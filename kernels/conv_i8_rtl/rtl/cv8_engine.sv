// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_engine — weight cache, MAC grid and accumulators (the HLS
// process_conv_kernel_tile's Phases 1-2).
//
//   weight vectors ─► fill ─► weight cache (2 banks: slab k+1 fills while sweep k reads)
//                                    │ one LN-lane word per channel and instant
//   patch beats ─► issue ─► operand pipeline ─► skew ─► 2 x TMP packed chains ─► write-back
//                    │   (replay file for m-tiles 1..G-1)   ▲ shifts, seeds     │
//                    └► seed reads (accumulators or bias) ───┘                   ▼
//                                   accumulator buffers (one per chunk parity) ─► drain
//
// A sweep walks (output row, pixel group, m-tile g, window position) at one
// instant per cycle, exactly the HLS flat sweep: each instant multiplies the
// NPIX pixels' LN-lane patch columns (a lane tile: two of the layout's tiles)
// against the weight words of the m-tile's TM channels.  A chain pair
// (cv8_mac_chain) serves one pixel and two channels: two chains of LH DSPs
// multiply packed weight pairs, accumulating DSPs behind them take the 16-term
// sums apart, shift them by the pixel's block shift (the patch beat's code:
// 7 - δ for an int8 x, 8 / 0 for an int16 x's high / low bytes), add the two
// chains' and sum the window (doc/plans/INT8_PLAN.md §10.6, §11.10).  The seed
// of an accumulator word — the bias for the first lane tile, else the stored
// partial sum — enters pixel x's accumulating DSPs at window position x (a
// window is at least NPIX instants); the window's sums leave them LH + 6
// cycles after its last instant and are stored, pixel 0 first, one a cycle.
// With a bank per pixel (PBANK, doc/plans/CONV8_WIDE_PLAN.md E1) every pixel
// seeds at the window's first instant and all store in the same cycle, each in
// its own bank (pixel x of a group is a column = x mod NPIX: the drain reads
// a column's word from bank column mod NPIX, at the same address), so a window
// is n_pos instants.
// The fill takes a lane
// tile's two tiles one after the other (the first in a holding buffer) and
// writes each position's 32 lanes at once.  A depthwise sweep is a
// standard one with a single m-tile and diagonal weight words (channel m1
// holds only lane m1).  With int16 weights (fmt b5, INT8_PLAN §11.5: P4) a
// tap is two instants, its high plane then its low plane (cache positions
// 2p and 2p + 1): one patch beat serves both — it is popped at the second —
// and the high instant's code takes 8 more (15 - δ).  Paired (j.pr: int16
// weights, at most 8 output channels) a tap is one instant: channel m's low
// plane is cache column 2m and its high plane column 2m + 1, the two fields of
// grid column m's DSPs; the high field's accumulating DSPs take 2^(code + 8),
// the bias seeds the low field (cv8_bias puts record m in lane 2m, 0 in lane
// 2m + 1), and the write-back stores the sum of lanes 2m and 2m + 1 in lane 2m
// (lane 2m + 1: 0), so stored sums seed as they are and the drain reads channel
// m in lane 2m.  Blocked int8 weights (fmt b6, INT8_PLAN §11.11): each weight
// vector carries its block's code 7 - δ (cv8_wload; 0 otherwise), the cache word
// a channel's chain A and chain B codes beside its lanes; the accumulating DSP of
// pixel x, channel m and chain h shifts by x's code plus the weights' (0..14):
// one one-hot per accumulating DSP.
//
// The grid's DSPs and the 48 UltraRAMs fill a large part of the device,
// so every signal that reaches all chains or all RAMs is a fan-out tree of
// registers — one copy near the source, one per column group, one per column
// (or chain) next to its DSPs or RAMs — and every RAM read has its output
// register: no register drives loads that lie far apart.
// ---------------------------------------------------------------------------
module cv8_engine
  import cv8_pkg::*;
#(
  parameter int NPIX  = 2,                 // output pixels per instant (a power of two)
  parameter bit PBANK = 1'b0,              // an accumulator bank per pixel (E1)
  parameter int NV    = 1                  // fill streams (weight loaders; E2): 1, 2 or 4
)
(
  input  logic          clk,
  input  logic          rst,
  input  job_t          j,

  input  logic          fq_valid,          // sweep descriptors for the fill
  output logic          fq_ready,
  input  sweep_t        fq,
  input  logic [NV-1:0] wv_valid,          // weight vectors (standard) / beats (depthwise), per stream
  output logic [NV-1:0] wv_ready,
  input  logic [NV-1:0][TIC*WLW+WCW-1:0] wv_data,   // int8 weights: one 16-lane beat, its block code

  input  logic          eq_valid,          // sweep descriptors for the issue
  output logic          eq_ready,
  input  sweep_t        eq,

  input  logic          pt_valid,          // patch beats: pixel x lane l at [x*PXW + l*XW +: XW]
  output logic          pt_ready,
  input  logic [NPIX*PXW-1:0] pt_data,

  input  logic          bias_ok,           // the bias RAM is loaded
  output logic [6:0]    bias_tile,         // the m-tile of this instant's bias
  input  logic [TM*32-1:0] bias_vec,       // the biases (int32) of the previous cycle's bias_tile

  output logic          dr_valid,          // finished chunks
  input  logic          dr_ready,
  output dreq_t         dr,
  input  logic          d_ren,             // the drain's reads
  input  logic          d_par,
  input  logic [(PBANK ? NPIX : 1)-1:0][11:0] d_addr,         // per bank (PBANK: pixel x's bank x)
  output logic [(PBANK ? NPIX : 1)-1:0][TM*ACW-1:0] d_rdata,  // three cycles after d_ren
  input  logic          d_free,            // the drain is done with buffer d_free_par
  input  logic          d_free_par,

  output logic          idle
);
  // ---- the operand pipeline (issue cycle I) ---------------------------------------------
  //   I+1  weight-cache address (a copy per column group), I+2 one per column; the RAM
  //   latch I+3, its output register I+4, a register I+5, lane 0's
  //   operand register next to the DSPs: E = I + D_E.
  localparam int D_E  = 6;                 // issue -> E (lane 0's operands at the DSPs)
  localparam int LAT  = D_E + LH + 6;      // issue -> the window's sums (cv8_mac_chain)
  localparam int WBS  = 3;                 // write-back registers: the pixel mux, a middle one, a copy per buffer
  localparam int LSTO = LAT + WBS + NPIX - 1;   // issue -> the cycle of an instant's last store (pixel NPIX - 1)
  localparam int PATCH_W = NPIX * PXW;     // a patch beat: the group's NPIX columns
  localparam int LPX  = $clog2(NPIX);
  localparam int NG   = 4;                 // column groups of the fan-out trees
  // the card's configuration (fill streams NV > 1: ports wider than 16 bytes):
  // its timing stages (doc/plans/CONV8_WIDE_PLAN.md §6 E4)
  localparam bit WIDE = (NV > 1);
  localparam int GW   = TM / NG;           // channels per group
  localparam int GWP  = TMP / NG;          // grid columns (channel pairs) per group
  localparam int WW   = PXW;               // one pixel's patch column (LN lanes, the shift code)
  localparam int PSN  = 16;                // WIDE: the patch register's select copies
  localparam int PSC  = PATCH_W / PSN;
  localparam int WVW  = TIC * WLW;         // one weight vector of the loader (a tile's 16 int8 lanes)
  localparam int WVC  = WVW + WCW;         // the vector with its block code (blocked weights; else 0)
  localparam int WWW  = LN * WLW;          // one weight-cache word (the lane tile's 32 int8 lanes)
  localparam int WWC  = WWW + 2 * WCW;     // the word with its chains' codes {chain B's, chain A's}
  // The block shifts reach the chains (chain B's accumulating DSPs; chain A's
  // a cycle later) at E + LH + 1 = I + SHT, the seeds (chain B's C ports) at
  // E + LH + 3 = I + SDL, wfb (chain A's) at E + LH + 4 = I + SDL + 1.  The
  // seed read (the accumulator word or the bias) is issued from the control
  // delay line SRD cycles after the issue, so the word arrives in time.
  localparam int SHT  = D_E + LH + 1;      // issue -> the shifts at the chains (23)
  localparam int SDL  = D_E + LH + 3;      // issue -> the seeds at the chains (25)
  localparam int SWF  = SDL + 1;           // issue -> wfb at the chains (26)
  localparam int SRD  = SDL - 6;           // issue -> the seed read's address (19)
  // A sweep that reads stored partial sums may start right behind one at least
  // HAZ instants long: a word's store (issue + LAT + WBS) lands before the
  // next sweep reads it (issue + SRD + 2), at least L - n_win + 3 cycles
  // later (the check below still assumes one cycle less: one to spare).
  localparam int HAZ  = 80;

  // the weight cache address {bank, tile, khi, kwi} is a bit concatenation
  if (WC_ROW != 8 || MAXK > WC_ROW || MPG != 4 || WC_WORDS != 512) begin : g_wc_check
    $error("cv8_engine: the weight cache address assumes WC_ROW = 8, MPG = 4");
  end
  if (HAZ < LAT + WBS - (SRD + 2) + MAXWIN || MAXWIN < MAXK * MAXK || WC_POS < MAXWIN) begin : g_haz_check
    $error("cv8_engine: HAZ too short for the store latency");
  end
  if (NV != 1 && NV != 2 && NV != 4) begin : g_nv_check
    $error("cv8_engine: NV = %0d: 1, 2 or 4", NV);
  end
  if (D_E != 6 || TMP % NG != 0) begin : g_pipe_check
    $error("cv8_engine: the operand pipeline assumes D_E = 6");
  end

  // the job constants the engine uses, registered here: j is stable from one
  // cycle before the units' reset, so the copy is valid from the reset on
  logic [2:0]  jq_kh, jq_kw;
  logic [5:0]  jq_n_pos;
  logic [6:0]  jq_n_win;
  logic [6:0]  jq_n_tap;                   // the fill's cache positions per channel: n_pos, 2 * n_pos (w16)
  logic [6:0]  jq_n_iss;                   // the window's instants that take a tap: n_pos, 2 * n_pos (w16
                                           // unpaired)
  logic        jq_w16, jq_pr;
  logic        jq_pop2;                    // a beat serves a tap's two instants (w16 unpaired)
  logic [CHB-1:0] jq_out_ch;
  logic [6:0]  jq_m_tiles;
  logic [12:0] jq_row_words;
  logic        jq_dwm;
  logic [11:0] jq_mtx [NPIX];              // x * m_tiles: pixel x's accumulator word past pixel 0's (x >= 2)
  always_ff @(posedge clk) begin
    jq_kh        <= j.kh;
    jq_kw        <= j.kw;
    jq_n_pos     <= j.n_pos;
    jq_n_win     <= j.n_win;
    jq_n_tap     <= j.wbr ? {1'b0, j.n_pos} : j.wpos;      // (wbr: an int8 entry per position)
    jq_n_iss     <= ((j.w16 && j.pr) || j.wbr) ? {1'b0, j.n_pos} : j.wpos;
    jq_w16       <= j.w16;
    jq_pr        <= j.w16 && j.pr;
    jq_pop2      <= j.w16 && !j.pr;
    jq_out_ch    <= CHB'(j.out_ch);    // <= MAXOC inside the contract
    jq_m_tiles   <= j.m_tiles;
    jq_row_words <= j.row_words;
    jq_dwm       <= j.dwm;
    for (int x = 2; x < NPIX; x++) jq_mtx[x] <= 12'(x) * {5'b0, j.m_tiles};
  end

  // ===========================================================================
  // Slab bookkeeping.  Slab k (= sweep k) lives in bank k mod 2.  cB fills
  // begun, cF slabs filled, cS sweeps started, cR sweeps done reading (all
  // mod 4): the fill may begin slab cB when bank cB mod 2 is no longer read
  // (cB - cR < 2), a sweep may start when its slab is in (cF != cS).
  // ===========================================================================
  logic [1:0] cB, cF, cS, cR;
  logic       f_done_pulse, s_start, r_done;

  // ===========================================================================
  // Fill.  NV streams (doc/plans/CONV8_WIDE_PLAN.md §5 E2), stream k the
  // weight loader k's vectors, writing the columns c with (c / 2) mod NV = k
  // (channels 2k + 2NV i and 2k + 2NV i + 1; paired, whose channel m writes
  // columns 2m and 2m + 1: k + NV i) — NV columns a cycle.  A slab is filled
  // when every stream is done.  The weight vectors pass a two-entry FIFO
  // first: its count is a register, so neither side's handshake reaches the
  // other's logic.
  // ===========================================================================
  logic [NV-1:0] f_actv, f_fin, f_fd, wf_valid;
  logic          f_act, f_all;
  assign f_act        = |f_actv;
  assign f_all        = &(f_fd | f_fin);
  assign f_done_pulse = f_all;
  always_ff @(posedge clk)
    if (rst) f_fd <= '0;
    else     f_fd <= f_all ? '0 : (f_fd | f_fin);

  logic [1:0]  f_ahead;
  assign f_ahead  = cB - cR;
  assign fq_ready = !f_act && (f_ahead != 2'd2);

  function automatic logic [4:0] mvalid(input logic [CHB-1:0] rem);
    return (rem >= CHB'(TM)) ? 5'(TM) : rem[4:0];
  endfunction

  // the write reaches the RAMs through two registers: one copy, then one per
  // column group (it lands the cycle after f_done_pulse; the first read of a
  // sweep that waits for the slab is three cycles later): stream k's, wg_*[k]
  logic          wg_we   [NV][NG];
  logic [1:0]    wg_col  [NV][NG];
  logic [8:0]    wg_addr [NV][NG];
  logic [WWC-1:0] wg_data [NV][NG];

  for (genvar k = 0; k < NV; k++) begin : g_fs
    logic        wf_ready;
    logic [WVC-1:0] wf_data;
    logic [1:0]  wf_n;
    cv8_fifo #(.W(WVC), .D(2), .BRAM(1'b0)) u_wv (
      .clk, .rst, .in_valid (wv_valid[k]), .in_ready (wv_ready[k]), .in_data (wv_data[k]),
      .out_valid (wf_valid[k]), .out_ready (wf_ready), .out_data (wf_data), .count (wf_n)
    );

    logic        f_a, f_f;                 // the stream is filling; it is done (a pulse)
    assign f_actv[k] = f_a;
    assign f_fin[k]  = f_f;
    logic        f_dw, f_bank;
    logic [2:0]  f_t, f_gn;
    logic [4:0]  f_m1, f_mv;
    logic [CHB-1:0] f_mrem;
    logic [2:0]  f_khi, f_kwi;
    logic [5:0]  f_pos;
    logic [3:0]  f_q;
    logic        f_have;
    logic        f_init;                   // first fill cycle: f_mv from f_mrem
    logic        f_two;                    // the lane tile is two tiles: a channel's run is the first
                                           // tile's positions, then the second's
    logic        f_half;                   // the second tile's positions are filling
    logic [127:0] f_beat;
    logic        wc_we;
    logic [3:0]  wc_col;
    logic [8:0]  wc_addr;
    logic [WWC-1:0] wc_data;

    // the stream's channels: the first (own0), the one after f_m1 (m1n)
    logic [4:0]  own0, m1n;
    assign own0 = jq_pr ? 5'(k) : 5'(2 * k);
    assign m1n  = (NV == 1) ? f_m1 + 5'd1 : jq_pr ? f_m1 + 5'(NV) : f_m1[0] ? f_m1 + 5'(2 * NV - 1)
                                                                           : f_m1 + 5'd1;

    // the fill's write this cycle
    logic f_std_w, f_dw_w, f_dw_ld;
    assign f_std_w  = f_a && !f_init && !f_dw && wf_valid[k];
    assign f_dw_ld  = f_a && !f_init && f_dw && !f_have && wf_valid[k];
    assign f_dw_w   = f_a && !f_init && f_dw && f_have;
    assign wf_ready = f_std_w || f_dw_ld;

    // A lane tile of two tiles: the first tile's vectors of a channel wait in a
    // holding buffer (a position each); each of the second's is written with its
    // position's first-tile vector, lanes 0-15 and 16-31 of one cache word.  A
    // lone tile writes lanes 0-15 (lanes 16-31 meet zero patch lanes).
    logic [WVC-1:0] hb_rd;
    cv8_lutram #(.W(WVC), .D(WC_POS)) u_hb (
      .clk, .we (f_std_w && f_two && !f_half), .waddr (f_pos), .wdata (wf_data),
      .raddr (f_pos), .rdata (hb_rd)
    );

    // int16 weights: the cache position is the window index (high plane even);
    // paired, the tap p's planes go to position p of columns 2 m1 + 1 (high) and
    // 2 m1 (low)
    always_comb begin
      wc_we   = (f_std_w && (!f_two || f_half)) || f_dw_w;
      wc_col  = jq_pr ? {f_m1[2:0], !f_pos[0]} : f_m1[3:0];
      wc_addr = {f_bank, f_t[1:0], jq_pr ? {1'b0, f_pos[5:1]} : jq_w16 ? f_pos : {f_khi, f_kwi}};
      if (f_dw) begin
        wc_data = '0;
        for (int l = 0; l < TIC; l++)
          if (l == int'(f_m1)) wc_data[l * WLW +: WLW] = f_beat[f_q * WLW +: WLW];
      end else begin
        // the lanes, then the codes: chain B's (the second tile's vector), chain A's
        wc_data = f_two ? {wf_data[WVW +: WCW], hb_rd[WVW +: WCW], wf_data[WVW-1:0], hb_rd[WVW-1:0]}
                        : {{WCW{1'b0}}, wf_data[WVW +: WCW], {(WWW - WVW){1'b0}}, wf_data[WVW-1:0]};
      end
    end

    always_ff @(posedge clk) begin
      f_f <= 1'b0;
      if (rst) begin
        f_a <= 1'b0;
        f_have    <= 1'b0;
      end else if (!f_a) begin
        if (fq_valid && fq_ready) begin
          f_a <= 1'b1;
          f_dw   <= jq_dwm;
          f_bank <= cB[0];
          f_gn   <= fq.g_n;
          f_t    <= '0;
          f_m1   <= own0;
          f_mrem <= jq_out_ch - CHB'({fq.mt_base, 4'b0});
          f_init <= 1'b1;
          f_two  <= !jq_dwm && (fq.ch_valid > 6'(TIC));
          f_half <= 1'b0;
          f_khi  <= '0;
          f_kwi  <= '0;
          f_pos  <= '0;
          f_q    <= '0;
          f_have <= 1'b0;
        end
      end else if (f_init) begin
        f_mv   <= mvalid(f_mrem);
        f_init <= 1'b0;
        // (NV > 1) none of the stream's channels: only the last m-tile is partial
        if (NV > 1 && own0 >= mvalid(f_mrem)) begin
          f_a <= 1'b0;
          f_f  <= 1'b1;
        end
      end else if (!f_dw) begin
        if (f_std_w) begin
          // order (t, m1, khi, kwi); int16 weights (t, m1, position f_pos: the taps'
          // planes, high then low)
          logic plast;
          plast = jq_w16 ? (7'(f_pos) + 7'd1 == jq_n_tap)
                         : (f_kwi == jq_kw - 3'd1 && f_khi == jq_kh - 3'd1);
          f_pos <= f_pos + 6'd1;
          if (f_kwi != jq_kw - 3'd1) f_kwi <= f_kwi + 3'd1;
          else begin
            f_kwi <= '0;
            f_khi <= f_khi + 3'd1;
          end
          if (plast) begin
            f_pos  <= '0;
            f_khi  <= '0;
            f_kwi  <= '0;
            f_half <= f_two && !f_half;
            if (f_two && !f_half) ;         // the same channel's second tile
            else if (m1n < f_mv) f_m1 <= m1n;
            else begin
              f_m1 <= own0;
              if (f_t + 3'd1 == f_gn || (NV > 1 && own0 >= mvalid(f_mrem - CHB'(TM)))) begin
                f_a <= 1'b0;
                f_f  <= 1'b1;
              end else begin
                f_t    <= f_t + 3'd1;
                f_mrem <= f_mrem - CHB'(TM);
                f_mv   <= mvalid(f_mrem - CHB'(TM));
              end
            end
          end
        end
      end else begin
        // depthwise: one beat (16 positions) at a time, one position per cycle
        if (f_dw_ld) begin
          f_beat <= wf_data[WVW-1:0];
          f_have <= 1'b1;
          f_q    <= '0;
        end
        if (f_dw_w) begin
          if (f_kwi != jq_kw - 3'd1) f_kwi <= f_kwi + 3'd1;
          else begin
            f_kwi <= '0;
            f_khi <= f_khi + 3'd1;
          end
          f_q <= f_q + 4'd1;
          if (f_pos + 6'd1 == jq_n_pos) begin
            // the channel's last position: its remaining beat lanes are padding
            f_have <= 1'b0;
            f_pos  <= '0;
            f_khi  <= '0;
            f_kwi  <= '0;
            if (m1n >= f_mv) begin
              f_a <= 1'b0;
              f_f  <= 1'b1;
            end else begin
              f_m1 <= m1n;
            end
          end else begin
            f_pos <= f_pos + 6'd1;
            if (f_q == 4'd15) f_have <= 1'b0;
          end
        end
      end
    end

    logic unused_fs;
    assign unused_fs = f_t[2] ^ ^wf_n;

    // the write: one copy, then one per column group (the stream's own registers)
    (* keep = "true" *) logic          wk_we   [NG];
    (* keep = "true" *) logic [1:0]    wk_col  [NG];
    (* keep = "true" *) logic [8:0]    wk_addr [NG];
    (* keep = "true" *) logic [WWC-1:0] wk_data [NG];
    for (genvar g = 0; g < NG; g++) begin : g_o
      assign wg_we[k][g]   = wk_we[g];
      assign wg_col[k][g]  = wk_col[g];
      assign wg_addr[k][g] = wk_addr[g];
      assign wg_data[k][g] = wk_data[g];
    end
    logic          wc_we_q;
    logic [3:0]    wc_col_q;
    logic [8:0]    wc_addr_q;
    logic [WWC-1:0] wc_data_q;
    always_ff @(posedge clk) begin
      wc_we_q   <= wc_we && !rst;
      wc_col_q  <= wc_col;
      wc_addr_q <= wc_addr;
      wc_data_q <= wc_data;
      for (int g = 0; g < NG; g++) begin
        wk_we[g]   <= wc_we_q && (int'(wc_col_q) / GW == g) && !rst;
        wk_col[g]  <= wc_col_q[1:0];
        wk_addr[g] <= wc_addr_q;
        wk_data[g] <= wc_data_q;
      end
    end
  end
  // ===========================================================================
  // Weight cache: TM columns (one per channel of the m-tile) of WC_WORDS
  // words of LN lanes; columns [0, TM/2) in block RAM, [TM/2, TM) in
  // UltraRAM.  Address {bank, tile, khi, kwi}.  A column is WQ = 4 RAMs of 64
  // bits, one per group of 4 int8 lanes of each chain (lanes 4k..4k+3 and
  // LH+4k..LH+4k+3: the two chains take their weight lanes at the same times),
  // and group k is read 4k cycles after group 0: that is most of the weight
  // lanes' skew (lane l at E + (l mod LH) - 1); up to three registers per lane
  // take the rest (doc/plans/AREA_PLAN.md).  A 512 x 64 group is a RAMB36 or
  // one UltraRAM, as 512 x 32 was.
  // Columns 2j and 2j + 1 feed the packed pairs of grid column j.  From the
  // issue: the address register at I + 1 (a copy per column group of the
  // fan-out trees: the columns span the BRAM and UltraRAM sites), delayed 4k
  // for RAM group k (a copy per column group), its copy per column and RAM
  // group at I + 2 + 4k (each drives one RAM), the RAM latch, the RAM's
  // output register, then one more register
  // at I + 5 + 4k (in the fabric, toward the DSP columns: keep, or synthesis
  // takes it into the UltraRAM's output pipeline).  A column past the
  // m-tile's channels reads stale weights: it only feeds accumulator lanes
  // of channels >= out_ch, which every seed from the bias overwrites and the
  // drain never emits.  The writes are not delayed: a sweep's bank is
  // released 4 (WQ - 1) cycles later instead.  The last group's word also
  // holds the channel's block codes (6 bits: the RAMs are 72 bits wide), read
  // at I + 5 + WSK.
  // ===========================================================================
  localparam int WQ  = 4;                  // RAM groups per column
  localparam int WQW = LH * WLW / WQ;      // 32 bits: 4 int8 lanes of a chain
  localparam int WQL = LH / WQ;            // lanes per group and chain
  localparam int WSK = 4 * (WQ - 1);       // the last group's read delay
  (* keep = "true" *) logic [8:0] wa1 [NG];                         // I + 1, per column group
  (* keep = "true", srl_style = "register" *) logic [8:0] wa_dl [NG][1:WSK];   // wa1 delayed: at I + 1 + d
  (* keep = "true" *) logic [8:0] wa_q [TM][WQ];   // I + 2 + 4k, per column and group
  logic [2*WQW-1:0] wr_q [TM][WQ];         // group k's word {chain B's, chain A's}, I + 5 + 4k
  logic [2*WCW-1:0] wcw_q [TM];            // the channel's codes {chain B's, chain A's}, I + 5 + WSK

  for (genvar m = 0; m < TM; m++) begin : g_wc
    localparam int G = m / GW;
    localparam int S = (m / 2) % NV;       // its fill stream
    for (genvar k = 0; k < WQ; k++) begin : g_q
      localparam int QW = 2 * WQW + ((k == WQ - 1) ? 2 * WCW : 0);
      logic [QW-1:0] wd, rd0, rd1;
      (* keep = "true" *) logic [QW-1:0] rd2;   // not absorbed into the UltraRAM
      if (k == WQ - 1) begin : g_cw
        assign wd = {wg_data[S][G][WWW +: 2 * WCW], wg_data[S][G][LH * WLW + k * WQW +: WQW],
                     wg_data[S][G][k * WQW +: WQW]};
        assign wcw_q[m] = rd2[2 * WQW +: 2 * WCW];
      end else begin : g_nc
        assign wd = {wg_data[S][G][LH * WLW + k * WQW +: WQW], wg_data[S][G][k * WQW +: WQW]};
      end
      if (m < TM / 2) begin : g_b
        (* ram_style = "block" *) logic [QW-1:0] mem [WC_WORDS];
        always_ff @(posedge clk) begin
          if (wg_we[S][G] && wg_col[S][G] == 2'(m % GW)) mem[wg_addr[S][G]] <= wd;
          rd0 <= mem[wa_q[m][k]];
        end
      end else begin : g_u
        (* ram_style = "ultra" *) logic [QW-1:0] mem [WC_WORDS];
        always_ff @(posedge clk) begin
          if (wg_we[S][G] && wg_col[S][G] == 2'(m % GW)) mem[wg_addr[S][G]] <= wd;
          rd0 <= mem[wa_q[m][k]];
        end
      end
      always_ff @(posedge clk) begin
        rd1 <= rd0;                        // the RAM's output register
        rd2 <= rd1;
      end
      assign wr_q[m][k] = rd2[2 * WQW - 1:0];
    end
  end

  // ===========================================================================
  // Issue
  // ===========================================================================
  logic        s_act, s_bank;
  sweep_t      sd;
  logic [12:0] s_oh, s_grp, s_owa, s_word, s_wrow;
  logic [2:0]  s_g, s_khi, s_kwi;
  logic [5:0]  s_pos;
  logic [15:0] s_iters, prev_iters;
  logic        pipe_empty;

  typedef enum logic [1:0] {B_FREE, B_ENG, B_DRAIN} own_t;
  own_t        own [2];

  // need: the instant takes a patch beat (tile 0's taps); with int16 weights
  // (unpaired) a beat serves its tap's two instants and is popped at the second
  // (odd) one
  logic need, adv, s_lastit, s_first, s_lastp, s_atpos;
  logic [NPIX-1:0] s_v;                    // pixel x is the ow-tile's (cv8_patch's in_t)
  assign s_atpos  = ({1'b0, s_pos} < jq_n_iss);
  assign need     = s_act && s_atpos && (s_g == 3'd0);
  assign adv      = s_act && (!need || pt_valid);
  assign pt_ready = adv && need && (s_pos[0] || !jq_pop2);
  assign s_first  = (s_pos == 6'd0);
  assign s_lastp  = ({1'b0, s_pos} + 7'd1 == jq_n_win);
  for (genvar x = 0; x < NPIX; x++) begin : g_sv
    assign s_v[x] = ((x == NPIX - 1) || (s_owa + 13'(x) >= sd.ow_start)) &&
                    ((x == 0) || (s_owa + 13'(x) < sd.ow_end));
  end
  assign s_lastit = s_lastp && (s_g + 3'd1 == sd.g_n) && (s_grp + 13'd1 == sd.n_grps) &&
                    (s_oh + 13'd1 == sd.coh);

  logic slab_in, bias_in, buf_in, haz_ok;
  assign slab_in  = (cF != cS);
  assign bias_in  = !eq.seed_bias || bias_ok;
  assign buf_in   = !eq.chunk_first || (own[eq.par] == B_FREE);
  assign haz_ok   = eq.seed_bias || pipe_empty || (prev_iters >= 16'(HAZ));
  assign eq_ready = !s_act && slab_in && bias_in && buf_in && haz_ok;
  assign s_start  = eq_valid && eq_ready;

  // replay file: the window's patch beats, written at tile 0 (a cycle after
  // the issue, from the first patch register), read at tiles 1..G-1 — at
  // least n_win >= 2 instants later (int16 weights: both instants of a tap)
  logic [PATCH_W-1:0] rf_rdata;
  logic [PATCH_W-1:0] patch0;               // the instant's patch beat (tile 0) or its replay
  logic [PATCH_W-1:0] pd [1:D_E];           // the patch root chain: pd[k] at I + k
  (* max_fanout = 64 *) logic rf_we_q;
  logic [5:0] rf_wa_q;
  always_ff @(posedge clk) begin
    rf_we_q <= adv && need;
    rf_wa_q <= s_pos;
  end
  // A window of one instant (PBANK) reads the beat at the next m-tile's
  // instant, the cycle its write lands: from the write's data.
  logic [PATCH_W-1:0] rf_out;
  if (WIDE) begin : g_rfw
    // the card: each pixel's file with its own write enable and address, and
    // the patch register's selects as registers, one per 73 bits — sg0 is
    // (s_g == 0), byp (rf_we_q && rf_wa_q == s_pos): the write lands where the
    // read is only after the window's last position (s_pos 0 again; a window
    // of one instant)
    (* keep = "true" *) logic       rf_we_x [NPIX];
    (* keep = "true" *) logic [5:0] rf_wa_x [NPIX];
    always_ff @(posedge clk)
      for (int x = 0; x < NPIX; x++) begin
        rf_we_x[x] <= adv && need;
        rf_wa_x[x] <= s_pos;
      end
    for (genvar x = 0; x < NPIX; x++) begin : g_rf
      cv8_lutram #(.W(WW), .D(64)) u_rf (
        .clk, .we (rf_we_x[x]), .waddr (rf_wa_x[x]), .wdata (pd[1][x * WW +: WW]),
        .raddr (s_pos), .rdata (rf_rdata[x * WW +: WW])
      );
    end
    if (PATCH_W % PSN != 0) begin : g_ps_check
      $error("cv8_engine: the patch selects assume PATCH_W %% 16 == 0");
    end
    (* keep = "true" *) logic sg0 [PSN];
    (* keep = "true" *) logic byp [PSN];
    always_ff @(posedge clk)
      for (int k = 0; k < PSN; k++) begin
        if (!rst) begin
          if (s_start)                sg0[k] <= 1'b1;
          else if (adv && s_lastp)    sg0[k] <= (s_g + 3'd1 == sd.g_n) || (s_g == 3'd7);
        end
        byp[k] <= adv && need && s_lastp && s_first && PBANK;
      end
    always_comb
      for (int k = 0; k < PSN; k++)
        patch0[k * PSC +: PSC] = sg0[k] ? pt_data[k * PSC +: PSC]
                               : byp[k] ? pd[1][k * PSC +: PSC] : rf_rdata[k * PSC +: PSC];
    assign rf_out = rf_rdata;
    logic unused_rf;
    assign unused_rf = rf_we_q ^ ^rf_wa_q ^ ^rf_out;
  end else begin : g_rfn
    for (genvar x = 0; x < NPIX; x++) begin : g_rf
      cv8_lutram #(.W(WW), .D(64)) u_rf (
        .clk, .we (rf_we_q), .waddr (rf_wa_q), .wdata (pd[1][x * WW +: WW]),
        .raddr (s_pos), .rdata (rf_rdata[x * WW +: WW])
      );
    end
    if (PBANK) begin : g_rf_byp
      assign rf_out = (rf_we_q && rf_wa_q == s_pos) ? pd[1] : rf_rdata;
    end else begin : g_rf_ram
      assign rf_out = rf_rdata;
    end
    always_comb patch0 = (s_g == 3'd0) ? pt_data : rf_out;   // zeroed at I + 2 (pgate)
  end

  // the bias RAM's read address: the instant's m-tile, SRD cycles after the
  // issue (cv8_bias registers it: the word arrives a cycle later)
  assign bias_tile = ctl_d[SRD].btile;

  always_ff @(posedge clk) begin
    if (rst) begin
      s_act      <= 1'b0;
      prev_iters <= 16'hFFFF;
      own[0]     <= B_FREE;
      own[1]     <= B_FREE;
    end else begin
      if (s_start) begin
        s_act   <= 1'b1;
        sd      <= eq;
        s_bank  <= cS[0];
        s_oh    <= '0;
        s_grp   <= '0;
        s_g     <= '0;
        s_pos   <= '0;
        s_khi   <= '0;
        s_kwi   <= '0;
        s_owa   <= eq.grp_base;
        s_word  <= eq.wrow0;
        s_wrow  <= eq.wrow0;
        s_iters <= '0;
        if (eq.chunk_first) own[eq.par] <= B_ENG;
      end else if (adv) begin
        if (s_iters != 16'hFFFF) s_iters <= s_iters + 16'd1;
        if (s_lastit) begin
          s_act      <= 1'b0;
          prev_iters <= (s_iters == 16'hFFFF) ? s_iters : s_iters + 16'd1;
        end
        if (s_lastp) begin
          s_pos <= '0;
          s_khi <= '0;
          s_kwi <= '0;
          if (s_g + 3'd1 == sd.g_n) begin
            s_g <= '0;
            if (s_grp + 13'd1 == sd.n_grps) begin
              s_grp  <= '0;
              s_owa  <= sd.grp_base;
              s_wrow <= s_wrow + jq_row_words;
              s_word <= s_wrow + jq_row_words;
              s_oh   <= s_oh + 13'd1;
            end else begin
              s_grp  <= s_grp + 13'd1;
              s_owa  <= s_owa + 13'(NPIX);
              s_word <= s_word + (13'(jq_m_tiles) << LPX) - {10'b0, sd.g_n} + 13'd1;
            end
          end else begin
            s_g    <= s_g + 3'd1;
            s_word <= s_word + 13'd1;
          end
        end else begin
          s_pos <= s_pos + 6'd1;
          if (s_pos + 6'd1 < jq_n_pos) begin
            if (s_kwi == jq_kw - 3'd1) begin
              s_kwi <= '0;
              s_khi <= s_khi + 3'd1;
            end else begin
              s_kwi <= s_kwi + 3'd1;
            end
          end
        end
      end
      if (dr_valid && dr_ready) own[dr.par] <= B_DRAIN;
      if (d_free) own[d_free_par] <= B_FREE;
    end
  end

  // a sweep's bank is released the cycle after its last weight read reached
  // the RAMs (issue + 2, the last group WSK cycles later)
  logic [WSK+2:0] r_pipe;
  always_ff @(posedge clk) begin
    if (rst) r_pipe <= '0;
    else     r_pipe <= {r_pipe[WSK+1:0], adv && s_lastit};
  end
  assign r_done = r_pipe[WSK+2];

  always_ff @(posedge clk) begin
    if (rst) begin
      cB <= '0; cF <= '0; cS <= '0; cR <= '0;
    end else begin
      if (!f_act && fq_valid && fq_ready) cB <= cB + 2'd1;
      if (f_done_pulse) cF <= cF + 2'd1;
      if (s_start)      cS <= cS + 2'd1;
      if (r_done)       cR <= cR + 2'd1;
    end
  end

  // ===========================================================================
  // Operand pipeline.  Issue cycle I; weights and patches meet at E = I + D_E
  // (chain B's patch lanes a cycle early); the shifts at E + LH + 1, the seeds
  // at E + LH + 3, wfb at E + LH + 4 (cv8_mac_chain); sums at E + LH + 6 =
  // I + LAT; pixel x's stored at I + LAT + WBS + x.
  // ===========================================================================
  typedef struct packed {
    logic        v;                        // a real instant (not a bubble)
    logic        first, last;
    logic [NPIX-1:0] vp;                   // pixel x is the ow-tile's
    logic [NPIX-1:0] sp;                   // pixel x takes its seed now (window position x)
    logic        sbias;                    // seeds from the bias
    logic        par;
    logic [11:0] w0;                       // pixel 0's accumulator word
    logic [NPIX-1:1][11:0] wp;             // pixel x's: w0 + x * m_tiles
    logic [6:0]  btile;                    // the m-tile (its bias)
    logic        cdone;                    // the last instant of a chunk
  } ctl_t;

  ctl_t ctl0;
  always_comb begin
    ctl0.v     = adv;
    ctl0.first = s_first;
    ctl0.last  = s_lastp;
    ctl0.vp    = s_v;
    for (int x = 0; x < NPIX; x++) ctl0.sp[x] = PBANK ? (s_pos == 6'd0) : (s_pos == 6'(x));
    ctl0.sbias = sd.seed_bias;
    ctl0.par   = sd.par;
    ctl0.w0    = s_word[11:0];
    for (int x = 1; x < NPIX; x++)
      ctl0.wp[x] = s_word[11:0] + ((x == 1) ? {5'b0, jq_m_tiles} : jq_mtx[x]);
    ctl0.btile = sd.mt_base + {4'b0, s_g};
    ctl0.cdone = s_lastit && sd.chunk_last;
  end

  // control delay line: ctl_d[k] is the instant issued k cycles ago
  ctl_t ctl_d [1:LSTO];
  always_ff @(posedge clk) begin
    if (rst) begin
      for (int k = 1; k <= LSTO; k++) ctl_d[k] <= '0;
    end else begin
      ctl_d[1] <= ctl0;
      for (int k = 2; k <= LSTO; k++) ctl_d[k] <= ctl_d[k - 1];
    end
  end

  always_comb begin
    pipe_empty = !s_act;
    for (int k = 1; k <= LSTO; k++) if (ctl_d[k].v) pipe_empty = 1'b0;
  end

  // weights: the address tree (a copy per column group, then one per column
  // and RAM group; INT8_PLAN §11.12)
  always_ff @(posedge clk) begin
    for (int g = 0; g < NG; g++) begin
      wa1[g] <= {s_bank, s_g[1:0], jq_w16 ? s_pos : {s_khi, s_kwi}};
      wa_dl[g][1] <= wa1[g];
      for (int d = 2; d <= WSK; d++) wa_dl[g][d] <= wa_dl[g][d - 1];
    end
    for (int m = 0; m < TM; m++) begin
      wa_q[m][0] <= wa1[m / GW];
      for (int k = 1; k < WQ; k++) wa_q[m][k] <= wa_dl[m / GW][4 * k];
    end
  end

  // patches: the root chain pd[1..D_E], zeroed at I + 2 for bubbles and
  // positions past the window (pgate: one copy per PGC bits)
  localparam int PGN = 8;
  localparam int PGC = PATCH_W / PGN;
  if (PATCH_W % PGN != 0) begin : g_pg_check
    $error("cv8_engine: the patch gate assumes PATCH_W %% 8 == 0");
  end
  (* keep = "true" *) logic pgate [PGN];
  always_ff @(posedge clk) begin
    for (int k = 0; k < PGN; k++) pgate[k] <= adv && s_atpos;
    pd[1] <= patch0;
    for (int k = 0; k < PGN; k++) pd[2][k * PGC +: PGC] <= pgate[k] ? pd[1][k * PGC +: PGC] : '0;
    for (int k = 3; k <= D_E; k++) pd[k] <= pd[k - 1];
  end

  // ===========================================================================
  // Accumulator buffers: AWORDS words of TM x ACW bits per chunk parity.  Port
  // A reads (the seeds, or the drain when it owns the buffer), port B writes
  // (the write-back).  Read latency 3: address register, the RAM latch and
  // its output register.  The seed's address is taken from the control delay
  // line at I + SRD and registered once more (aaddr1), so its word arrives at
  // I + SRD + 4, where the seed register selects the buffer, bias or partial
  // sum in one step.  (The drain takes a buffer only after the chunk's last
  // store, so every seed read of the chunk is done by then.)
  // ===========================================================================
  // the stores: a copy per buffer (and bank), from the write-back below
  localparam int NB = PBANK ? NPIX : 1;           // accumulator banks per buffer
  (* keep = "true" *) logic             wq2_we   [2][NB];
  (* keep = "true" *) logic [11:0]      wq2_addr [2][NB];
  (* keep = "true" *) logic [TM*ACW-1:0] wq2_data [2][NB];

  // the seed words at the chains, per pixel (one buffer: the same word for all)
  logic [ACW-1:0]   swc [NPIX][TM];               // I + SDL
  logic [TM*32-1:0] bias_d2, bias_d3, bias_d4;   // I + SRD + 2 .. + 4
  (* keep = "true" *) logic par4 [NG];            // ctl.par, I + SRD + 4
  (* keep = "true" *) logic sb4  [NG];            // ctl.sbias, I + SRD + 4
  (* keep = "true" *) logic sp5 [NPIX][NG];       // pixel x seeds now: per group, I + SDL - 1
  (* keep = "true" *) logic sp6 [NPIX][TMP];      // per chain, I + SDL
  always_ff @(posedge clk) begin
    bias_d2 <= bias_vec;
    bias_d3 <= bias_d2;
    bias_d4 <= bias_d3;
    for (int g = 0; g < NG; g++) begin
      par4[g]   <= ctl_d[SRD + 3].par;
      sb4[g]    <= ctl_d[SRD + 3].sbias;
      for (int x = 0; x < NPIX; x++) sp5[x][g] <= ctl_d[SRD + 4].v && ctl_d[SRD + 4].sp[x];
    end
    for (int x = 0; x < NPIX; x++)
      for (int c = 0; c < TMP; c++) sp6[x][c] <= sp5[x][c / GWP];
  end

  // the drain's buffer: three cycles after its address
  logic [2:0] dpar_d;
  always_ff @(posedge clk) dpar_d <= {dpar_d[1:0], d_par};

  logic unused_ren;
  assign unused_ren = d_ren;

  if (!PBANK) begin : g_one
    logic [TM*ACW-1:0] acc_rd [2];
    logic [11:0]      a_ra [2];
    logic [11:0]      aaddr1;                        // I + SRD + 1

    always_ff @(posedge clk) begin
      aaddr1 <= ctl_d[SRD].w0;
      for (int x = 1; x < NPIX; x++)
        if (ctl_d[SRD].sp[x] && ctl_d[SRD].vp[x]) aaddr1 <= ctl_d[SRD].wp[x];
      for (int b = 0; b < 2; b++)
        a_ra[b] <= (own[b] == B_DRAIN) ? d_addr[0] : aaddr1;
    end

    for (genvar b = 0; b < 2; b++) begin : g_acc
      (* ram_style = "ultra" *) logic [TM*ACW-1:0] mem [AWORDS];
      logic [TM*ACW-1:0] r1, r2;
      always_ff @(posedge clk) begin
        if (wq2_we[b][0]) mem[wq2_addr[b][0]] <= wq2_data[b][0];
        r1 <= mem[a_ra[b]];
        r2 <= r1;
      end
      assign acc_rd[b] = r2;
    end
    assign d_rdata[0] = acc_rd[dpar_d[2]];

    // Seeds.  I + SRD + 4: the accumulator word (both buffers); + 5: the
    // chunk's buffer's word or the bias (one copy, one LUT per bit; the lanes
    // of channels >= out_ch are not masked: never emitted); + 6 = I + SDL:
    // again, near the columns, on the accumulating DSPs' C ports, whose
    // register's reset zeroes it unless the pixel seeds now (pixel x at its
    // position x).
    logic [ACW-1:0] sw5 [TM];                     // I + SRD + 5
    logic [ACW-1:0] sw6 [TM];                     // I + SDL
    always_ff @(posedge clk) begin
      for (int m = 0; m < TM; m++) begin
        if (sb4[m / GW])       sw5[m] <= {{(ACW-32){bias_d4[m * 32 + 31]}}, bias_d4[m * 32 +: 32]};
        else if (par4[m / GW]) sw5[m] <= acc_rd[1][m * ACW +: ACW];
        else                   sw5[m] <= acc_rd[0][m * ACW +: ACW];
        sw6[m] <= sw5[m];
      end
    end
    always_comb
      for (int x = 0; x < NPIX; x++)
        for (int m = 0; m < TM; m++) swc[x][m] = sw6[m];

  end else begin : g_bank
    // A bank per pixel and buffer: pixel x's words in bank x, each the
    // buffer's whole address space (one UltraRAM deep).  Every pixel's seed
    // is read at once, at its own word.
    logic [TM*ACW-1:0] acc_rd [2][NPIX];
    logic [11:0]      a_ra [2][NPIX];
    logic [11:0]      aaddr1 [NPIX];                 // I + SRD + 1

    always_ff @(posedge clk) begin
      aaddr1[0] <= ctl_d[SRD].w0;
      for (int x = 1; x < NPIX; x++) aaddr1[x] <= ctl_d[SRD].wp[x];
      for (int b = 0; b < 2; b++)
        for (int x = 0; x < NPIX; x++)
          a_ra[b][x] <= (own[b] == B_DRAIN) ? d_addr[x] : aaddr1[x];
    end

    for (genvar b = 0; b < 2; b++) begin : g_acc
      for (genvar x = 0; x < NPIX; x++) begin : g_x
        (* ram_style = "ultra" *) logic [TM*ACW-1:0] mem [AWORDS];
        logic [TM*ACW-1:0] r1, r2;
        always_ff @(posedge clk) begin
          if (wq2_we[b][x]) mem[wq2_addr[b][x]] <= wq2_data[b][x];
          r1 <= mem[a_ra[b][x]];
          r2 <= r1;
        end
        assign acc_rd[b][x] = r2;
      end
    end
    always_comb for (int x = 0; x < NPIX; x++) d_rdata[x] = acc_rd[dpar_d[2]][x];

    // Seeds: as with one buffer, each pixel from its own bank's word.  The
    // selects: par4 / sb4, or (WIDE: the banks lie far apart) a copy of them
    // per pixel and column group
    logic sbx [NPIX][NG];
    logic pax [NPIX][NG];
    if (WIDE) begin : g_selx
      (* keep = "true" *) logic par4x [NPIX][NG];
      (* keep = "true" *) logic sb4x  [NPIX][NG];
      always_ff @(posedge clk)
        for (int x = 0; x < NPIX; x++)
          for (int g = 0; g < NG; g++) begin
            par4x[x][g] <= ctl_d[SRD + 3].par;
            sb4x[x][g]  <= ctl_d[SRD + 3].sbias;
          end
      for (genvar x = 0; x < NPIX; x++) begin : g_x
        for (genvar g = 0; g < NG; g++) begin : g_g
          assign sbx[x][g] = sb4x[x][g];
          assign pax[x][g] = par4x[x][g];
        end
      end
      logic unused_s4;                     // par4 / sb4: the one-bank seeds'
      always_comb begin
        unused_s4 = 1'b0;
        for (int g = 0; g < NG; g++) unused_s4 = unused_s4 ^ par4[g] ^ sb4[g];
      end
    end else begin : g_sel1
      for (genvar x = 0; x < NPIX; x++) begin : g_x
        for (genvar g = 0; g < NG; g++) begin : g_g
          assign sbx[x][g] = sb4[g];
          assign pax[x][g] = par4[g];
        end
      end
    end
    logic [ACW-1:0] sw5 [NPIX][TM];               // I + SRD + 5
    logic [ACW-1:0] sw6 [NPIX][TM];               // I + SDL
    always_ff @(posedge clk) begin
      for (int x = 0; x < NPIX; x++)
        for (int m = 0; m < TM; m++) begin
          if (sbx[x][m / GW])       sw5[x][m] <= {{(ACW-32){bias_d4[m * 32 + 31]}}, bias_d4[m * 32 +: 32]};
          else if (pax[x][m / GW]) sw5[x][m] <= acc_rd[1][x][m * ACW +: ACW];
          else                   sw5[x][m] <= acc_rd[0][x][m * ACW +: ACW];
          sw6[x][m] <= sw5[x][m];
        end
    end
    always_comb
      for (int x = 0; x < NPIX; x++)
        for (int m = 0; m < TM; m++) swc[x][m] = sw6[x][m];
  end

  // ===========================================================================
  // Skew and the grid.  Lane l of every operand is delayed l cycles past E.
  // ===========================================================================
  logic [LN-1:0][XW-1:0]   a_sk [NPIX][TMP];   // patch lanes, per chain pair
  logic [LN-1:0][WLW-1:0]  b_sk [TM];          // weight lanes, per channel

  // Lane l of a pixel's patch reaches the DSPs of all TMP columns at E + TL
  // (TL = l for chain A's lanes, l - LH - 1 for chain B's: a cycle early)
  // through a tree: one register at E + TL - 2 (TL <= 2: the root chain;
  // else a shift register from pd[D_E] — a register in front of the SRL and
  // one after it), NG copies at E + TL - 1, one per column at E + TL.
  for (genvar x = 0; x < NPIX; x++) begin : g_ask
    for (genvar l = 0; l < LN; l++) begin : g_l
      localparam int TL = (l < LH) ? l : l - LH - 1;
      logic [XW-1:0] lv0;
      (* keep = "true" *) logic [XW-1:0] lv1 [NG];
      (* keep = "true" *) logic [XW-1:0] lv2 [TMP];
      if (TL <= 2) begin : g_root
        assign lv0 = pd[D_E - 2 + TL][x * WW + l * XW +: XW];
      end else begin : g_sr
        (* srl_style = "srl_reg" *) logic [XW-1:0] sr [TL - 2];
        always_ff @(posedge clk) begin
          sr[0] <= pd[D_E][x * WW + l * XW +: XW];
          for (int k = 1; k < TL - 2; k++) sr[k] <= sr[k - 1];
        end
        assign lv0 = sr[TL - 3];
      end
      always_ff @(posedge clk) begin
        for (int c = 0; c < NG; c++) lv1[c] <= lv0;
        for (int c = 0; c < TMP; c++) lv2[c] <= lv1[c / GWP];
      end
      for (genvar c = 0; c < TMP; c++) begin : g_c
        assign a_sk[x][c][l] = lv2[c];
      end
    end
  end

  // A weight lane drives the NPIX pixels' chains of its channel pair: lane l
  // at E + (l mod LH) - 1 (cv8_mac_chain: A2 and D, then AD; chain B's without
  // AD).  Lane l = h LH + 4k + r of group k's word (at E - 1 + 4k; chain h's
  // half) through r registers.
  for (genvar m = 0; m < TM; m++) begin : g_bsk
    for (genvar l = 0; l < LN; l++) begin : g_l
      localparam int H  = l / LH;
      localparam int K  = (l % LH) / WQL;
      localparam int RR = (l % LH) % WQL;
      if (RR == 0) begin : g_dir
        assign b_sk[m][l] = wr_q[m][K][H * WQW +: WLW];
      end else begin : g_reg
        logic [WLW-1:0] wd [RR];
        always_ff @(posedge clk) begin
          wd[0] <= wr_q[m][K][H * WQW + RR * WLW +: WLW];
          for (int d = 1; d < RR; d++) wd[d] <= wd[d - 1];
        end
        assign b_sk[m][l] = wd[RR - 1];
      end
    end
  end

  // The block shifts: each pixel's code rides in its patch column; from the
  // gated root (pd[2], I + 2) a delay line to I + SHT - 3.  The high-plane
  // instant of an int16 weight's tap adds 8 to the code (an int8 x's code is
  // 7 - δ <= 7: bit 3 is free); hi2 is the flag at I + 2.  Paired, the chains'
  // high fields take the code plus 8 (the high plane on the field).  The
  // weights' block codes (blocked weights; else 0) leave the cache at I + 5 + WSK
  // and are delayed to I + SHT - 2.  Per accumulating DSP (pixel x, column c,
  // chain h, field k): NG copies of the pixel's codes at I + SHT - 2, the sum with
  // channel 2c + k's chain-h code at I + SHT - 1, the one-hot 2^code at I + SHT
  // (chain A's a register later, in cv8_mac_chain).
  localparam int CWD = SHT - 2 - (D_E - 1 + WSK);   // the codes' delay: I + 5 + WSK -> I + SHT - 2
  if (CWD < 1) begin : g_cwd_check
    $error("cv8_engine: the weights' block codes leave the cache too late");
  end
  logic hi1, hi2;
  always_ff @(posedge clk) begin
    hi1 <= jq_pop2 && !s_pos[0];
    hi2 <= hi1;
  end
  logic [SCW-1:0] cdl [NPIX][SHT - 5];            // cdl[x][k] at I + 3 + k
  logic [2*WCW-1:0] cwd [TM][CWD];                // cwd[m][k] at I + 6 + WSK + k
  (* keep = "true" *) logic [SCW-1:0] cc1  [NPIX][NG];   // x's code, I + SHT - 2
  (* keep = "true" *) logic [SCW-1:0] cch1 [NPIX][NG];   // field 1's (paired: + 8)
  (* keep = "true" *) logic [SCW-1:0] csum [NPIX][TMP][2][2];   // [x][c][h][k], I + SHT - 1
  (* keep = "true" *) logic [SHW-1:0] sh2  [NPIX][TMP][2][2];   // the one-hot, I + SHT
  always_ff @(posedge clk) begin
    for (int m = 0; m < TM; m++) begin
      cwd[m][0] <= wcw_q[m];
      for (int k = 1; k < CWD; k++) cwd[m][k] <= cwd[m][k - 1];
    end
    for (int x = 0; x < NPIX; x++) begin
      cdl[x][0] <= pd[2][x * WW + LN * XW +: SCW] | {hi2, 3'b0};
      for (int k = 1; k < SHT - 5; k++) cdl[x][k] <= cdl[x][k - 1];
      for (int g = 0; g < NG; g++) begin
        cc1[x][g]  <= cdl[x][SHT - 6];
        cch1[x][g] <= cdl[x][SHT - 6] | {jq_pr, 3'b0};
      end
      for (int c = 0; c < TMP; c++)
        for (int h = 0; h < 2; h++)
          for (int k = 0; k < 2; k++) begin
            csum[x][c][h][k] <= ((k == 1) ? cch1[x][c / GWP] : cc1[x][c / GWP]) +
                                SCW'(cwd[2 * c + k][CWD - 1][h * WCW +: WCW]);
            sh2[x][c][h][k]  <= SHW'(1) << csum[x][c][h][k];
          end
    end
  end

  // wfb: accumulate unless the instant is a window's first (at I + SWF): one
  // register at I + SWF - 2, NG copies at I + SWF - 1, one per chain at I + SWF
  logic wfb0;
  (* keep = "true" *) logic wfb1 [NG];
  (* keep = "true" *) logic wfb2 [NPIX][TMP];
  always_ff @(posedge clk) begin
    wfb0 <= !(ctl_d[SWF - 3].v && ctl_d[SWF - 3].first);
    for (int g = 0; g < NG; g++) wfb1[g] <= wfb0;
    for (int x = 0; x < NPIX; x++)
      for (int c = 0; c < TMP; c++) wfb2[x][c] <= wfb1[c / GWP];
  end

  logic [ACW-1:0] psum [NPIX][TM];
  for (genvar x = 0; x < NPIX; x++) begin : g_px
    for (genvar c = 0; c < TMP; c++) begin : g_col
      cv8_mac_chain u_chain (
        .clk, .a (a_sk[x][c]), .b0 (b_sk[2 * c]), .b1 (b_sk[2 * c + 1]),
        .sha (sh2[x][c][0][0]), .shha (sh2[x][c][0][1]), .shb (sh2[x][c][1][0]), .shhb (sh2[x][c][1][1]),
        .c0 (swc[x][2 * c]), .c1 (swc[x][2 * c + 1]), .crst (!sp6[x][c]), .wfb (wfb2[x][c]),
        .p0 (psum[x][2 * c]), .p1 (psum[x][2 * c + 1])
      );
    end
  end

  // ===========================================================================
  // Write-back.  The window's sums leave the chains at I_last + LAT; the
  // first register (next to the chains) takes pixel 0's word, then pixel x's
  // x cycles later (held in a shift chain: loaded at the window's last
  // instant, shifted after); then a middle register and a copy per buffer
  // next to its UltraRAMs.  Stores at I_last + LAT + WBS + x.
  // Paired, the middle register adds each column's high field to its low one
  // (lane 2m + 1 into lane 2m, 40 bits, wrapping) and zeroes lane 2m + 1.
  // ===========================================================================
  ctl_t             wbc;
  logic             hold_any;              // a pixel's store still to come
  assign wbc = ctl_d[LAT];

  logic wb_sel;
  assign wb_sel = wbc.v && wbc.last;

  if (!PBANK) begin : g_one_wb
    (* keep = "true" *) logic sel_g [NG];   // the instant at I + LAT is a window's last: per group, I + LAT - 1
    (* keep = "true" *) logic sel_c [TM];   // per column, I + LAT
    // pixel x's word, address, enable and buffer, x - 1 cycles from the head of
    // the chain (entry x: pixels 1..NPIX - 1; the last is loaded every cycle)
    logic [ACW-1:0]   h [1:NPIX-1][TM];
    logic [11:0]      hold_addr [1:NPIX-1];
    logic             hold_en [1:NPIX];      // (entry NPIX: a constant 0)
    logic             hold_par [1:NPIX-1];
    logic [TM*ACW-1:0] wq1_data, wqm_data;
    logic             wq1_we [2], wqm_we [2];
    logic [11:0]      wq1_addr, wqm_addr;

    always_ff @(posedge clk) begin
      for (int g = 0; g < NG; g++) sel_g[g] <= ctl_d[LAT - 2].v && ctl_d[LAT - 2].last;
      for (int m = 0; m < TM; m++) begin
        sel_c[m] <= sel_g[m / GW];
        h[NPIX - 1][m] <= psum[NPIX - 1][m];
        for (int x = 1; x < NPIX - 1; x++) h[x][m] <= sel_c[m] ? psum[x][m] : h[x + 1][m];
        wq1_data[m * ACW +: ACW] <= sel_c[m] ? psum[0][m] : h[1][m];
      end
      hold_par[NPIX - 1]  <= wbc.par;
      hold_addr[NPIX - 1] <= wbc.wp[NPIX - 1];
      for (int x = 1; x < NPIX - 1; x++) begin
        hold_par[x]  <= wb_sel ? wbc.par : hold_par[x + 1];
        hold_addr[x] <= wb_sel ? wbc.wp[x] : hold_addr[x + 1];
      end
      if (wb_sel) wq1_addr <= wbc.w0;
      else        wq1_addr <= hold_addr[1];
      hold_en[NPIX] <= 1'b0;
      if (rst) begin
        for (int x = 1; x < NPIX; x++) hold_en[x] <= 1'b0;
        wq1_we[0] <= 1'b0;
        wq1_we[1] <= 1'b0;
      end else begin
        for (int x = 1; x < NPIX; x++) hold_en[x] <= wb_sel ? wbc.vp[x] : hold_en[x + 1];
        for (int b = 0; b < 2; b++)
          wq1_we[b] <= wb_sel ? (wbc.vp[0] && wbc.par == 1'(b))
                              : (hold_en[1] && hold_par[1] == 1'(b));
      end
      for (int b = 0; b < 2; b++) begin
        wqm_we[b]   <= wq1_we[b] && !rst;
        wq2_we[b][0]   <= wqm_we[b] && !rst;
        wq2_addr[b][0] <= wqm_addr;
        wq2_data[b][0] <= wqm_data;
      end
      wqm_addr <= wq1_addr;
      for (int c = 0; c < TMP; c++) begin
        wqm_data[2 * c * ACW +: ACW]       <= wq1_data[2 * c * ACW +: ACW] +
                                              (jq_pr ? wq1_data[(2 * c + 1) * ACW +: ACW] : '0);
        wqm_data[(2 * c + 1) * ACW +: ACW] <= jq_pr ? '0 : wq1_data[(2 * c + 1) * ACW +: ACW];
      end
    end
    always_comb begin
      hold_any = 1'b0;
      for (int x = 1; x < NPIX; x++) if (hold_en[x]) hold_any = 1'b1;
    end

  end else begin : g_bank_wb
    // a bank per pixel: every pixel's word is taken at I_last + LAT and stored
    // WBS cycles later, all in the same cycle
    logic [TM*ACW-1:0] wq1_data [NPIX], wqm_data [NPIX];
    logic             wq1_we [2][NPIX], wqm_we [2][NPIX];
    logic [11:0]      wq1_addr [NPIX], wqm_addr [NPIX];
    always_ff @(posedge clk) begin
      for (int x = 0; x < NPIX; x++)
        for (int m = 0; m < TM; m++) wq1_data[x][m * ACW +: ACW] <= psum[x][m];
      wq1_addr[0] <= wbc.w0;
      for (int x = 1; x < NPIX; x++) wq1_addr[x] <= wbc.wp[x];
      for (int b = 0; b < 2; b++)
        for (int x = 0; x < NPIX; x++) begin
          wq1_we[b][x]   <= !rst && wb_sel && wbc.vp[x] && wbc.par == 1'(b);
          wqm_we[b][x]   <= wq1_we[b][x] && !rst;
          wq2_we[b][x]   <= wqm_we[b][x] && !rst;
          wq2_addr[b][x] <= wqm_addr[x];
          wq2_data[b][x] <= wqm_data[x];
        end
      for (int x = 0; x < NPIX; x++) begin
        wqm_addr[x] <= wq1_addr[x];
        for (int c = 0; c < TMP; c++) begin
          wqm_data[x][2 * c * ACW +: ACW]       <= wq1_data[x][2 * c * ACW +: ACW] +
                                                   (jq_pr ? wq1_data[x][(2 * c + 1) * ACW +: ACW] : '0);
          wqm_data[x][(2 * c + 1) * ACW +: ACW] <= jq_pr ? '0 : wq1_data[x][(2 * c + 1) * ACW +: ACW];
        end
      end
    end
    assign hold_any = 1'b0;
  end

  // ===========================================================================
  // Finished chunks: the request is queued when the chunk's last sweep
  // starts and released once its last store is done (the cycle of the
  // store of the chunk's last instant's pixel NPIX - 1).
  // ===========================================================================
  dreq_t pend_in;
  logic  pend_valid, pend_ready, pend_in_ready;
  logic [2:0] pend_n;
  assign pend_in = '{par: eq.par, y_cbase: eq.y_cbase, dy_cbase: eq.dy_cbase, run_len: eq.run_len};
  cv8_fifo #(.W($bits(dreq_t)), .D(4), .BRAM(1'b0)) u_pend (
    .clk, .rst,
    .in_valid (s_start && eq.chunk_last), .in_ready (pend_in_ready), .in_data (pend_in),
    .out_valid (pend_valid), .out_ready (pend_ready), .out_data (dr),
    .count (pend_n)
  );

  logic [2:0] c_ready;                     // chunks whose stores are done
  logic       c_done;
  assign c_done     = ctl_d[LSTO].v && ctl_d[LSTO].cdone;
  assign dr_valid   = pend_valid && (c_ready != '0);
  assign pend_ready = dr_valid && dr_ready;
  always_ff @(posedge clk) begin
    if (rst) c_ready <= '0;
    else     c_ready <= c_ready + 3'(c_done) - 3'(pend_ready);
  end

  assign idle = !f_act && !s_act && pipe_empty && !hold_any && !pend_valid && !(|wf_valid);

  logic unused;
  assign unused = ^pend_n ^ ^sd ^ ^j ^ s_g[2] ^ pend_in_ready;

endmodule
