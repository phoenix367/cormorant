// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_drain — a finished chunk's accumulators to channel-major output words,
// while the engine computes the next chunk in the other accumulator buffer.
//
// Per (m-tile, 256-pixel segment): the fill reads the segment's accumulator
// words (one per pixel, TM channels of 40 bits) — a group of up to RP
// consecutive pixels of one output row a read (RP = 1; with a bank per pixel,
// PBANK, min(NPIX, XB / 16): the pixels' words are in distinct banks) —,
// requantizes them eight channels of each pixel a cycle — rne by each
// channel's shift, saturated to int8 or int16 (int8_spec.requant; the bias is
// already in the accumulator: the engine seeded it) — so a tile with more than
// 8 valid channels takes two cycles per group, and scatters the bytes into one
// of two transposer buffers; the emitter reads the other buffer as runs of NB
// = XB consecutive bytes of one channel (NB int8 or NB / 2 int16 pixels), one
// output word per cycle, rotated onto the run's byte alignment in y, and hands
// the writer one run per (channel, segment).
//
// The transposer: NB byte banks at {buffer, channel m1, word}.  Byte b of
// channel m1's run lives in bank (RP m1 + b) mod NB (int8) or
// (2 RP (m1 mod 8) + b) mod NB (int16), at word b / NB — the fill's eight
// channels of RP pixels and the emitter's NB bytes are each spread over the
// NB banks.
//
// Blocked along pixels (j.yblk; INT8_PLAN §10.3 step 2): every 32 pixels of a
// channel share a shift d (int8_spec.requant_blocked: the largest d in [0, 7]
// at which every rne(acc / 2^(s - d)) of the block fits int8, else 0 and
// saturated).  The fill reads each segment twice: a scan pass, whose groups
// go through the requantizer with the floor shift s - 8 and come out as each
// element's largest fitting d (t = floor(acc / 2^(s - 8)) fits at d when
// -257 * 2^(7-d) <= t < 255 * 2^(7-d)), folded into a per-(channel, block)
// minimum; then the output pass, rounding at s - d.  The emitter follows a
// channel's y run with its δ run: one byte per block at dy + e / 32 (e: the
// block's first element in y).  The contract: y int8, every shift >= 8, every
// plane's start and the chunks' first pixels multiples of 32.
//
// Blocked along channels (j.ycblk, step 2b): the 32 channels of a pixel — two
// m-tiles — share d.  The fill takes the m-tiles in pairs and runs, per
// segment, the scans of both tiles (each element's largest fitting d at its
// channel's shift, the minimum per pixel in pm[bank][p]), then their output
// passes at s - pm[p]; after the pair's second output pass the emitter writes
// the segment's δ bytes, one per pixel, at dy + (ni * nb + pair) * out_hw +
// pixel (the δ plane [N][ceil(C/32)][H][W], ConvKernel8's x layout).  Two pm
// banks alternate by segment; a scan waits until its bank's δ run is out.  The
// contract: y int8 and dense (no y pattern), every shift >= 8.
//
// With int16 weights paired (j.pr, at most 8 output channels) the engine stores
// channel m's sum in lane 2m: the read register takes it into lane m.
// ---------------------------------------------------------------------------
module cv8_drain
  import cv8_pkg::*;
#(
  parameter int NPIX  = 2,                 // the engine's pixels per instant
  parameter bit PBANK = 1'b0,              // its accumulators: a bank per pixel (E1)
  parameter int XB    = 16                 // bytes an output word (gmem3's beat)
)
(
  input  logic          clk,
  input  logic          rst,
  input  job_t          j,

  input  logic          dr_valid,
  output logic          dr_ready,
  input  dreq_t         dr,

  output logic          d_ren,             // accumulator reads (latency 3)
  output logic          d_par,
  output logic [(PBANK ? NPIX : 1)-1:0][11:0] d_addr,         // per accumulator bank
  input  logic [(PBANK ? NPIX : 1)-1:0][TM*ACW-1:0] d_rdata,  // three cycles later
  output logic          d_free,            // the chunk's buffer is read to the end
  output logic          d_free_par,

  output logic [6:0]    sh_tile,           // the channels' shifts (cv8_bias), a cycle later
  input  logic [TM*6-1:0] sh_vec,

  output logic          run_valid,         // one (channel, segment) run
  input  logic          run_ready,
  output logic [31:0]   run_e,             // byte offset in y
  output logic [9:0]    run_len,           // bytes, 1 .. 2 DSEG
  output logic          run_dl,            // a δ run (the dy plane)
  output logic          yw_valid,          // its words, ceil(len / XB) of them
  input  logic          yw_ready,
  output logic [8*XB-1:0] yw_data,

  output logic          idle
);
  localparam int NB  = XB;                 // transposer banks (bytes): the output word
  localparam int LNB = $clog2(NB);
  localparam int TW  = 2 * DSEG / NB;      // words per (channel, segment) at int16: 32 at NB 16
  localparam int LTW = $clog2(TW);
  localparam int NBK = PBANK ? NPIX : 1;   // the engine's accumulator banks
  localparam int RP  = !PBANK ? 1 : (NPIX < XB / 16) ? NPIX : XB / 16;   // pixels a read
  localparam int LPX = $clog2(NPIX);
  localparam int LMX = $clog2(NPIX + 1);   // an index 0 .. NPIX
  localparam int LRP = $clog2(RP);        // 0 .. 2
  localparam int LPM = 8 - LNB;            // a pm lane's word bits (pixels / NB of a segment)
  // the ports wider than 16 bytes (the card): its timing stages (doc/plans/
  // CONV8_WIDE_PLAN.md §6 E4) — XB = 16 elaborates without them
  localparam bit WIDE = (XB > 16);
  if (NB != 16 && NB != 32 && NB != 64 || 16 * RP > NB) begin : g_nb_check
    $error("cv8_drain: XB = %0d: 16, 32 or 64, at least 16 bytes a read pixel", XB);
  end

  // ---- segment descriptors between the fill and the emitter ----------------------
  typedef struct packed {
    logic        buf_i;
    logic [4:0]  mv;                       // valid channels
    logic [8:0]  len;                      // pixels
    logic [31:0] e0;                       // element offset of channel 0 of the tile, segment start
    logic        dl;                       // a channel-blocked y: the segment's δ run follows
    logic        pmb;                      // its pm bank
    logic [31:0] dyo;                      // its byte offset in the dy plane
  } seg_t;

  logic jy16, jyb, jyc, jpr;               // the job's y is int16 / blocked along pixels / channels;
  always_ff @(posedge clk) begin           // its sums in the even lanes (stable while the drain runs)
    jy16 <= j.y16;
    jyb  <= j.yblk;
    jyc  <= j.ycblk;
    jpr  <= j.w16 && j.pr;
  end

  // ---- fill ---------------------------------------------------------------------------
  // A segment's phases, for a group of m-tiles (one; two for a y blocked along
  // channels): the scans of the group's tiles (a blocked y), then their
  // output passes.  The group's segment s of pixels [256 s, ...) of every tile.
  logic        f_act, f_par;
  logic [12:0] f_runlen;
  logic [6:0]  f_gt;                       // the group's first m-tile
  logic [1:0]  f_gn;                       // m-tiles in the group (1, 2)
  logic        f_k;                        // the phase's tile within the group
  logic [6:0]  f_mt;                       // = f_gt + f_k
  logic [12:0] f_seg0;                     // first pixel of the segment
  logic [8:0]  f_len, f_p;                 // segment length, pixels read
  logic [4:0]  f_mv;
  logic [11:0] f_word;                     // accumulator word of pixel f_p of tile f_mt
  logic [11:0] f_wseg;                     // accumulator word of (the segment's first pixel, tile 0)
  logic        f_two;                      // two fill cycles per pixel (mv > 8)
  logic        f_half;                     // read pacing: second cycle of a two-cycle pixel
  logic        f_buf;                      // transposer buffer being filled
  logic [1:0]  full;                       // transposer buffers holding a segment (or being scattered)
  logic [31:0] f_mbase;                    // element offset of the group's first tile's channel 0
  logic [31:0] f_gbase;                    // element offset of the y pattern group's channel 0
  logic [6:0]  f_tig;                      // m-tile within the y pattern group
  logic        f_pass;                     // 0: a scan (a blocked y), 1: an output pass
  logic [3:0]  f_wait;                     // between the scans and the output passes
  logic        f_pmb;                      // the segment's pm bank (a channel-blocked y)
  logic [1:0]  pm_busy;                    // a pm bank whose δ run is not yet out
  logic [31:0] f_dyb;                      // dy byte offset of (ni, oh_start, the group's block)
  logic        sq_in_ready;

  logic f_issue, f_seg_last_rd, f_out_last_rd, f_last_ph, f_chunk_last_rd;

  assign dr_ready = !f_act;
  assign f_mt     = f_gt + {6'b0, f_k};
  assign sh_tile  = f_mt;

  function automatic logic [4:0] mvalid(input logic [CHB-1:0] rem);
    return (rem >= CHB'(TM)) ? 5'(TM) : rem[4:0];
  endfunction
  // the channels of tile t on (out_ch <= MAXOC inside the contract; past the
  // last tile the value is not used)
  function automatic logic [CHB-1:0] trem(input logic [6:0] t);
    return CHB'(j.out_ch) - CHB'({t, 4'b0});
  endfunction

  // one accumulator read per group of f_g pixels (1; with RP > 1 up to RP, to
  // the row's and the segment's end), every cycle (mv <= 8) or every other; a
  // channel-blocked y's scan only into a free pm bank
  logic [3:0]  f_g;
  logic [2:0]  f_c0;                       // the group's first column mod NPIX (PBANK)
  logic [11:0] mtx [NPIX + 1];             // k * m_tiles: the word of pixel k of the group
  always_comb for (int k = 0; k <= NPIX; k++) mtx[k] = 12'(k * 32'(j.m_tiles));
  assign f_issue = f_act && (f_p != f_len) && !full[f_buf] && !f_half && (f_wait == '0) &&
                   !(jyc && !f_pass && pm_busy[f_pmb]);
  assign d_ren   = f_issue;
  assign d_par   = f_par;
  if (PBANK) begin : g_baddr
    // bank b holds column f_c0 + ((b - f_c0) mod NPIX): the group's pixel (b - f_c0) mod NPIX
    always_comb
      for (int b = 0; b < NPIX; b++) d_addr[b] = f_word + mtx[LMX'(LPX'(32'(b) - 32'(f_c0)))];
  end else begin : g_addr1
    assign d_addr[0] = f_word;
  end

  assign f_seg_last_rd   = f_issue && (f_p + 9'(f_g) == f_len);   // any phase
  assign f_out_last_rd   = f_seg_last_rd && f_pass;               // an output pass
  assign f_last_ph       = f_pass && ({1'b0, f_k} + 2'd1 == f_gn); // the segment's last phase
  assign f_chunk_last_rd = f_seg_last_rd && f_last_ph && ({1'b0, f_gt} + {6'b0, f_gn} >= {1'b0, j.m_tiles}) &&
                           (f_seg0 + 13'(DSEG) >= f_runlen);

  // the emitter's (below), declared before their use here (xsim)
  logic        e_dc_done;
  seg_t        es;
  always_ff @(posedge clk) begin
    if (rst) begin
      f_act   <= 1'b0;
      f_buf   <= 1'b0;
      f_gt    <= '0;
      f_k     <= 1'b0;
      f_pmb   <= 1'b0;
      pm_busy <= '0;
    end else begin
      if (e_dc_done) pm_busy[es.pmb] <= 1'b0;
      if (f_out_last_rd && f_last_ph && jyc) pm_busy[f_pmb] <= 1'b1;
      if (!f_act) begin
        if (dr_valid) begin
          f_act    <= 1'b1;
          f_par    <= dr.par;
          f_runlen <= dr.run_len;
          f_gt     <= '0;
          f_gn     <= (j.ycblk && j.m_tiles > 7'd1) ? 2'd2 : 2'd1;
          f_k      <= 1'b0;
          f_seg0   <= '0;
          f_len    <= (dr.run_len >= 13'(DSEG)) ? 9'(DSEG) : dr.run_len[8:0];
          f_p      <= '0;
          f_mv     <= mvalid(trem(7'd0));
          f_two    <= (trem(7'd0) > CHB'(8));
          f_half   <= 1'b0;
          f_word   <= '0;
          f_wseg   <= '0;
          f_mbase  <= dr.y_cbase;
          f_gbase  <= dr.y_cbase;
          f_tig    <= '0;
          f_pass   <= !(j.yblk || j.ycblk);
          f_wait   <= '0;
          f_dyb    <= dr.dy_cbase;
        end
      end else begin
        if (f_wait != '0) f_wait <= f_wait - 4'd1;
        if (f_issue) begin
          f_p    <= f_p + 9'(f_g);
          f_word <= f_word + mtx[LMX'(f_g)];
          f_half <= f_two;
        end else if (f_half) begin
          f_half <= 1'b0;
        end
        if (f_seg_last_rd) begin
          f_p <= '0;
          if (f_pass) f_buf <= !f_buf;     // an output pass filled its transposer buffer
          if ({1'b0, f_k} + 2'd1 != f_gn) begin
            // the group's next tile, same pass
            f_k    <= 1'b1;
            f_word <= f_wseg + {5'b0, f_gt} + 12'd1;
            f_mv   <= mvalid(trem(f_gt + 7'd1));
            f_two  <= (trem(f_gt + 7'd1) > CHB'(8));
          end else if (!f_pass) begin
            // the scans are done: the output passes, once their last groups landed
            f_pass <= 1'b1;
            f_k    <= 1'b0;
            f_word <= f_wseg + {5'b0, f_gt};
            f_mv   <= mvalid(trem(f_gt));
            f_two  <= (trem(f_gt) > CHB'(8));
            f_wait <= 4'd12;
          end else begin
            // the segment is done: the next one, or the next group of tiles
            f_k    <= 1'b0;
            f_pass <= !(jyb || jyc);
            f_pmb  <= f_pmb ^ jyc;
            if (f_seg0 + 13'(DSEG) < f_runlen) begin
              f_seg0 <= f_seg0 + 13'(DSEG);
              f_len  <= (f_runlen - f_seg0 - 13'(DSEG) >= 13'(DSEG)) ? 9'(DSEG)
                                                                   : 9'(f_runlen - f_seg0 - 13'(DSEG));
              f_wseg <= f_wseg + {j.m_tiles[3:0], 8'b0};
              f_word <= f_wseg + {j.m_tiles[3:0], 8'b0} + {5'b0, f_gt};
              f_mv   <= mvalid(trem(f_gt));
              f_two  <= (trem(f_gt) > CHB'(8));
            end else begin
              logic [6:0] ng;
              ng      = f_gt + {5'b0, f_gn};
              f_seg0  <= '0;
              f_len   <= (f_runlen >= 13'(DSEG)) ? 9'(DSEG) : f_runlen[8:0];
              f_gt    <= ng;
              f_gn    <= (jyc && j.m_tiles - ng > 7'd1) ? 2'd2 : 2'd1;
              f_wseg  <= '0;
              f_word  <= {5'b0, ng};
              f_mv    <= mvalid(trem(ng));
              f_two   <= (trem(ng) > CHB'(8));
              f_dyb   <= f_dyb + j.out_hw;
              // the next tile: 16 channels on (y_cs16; 16 * out_hw when dense), or
              // the next group's first channel (y_gs on from this group's); a
              // channel-blocked y (dense) moves two tiles
              if (jyc) begin
                f_mbase <= f_mbase + {j.y_cs16[30:0], 1'b0};
              end else if (j.y_tpg != '0 && f_tig + 7'd1 == j.y_tpg) begin
                f_tig   <= '0;
                f_gbase <= f_gbase + j.y_gs;
                f_mbase <= f_gbase + j.y_gs;
              end else begin
                f_tig   <= f_tig + 7'd1;
                f_mbase <= f_mbase + j.y_cs16;
              end
              if (ng >= j.m_tiles) f_act <= 1'b0;
            end
          end
        end
      end
    end
  end

  // PBANK: the column of pixel f_p (the run is coh rows of out_w pixels), and
  // of the segment's first; the engine stored column c's words in bank c mod
  // NPIX.  The same transitions as f_word's above.  A group ends at the row's
  // end (its columns consecutive: distinct banks), at the segment's and at a
  // blocked y's 32-pixel block's (one block shift a group).
  if (PBANK) begin : g_col
    logic [12:0] f_col, f_scol, f_coln, f_rrem;
    logic [8:0]  f_srem;
    assign f_rrem = j.out_w[12:0] - f_col;
    assign f_srem = f_len - f_p;
    logic [5:0]  f_brem;                   // pixels to the 32-pixel block's end (a blocked y)
    assign f_brem = 6'd32 - {1'b0, f_p[4:0]};
    always_comb begin
      f_g = 4'(RP);
      if (f_rrem < 13'(RP) && 4'(f_rrem) < f_g) f_g = 4'(f_rrem);
      if (f_srem < 9'(RP) && 4'(f_srem) < f_g) f_g = 4'(f_srem);
      if (jyb && f_brem < 6'(RP) && 4'(f_brem) < f_g) f_g = 4'(f_brem);
    end
    assign f_c0   = 3'(f_col[LPX-1:0]);
    assign f_coln = (f_col + 13'(f_g) == j.out_w[12:0]) ? '0 : f_col + 13'(f_g);
    always_ff @(posedge clk) begin
      if (!f_act) begin
        f_col  <= '0;
        f_scol <= '0;
      end else begin
        if (f_issue) f_col <= f_coln;
        if (f_seg_last_rd) begin
          if (({1'b0, f_k} + 2'd1 != f_gn) || !f_pass) begin
            f_col <= f_scol;                 // the segment again: the next tile or pass
          end else if (f_seg0 + 13'(DSEG) < f_runlen) begin
            f_col  <= f_coln;                // the next segment
            f_scol <= f_coln;
          end else begin
            f_col  <= '0;                    // the next group of tiles
            f_scol <= '0;
          end
        end
      end
    end
  end else begin : g_col1
    assign f_g  = 4'd1;
    assign f_c0 = 3'd0;
  end

  logic [3:0] f_chunk_last_rd_d;
  logic [3:0] f_par_d;
  assign d_free     = f_chunk_last_rd_d[3];
  assign d_free_par = f_par_d[3];
  always_ff @(posedge clk) begin
    if (rst) f_chunk_last_rd_d <= '0;
    else     f_chunk_last_rd_d <= {f_chunk_last_rd_d[2:0], f_chunk_last_rd};
    f_par_d <= {f_par_d[2:0], f_par};
  end

  // The read's data returns 3 cycles after the address (fr_d[3]) and is
  // registered (d_rq, with fr_d[4]); the tile's shifts arrive a cycle after
  // sh_tile and travel with the request from stage 2 on.  Stage 5 hands the
  // requantizer one group of eight channels: channels 0-7 of the word, and
  // the cycle after (a two-cycle pixel) channels 8-15 of the held word.
  typedef struct packed {
    logic        v;
    logic        pass;
    logic        k;
    logic        pmb;
    logic        dl;                       // the segment's δ run follows this pass (channel-blocked)
    logic [31:0] dyo;
    logic        two;
    logic        buf_i;
    logic [8:0]  p;                        // the group's first pixel
    logic [3:0]  g;                        // its pixels
    logic [2:0]  c0;                       // the bank of its first (PBANK)
    logic        seg_last;
    logic [4:0]  mv;
    logic [8:0]  len;
    logic [31:0] e0;
  } fr_t;
  fr_t fr0, fr_d [1:4];
  assign fr0 = '{v: f_issue, pass: f_pass, k: f_k, pmb: f_pmb, dl: jyc && f_last_ph,
                 dyo: f_dyb + {19'b0, f_seg0}, two: f_two, buf_i: f_buf, p: f_p, g: f_g, c0: f_c0,
                 seg_last: f_seg_last_rd, mv: f_mv, len: f_len,
                 e0: f_mbase + (f_k ? j.y_cs16 : 32'd0) + {19'b0, f_seg0}};
  (* shreg_extract = "no" *) logic [TM*6-1:0] sh_d [2:4];
  logic [1:0][TM-1:0][7:0][2:0] bkd;       // a blocked y's block shifts (below)
  always_ff @(posedge clk) begin
    if (rst) begin
      fr_d[1] <= '0; fr_d[2] <= '0; fr_d[3] <= '0; fr_d[4] <= '0;
    end else begin
      fr_d[1] <= fr0; fr_d[2] <= fr_d[1]; fr_d[3] <= fr_d[2]; fr_d[4] <= fr_d[3];
    end
    sh_d[2] <= sh_vec;                     // the shifts of the tile read at stage 0
    sh_d[3] <= sh_d[2];
    sh_d[4] <= sh_d[3];
  end

  // pixel r of a group: its word from bank (c0 + r) mod NPIX (PBANK; else the one)
  logic [RP-1:0][TM*ACW-1:0] d_rq, d_hold;
  logic [TM*6-1:0]   sh_hold;
  fr_t               fr_hold;
  logic              hi_pend;              // the held words' channels 8-15 are next
  // a blocked y's block shifts of the request: looked up at stage 3, so the
  // requantizer takes them from a register (bd4: channels 0-7 and 8-15; a
  // group's pixels share the block, a channel-blocked y's have their own d)
  logic [RP-1:0][TM-1:0][2:0] bd4, bd_hold;
  logic [RP-1:0][2:0]         pmd3;        // a channel-blocked y: the pixels' d (pm, below)
  // d_hold's enable: fr_d[4].v, a copy per two channels of a pixel (it reaches
  // TM x ACW flip-flops; INT8_PLAN §11.12)
  (* keep = "true" *) logic hv [RP][TM / 2];
  always_ff @(posedge clk)
    for (int r = 0; r < RP; r++)
      for (int k = 0; k < TM / 2; k++) hv[r][k] <= !rst && fr_d[3].v;
  // the other holds' enables: fr_d[4].v, or (WIDE) copies of it — hv's for
  // bd_hold, two more for sh_hold and fr_hold
  logic bh_en [RP][TM / 2];
  logic sh_en, fh_en;
  if (WIDE) begin : g_hen
    (* keep = "true" *) logic hvs, hvf;
    always_ff @(posedge clk) begin
      hvs <= !rst && fr_d[3].v;
      hvf <= !rst && fr_d[3].v;
    end
    assign sh_en = hvs;
    assign fh_en = hvf;
    for (genvar r = 0; r < RP; r++) begin : g_r
      for (genvar k = 0; k < TM / 2; k++) begin : g_k
        assign bh_en[r][k] = hv[r][k];
      end
    end
  end else begin : g_hen1
    assign sh_en = fr_d[4].v;
    assign fh_en = fr_d[4].v;
    for (genvar r = 0; r < RP; r++) begin : g_r
      for (genvar k = 0; k < TM / 2; k++) begin : g_k
        assign bh_en[r][k] = fr_d[4].v;
      end
    end
  end
  always_ff @(posedge clk)
    for (int r = 0; r < RP; r++)
      for (int m = 0; m < TM; m++) begin
        bd4[r][m] <= jyc ? pmd3[r] : bkd[fr_d[3].buf_i][m][fr_d[3].p[7:5]];
        if (bh_en[r][m / 2]) bd_hold[r][m] <= bd4[r][m];
      end
  always_ff @(posedge clk) begin
    for (int r = 0; r < RP; r++) begin
      logic [TM*ACW-1:0] w;
      w = d_rdata[(32'(fr_d[3].c0) + r) % NBK];
      for (int m = 0; m < TM; m++) begin
        d_rq[r][m * ACW +: ACW] <= (jpr && m < TM / 2) ? w[2 * m * ACW +: ACW] : w[m * ACW +: ACW];
        if (hv[r][m / 2]) d_hold[r][m * ACW +: ACW] <= d_rq[r][m * ACW +: ACW];
      end
    end
    if (sh_en) sh_hold <= sh_d[4];
    if (fh_en) fr_hold <= fr_d[4];
    if (rst) hi_pend <= 1'b0;
    else     hi_pend <= fr_d[4].v && fr_d[4].two;
  end

  // the group of this cycle (stage 5): channels 8h .. 8h + 7
  typedef struct packed {
    logic        v;
    logic        pass;
    logic        k;
    logic        pmb;
    logic        dl;
    logic [31:0] dyo;
    logic        h;
    logic        buf_i;
    logic [8:0]  p;                        // the group's first pixel
    logic [3:0]  g;                        // its pixels
    logic        last;                     // the segment's last group
    logic [4:0]  mv;
    logic [8:0]  len;
    logic [31:0] e0;
  } grp_t;
  grp_t g5;
  logic [RP-1:0][7:0][ACW-1:0] ga5;
  logic [7:0][5:0]             gs5;
  logic [RP-1:0][7:0][2:0]     bd5;        // output pass of a blocked y: the block's d, per lane
  always_comb begin
    if (hi_pend) begin
      g5 = '{v: 1'b1, pass: fr_hold.pass, k: fr_hold.k, pmb: fr_hold.pmb, dl: fr_hold.dl, dyo: fr_hold.dyo,
             h: 1'b1, buf_i: fr_hold.buf_i, p: fr_hold.p, g: fr_hold.g, last: fr_hold.seg_last,
             mv: fr_hold.mv, len: fr_hold.len, e0: fr_hold.e0};
      for (int c = 0; c < 8; c++) begin
        gs5[c] = sh_hold[(8 + c) * 6 +: 6];
        for (int r = 0; r < RP; r++) begin
          ga5[r][c] = d_hold[r][(8 + c) * ACW +: ACW];
          bd5[r][c] = bd_hold[r][8 + c];
        end
      end
    end else begin
      g5 = '{v: fr_d[4].v, pass: fr_d[4].pass, k: fr_d[4].k, pmb: fr_d[4].pmb, dl: fr_d[4].dl,
             dyo: fr_d[4].dyo, h: 1'b0, buf_i: fr_d[4].buf_i, p: fr_d[4].p, g: fr_d[4].g,
             last: fr_d[4].seg_last && !fr_d[4].two, mv: fr_d[4].mv, len: fr_d[4].len,
             e0: fr_d[4].e0};
      for (int c = 0; c < 8; c++) begin
        gs5[c] = sh_d[4][c * 6 +: 6];
        for (int r = 0; r < RP; r++) begin
          ga5[r][c] = d_rq[r][c * ACW +: ACW];
          bd5[r][c] = bd4[r][c];
        end
      end
    end
  end

  // ---- requantizer: five stages ----------------------------------------------------
  //   RP: the operands: a (sign-extended) and the effective shift s (the
  //       scan's s - 8, a blocked y's s - d, else s; clamped to 40)
  //   R0: the guard bit g = a[s-1] and t = the trailing zeros of a (both for
  //       s >= 1, the output pass; the scan floors)
  //   R1: the sticky bit: a's bits below s - 1 not all zero (t < s - 1)
  //   R2: q = a >>> s (floor), its low 16 bits; u = L(a) + s, L(a) the leading
  //       sign bits of a (1 .. QW): q's bits QW-1 .. j are all equal iff
  //       u >= QW - j
  //   R3: + r = g & (sticky | q[0]) (round half to even, int8_spec.rne_shr),
  //       saturated to int8 (q[QW-1:7] all equal) / int16 (q[QW-1:15]; the
  //       increment past the top saturates to it); the scan's fits from u and
  //       10-bit windows of q
  localparam int QW = ACW + 2;
  // (RP pixels of eight lanes each)
  grp_t                        gp, g6, g7, g8, g9;
  logic [RP-1:0][7:0][QW-1:0]  ap, a6, a7;
  logic [RP-1:0][7:0][6:0]     tz6;        // a's trailing zeros (QW: a = 0)
  logic [RP-1:0][7:0]          gd6, gd7, gd8, st7, st8;   // the guard and sticky bits
  logic [RP-1:0][7:0][15:0]    q8;         // q's low 16 bits
  logic [RP-1:0][7:0][6:0]     u8;         // L(b) + s
  logic [RP-1:0][7:0]          sg8;        // q's sign
  logic [RP-1:0][7:0][5:0]     sp;
  logic [RP-1:0][7:0][5:0]     s6, s7;
  logic [RP-1:0][7:0][15:0]    o9;         // int16, or int8 in the low byte
  logic [RP-1:0][7:0][6:0]     fm9;        // scan pass: bit d - 1 = the element fits at d (1 .. 7)

  // the trailing zeros of a QW-bit value (QW for 0)
  function automatic logic [6:0] tz_count(input logic [QW-1:0] b);
    logic [6:0] n;
    n = 7'(QW);
    for (int i = QW - 1; i >= 0; i--) if (b[i]) n = 7'(i);
    return n;
  endfunction

  // the leading sign bits of a QW-bit value (1 .. QW)
  function automatic logic [6:0] lsb_count(input logic [QW-1:0] b);
    logic [QW-2:0] x;
    logic [6:0]    n;
    x = b[QW-2:0] ^ {(QW-1){b[QW-1]}};
    n = 7'(QW);
    for (int i = 0; i < QW - 1; i++) if (x[i]) n = 7'(QW - 1 - i);
    return n;
  endfunction
  always_ff @(posedge clk) begin
    if (rst) begin
      gp.v <= 1'b0; g6.v <= 1'b0; g7.v <= 1'b0; g8.v <= 1'b0; g9.v <= 1'b0;
    end else begin
      gp.v <= g5.v; g6.v <= gp.v; g7.v <= g6.v; g8.v <= g7.v; g9.v <= g8.v;
    end
    {gp.pass, gp.k, gp.pmb, gp.dl, gp.dyo, gp.h, gp.buf_i, gp.p, gp.g, gp.last, gp.mv, gp.len, gp.e0} <=
      {g5.pass, g5.k, g5.pmb, g5.dl, g5.dyo, g5.h, g5.buf_i, g5.p, g5.g, g5.last, g5.mv, g5.len, g5.e0};
    {g6.pass, g6.k, g6.pmb, g6.dl, g6.dyo, g6.h, g6.buf_i, g6.p, g6.g, g6.last, g6.mv, g6.len, g6.e0} <=
      {gp.pass, gp.k, gp.pmb, gp.dl, gp.dyo, gp.h, gp.buf_i, gp.p, gp.g, gp.last, gp.mv, gp.len, gp.e0};
    {g7.pass, g7.k, g7.pmb, g7.dl, g7.dyo, g7.h, g7.buf_i, g7.p, g7.g, g7.last, g7.mv, g7.len, g7.e0} <=
      {g6.pass, g6.k, g6.pmb, g6.dl, g6.dyo, g6.h, g6.buf_i, g6.p, g6.g, g6.last, g6.mv, g6.len, g6.e0};
    {g8.pass, g8.k, g8.pmb, g8.dl, g8.dyo, g8.h, g8.buf_i, g8.p, g8.g, g8.last, g8.mv, g8.len, g8.e0} <=
      {g7.pass, g7.k, g7.pmb, g7.dl, g7.dyo, g7.h, g7.buf_i, g7.p, g7.g, g7.last, g7.mv, g7.len, g7.e0};
    {g9.pass, g9.k, g9.pmb, g9.dl, g9.dyo, g9.h, g9.buf_i, g9.p, g9.g, g9.last, g9.mv, g9.len, g9.e0} <=
      {g8.pass, g8.k, g8.pmb, g8.dl, g8.dyo, g8.h, g8.buf_i, g8.p, g8.g, g8.last, g8.mv, g8.len, g8.e0};
    for (int r = 0; r < RP; r++) begin
      for (int c = 0; c < 8; c++) begin
        logic [5:0] sc;
        // RP — the scan: the floor shift s - 8; blocked output: s - d; else s
        sc         = !g5.pass ? ((gs5[c] < 6'd8) ? 6'd0 : gs5[c] - 6'd8)
                   : (jyb || jyc) ? gs5[c] - {3'b0, bd5[r][c]} : gs5[c];
        sp[r][c]   <= (sc > 6'd40) ? 6'd40 : sc;
        ap[r][c]   <= QW'(signed'(ga5[r][c]));
        // R0
        a6[r][c]   <= ap[r][c];
        s6[r][c]   <= sp[r][c];
        gd6[r][c]  <= (sp[r][c] != 6'd0) && gp.pass && ap[r][c][sp[r][c] - 6'd1];
        tz6[r][c]  <= tz_count(ap[r][c]);
        // R1
        a7[r][c]   <= a6[r][c];
        s7[r][c]   <= s6[r][c];
        gd7[r][c]  <= gd6[r][c];
        st7[r][c]  <= (s6[r][c] > 6'd1) && (tz6[r][c] < 7'(s6[r][c] - 6'd1));
        // R2
        q8[r][c]   <= 16'(signed'(a7[r][c]) >>> s7[r][c]);
        u8[r][c]   <= lsb_count(a7[r][c]) + {1'b0, s7[r][c]};
        sg8[r][c]  <= a7[r][c][QW-1];
        gd8[r][c]  <= gd7[r][c];
        st8[r][c]  <= st7[r][c];
        begin
          logic signed [9:0] x;
          logic              rb;
          // the round bit; q (floor) fits int16 / int8: its bits QW-1 .. 15 / 7 all
          // equal — then q + r, the top + 1 saturating to the top
          rb = gd8[r][c] && (st8[r][c] || q8[r][c][0]);
          if (jy16) o9[r][c] <= (u8[r][c] < 7'(QW - 15)) ? (sg8[r][c] ? 16'h8000 : 16'h7FFF)
                              : (q8[r][c] == 16'h7FFF) ? 16'h7FFF : q8[r][c] + 16'(rb);
          else      o9[r][c] <= {8'h00, (u8[r][c] < 7'(QW - 7)) ? (sg8[r][c] ? 8'h80 : 8'h7F)
                              : (q8[r][c][7:0] == 8'h7F) ? 8'h7F : q8[r][c][7:0] + 8'(rb)};
          // the scan: t = floor(acc / 2^(s - 8)) fits at d when
          // -257 * 2^(7 - d) <= t <= 255 * 2^(7 - d) - 1 (rne at s - d into int8), i.e.
          // t >>> k in [-257, 254] (k = 7 - d): its bits above 9 all equal (t's from
          // 9 + k up) and its low 10 bits in range
          for (int d = 1; d < 8; d++) begin
            x = signed'(q8[r][c][(16 - d) -: 10]);
            fm9[r][c][d - 1] <= (u8[r][c] >= 7'(QW - 16 + d)) && (x >= -10'sd257) && (x <= 10'sd254);
          end
        end
      end
    end
  end

  // ---- block shifts (blocked y): the scan's per-(channel, block) fit mask ----------
  // Channel 8h + c of a scan group ANDs its element's fit mask (bit d - 1: it
  // fits at d) into rmsk (all ones: no element yet); at the block's last pixel
  // (p mod 32 = 31, or the segment's last) the block's d is the mask's top bit,
  // or 0 when an element fits at no shift (saturated) — in
  // bkd[buffer][channel][block].  The masks are thermometers (a fit at d implies
  // one at every smaller d), so their AND is the block's.
  function automatic logic [2:0] top_d(input logic [6:0] m);
    for (int d = 7; d >= 1; d--) if (m[d - 1]) return 3'(d);
    return 3'd0;
  endfunction

  logic [TM-1:0][6:0]         rmsk;
  logic [8:0]                 g9_pl;       // the group's last pixel (the group is inside a block)
  logic                       g9_end;      // it ends its block (or the segment)
  assign g9_pl = g9.p + 9'(g9.g) - 9'd1;
  if (WIDE) begin : g_bend
    // the compare a stage early, registered beside g9 (g9 is g8 a cycle on)
    logic [8:0] g8_pl;
    logic       be_q;
    assign g8_pl = g8.p + 9'(g8.g) - 9'd1;
    always_ff @(posedge clk) be_q <= (g8_pl[4:0] == 5'd31) || (g8_pl + 9'd1 == g8.len);
    assign g9_end = be_q;
    logic unused_pl;
    assign unused_pl = ^g9_pl;
  end else begin : g_bend1
    assign g9_end = (g9_pl[4:0] == 5'd31) || (g9_pl + 9'd1 == g9.len);
  end
  always_ff @(posedge clk) begin
    if (rst) begin
      for (int m = 0; m < TM; m++) rmsk[m] <= 7'h7F;
    end else if (g9.v && !g9.pass && jyb) begin
      for (int c = 0; c < 8; c++) begin
        logic [6:0] mk;
        mk = rmsk[8 * g9.h + c];
        for (int r = 0; r < RP; r++) if (4'(r) < g9.g) mk = mk & fm9[r][c];
        if (g9_end) begin
          bkd[g9.buf_i][8 * g9.h + c][g9.p[7:5]] <= top_d(mk);
          rmsk[8 * g9.h + c] <= 7'h7F;
        end else begin
          rmsk[8 * g9.h + c] <= mk;
        end
      end
    end
  end

  // ---- pixel shifts (a channel-blocked y): pm[bank][p] ------------------------------
  // The fits of a pixel's channels as a mask, bit d - 1 = every channel so far fits
  // at d (a fit at d implies one at every smaller d: the masks are thermometers,
  // their AND the block's, its top bit the block's d).  Sixteen lane RAMs (pixel
  // p mod 16) of {bank, p / 16}: a scan group's mask (the AND over its valid
  // lanes, at stage 9) is ANDed into the pixel's entry at stage 10 by the lane's
  // own read-modify-write (the pixel's first group — tile 0, channels 0-7 —
  // starts it); the output passes read it at stage 3, the emitter a whole word
  // (16 pixels) per δ word.
  logic [NB-1:0][6:0] pm_rd3, pm_rde;
  logic [NB-1:0][2:0] pm_d;                // the emitter's pixels' d, before the rotation
  logic [LPM:0]       pm_ae;               // the emitter's address {bank, word}
  logic               pw_v, pw_first;      // stage 10: the write of a scan group
  logic               pw_pmb;
  logic [8:0]         pw_p;                // the group's first pixel
  logic [3:0]         pw_g;                // its pixels
  logic [RP-1:0][6:0] pw_m;
  always_ff @(posedge clk) begin
    for (int r = 0; r < RP; r++) begin
      logic [6:0] m;
      m = 7'h7F;
      for (int c = 0; c < 8; c++)
        if (5'({g9.h, 3'(c)}) < g9.mv) m = m & fm9[r][c];
      pw_m[r] <= m;
    end
    pw_v     <= g9.v && !g9.pass && jyc && !rst;
    pw_first <= !g9.k && !g9.h;
    pw_pmb   <= g9.pmb;
    pw_p     <= g9.p;
    pw_g     <= g9.g;
  end
  // lane q holds pixel p at {bank, p / NB} for p mod NB = q; a group's pixels
  // are in distinct lanes (RP <= NB)
  for (genvar q = 0; q < NB; q++) begin : g_pm
    (* ram_style = "distributed" *) logic [6:0] mem [2 << LPM];
    logic [LPM:0] wa, ra;
    logic         we;
    logic [6:0]   wm;
    if (RP == 1) begin : g_one
      assign we = pw_v && (pw_p[LNB-1:0] == LNB'(q));
      assign wa = {pw_pmb, pw_p[7:LNB]};
      assign wm = pw_m[0];
      assign ra = {fr_d[3].pmb, fr_d[3].p[7:LNB]};
    end else begin : g_grp
      logic [LNB-1:0] wr, rr;              // the group's pixel in this lane, (q - p) mod NB
      logic [8:0]     wp, rp;
      assign wr = LNB'(q) - pw_p[LNB-1:0];
      assign wp = pw_p + 9'(wr);
      assign we = pw_v && (9'(wr) < 9'(pw_g));
      assign wa = {pw_pmb, wp[7:LNB]};
      assign wm = pw_m[32'(wr) % RP];
      if (WIDE) begin : g_ra
        // the read address a stage early, registered (fr_d[3] is fr_d[2] a cycle on)
        (* max_fanout = 16 *) logic [LPM:0] ra_q;
        always_ff @(posedge clk) ra_q <= {fr_d[2].pmb, rp[7:LNB]};
        assign rr = LNB'(q) - fr_d[2].p[LNB-1:0];
        assign rp = fr_d[2].p + 9'(rr);
        assign ra = ra_q;
      end else begin : g_ra1
        assign rr = LNB'(q) - fr_d[3].p[LNB-1:0];
        assign rp = fr_d[3].p + 9'(rr);
        assign ra = {fr_d[3].pmb, rp[7:LNB]};
      end
    end
    always_ff @(posedge clk)
      if (we) mem[wa] <= (pw_first ? 7'h7F : mem[wa]) & wm;
    assign pm_rd3[q] = mem[ra];
    assign pm_rde[q] = mem[pm_ae];
  end
  if (WIDE) begin : g_pms
    // the group's lanes, selected by registered indices (fr_d[2]'s, a cycle on)
    (* max_fanout = 32 *) logic [LNB-1:0] pix_q [RP];
    always_ff @(posedge clk) for (int r = 0; r < RP; r++) pix_q[r] <= LNB'(32'(fr_d[2].p) + r);
    always_comb for (int r = 0; r < RP; r++) pmd3[r] = top_d(pm_rd3[pix_q[r]]);
  end else begin : g_pms1
    always_comb for (int r = 0; r < RP; r++) pmd3[r] = top_d(pm_rd3[LNB'(32'(fr_d[3].p) + r)]);
  end
  if (RP == 1) begin : g_pw1
    logic unused_pwg;                      // one pixel a group
    assign unused_pwg = ^pw_g;
  end
  always_comb for (int q = 0; q < NB; q++) pm_d[q] = top_d(pm_rde[q]);

  // ---- scatter (stage 9 -> the banks' write registers) -----------------------------
  logic seg_done;                          // a segment's last scatter
  assign seg_done = g9.v && g9.pass && g9.last;

  // the filled segment's descriptor
  seg_t sq_in, sq;
  logic sq_valid, sq_pop;
  logic [2:0] sq_n;
  assign sq_in = '{buf_i: g9.buf_i, mv: g9.mv, len: g9.len, e0: g9.e0, dl: g9.dl, pmb: g9.pmb,
                   dyo: g9.dyo};
  cv8_fifo #(.W($bits(seg_t)), .D(4), .BRAM(1'b0)) u_sq (
    .clk, .rst, .in_valid (seg_done), .in_ready (sq_in_ready), .in_data (sq_in),
    .out_valid (sq_valid), .out_ready (sq_pop), .out_data (sq), .count (sq_n)
  );

  // The banks are spread over several block-RAM columns: the scatter reaches
  // each bank through a register (enable, address, byte), the emitter's read
  // address too (a copy per bank), and the read has the RAM's output
  // register — the data of the address given with e_go arrives with rd_v3.
  // A segment's last write lands the cycle after its seg_done; the emitter
  // reads it three cycles later at the earliest.  Pixel p + r of a group,
  // channel 8h + c:
  //   int8:  in bank (RP (8h + c) + p + r) mod NB, at word (p + r) / NB
  //   int16: byte i in bank (2 RP c + 2 (p + r) + i) mod NB, at word (p + r) / (NB / 2)
  localparam int TA = 14 - LNB;            // a bank's address bits: {buffer, channel, word}
  logic [NB*8-1:0]       t_rdata;
  logic [TA-1:0]         t_raddr;
  logic [NB-1:0]         tw_v;             // stage 9: each bank's write
  logic [NB-1:0][TA-1:0] tw_a;
  logic [NB-1:0][7:0]    tw_b;
  if (RP == 1) begin : g_sc1
    always_comb
      for (int k = 0; k < NB; k++) begin
        logic [LNB-1:0] r8, r16;
        logic [2:0]     c8, c16;
        r8  = LNB'(k) - LNB'({g9.h, 3'b0}) - g9.p[LNB-1:0];
        c8  = r8[2:0];
        r16 = LNB'(k) - {g9.p[LNB-2:0], 1'b0};
        c16 = r16[3:1];
        if (jy16) begin
          tw_v[k] = g9.v && g9.pass && (32'(r16) < 16);
          tw_a[k] = {g9.buf_i, g9.h, c16, g9.p[7:LNB-1]};
          tw_b[k] = r16[0] ? o9[0][c16][15:8] : o9[0][c16][7:0];
        end else begin
          tw_v[k] = g9.v && g9.pass && (32'(r8) < 8);
          tw_a[k] = {g9.buf_i, g9.h, c8, 1'b0, g9.p[7:LNB]};
          tw_b[k] = o9[0][c8][7:0];
        end
      end
  end else begin : g_scr
    // the group's bytes in order t (int8: t = RP c + r; int16: t = 2 RP c + 2 r
    // + i), rotated onto the banks: bank (t + sh) mod NB
    logic [NB-1:0][7:0]  wv;
    logic [NB-1:0]       wm;
    logic [LNB-1:0]      sh;
    logic [2*NB*8-1:0]   dv;
    logic [2*NB-1:0]     dm;
    always_comb begin
      for (int t = 0; t < NB; t++) begin
        wv[t] = '0;
        wm[t] = 1'b0;
        if (jy16) begin
          if (t < 16 * RP) begin
            wv[t] = (t % 2 == 1) ? o9[(t / 2) % RP][t / (2 * RP)][15:8] : o9[(t / 2) % RP][t / (2 * RP)][7:0];
            wm[t] = 4'((t / 2) % RP) < g9.g;
          end
        end else if (t < 8 * RP) begin
          wv[t] = o9[t % RP][t / RP][7:0];
          wm[t] = 4'(t % RP) < g9.g;
        end
      end
      sh = jy16 ? LNB'({g9.p, 1'b0}) : LNB'(32'(RP) * 32'({g9.h, 3'b0}) + 32'(g9.p));
      dv = {wv, wv} << (8 * sh);
      dm = {wm, wm} << sh;
      for (int k = 0; k < NB; k++) begin
        logic [LNB-1:0] t;
        logic [2:0]     c;
        logic [8:0]     pk;                // the byte's pixel
        t  = LNB'(k) - sh;
        c  = jy16 ? 3'(t >> (LRP + 1)) : 3'(t >> LRP);
        pk = g9.p + 9'(jy16 ? (32'(t) >> 1) % RP : 32'(t) % RP);
        tw_v[k] = g9.v && g9.pass && dm[NB + k];
        tw_b[k] = dv[(NB + k) * 8 +: 8];
        tw_a[k] = jy16 ? TA'({g9.buf_i, g9.h, c, pk[7:LNB-1]}) : TA'({g9.buf_i, g9.h, c, 1'b0, pk[7:LNB]});
      end
    end
  end
  for (genvar k = 0; k < NB; k++) begin : g_tb
    (* ram_style = "block" *) logic [7:0] mem [2 * TM * TW];
    logic          tw_we;
    logic [TA-1:0] tw_addr;
    (* keep = "true" *) logic [TA-1:0] tr_addr;
    logic [7:0]    tw_data, rd;
    always_ff @(posedge clk) begin
      tw_we   <= tw_v[k] && !rst;
      tw_addr <= tw_a[k];
      tw_data <= tw_b[k];
    end
    always_ff @(posedge clk) begin
      tr_addr <= t_raddr;
      if (tw_we) mem[tw_addr] <= tw_data;
      rd <= mem[tr_addr];
      t_rdata[k * 8 +: 8] <= rd;
    end
  end

  // ---- emitter --------------------------------------------------------------------
  logic        e_act;
  logic [4:0]  e_m1;
  logic [5:0]  e_j, e_nw;                  // word within the channel's run
  logic [31:0] e_e;                        // element offset of (channel e_m1, segment)
  logic [31:0] e_b;                        // its byte offset
  logic        e_go, e_runpush, e_dl;     // e_dl: this step is the channel's δ word
  logic        e_dc;                       // a channel-blocked y: the segment's δ run (after its channels)
  logic        rd_v1, rd_v2, rd_v3, rd_dl1, rd_dl2, rd_dl3;
  logic [8*NB-1:0] dlw2, dlw3;             // the δ word, rotated, beside the RAM read
  logic [LNB-1:0]  rd_rot1, rd_rot2, rd_rot3;
  // y's and the δ plane's byte address mod NB (the words' lanes are absolute)
  logic [LNB-1:0]  y_lo, dy_lo;
  assign y_lo  = LNB'({j.y_w, 4'b0});
  assign dy_lo = LNB'({j.dy_w, 4'b0});
  logic        yq_in_ready, rq_in_ready;
  logic [5:0]  yq_n;
  logic [2:0]  rq_n;

  assign e_b = jy16 ? {e_e[30:0], 1'b0} : e_e;

  // output word queue (credit: words in the RAM read pipeline count)
  assign e_dl     = jyb && (e_j == e_nw);
  assign e_go     = e_act && (32'(yq_n) + 32'(rd_v1) + 32'(rd_v2) + 32'(rd_v3) < 30) &&
                    ((e_j != 0 && !e_dl) || rq_in_ready);
  assign e_runpush = e_go && (e_j == 6'd0 || e_dl);
  assign e_dc_done = e_go && e_dc && (e_j + 6'd1 == e_nw);
  assign pm_ae     = {es.pmb, e_j[LPM-1:0]};
  // int16 channels 0-7 / 8-15 use words 0 .. TW - 1 of their row; int8 channels the
  // even half-rows {m1[3], m1[2:0], 0}: (m1 >> 3, m1 mod 8, the word's top bit 0)
  assign t_raddr  = jy16 ? TA'({es.buf_i, e_m1[3:0], e_j[LTW-1:0]})
                         : TA'({es.buf_i, e_m1[3:0], 1'b0, e_j[LTW-2:0]});
  assign sq_pop   = !e_act && sq_valid;

  always_ff @(posedge clk) begin
    if (rst) begin
      e_act <= 1'b0;
      e_dc  <= 1'b0;
      full  <= '0;
      rd_v1 <= 1'b0;
      rd_v2 <= 1'b0;
      rd_v3 <= 1'b0;
    end else begin
      if (sq_pop) begin
        e_act <= 1'b1;
        es    <= sq;
        e_m1  <= '0;
        e_j   <= '0;
        e_nw  <= jy16 ? 6'((10'(sq.len) + 10'(NB / 2 - 1)) >> (LNB - 1))
                      : 6'((10'(sq.len) + 10'(NB - 1)) >> LNB);
        e_e   <= sq.e0;
        e_dc  <= 1'b0;
      end else if (e_go) begin
        if (e_dc) begin
          // the δ run's words: 16 pixels each
          if (e_j + 6'd1 == e_nw) begin
            e_act <= 1'b0;
            e_dc  <= 1'b0;
            e_j   <= '0;
          end else begin
            e_j <= e_j + 6'd1;
          end
        end else if (e_j + 6'd1 == e_nw && !jyb || e_dl) begin
          e_j <= '0;
          e_e <= e_e + j.y_cs;                // the next channel (out_hw when dense)
          if (e_m1 + 5'd1 == es.mv) begin
            full[es.buf_i] <= 1'b0;
            if (es.dl) e_dc  <= 1'b1;         // the segment's δ run follows
            else       e_act <= 1'b0;
          end else begin
            e_m1 <= e_m1 + 5'd1;
          end
        end else begin
          e_j <= e_j + 6'd1;
        end
      end
      // a buffer is taken from its segment's last read on (its scatter is
      // still under way), so the fill cannot start the segment after next in it
      if (f_out_last_rd) full[f_buf] <= 1'b1;
      rd_v1 <= e_go;
      rd_v2 <= rd_v1;
      rd_v3 <= rd_v2;
    end
    rd_dl1 <= e_dl || e_dc;
    rd_dl2 <= rd_dl1;
    rd_dl3 <= rd_dl2;
    // byte q of the word is in bank (q + off) mod NB, off = RP m1 (int8) or
    // 2 RP (m1 mod 8) (int16), and goes to lane (q + a) mod NB — the run's own
    // byte alignment, a = its byte address — so the y writer only picks each
    // lane from this word or the previous one
    rd_rot1 <= LNB'(jy16 ? 32'(2 * RP) * 32'(e_m1[2:0]) : 32'(RP) * 32'(e_m1[3:0])) - LNB'(e_b) - y_lo;
    rd_rot2 <= rd_rot1;
    rd_rot3 <= rd_rot2;
  end

  // the δ word: block q's byte in lane (q + a) mod NB, a = the run's byte
  // address (e / 32 of the δ plane); a channel-blocked y's: pixel NB j + q's
  // in lane (q + a) mod NB, a = dyo of the δ plane
  if (WIDE) begin : g_dlw
    // the words and the rotations registered at stage 1, rotated at stage 2
    // (no dlw1): the same word in dlw2 and dlw3
    logic [NB-1:0][2:0] pmq;
    logic [7:0][2:0]    bkq;
    logic [LNB-1:0]     rq1, rpq1;
    logic               edc1;
    always_ff @(posedge clk) begin
      pmq  <= pm_d;
      bkq  <= bkd[es.buf_i][e_m1[3:0]];
      rq1  <= -LNB'(e_e >> 5) - dy_lo;
      rpq1 <= -LNB'(es.dyo) - dy_lo;
      edc1 <= e_dc;
      for (int l = 0; l < NB; l++) begin
        logic [LNB-1:0] q, qp;
        q  = LNB'(l) + rq1;
        qp = LNB'(l) + rpq1;
        if (edc1) dlw2[l * 8 +: 8] <= {5'b0, pmq[qp]};
        else      dlw2[l * 8 +: 8] <= (32'(q) < 8) ? {5'b0, bkq[q[2:0]]} : 8'h00;
      end
      dlw3 <= dlw2;
    end
  end else begin : g_dlw1
    logic [8*NB-1:0] dlw1;
    always_ff @(posedge clk) begin
      for (int l = 0; l < NB; l++) begin
        logic [LNB-1:0] q, qp;
        q  = LNB'(l) - LNB'(e_e >> 5) - dy_lo;
        qp = LNB'(l) - LNB'(es.dyo) - dy_lo;
        if (e_dc) dlw1[l * 8 +: 8] <= {5'b0, pm_d[qp]};
        else      dlw1[l * 8 +: 8] <= (32'(q) < 8) ? {5'b0, bkd[es.buf_i][e_m1[3:0]][q[2:0]]} : 8'h00;
      end
      dlw2 <= dlw1;
      dlw3 <= dlw2;
    end
  end

  logic [8*NB-1:0] yw_in;
  always_comb
    for (int l = 0; l < NB; l++)
      yw_in[l * 8 +: 8] = rd_dl3 ? dlw3[l * 8 +: 8] : t_rdata[LNB'(rd_rot3 + LNB'(l)) * 8 +: 8];

  cv8_fifo #(.W(8 * NB), .D(32), .BRAM(1'b0)) u_yq (
    .clk, .rst, .in_valid (rd_v3), .in_ready (yq_in_ready), .in_data (yw_in),
    .out_valid (yw_valid), .out_ready (yw_ready), .out_data (yw_data), .count (yq_n)
  );
  // a y run: the channel's bytes of the segment; a δ run: one byte per block at
  // e / 32 of the dy plane
  logic [9:0]  e_lenb;
  logic [31:0] e_rb;
  assign e_lenb = e_dc ? {1'b0, es.len} : e_dl ? 10'((es.len + 9'd31) >> 5)
                : jy16 ? {es.len, 1'b0} : {1'b0, es.len};
  assign e_rb   = e_dc ? es.dyo : e_dl ? {5'b0, e_e[31:5]} : e_b;
  cv8_fifo #(.W(43), .D(4), .BRAM(1'b0)) u_rq (
    .clk, .rst, .in_valid (e_runpush), .in_ready (rq_in_ready), .in_data ({e_dl || e_dc, e_rb, e_lenb}),
    .out_valid (run_valid), .out_ready (run_ready), .out_data ({run_dl, run_e, run_len}), .count (rq_n)
  );

  assign idle = !f_act && !fr_d[1].v && !fr_d[2].v && !fr_d[3].v && !fr_d[4].v && !hi_pend &&
                !gp.v && !g6.v && !g7.v && !g8.v && !g9.v && !sq_valid &&
                !e_act && !rd_v1 && !rd_v2 && !rd_v3 && (full == '0);

  logic unused;
  assign unused = sq_in_ready ^ yq_in_ready ^ ^sq_n ^ ^rq_n ^ ^j ^ ^fr_hold;

endmodule
