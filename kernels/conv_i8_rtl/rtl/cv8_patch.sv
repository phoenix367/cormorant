// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_patch — the line buffer and the patch producer (the HLS
// input_patch_producer).
//
// Line buffer: LN / 2 banks of two lanes (c, c + LH), LBR rows x LBC columns
// (block RAM, row ih mod LBR, column iw mod LBC), a copy per pixel of a group
// (NPIX), so that loads and window reads never share a port: each copy is
// written through its port A (one column of all channels per cycle from the x
// loader) and read through its port B (copy x for pixel x of the group).
//
// Two sequencers walk the sweep's output rows.  The writer loads, per
// output row, the input rows the window still lacks (a loading sweep only);
// the emitter reads, per pixel group and window position, one beat of the
// NPIX pixels' LN-lane columns, once the writer has finished that output row.
// The writer may run one output row ahead of the emitter when the rows it
// then writes cannot alias the rows the emitter reads (stride_h + reach_h
// < LBR: the loads of output row e + 1 overlap the emission of row e —
// DEPTHWISE_PLAN option B3); otherwise it waits, as the HLS producer did.
// The line buffer holds the x loader's 9-bit lanes (an int8 x, or the
// sweep's byte half of an int16 x) and, beside lane 0, the column's δ.  A
// beat carries per pixel its LN lanes and its shift code: the power of two
// its block sum enters the accumulator at (7 - δ for an int8 x, 8 / 0 for
// the high / low bytes of an int16 x; doc/plans/INT8_PLAN.md §10.6).  Lanes
// of a tap outside the input take xpad (as the sweep's lanes: an int8 x's
// xpad / 2^7, or the int16 xpad's byte half), with code 7 for an int8 x;
// lanes past the lane tile's channels (written as zeros) or of a pixel outside
// the ow-tile are zero.
//
// The x stream (j.xs, the GEMV geometry: every column used once) bypasses the
// line buffer: the x loader makes the beats, a pixel group's each, and the
// patch FIFO takes them in place of the emitter's; the sweeps pass through.
// ---------------------------------------------------------------------------
module cv8_patch
  import cv8_pkg::*;
#(
  parameter int NPIX = 2,                  // output pixels per beat (a power of two)
  parameter bit WIDE = 1'b0                // the card's configuration: its timing stages (§6 E4)
)
(
  input  logic          clk,
  input  logic          rst,
  input  job_t          j,

  input  logic          pq_valid,
  output logic          pq_ready,
  input  sweep_t        pq,

  input  logic          col_valid,
  output logic          col_ready,
  input  logic [COLW-1:0] col_data,

  input  logic          bt_valid,          // the x stream's beats (j.xs)
  output logic          bt_ready,
  input  logic [NPIX*PXW-1:0] bt_data,

  output logic          pt_valid,
  input  logic          pt_ready,
  output logic [NPIX*PXW-1:0] pt_data,

  output logic          idle
);
  localparam int PD = 64;                  // patch FIFO depth
  localparam int PATCH_W = NPIX * PXW;     // a beat: the group's NPIX columns
  localparam int LPX = $clog2(NPIX);

  typedef enum logic [1:0] {W_IDLE, W_ROW, W_LOAD} wst_t;
  typedef enum logic [1:0] {E_IDLE, E_ROW, E_EMIT} est_t;
  wst_t        ws;
  est_t        es;
  sweep_t      sd;
  logic        ovl;                        // the writer may run a row ahead

  // the padding lanes and the codes of the sweep's taps: an int8 x's xpad is
  // q * 2^7 (q its byte: bits 14:7, bits 15 and 6:0 ignored), an int16 x's
  // splits into bytes as the x loader's lanes do (x = 256 * hi + lo,
  // lo = sext(x[7:0]), hi = x[15:8] + x[7])
  logic          jx16, jxs;
  logic [XW-1:0] xp8, xph, xpl;
  always_ff @(posedge clk) begin
    jx16 <= j.x16;
    jxs  <= j.xs;
    xp8  <= {j.xpad[14], j.xpad[14:7]};     // a byte: an out-of-contract xpad cannot break the field bound
    xpl  <= {j.xpad[7], j.xpad[7:0]};
    xph  <= {j.xpad[15], j.xpad[15:8]} + XW'(j.xpad[7]);
  end

  // writer
  logic [12:0] w_oh, w_done;               // row being prepared; rows resident
  logic [31:0] w_last, w_ihmin, w_ih, w_le;
  logic [1:0]  w_settle;                   // ls / le valid after two cycles
  logic [6:0]  w_j;
  logic [5:0]  w_col;                      // (iw_lo + w_j) mod LBC
  logic [31:0] inh1;                       // in_h - 1

  // emitter
  logic [12:0] e_oh;
  logic [31:0] e_ihmin;
  logic [12:0] e_grp, e_owa;
  logic [2:0]  e_khi, e_kwi;
  logic [31:0] e_ih;
  logic [31:0] e_iwb [NPIX];               // pixel x's: the group's column (+ x stride_w), current column
  logic [31:0] e_iw  [NPIX];
  logic [31:0] swx   [NPIX];               // x * stride_w (from pixel 2 on: registered)
  always_ff @(posedge clk) for (int x = 0; x < NPIX; x++) swx[x] <= 32'(x) * j.sw;

  assign pq_ready = jxs || ((ws == W_IDLE) && (es == E_IDLE));   // the x stream: no line buffer

  // The window of output row w_oh decides about: input rows [ls, le] =
  // [max(last + 1, ihmin, 0), min(ihmin + reach_h, in_h - 1)].  Two
  // pipeline stages from w_ihmin / w_last (w_settle).
  logic [31:0] s1_ih, s1_le, s1_last1, ls, le;
  always_ff @(posedge clk) begin
    s1_ih    <= w_ihmin;
    s1_le    <= w_ihmin + {28'b0, j.reach_h};
    s1_last1 <= w_last + 32'd1;
    ls       <= ($signed(s1_last1) > $signed(s1_ih)) ? (s1_last1[31] ? '0 : s1_last1)
                                                     : (s1_ih[31] ? '0 : s1_ih);
    le       <= ($signed(s1_le) >= $signed(j.in_h)) ? inh1 : s1_le;
  end

  // patch FIFO room: entries + beats in the read pipeline
  logic [$clog2(PD):0] pf_n;
  logic [1:0]          inflight;
  logic                e_go, l_go, w_may;
  // the writer's row may be loaded: the emitter waits for it (same row), or
  // emits the row before and the new rows alias none of its window's
  assign w_may     = (w_oh == e_oh) || (ovl && (w_oh == e_oh + 13'd1));
  assign l_go      = (ws == W_LOAD) && col_valid;
  assign col_ready = (ws == W_LOAD);
  assign e_go      = (es == E_EMIT) && (32'(pf_n) + 32'(inflight) < PD - 1);

  logic e_last_beat;
  assign e_last_beat = (e_kwi == j.kw - 3'd1) && (e_khi == j.kh - 3'd1) &&
                       (e_grp + 13'd1 == sd.n_grps);

  logic accept;
  assign accept = pq_valid && !jxs && (ws == W_IDLE) && (es == E_IDLE);

  // ---- the writer ------------------------------------------------------------------
  always_ff @(posedge clk) begin
    if (rst) begin
      ws <= W_IDLE;
    end else begin
      case (ws)
        W_IDLE: if (accept) begin
          sd       <= pq;
          ovl      <= (j.sh + {28'b0, j.reach_h}) < 32'(LBR);
          w_oh     <= '0;
          w_last   <= pq.ih0 - 32'd1;
          w_ihmin  <= pq.ih0;
          inh1     <= j.in_h - 32'd1;
          w_settle <= 2'd2;
          if (pq.load && pq.iw_cnt != '0) begin
            w_done <= '0;
            ws     <= W_ROW;
          end else begin
            w_done <= pq.coh;                // the rows are resident already
          end
        end
        W_ROW: begin
          if (w_settle != 2'd0) begin
            w_settle <= w_settle - 2'd1;
          end else if (w_may) begin
            if ($signed(ls) <= $signed(le)) begin
              w_ih  <= ls;
              w_le  <= le;
              w_j   <= '0;
              w_col <= sd.iw_lo[5:0];
              ws    <= W_LOAD;
            end else begin
              // nothing new; the resident-row bound still follows the HLS loader
              if ($signed(le) > $signed(w_last)) w_last <= le;
              w_done   <= w_done + 13'd1;
              w_oh     <= w_oh + 13'd1;
              w_ihmin  <= w_ihmin + j.sh;
              w_settle <= 2'd2;
              if (w_oh + 13'd1 == sd.coh) ws <= W_IDLE;
            end
          end
        end
        W_LOAD: if (l_go) begin
          w_col <= w_col + 6'd1;
          if (w_j + 7'd1 == sd.iw_cnt) begin
            w_j   <= '0;
            w_col <= sd.iw_lo[5:0];
            w_ih  <= w_ih + 32'd1;
            if (w_ih == w_le) begin
              w_last   <= w_le;
              w_done   <= w_done + 13'd1;
              w_oh     <= w_oh + 13'd1;
              w_ihmin  <= w_ihmin + j.sh;
              w_settle <= 2'd2;
              ws       <= (w_oh + 13'd1 == sd.coh) ? W_IDLE : W_ROW;
            end
          end else begin
            w_j <= w_j + 7'd1;
          end
        end
        default: ws <= W_IDLE;
      endcase
    end
  end

  // ---- the emitter -----------------------------------------------------------------
  always_ff @(posedge clk) begin
    if (rst) begin
      es <= E_IDLE;
    end else begin
      case (es)
        E_IDLE: if (accept) begin
          e_oh    <= '0;
          e_ihmin <= pq.ih0;
          es      <= E_ROW;
        end
        E_ROW: begin
          e_grp  <= '0;
          e_owa  <= sd.grp_base;
          e_khi  <= '0;
          e_kwi  <= '0;
          e_ih   <= e_ihmin;
          for (int x = 0; x < NPIX; x++) begin
            e_iwb[x] <= sd.iwb0 + ((x == 0) ? 32'd0 : (x == 1) ? j.sw : swx[x]);
            e_iw[x]  <= sd.iwb0 + ((x == 0) ? 32'd0 : (x == 1) ? j.sw : swx[x]);
          end
          if (w_done > e_oh) es <= E_EMIT;
        end
        E_EMIT: if (e_go) begin
          if (e_kwi != j.kw - 3'd1) begin
            e_kwi <= e_kwi + 3'd1;
            for (int x = 0; x < NPIX; x++) e_iw[x] <= e_iw[x] + j.dw;
          end else begin
            e_kwi <= '0;
            if (e_khi != j.kh - 3'd1) begin
              e_khi <= e_khi + 3'd1;
              e_ih  <= e_ih + j.dh;
              for (int x = 0; x < NPIX; x++) e_iw[x] <= e_iwb[x];
            end else begin
              e_khi  <= '0;
              e_ih   <= e_ihmin;
              e_grp  <= e_grp + 13'd1;
              e_owa  <= e_owa + 13'(NPIX);
              for (int x = 0; x < NPIX; x++) begin
                e_iwb[x] <= e_iwb[x] + (j.sw << LPX);
                e_iw[x]  <= e_iwb[x] + (j.sw << LPX);
              end
            end
          end
          if (e_last_beat) begin
            e_oh    <= e_oh + 13'd1;
            e_ihmin <= e_ihmin + j.sh;
            es      <= (e_oh + 13'd1 == sd.coh) ? E_IDLE : E_ROW;
          end
        end
        default: es <= E_IDLE;
      endcase
    end
  end

  // ---- the read: addresses and masks of this beat --------------------------------
  // pixel x is the ow-tile's: past its start (the group's last pixel always is,
  // the group starting at most NPIX - 1 columns before it) and before its end
  // (pixel 0 always is)
  logic            ih_ok;
  logic [NPIX-1:0] in_t, ok;
  logic [9:0]      w_addr;
  logic [9:0]      r_addr [NPIX];
  assign ih_ok  = !e_ih[31] && (e_ih < j.in_h);
  assign w_addr = {w_ih[3:0], w_col};
  for (genvar x = 0; x < NPIX; x++) begin : g_msk
    assign in_t[x]   = ((x == NPIX - 1) || (e_owa + 13'(x) >= sd.ow_start)) &&
                       ((x == 0) || (e_owa + 13'(x) < sd.ow_end));
    assign ok[x]     = ih_ok && in_t[x] && !e_iw[x][31] && (e_iw[x] < j.in_w);
    assign r_addr[x] = {e_ih[3:0], e_iw[x][5:0]};
  end

  // The banks are spread over several block-RAM columns: their ports take a
  // register stage (the write address, enable and the NPIX read addresses a
  // copy per LBG banks — each copy drives the NPIX copies of its banks), the
  // reads the RAM's output register — a beat is pushed three cycles after
  // its e_go, a column written one cycle after its l_go (writes and reads
  // keep their order: the emitter starts a row only after its writes went in).
  localparam int LBG = 2;
  (* keep = "true" *) logic [9:0] pw_addr [TIC / LBG];
  (* keep = "true" *) logic [9:0] pr_addr [NPIX][TIC / LBG];
  (* keep = "true" *) logic       pw_we   [TIC / LBG];
  logic [COLW-1:0] pw_wd;
  always_ff @(posedge clk) begin
    for (int g = 0; g < TIC / LBG; g++) begin
      pw_addr[g] <= w_addr;
      for (int x = 0; x < NPIX; x++) pr_addr[x][g] <= r_addr[x];
      pw_we[g]   <= l_go && !rst;
    end
    pw_wd <= col_data;
  end

  // The beat mask (the pixel's ok) zeroes the words in the RAMs' output
  // registers: their synchronous reset, registered one stage ahead (rz_*[c] at
  // the second cycle after the read, applied at the third) — no 512-bit AND
  // after the registers (doc/plans/AREA_PLAN.md).  The lanes past the lane
  // tile's channels need no mask: the x loader writes them as zeros.
  // Bank c holds lanes c and c + LH (18 bits: a RAMB18); bank 0 also the
  // column's δ (21 bits).
  localparam int NBK = LN / 2;
  logic [LN*XW-1:0]  rd [NPIX];
  logic [2:0]        dl [NPIX];            // the columns' δ (0 when zeroed)
  (* keep = "true" *) logic [NBK-1:0] rz [NPIX];
  for (genvar c = 0; c < NBK; c++) begin : g_lb
    localparam int G  = c / LBG;
    localparam int LW = (c == 0) ? 2 * XW + 3 : 2 * XW;
    logic [LW-1:0] wd;
    if (c == 0) begin : g_d
      assign wd = {pw_wd[LN * XW +: 3], pw_wd[(c + LH) * XW +: XW], pw_wd[c * XW +: XW]};
    end else begin : g_x
      assign wd = {pw_wd[(c + LH) * XW +: XW], pw_wd[c * XW +: XW]};
    end
    for (genvar x = 0; x < NPIX; x++) begin : g_px
      (* ram_style = "block" *) logic [LW-1:0] mem [LBR * LBC];   // read by pixel x
      logic [LW-1:0] r0, r1;
      always_ff @(posedge clk) begin
        if (pw_we[G]) mem[pw_addr[G]] <= wd;
        r0 <= mem[pr_addr[x][G]];
      end
      always_ff @(posedge clk) begin         // the RAM's output register
        if (rz[x][c]) r1 <= '0;
        else          r1 <= r0;
      end
      assign rd[x][c * XW +: XW]        = r1[XW-1:0];
      assign rd[x][(c + LH) * XW +: XW] = r1[XW +: XW];
      if (c == 0) begin : g_dl
        assign dl[x] = r1[2 * XW +: 3];
      end
    end
  end

  // masks travel with the read: registered as the output registers' resets at
  // the second cycle, applied with the RAM word at the third; the beat is pushed
  logic        r_v1, r_v2, r_v;
  logic [NPIX-1:0] r_ok, r_pd;
  logic        r_lo1, r_lo2, r_lo;         // the beat's sweep takes an int16 x's low bytes
  logic [5:0]  r_chv1;
  logic [LN-1:0]  rp [NPIX];              // lanes that take xpad: the second cycle ...
  logic [LN-1:0]  rq [NPIX];              // ... and the third, with the RAM word
  always_ff @(posedge clk) begin
    if (rst) {r_v1, r_v2, r_v} <= '0;
    else     {r_v1, r_v2, r_v} <= {e_go, r_v1, r_v2};
    r_lo1  <= sd.lo;
    r_lo2  <= r_lo1;
    r_lo   <= r_lo2;
    r_ok   <= ok;
    r_pd   <= in_t & ~ok;                  // a tap of the pixel outside the input
    r_chv1 <= sd.ch_valid;
    for (int x = 0; x < NPIX; x++) begin
      for (int c = 0; c < NBK; c++) rz[x][c] <= !r_ok[x];
      rq[x] <= rp[x];
    end
  end
  // the padding lanes: from r_pd and r_chv1, or (WIDE: the lanes' registers lie
  // far apart) from copies of them, one per eight lanes
  if (WIDE) begin : g_rpk
    (* keep = "true" *) logic [NPIX-1:0] r_pdk [LN / 8];
    (* keep = "true" *) logic [5:0]      r_chvk [NPIX][LN / 8];
    always_ff @(posedge clk) begin
      for (int k = 0; k < LN / 8; k++) begin
        r_pdk[k] <= in_t & ~ok;
        for (int x = 0; x < NPIX; x++) r_chvk[x][k] <= sd.ch_valid;
      end
      for (int x = 0; x < NPIX; x++)
        for (int c = 0; c < LN; c++) rp[x][c] <= (6'(c) < r_chvk[x][c / 8]) && r_pdk[c / 8][x];
    end
    logic unused_rp;
    assign unused_rp = ^r_pd ^ ^r_chv1;
  end else begin : g_rp1
    always_ff @(posedge clk)
      for (int x = 0; x < NPIX; x++)
        for (int c = 0; c < LN; c++) rp[x][c] <= (6'(c) < r_chv1) && r_pd[x];
  end
  assign inflight = 2'(r_v1) + 2'(r_v2) + 2'(r_v);

  // the beat's padding lane, registered beside r_lo (from r_lo2), one copy per pixel of
  // the group: it fans out to every lane of the patch FIFO's write data (INT8_PLAN §11.12)
  (* keep = "true" *) logic [XW-1:0] xp [NPIX];
  always_ff @(posedge clk) begin
    for (int x = 0; x < NPIX; x++) xp[x] <= !jx16 ? xp8 : (r_lo2 ? xpl : xph);
  end
  logic [SCW-1:0] scode;                   // an int16 x's code: 8 (high bytes) or 0
  assign scode = r_lo ? SCW'(0) : SCW'(8);

  logic [PATCH_W-1:0] beat;
  always_comb begin
    for (int x = 0; x < NPIX; x++) begin
      for (int c = 0; c < LN; c++)
        beat[x * PXW + c * XW +: XW] = rq[x][c] ? xp[x] : rd[x][c * XW +: XW];
      beat[x * PXW + LN * XW +: SCW] = jx16 ? scode : SCW'(3'd7 - dl[x]);
    end
  end

  // the FIFO takes the emitter's beats, or the x stream's (j.xs: the emitter is
  // idle, the loader holds a beat until the FIFO has room)
  logic pf_in_ready;
  cv8_fifo #(.W(PATCH_W), .D(PD), .BRAM(1'b0), .RREG(1'b1)) u_pf (   // in_ready: the x loader's emitter
    .clk, .rst, .in_valid (jxs ? bt_valid : r_v), .in_ready (pf_in_ready),
    .in_data (jxs ? bt_data : beat),
    .out_valid (pt_valid), .out_ready (pt_ready), .out_data (pt_data), .count (pf_n)
  );
  assign bt_ready = jxs && pf_in_ready;

  assign idle = (ws == W_IDLE) && (es == E_IDLE) && !r_v1 && !r_v2 && !r_v && !pt_valid;

  logic unused;
  assign unused = ^j ^ ^sd;

endmodule
