// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_xload — the input reader (gmem0, the HLS x_row_loader).
//
// For every sweep that loads (the first m-group of a (chunk, channel tile,
// ow-tile)), it walks the output rows and works out, exactly as the patch
// producer does, the input rows the line buffer still lacks; each such row
// is read as one run per channel (the whole words covering the tile's input
// columns: int8 or int16 elements; a lane tile of up to LN channels) into one
// half of a ping-pong row buffer —
// and, for a blocked x, one run of the row's δ bytes (the lane tile's
// 32-channel block) into an (LN+1)th buffer — then emitted as one column of LN 9-bit lanes
// and the column's δ per cycle: an int8 x as it is (δ = 0 for a static x), an
// int16 x as the sweep's byte half, x = 256 * hi + lo with lo = sext(x[7:0])
// and hi = x[15:8] + x[7] in [-128, 128] (the engine shifts each pixel's block
// sum: doc/plans/INT8_PLAN.md §10.6).  The next row's runs are requested as
// soon as its half has been emitted, so the reads of row r + 1 overlap the
// emission of row r.
//
// The x stream (j.xs: the GEMV geometry — 1 x kw at stride kw, kw in {1, 2,
// 4}, no padding, rows of whole words, every column used once): the row
// buffer is a ring of XS_RING words a channel, the sweep's rows are read
// through both ports (the even channels on gmem0, the odd ones on gmem1
// through the core's arbiter, the δ run on either by turns) in pieces of up
// to XS_PIECE words a channel — one burst a channel, across rows where the
// tile is the whole input row — as soon as the ring has room, and the emitter
// hands the patch FIFO one beat a cycle: the pixel group's NPIX columns
// (NPIX p kw + t + x kw for pixel x, in one 16-byte part of a word: NPIX kw
// divides 16) of every channel and their δ, past the line buffer.  The x
// stream's words are the ports' beats, XB bytes (doc/plans/CONV8_WIDE_PLAN.md
// §4 R3: its rows of whole XB-byte words, at XB-byte addresses); so are the
// line buffer's runs (§5 E2): a run is the beats that cover it, its first
// column at the run's byte offset in the first.  A piece can be read once both
// ports have written all its words; a word is free again once the emitter has
// moved past it.
// ---------------------------------------------------------------------------
module cv8_xload
  import cv8_pkg::*;
#(
  parameter int NPIX = 2,                  // output pixels per beat (a power of two)
  parameter int XB   = 16                  // bytes of the ports' beats (the x stream's words)
)
(
  input  logic          clk,
  input  logic          rst,
  input  job_t          j,

  input  logic          xq_valid,
  output logic          xq_ready,
  input  sweep_t        xq,

  output logic          arvalid,
  input  logic          arready,
  output logic [63:0]   araddr,
  output logic [7:0]    arlen,
  input  logic          rvalid,
  output logic          rready,
  input  logic [8*XB-1:0] rdata,          // a 16-byte word in bits 127:0, or the x stream's beat
  input  logic          rlast,

  // the x stream's second port (gmem1 through the core's arbiter)
  output logic          arvalid1,
  input  logic          arready1,
  output logic [63:0]   araddr1,
  output logic [7:0]    arlen1,
  input  logic          rvalid1,
  input  logic [8*XB-1:0] rdata1,
  input  logic          rlast1,

  output logic          col_valid,         // one input column: channel c in lane c
  input  logic          col_ready,
  output logic [COLW-1:0] col_data,         // lanes, then the column's δ

  output logic          bt_valid,          // the x stream's beats: a pixel pair's columns
  input  logic          bt_ready,
  output logic [NPIX*PXW-1:0] bt_data,

  output logic          idle
);
  localparam int OW  = $clog2(X_OUTS) + 1;
  localparam int XBW = 8 * XB;             // the x stream's word
  localparam int LXB = $clog2(XB);
  localparam int LW  = LXB - 4;            // log2 of its 16-byte parts
  // the ports wider than 16 bytes (the card): its timing stages (doc/plans/
  // CONV8_WIDE_PLAN.md §6 E4); XB = 16 elaborates without them
  localparam bit WIDE = (XB > 16);

  // the job's formats, registered here (j is stable from a cycle before the
  // unit's reset): they reach every lane of the emitter
  logic jx16, jblk, jxs;
  logic [1:0]  jkwl;                       // the x stream: log2(kw)
  logic [3:0]  jkw;
  logic [4:0]  jkwg;                       // (NPIX - 1) kw: a group's last column to the next's first, - 1
  logic [3:0]  jkwx [NPIX];                // x kw: pixel x's column past pixel 0's (x >= 2)
  logic [27:0] jrs, jcs;                   // words from an input row to the next, a channel's plane to the next
  always_ff @(posedge clk) begin
    jx16 <= j.x16;
    jblk <= (j.xfmt == 2'd1);
    jxs  <= j.xs;
    jkwl <= j.kwl;
    jkw  <= 4'd1 << j.kwl;
    jkwg <= 5'((NPIX - 1) << j.kwl);
    for (int x = 2; x < NPIX; x++) jkwx[x] <= 4'(x << j.kwl);
    jrs  <= j.in_w[31:4];
    jcs  <= j.in_hw[31:4];
  end

  // ---- row generator: the rows each output row adds to the line buffer ----------
  typedef struct packed {
    logic [31:0] ih;
    logic [31:0] x_cbase;
    logic [31:0] d_cbase;
    logic [31:0] iw_lo;
    logic [6:0]  iw_cnt;
    logic [5:0]  ch_valid;
    logic        lo;                       // an int16 x's low bytes
  } row_t;

  logic        g_act;
  sweep_t      gd;
  logic [12:0] g_oh;
  logic [31:0] g_last, g_ihmin, g_ih, g_le;
  logic        g_rows;                     // emitting rows ls..le of output row g_oh
  logic        rq_in_ready, rq_valid, rq_pop;
  row_t        rq_in, rq;
  logic [2:0]  rq_n;

  logic        xs_take;                    // the x stream takes the sweep (below)
  assign xq_ready = jxs ? xs_take : !g_act;

  // window of output row g_oh: input rows [ihmin, ihmin + reach_h]; the rows
  // it adds are [max(last + 1, ihmin, 0), min(ihmin + reach_h, in_h - 1)] —
  // two pipeline stages, valid two cycles after g_ihmin / g_last last changed
  // (g_settle)
  logic [31:0] s1_ih, s1_le, s1_last1, ls, le, g_inh1;
  logic [1:0]  g_settle;
  always_ff @(posedge clk) begin
    s1_ih    <= g_ihmin;
    s1_le    <= g_ihmin + {28'b0, j.reach_h};
    s1_last1 <= g_last + 32'd1;
    ls       <= ($signed(s1_last1) > $signed(s1_ih)) ? (s1_last1[31] ? '0 : s1_last1)
                                                     : (s1_ih[31] ? '0 : s1_ih);
    le       <= ($signed(s1_le) >= $signed(j.in_h)) ? g_inh1 : s1_le;
  end

  assign rq_in = '{ih: g_ih, x_cbase: gd.x_cbase, d_cbase: gd.d_cbase, iw_lo: gd.iw_lo,
                   iw_cnt: gd.iw_cnt, ch_valid: gd.ch_valid, lo: gd.lo};

  always_ff @(posedge clk) begin
    if (rst) begin
      g_act <= 1'b0;
    end else if (!g_act) begin
      if (xq_valid && !jxs && xq.load && xq.iw_cnt != '0) begin
        g_act   <= 1'b1;
        gd      <= xq;
        g_oh    <= '0;
        g_last  <= xq.ih0 - 32'd1;
        g_ihmin <= xq.ih0;
        g_rows  <= 1'b0;
        g_inh1  <= j.in_h - 32'd1;
        g_settle <= 2'd2;
      end
    end else if (g_settle != 2'd0) begin
      g_settle <= g_settle - 2'd1;
    end else if (!g_rows) begin
      // output row g_oh: its new input rows, if any
      if ($signed(ls) <= $signed(le)) begin
        g_rows <= 1'b1;
        g_ih   <= ls;
        g_le   <= le;
      end else begin
        // nothing new; the resident-row bound still follows the HLS loader
        if ($signed(le) > $signed(g_last)) g_last <= le;
        if (g_oh + 13'd1 == gd.coh) g_act <= 1'b0;
        g_oh    <= g_oh + 13'd1;
        g_ihmin <= g_ihmin + j.sh;
        g_settle <= 2'd2;
      end
    end else if (rq_in_ready) begin
      // one row task per cycle
      g_ih <= g_ih + 32'd1;
      if (g_ih == g_le) begin
        g_rows  <= 1'b0;
        g_last  <= g_le;
        if (g_oh + 13'd1 == gd.coh) g_act <= 1'b0;
        g_oh    <= g_oh + 13'd1;
        g_ihmin <= g_ihmin + j.sh;
        g_settle <= 2'd2;
      end
    end
  end

  cv8_fifo #(.W($bits(row_t)), .D(4), .BRAM(1'b0)) u_rq (
    .clk, .rst, .in_valid (g_act && g_rows), .in_ready (rq_in_ready), .in_data (rq_in),
    .out_valid (rq_valid), .out_ready (rq_pop), .out_data (rq), .count (rq_n)
  );

  // a run (<= LBC int16 columns at any alignment) is at most LBC / E + 1 words
  if (X_BURST < LBC / E + 1) begin : g_burst_check
    $error("cv8_xload: X_BURST must hold a run of LBC / E + 1 words");
  end

  // ---- issuer: one run per channel of the row, into a free half ------------------
  // A row is in half h = rows issued mod 2; a half is free once the emitter
  // has emitted the row it held.
  logic [1:0]  h_busy;                     // half holds a row not yet emitted
  logic        i_half;                     // half of the next row
  logic        i_act;
  row_t        ir;
  logic [2:0]  i_mul;                      // row base multiply in flight
  logic [31:0] i_prod, i_runoff, i_doff;
  logic [5:0]  i_c;                        // channel 0..ch_valid-1, then LN: the δ run
  logic        i_second;                   // the run's second burst (4 KiB split) is next
  logic [OW-1:0] outs;
  logic [WA-1:0] i_waddr;                  // the run's first beat, in 16-byte words (a multiple of XB / 16)
  logic [3:0]  i_nw;                       // beats of the current run

  // per-half row info for the emitter: the byte offset of each run in its
  // first beat (channels, then the δ run)
  logic [LN:0][LXB-1:0] h_shift [2];
  logic [5:0]  h_chv [2];
  logic        h_lo [2];
  logic [6:0]  h_cnt [2];
  (* ram_style = "registers" *) logic [7:0] h_words [2];   // words of the row
  logic [7:0]  h_got [2];                  // words received
  logic        hw_v, hw_h;                 // WIDE: a run's words to add to h_words[hw_h]
  logic [3:0]  hw_nw;

  // run queue: which channel / half each arriving word belongs to
  typedef struct packed {
    logic        h;
    logic [5:0]  c;
    logic [3:0]  nw;
  } run_t;
  logic run_in_ready, run_valid, run_pop;
  run_t run_in, run_out;
  assign run_in = '{h: i_half, c: i_c, nw: i_nw};
  logic [5:0] run_n;

  assign rq_pop = !i_act && rq_valid && !h_busy[i_half];

  logic [8:0]  to4k;                       // beats to the next 4 KiB page
  logic [3:0]  b_len;
  logic        b_last;
  always_comb begin
    to4k = (9'd256 - {1'b0, i_waddr[7:0]}) >> LW;
    if (!i_second) begin
      b_len  = (9'(i_nw) > to4k) ? to4k[3:0] : i_nw;
      b_last = (9'(i_nw) <= to4k);
    end else begin
      b_len  = i_nw - to4k[3:0];
      b_last = 1'b1;
    end
  end

  logic issue;
  assign issue = i_act && (i_mul == '0) && (!arvalid || arready) && (outs != OW'(X_OUTS)) &&
                 (i_second || run_in_ready);

  // the x stream's issue on gmem0 / gmem1 this cycle (below), its AR
  logic          xs_iss0, xs_iss1;
  logic [WA-1:0] xs_baddr;
  logic [3:0]    xs_blen;                  // beats - 1

  // the run's geometry follows its byte offset: x (int8: the element offset,
  // int16: twice it) or the δ plane (bytes)
  logic        i_dl;                       // the δ run
  logic [31:0] i_boff, i_rbytes, nw_sum;
  logic [WA-1:0] i_wa16;                   // the run's first 16-byte word
  logic [LXB-1:0] i_sh;                    // its first byte in its first beat
  assign i_dl     = i_c[5];                // i_c == LN (channels are 0..LN-1)
  assign i_boff   = i_dl ? i_doff : (jx16 ? {i_runoff[30:0], 1'b0} : i_runoff);
  assign i_rbytes = (jx16 && !i_dl) ? {24'b0, ir.iw_cnt, 1'b0} : {25'b0, ir.iw_cnt};
  assign i_wa16   = (i_dl ? j.d_w : j.x_w) + WA'(i_boff[31:4]);
  if (XB > 16) begin : g_iw
    assign i_sh    = {i_wa16[LW-1:0], i_boff[3:0]};
    assign i_waddr = {i_wa16[WA-1:LW], {LW{1'b0}}};
  end else begin : g_iw16
    assign i_sh    = i_boff[3:0];
    assign i_waddr = i_wa16;
  end
  assign nw_sum   = 32'(i_sh) + i_rbytes + 32'(XB - 1);
  assign i_nw     = 4'(nw_sum >> LXB);

  // A run split at 4 KiB: its second burst starts at the next page,
  // i_waddr + to4k = {i_waddr[WA-1:8] + 1, 8'd0}, from i_waddr registered (INT8_PLAN
  // §11.12).  i_waddr changes only with the run (i_c, i_runoff / i_doff: an issue with
  // b_last, or the row's setup), so it was the same in the first burst's cycle.
  logic [WA-1:0] i_wa_q, i_wa2;
  always_ff @(posedge clk) i_wa_q <= i_waddr;
  assign i_wa2 = {i_wa_q[WA-1:8] + (WA-8)'(1), 8'd0};

  always_ff @(posedge clk) begin
    if (rst) begin
      i_act    <= 1'b0;
      i_half   <= 1'b0;
      arvalid  <= 1'b0;
      outs     <= '0;
      i_second <= 1'b0;
      hw_v     <= 1'b0;
    end else begin
      if (arvalid && arready) arvalid <= 1'b0;
      if (xs_iss0) begin
        arvalid <= 1'b1;
        araddr  <= {{(60-WA){1'b0}}, xs_baddr, 4'b0};
        arlen   <= {4'b0, xs_blen};
      end
      if (rq_pop) begin
        i_act   <= 1'b1;
        ir      <= rq;
        i_mul   <= 3'd5;
        i_c     <= '0;
        h_chv[i_half]   <= rq.ch_valid;
        h_lo[i_half]    <= rq.lo;
        h_cnt[i_half]   <= rq.iw_cnt;
        h_words[i_half] <= '0;
      end
      if (i_act && i_mul != '0) begin
        i_mul <= i_mul - 3'd1;
        if (i_mul == 3'd1) begin
          i_runoff <= ir.x_cbase + i_prod + ir.iw_lo;
          i_doff   <= ir.d_cbase + i_prod + ir.iw_lo;
        end
      end
      if (issue) begin
        arvalid  <= 1'b1;
        araddr   <= {{(60-WA){1'b0}}, (i_second ? i_wa2 : i_waddr), 4'b0};
        arlen    <= {4'b0, b_len - 4'd1};
        i_second <= !b_last;
        if (b_last) begin
          // the run is out: next channel / row done
          if (!WIDE) h_words[i_half] <= h_words[i_half] + {4'b0, i_nw};
          if (i_dl || (i_c + 6'd1 == ir.ch_valid && !jblk)) begin
            i_act  <= 1'b0;
            i_half <= !i_half;
          end else if (i_c + 6'd1 == ir.ch_valid) begin
            i_c      <= 6'(LN);               // a blocked x: the row's δ run last
          end else begin
            i_c      <= i_c + 6'd1;
            i_runoff <= i_runoff + j.in_hw;
          end
        end
      end
      outs <= outs + ((issue || xs_iss0) ? OW'(1) : '0) - ((rvalid && rlast) ? OW'(1) : '0);
      // WIDE: the run's words counted a cycle after its issue (h_full waits for it)
      hw_v <= issue && b_last;
      if (WIDE && hw_v) h_words[hw_h] <= h_words[hw_h] + {4'b0, hw_nw};
    end
    hw_h  <= i_half;
    hw_nw <= i_nw;
    for (int c = 0; c <= LN; c++)
      if (issue && !i_second && i_c == 6'(c)) h_shift[i_half][c] <= i_sh;
  end

  // ih * in_w for the row base: i_prod is valid 5 cycles after the pop (the
  // x stream's setup takes its two products, xs_ma * xs_mb, below)
  logic [31:0] m_a, m_b, m_p1, m_p2;
  logic [31:0] xs_ma, xs_mb;
  always_ff @(posedge clk) begin
    m_a    <= jxs ? xs_ma : ir.ih;
    m_b    <= jxs ? xs_mb : j.in_w;
    m_p1   <= m_a * m_b;
    m_p2   <= m_p1;
    i_prod <= m_p2;
  end

  cv8_fifo #(.W($bits(run_t)), .D(32), .BRAM(1'b0)) u_run (
    .clk, .rst, .in_valid (issue && !i_second), .in_ready (run_in_ready),
    .in_data (run_in),
    .out_valid (run_valid), .out_ready (run_pop), .out_data (run_out), .count (run_n)
  );

  // ---- the x stream's issuer (j.xs) -------------------------------------------------
  // Per sweep: the tile's row is n = (ow_end - ow_start) * kw bytes, nw =
  // ceil(n / 16) words a channel; flat when it is the whole input row (the
  // sweep's rows are then one span of coh * nw words a channel), else a span a
  // row (in_w bytes apart).  A span is read in pieces of S <= XS_PIECE words: a
  // run per channel and the δ run, each one burst (two across 4 KiB), into ring
  // words [iw, iw + S) of every bank, once the ring has room; the piece's
  // completion targets (the beats owed on each port, as running counts) go to
  // the piece FIFO, the sweep's walk to the emit queue.
  // Setup (XI_SU): cycle 0 the multiplier takes ih0 * in_w, cycle 2 coh * nw (the
  // sweep's words a channel), read in cycles 4 and 6.
  typedef enum logic [1:0] {XI_IDLE, XI_SU, XI_PC, XI_BU} xist_t;
  typedef struct packed {
    logic [5:0]  c;                        // bank: the channel, LN for the δ run
    logic [4:0]  rs;                       // first ring word
    logic [4:0]  len;                      // words (1..16)
  } xrun_t;
  typedef struct packed {
    logic [15:0] e;                        // the ring words written once the piece is in
    logic [15:0] t0, t1;                   // the beats each port has written by then
  } xpc_t;
  typedef struct packed {
    logic [15:0] base;                     // the sweep's first ring word (running count)
    logic [12:0] coh, np;                  // its rows, pixel groups a row
    logic [4:0]  nw;                       // words a row
    logic [5:0]  chv;                      // channels
  } xem_t;

  xist_t         xi;
  sweep_t        xd;
  logic [2:0]    xi_su;
  logic [9:0]    xi_n;                     // bytes of the tile's row (<= XS_ROW)
  logic [4:0]    xi_nw;                    // its words (1..16)
  logic          xi_flat;
  logic [31:0]   xi_tx, xi_td, xi_ux, xi_ud;   // the sweep's byte offsets in x / the δ plane
  logic [17:0]   xi_wl;                    // words left in the span
  logic [12:0]   xi_rows;                  // spans left (flat: 1; else rows)
  logic [WA-1:0] xi_pa, xi_pd, xi_ba;      // word addresses: the piece's (channel 0, δ run), the burst's
  logic [WA-1:0] xi_ra, xi_rd;             // the span's (channel 0, δ run)
  logic [5:0]    xi_c;                     // the burst's channel; LN: the δ run
  logic [4:0]    xi_s;                     // the piece's words
  logic [4:0]    xi_rs;                    // its first ring word
  logic          xi_second;                // the burst's second half (4 KiB) is next
  logic [15:0]   xi_iw, xe_free;           // ring words allocated / done with (running counts)
  logic [15:0]   xi_o0, xi_o1;             // beats owed on gmem0 / gmem1 (running counts)
  logic [4:0]    xi_n0, xi_n1;             // channel runs a piece on gmem0 (even channels) / gmem1 (odd)
  logic [4:0]    xi_m0, xi_m1;             // the next piece's runs on each (its δ run included)
  logic          xi_dp;                    // the piece's δ run on gmem1 (it alternates: the ports' shares
                                           // even out)
  logic          xi_dpn;                   // the next piece's
  logic [OW-1:0] outs1;
  logic          xe_in_ready, xp_in_ready, xr0_in_ready, xr1_in_ready;

  assign xs_take = jxs && (xi == XI_IDLE) && xe_in_ready;

  // The next piece's words and the ring's free words are registers: the first
  // is set with the span's words left, the second a cycle late (conservative:
  // words only come free; an allocation in XI_PC is followed by XI_BU first);
  // so are the piece's runs on each port.  The piece's FIFO entry is written a
  // cycle after its allocation, from the registers it updates.
  //
  // A lane tile of more than TIC channels whose whole sweep one piece would
  // hold (at most XS_PIECE words a channel) is read in two pieces of
  // XS_PIECE / 2: the emitter needs a whole piece of 33 runs before its beats
  // go, so it starts on the first half while the second lands.  Other sweeps
  // keep XS_PIECE-beat bursts: smaller ones keep too few beats in flight for
  // the ports' outstanding counts at a long latency (measured: 2–5 % slower
  // GEMVs at the bench's random timing).
  logic [4:0]  xi_sp;                      // the span's next piece's words
  logic        xi_c4;                      // the sweep's pieces are XS_PIECE / 2 words
  logic [5:0]  xi_space;                   // ring words free
  logic        xi_room;
  function automatic logic [4:0] piece(input logic [17:0] wl, input logic c4);
    if (c4) return (wl >= 18'(XS_PIECE / 2)) ? 5'(XS_PIECE / 2) : wl[4:0];
    return (wl >= 18'(XS_PIECE)) ? 5'(XS_PIECE) : wl[4:0];
  endfunction
  logic        su_c4;
  assign su_c4 = (xd.ch_valid > 6'(TIC)) && (i_prod[31:0] <= 32'(XS_PIECE));
  always_ff @(posedge clk) xi_space <= 6'(16'(XS_RING) - (xi_iw - xe_free));
  assign xi_room  = (xi_space >= {1'b0, xi_sp}) && xp_in_ready;

  always_comb begin
    xs_ma = (xi_su == 3'd0) ? xd.ih0 : {19'b0, xd.coh};
    xs_mb = (xi_su == 3'd0) ? j.in_w : {27'b0, xi_nw};
  end

  // the burst: its port, first word, beats
  logic          xb_dl, xb_p1, xb_last, xb_go0, xb_go1;
  logic [WA-1:0] xb_a0;
  logic [8:0]    xb_to4k;
  logic [4:0]    xb_len;
  assign xb_dl   = xi_c[5];                // xi_c == LN (channels are 0..LN-1)
  assign xb_p1   = xb_dl ? xi_dp : xi_c[0];
  assign xb_a0   = xb_dl ? xi_pd : xi_ba;
  assign xb_to4k = (9'd256 - {1'b0, xb_a0[7:0]}) >> LW;   // words to the 4 KiB page's end
  always_comb begin
    if (!xi_second) begin
      xb_len  = (9'(xi_s) > xb_to4k) ? xb_to4k[4:0] : xi_s;
      xb_last = (9'(xi_s) <= xb_to4k);
    end else begin
      xb_len  = xi_s - xb_to4k[4:0];
      xb_last = 1'b1;
    end
    xs_baddr = xi_second ? xb_a0 + (WA'(xb_to4k) << LW) : xb_a0;
    xs_blen  = 4'(xb_len - 5'd1);
  end
  assign xb_go0  = (!arvalid || arready) && (outs != OW'(X_OUTS)) && (xi_second || xr0_in_ready);
  assign xb_go1  = (!arvalid1 || arready1) && (outs1 != OW'(X_OUTS)) && (xi_second || xr1_in_ready);
  assign xs_iss0 = (xi == XI_BU) && !xb_p1 && xb_go0;
  assign xs_iss1 = (xi == XI_BU) && xb_p1 && xb_go1;

  xrun_t xr_in;
  assign xr_in = '{c: xi_c, rs: xi_rs, len: xi_s};
  xpc_t  xp_in;
  xem_t  xe_in;
  logic  xp_push, xp_wr, xe_push;
  logic [8:0] xi_b0, xi_b1;                // the piece's beats on each port
  assign xi_b0   = 9'(xi_sp) * 9'(xi_m0);
  assign xi_b1   = 9'(xi_sp) * 9'(xi_m1);
  assign xp_push = (xi == XI_PC) && xi_room;
  assign xp_in   = '{e: xi_iw + {11'b0, xi_sp}, t0: xi_o0 + {7'b0, xi_b0}, t1: xi_o1 + {7'b0, xi_b1}};
  always_ff @(posedge clk) xp_wr <= !rst && xp_push;   // the entry: xi_iw, xi_o0, xi_o1 a cycle later
  assign xe_push = (xi == XI_SU) && (xi_su == 3'd6);
  assign xe_in   = '{base: xi_iw, coh: xd.coh, np: xd.n_grps, nw: xi_nw, chv: xd.ch_valid};

  always_ff @(posedge clk) begin
    if (rst) begin
      xi        <= XI_IDLE;
      xi_iw     <= '0;
      xi_o0     <= '0;
      xi_o1     <= '0;
      xi_second <= 1'b0;
      xi_dpn    <= 1'b0;
      arvalid1  <= 1'b0;
      outs1     <= '0;
    end else begin
      if (arvalid1 && arready1) arvalid1 <= 1'b0;
      if (xs_iss1) begin
        arvalid1 <= 1'b1;
        araddr1  <= {{(60-WA){1'b0}}, xs_baddr, 4'b0};
        arlen1   <= {4'b0, xs_blen};
      end
      outs1 <= outs1 + (xs_iss1 ? OW'(1) : '0) - ((rvalid1 && rlast1) ? OW'(1) : '0);
      case (xi)
        XI_IDLE: if (xq_valid && xs_take) begin
          xd    <= xq;
          xi_su <= '0;
          xi    <= XI_SU;
        end
        XI_SU: begin
          xi_su <= xi_su + 3'd1;
          case (xi_su)
            3'd0: begin
              xi_n  <= 10'({xd.ow_end - xd.ow_start, 2'b0} >> (2'd2 - jkwl));
              xi_tx <= xd.x_cbase + ({19'b0, xd.ow_start} << jkwl);
              xi_td <= xd.d_cbase + ({19'b0, xd.ow_start} << jkwl);
            end
            3'd1: begin
              xi_nw   <= 5'((xi_n + 10'(XB - 1)) >> LXB);
              xi_flat <= ({22'b0, xi_n} == j.in_w);
              xi_n0   <= 5'((xd.ch_valid + 6'd1) >> 1);
              xi_n1   <= 5'(xd.ch_valid >> 1);
            end
            3'd2: begin
              xi_m0   <= xi_n0 + {4'b0, jblk && !xi_dpn};
              xi_m1   <= xi_n1 + {4'b0, jblk && xi_dpn};
            end
            3'd4: begin
              xi_ux <= xi_tx + i_prod;
              xi_ud <= xi_td + i_prod;
            end
            3'd5: begin
              xi_pa    <= j.x_w + WA'(xi_ux[31:4]);
              xi_pd    <= j.d_w + WA'(xi_ud[31:4]);
              xi_ra    <= j.x_w + WA'(xi_ux[31:4]);
              xi_rd    <= j.d_w + WA'(xi_ud[31:4]);
            end
            3'd6: begin
              xi_wl    <= xi_flat ? i_prod[17:0] : {13'b0, xi_nw};
              xi_sp    <= piece(xi_flat ? i_prod[17:0] : {13'b0, xi_nw}, su_c4);
              xi_c4    <= su_c4;
              xi_rows  <= xi_flat ? 13'd1 : xd.coh;
              xi       <= XI_PC;
            end
            default: ;
          endcase
        end
        XI_PC: if (xi_room) begin
          xi_dp     <= xi_dpn;
          xi_dpn    <= !xi_dpn;
          xi_m0     <= xi_n0 + {4'b0, jblk && xi_dpn};
          xi_m1     <= xi_n1 + {4'b0, jblk && !xi_dpn};
          xi_s      <= xi_sp;
          xi_rs     <= xi_iw[4:0];
          xi_iw     <= xp_in.e;
          xi_o0     <= xp_in.t0;
          xi_o1     <= xp_in.t1;
          xi_c      <= '0;
          xi_ba     <= xi_pa;
          xi_second <= 1'b0;
          xi        <= XI_BU;
        end
        XI_BU: if (xs_iss0 || xs_iss1) begin
          xi_second <= !xb_last;
          if (xb_last) begin
            if (!xb_dl && xi_c + 6'd1 != xd.ch_valid) begin
              xi_c  <= xi_c + 6'd1;
              xi_ba <= xi_ba + WA'(jcs);
            end else if (!xb_dl && jblk) begin
              xi_c  <= 6'(LN);                // the δ run last
            end else begin
              // the piece is out: the span's next one, the next span (row), or
              // the sweep is done
              if (xi_wl != 18'(xi_s)) begin
                xi_wl    <= xi_wl - 18'(xi_s);
                xi_sp    <= piece(xi_wl - 18'(xi_s), xi_c4);
                xi_pa    <= xi_pa + (WA'(xi_s) << LW);
                xi_pd    <= xi_pd + (WA'(xi_s) << LW);
                xi       <= XI_PC;
              end else begin
                xi_wl    <= {13'b0, xi_nw};
                xi_sp    <= piece({13'b0, xi_nw}, xi_c4);
                xi_rows  <= xi_rows - 13'd1;
                xi_ra    <= xi_ra + WA'(jrs);
                xi_rd    <= xi_rd + WA'(jrs);
                xi_pa    <= xi_ra + WA'(jrs);
                xi_pd    <= xi_rd + WA'(jrs);
                xi       <= (xi_rows == 13'd1) ? XI_IDLE : XI_PC;
              end
            end
          end
        end
        default: xi <= XI_IDLE;
      endcase
    end
  end

  logic   xr0_v, xr1_v, xr0_pop, xr1_pop;
  xrun_t  xr0, xr1;
  logic [4:0] xr0_n, xr1_n;
  cv8_fifo #(.W($bits(xrun_t)), .D(16), .BRAM(1'b0)) u_xr0 (
    .clk, .rst, .in_valid (xs_iss0 && !xi_second), .in_ready (xr0_in_ready), .in_data (xr_in),
    .out_valid (xr0_v), .out_ready (xr0_pop), .out_data (xr0), .count (xr0_n)
  );
  cv8_fifo #(.W($bits(xrun_t)), .D(16), .BRAM(1'b0)) u_xr1 (
    .clk, .rst, .in_valid (xs_iss1 && !xi_second), .in_ready (xr1_in_ready), .in_data (xr_in),
    .out_valid (xr1_v), .out_ready (xr1_pop), .out_data (xr1), .count (xr1_n)
  );

  logic   xp_v, xp_pop, xp_wr_ready;
  xpc_t   xp_wd;
  assign xp_wd = '{e: xi_iw, t0: xi_o0, t1: xi_o1};
  // the entry a cycle after its allocation: the room it was allocated with is
  // still there (no other push between, pops only free entries); xp_in_ready
  // counts the entry being written
  assign xp_in_ready = xp_wr_ready && !xp_wr;
`ifdef VERILATOR
  // the FIFO checks hold from the first reset on: before it rst, a register, is
  // not up yet, and a random initial state (+verilator+rand+reset+2) breaks them
  logic sim_rst_seen = 1'b0;
  always_ff @(posedge clk) if (rst) sim_rst_seen <= 1'b1;
  always_ff @(posedge clk)
    if (sim_rst_seen && !rst && xp_wr && !xp_wr_ready) $fatal(1, "cv8_xload: the piece FIFO overflows");
`endif
  xpc_t   xp;
  logic [5:0] xp_n;
  cv8_fifo #(.W($bits(xpc_t)), .D(XS_RING), .BRAM(1'b0), .RREG(1'b1)) u_xp (
    .clk, .rst, .in_valid (xp_wr), .in_ready (xp_wr_ready), .in_data (xp_wd),
    .out_valid (xp_v), .out_ready (xp_pop), .out_data (xp), .count (xp_n)
  );

  logic   xe_v, xe_pop;
  xem_t   xe;
  logic [2:0] xe_n;
  cv8_fifo #(.W($bits(xem_t)), .D(4), .BRAM(1'b0)) u_xe (
    .clk, .rst, .in_valid (xe_push), .in_ready (xe_in_ready), .in_data (xe_in),
    .out_valid (xe_v), .out_ready (xe_pop), .out_data (xe), .count (xe_n)
  );

  // ---- data: R beats into the row buffer ------------------------------------------
  logic [3:0] d_q;
  assign rready  = 1'b1;
  assign run_pop = rvalid && run_valid && (d_q + 4'd1 == run_out.nw);

  logic [LN:0] rb_we;
  always_comb
    for (int c = 0; c <= LN; c++) rb_we[c] = rvalid && run_valid && (run_out.c == 6'(c));

  // the x stream's beats: gmem0's (even channels, its δ runs) and gmem1's (odd
  // channels; its δ runs through the FIFO below), each into ring word rs + beat
  // of its run's bank
  logic [4:0]   xd0, xd1;                  // beat within the run
  logic [LN:0] xw0, xw1;
  logic [4:0]   xa0, xa1;
  assign xr0_pop = jxs && rvalid && xr0_v && (xd0 + 5'd1 == xr0.len);
  assign xr1_pop = rvalid1 && xr1_v && (xd1 + 5'd1 == xr1.len);
  assign xa0     = xr0.rs + xd0;
  assign xa1     = xr1.rs + xd1;
  always_comb
    for (int c = 0; c <= LN; c++) begin
      xw0[c] = jxs && rvalid && xr0_v && (xr0.c == 6'(c));
      xw1[c] = rvalid1 && xr1_v && (xr1.c == 6'(c)) && (c < LN);   // its δ beats: the stage below
    end

  // gmem1's δ beats (the pieces whose δ run it reads) wait in a FIFO for the δ
  // bank's write port, which gmem0's δ beats take first: the low 3 bits of each
  // byte.  They wait only while gmem0 writes a δ beat — a run of at most
  // XS_PIECE at a time, gmem0's channel runs between its δ runs (they alternate
  // by piece) — so 16 entries suffice; the testbench stops on an overflow.
  localparam int DSW = 3 * XB;
  logic           x1d_push, x1d_v, x1d_pop, x1d_in_ready;
  logic [4:0]     x1d_a;
  logic [DSW-1:0] x1d_d, x1d_in;
  logic [4:0]     x1d_n;
  always_comb
    for (int b = 0; b < XB; b++) x1d_in[3 * b +: 3] = rdata1[8 * b +: 3];
  assign x1d_push = rvalid1 && xr1_v && (xr1.c == 6'(LN));
  assign x1d_pop  = x1d_v && !xw0[LN];
  cv8_fifo #(.W(5 + DSW), .D(16), .BRAM(1'b0)) u_x1d (
    .clk, .rst, .in_valid (x1d_push), .in_ready (x1d_in_ready), .in_data ({xa1, x1d_in}),
    .out_valid (x1d_v), .out_ready (x1d_pop), .out_data ({x1d_a, x1d_d}), .count (x1d_n)
  );
`ifdef VERILATOR
  always_ff @(posedge clk)
    if (sim_rst_seen && !rst && x1d_push && !x1d_in_ready) $fatal(1, "cv8_xload: the gmem1 δ FIFO overflows");
`endif
  logic [XBW-1:0] x1d_w;                   // its word: the δ bytes
  always_comb begin
    x1d_w = '0;
    for (int b = 0; b < XB; b++) x1d_w[8 * b +: 3] = x1d_d[3 * b +: 3];
  end
  always_ff @(posedge clk) begin
    if (rst) begin
      xd0 <= '0;
      xd1 <= '0;
    end else begin
      if (jxs && rvalid) xd0 <= xr0_pop ? 5'd0 : xd0 + 5'd1;
      if (rvalid1)       xd1 <= xr1_pop ? 5'd0 : xd1 + 5'd1;
    end
  end

  // The write reaches the row buffer through two register stages — first
  // one copy (the address of the even banks, the odd banks and the δ bank,
  // the data), then the address a copy per bank (it reaches every LUT of the
  // bank) and the data a copy per RBG banks (the odd banks' its own: the x
  // stream's gmem1; INT8_PLAN §11.12: the x stream's address is a FIFO read
  // and an add) — and is counted when it lands: the emitter reads a half
  // only once all its words are in, the x stream a piece once both ports'
  // counts reach its targets.
  localparam int RBG = 4;
  logic [LN:0]     rbw_we, rw0_we;
  (* keep = "true" *) logic [4:0]    rbw_addr [LN + 1];
  (* keep = "true" *) logic [XBW-1:0] rbw_data [LN / RBG + 1];
  (* keep = "true" *) logic [XBW-1:0] rbw_data1 [LN / RBG];
  logic             rbw_v, rbw_h, rbw_x0, rbw_x1, rbw_x1d;
  logic             rw0_v, rw0_h, rw0_x0, rw0_x1, rw0_x1d;
  logic [4:0]       rw0_ae, rw0_ao, rw0_ad;            // even banks, odd banks, the δ bank
  logic [XBW-1:0]   rw0_data, rw0_datad, rw0_data1;
  logic [XBW-1:0]   rd_odd;
  assign rd_odd = jxs ? rdata1 : rdata;
  always_ff @(posedge clk) begin
    rw0_we  <= rst ? '0 : (rb_we | xw0 | xw1 | {x1d_pop, {LN{1'b0}}});
    rw0_v   <= rvalid && run_valid && !rst;
    rw0_x0  <= jxs && rvalid && xr0_v && !rst;
    rw0_x1  <= rvalid1 && xr1_v && (xr1.c != 6'(LN)) && !rst;
    rw0_x1d <= x1d_pop && !rst;
    rw0_h   <= run_out.h;
    rw0_ae  <= !jxs ? {run_out.h, d_q} : xa0;
    rw0_ao  <= !jxs ? {run_out.h, d_q} : xa1;
    rw0_ad  <= !jxs ? {run_out.h, d_q} : !xw0[LN] ? x1d_a : xa0;
    rw0_data  <= rdata;
    rw0_datad <= (jxs && !xw0[LN]) ? x1d_w : rdata;   // the δ bank's
    rw0_data1 <= rd_odd;
  end
  always_ff @(posedge clk) begin
    rbw_we  <= rst ? '0 : rw0_we;
    rbw_v   <= rw0_v && !rst;
    rbw_x0  <= rw0_x0 && !rst;
    rbw_x1  <= rw0_x1 && !rst;
    rbw_x1d <= rw0_x1d && !rst;
    rbw_h   <= rw0_h;
    for (int g = 0; g < LN / RBG; g++) rbw_data[g] <= rw0_data;
    rbw_data[LN / RBG] <= rw0_datad;
    for (int g = 0; g < LN / RBG; g++)  rbw_data1[g] <= rw0_data1;
  end

  // the banks' write addresses: from the first stage's, or (WIDE: the banks lie
  // far apart) from copies of it, one per eight banks
  if (WIDE) begin : g_rwa
    (* keep = "true" *) logic [4:0] rw0_aek [4];
    (* keep = "true" *) logic [4:0] rw0_aok [4];
    always_ff @(posedge clk) begin
      for (int k = 0; k < 4; k++) begin
        rw0_aek[k] <= !jxs ? {run_out.h, d_q} : xa0;
        rw0_aok[k] <= !jxs ? {run_out.h, d_q} : xa1;
      end
      for (int c = 0; c <= LN; c++)
        rbw_addr[c] <= (c == LN) ? rw0_ad : (c % 2 == 1) ? rw0_aok[c / 8] : rw0_aek[c / 8];
    end
    logic unused_rwa;
    assign unused_rwa = ^rw0_ae ^ ^rw0_ao;
  end else begin : g_rwa1
    always_ff @(posedge clk)
      for (int c = 0; c <= LN; c++)
        rbw_addr[c] <= (c == LN) ? rw0_ad : (c % 2 == 1) ? rw0_ao : rw0_ae;
  end

  // the x stream's landed beats per port (running counts: a beat counts from
  // the cycle after its write) and the pieces whose words are all in
  logic [15:0] xl0, xl1, xav;              // xav: ring words readable
  logic        xp_rdy;
  always_ff @(posedge clk) begin
    if (rst) begin
      xl0 <= '0;
      xl1 <= '0;
      xav <= '0;
    end else begin
      if (rbw_x0) xl0 <= xl0 + 16'd1;
      xl1 <= xl1 + 16'(rbw_x1) + 16'(rbw_x1d);
      if (xp_pop) xav <= xp.e;
    end
  end
  assign xp_rdy = !(16'(xl0 - xp.t0) >= 16'h8000) && !(16'(xl1 - xp.t1) >= 16'h8000);
  assign xp_pop = xp_v && xp_rdy;

  logic        e_half, e_done;      // the emitter's (below): declared before this use (xsim)
  always_ff @(posedge clk) begin
    if (rst) begin
      d_q <= '0;
      h_got[0] <= '0;
      h_got[1] <= '0;
    end else begin
      if (rvalid && !jxs) d_q <= run_pop ? 4'd0 : d_q + 4'd1;
      if (rbw_v) h_got[rbw_h] <= h_got[rbw_h] + 8'd1;
      if (e_done) h_got[e_half] <= '0;
    end
  end

  // ---- emitter: one column of all channels per cycle ------------------------------
  // Two registered stages, which stall together: A takes the column's raw
  // values (LN int16 lanes, or LN bytes and the column's δ), B (the output
  // register) the 9-bit lanes.  The x stream's beat is NPIX columns: pixel x's
  // bytes in byte x of A's lanes.
  logic [6:0]  e_i;
  logic [XBW-1:0] rb_rd [LN + 1];          // the row buffer's word
  logic [BW-1:0]  rb_rs [LN + 1];          // its 16-byte part the column is in
  logic [LN-1:0][8*NPIX-1:0] e_raw;       // int16 lanes (bytes 0, 1) / int8 bytes (byte 0; the x stream: byte x pixel x's)
  logic [2:0]  e_dl;                       // the column's δ (0 unless blocked)
  logic [2:0]  e_dlx [1:NPIX-1];           // the x stream's pixel x's

  // The column's byte in each run, registered: computed every cycle for the
  // next cycle's column (e_i / e_half after this cycle's e_go: both
  // candidates, selected by e_go, below), so the row buffers' read starts
  // from a register.  A half's shifts are written when its runs are issued,
  // long before its last word arrives and its first column is emitted.
  logic       e_go;
  logic       e_half_n;
  assign e_half_n = (e_go && e_done) ? !e_half : e_half;

  // The x stream's walk (j.xs): per sweep its rows, pixel groups and taps t;
  // the beat's columns are NPIX p kw + t and that + x kw of the row, in ring word
  // x_f (x_rw: the row's first word).  The beat goes once its word is in
  // (x_f < xav); words before it are then done with (xe_free), and at the
  // sweep's last beat all of them.  x_*_n: the walk after this cycle, whose
  // word and bytes the banks' read registers take.
  logic        x_act, x_go, x_lt, x_lp, x_lr, x_end, x_ld;
  logic [12:0] x_coh, x_np, x_r, x_p;
  logic [4:0]  x_nw;
  logic [5:0]  x_chv;
  logic [1:0]  x_t;
  logic [8:0]  x_col, x_col_n;
  logic [15:0] x_rw, x_f, x_f_n;
  logic        adv;
  assign x_go  = x_act && (16'(x_f - xav) >= 16'h8000) && adv;
  assign x_lt  = ({2'b0, x_t} + 4'd1 == jkw);
  assign x_lp  = (x_p + 13'd1 == x_np);
  assign x_lr  = (x_r + 13'd1 == x_coh);
  assign x_end = x_go && x_lt && x_lp && x_lr;
  assign x_ld  = xe_v && (!x_act || x_end);              // the next sweep's walk
  assign xe_pop = x_ld;
  always_comb begin
    logic [4:0]   step;                    // a group's last column to the next's first, - 1
    logic [LXB:0] lo;
    step    = (NPIX == 2) ? {1'b0, jkw} : jkwg;
    lo      = {1'b0, x_col[LXB-1:0]} + (LXB+1)'(step) + (LXB+1)'(1);   // the next group's byte, its word's carry
    x_col_n = x_col;
    x_f_n   = x_f;
    if (x_ld) begin
      x_col_n = '0;
      x_f_n   = xe.base;
    end else if (x_go) begin
      if (!x_lt) begin
        x_col_n = x_col + 9'd1;                          // the same group: the same word
      end else if (!x_lp) begin
        x_col_n = x_col + {4'b0, step} + 9'd1;           // the next group: NPIX (p + 1) kw
        x_f_n   = x_f + {15'b0, lo[LXB]};
      end else begin
        x_col_n = '0;                                    // the next row
        x_f_n   = x_rw + {11'b0, x_nw};
      end
    end
  end
  always_ff @(posedge clk) begin
    if (rst) begin
      x_act   <= 1'b0;
      xe_free <= '0;
    end else begin
      if (x_go) xe_free <= x_end ? x_rw + {11'b0, x_nw} : x_f;
      if (x_ld) begin
        x_act <= 1'b1;
        x_coh <= xe.coh;
        x_np  <= xe.np;
        x_nw  <= xe.nw;
        x_chv <= xe.chv;
        x_r   <= '0;
        x_p   <= '0;
        x_t   <= '0;
        x_rw  <= xe.base;
      end else if (x_go) begin
        if (x_end) x_act <= 1'b0;
        if (!x_lt) begin
          x_t <= x_t + 2'd1;
        end else begin
          x_t <= '0;
          if (!x_lp) begin
            x_p <= x_p + 13'd1;
          end else begin
            x_p  <= '0;
            x_r  <= x_r + 13'd1;
            x_rw <= x_rw + {11'b0, x_nw};
          end
        end
      end
    end
    x_col <= x_col_n;
    x_f   <= x_f_n;
  end

  logic [5:0] chv_sel;                     // the lanes' valid channels
  assign chv_sel = jxs ? x_chv : h_chv[e_half];

  // the half's last column: e_done without e_go
  logic e_last;
  assign e_last = (e_i + 7'd1 == h_cnt[e_half]);

  localparam int EPW = LXB + 4;             // a column's position in its run's beats: beat, byte
  logic [6:0] e_i1;
  assign e_i1 = e_i + 7'd1;
  for (genvar c = 0; c <= LN; c++) begin : g_rb
    // the read address drives the bank's word (fanout XBW): replicated
    (* max_fanout = 32 *) logic [EPW-1:0] e_pos;   // the column's byte in the run's beats (x stream:
                                                    // {ring word, byte of its 16-byte part})
    (* max_fanout = 32 *) logic       e_ra4;   // the read address's top bit: the half (x stream: the ring's)
    logic [3:0] e_b [1:NPIX-1];            // the x stream's pixel x bytes (WIDE: replicated, below)
    logic [3:0] e_wa;                      // the bank's word: the run's beat (x stream: the ring word)
    // the next position without and with this cycle's e_go, computed beside it
    // (h_shift[e_half_n] + the next e_i, scaled for an int16 lane)
    logic [EPW-1:0] pos_stay, pos_go;
    if (c != LN) begin : g_pos
      assign pos_stay = EPW'(h_shift[e_half][c]) + (jx16 ? EPW'({e_i, 1'b0}) : EPW'(e_i));
      assign pos_go   = e_last ? EPW'(h_shift[!e_half][c])
                               : EPW'(h_shift[e_half][c]) + (jx16 ? EPW'({e_i1, 1'b0}) : EPW'(e_i1));
    end else begin : g_dpos
      assign pos_stay = EPW'(h_shift[e_half][c]) + EPW'(e_i);
      assign pos_go   = e_last ? EPW'(h_shift[!e_half][c]) : EPW'(h_shift[e_half][c]) + EPW'(e_i1);
    end
    always_ff @(posedge clk) begin
      if (jxs) begin
        e_pos <= EPW'({x_f_n[3:0], x_col_n[3:0]});
        e_ra4 <= x_f_n[4];
      end else begin
        e_pos <= e_go ? pos_go : pos_stay;
        e_ra4 <= e_half_n;
      end
    end
    if (WIDE) begin : g_eb
      (* max_fanout = 32 *) logic [3:0] e_bq [1:NPIX-1];
      always_ff @(posedge clk)
        for (int x = 1; x < NPIX; x++) e_bq[x] <= x_col_n[3:0] + ((x == 1) ? jkw : jkwx[x]);
      for (genvar x = 1; x < NPIX; x++) begin : g_x
        assign e_b[x] = e_bq[x];
      end
    end else begin : g_eb16
      always_ff @(posedge clk)
        for (int x = 1; x < NPIX; x++) e_b[x] <= x_col_n[3:0] + ((x == 1) ? jkw : jkwx[x]);
    end
    cv8_lutram #(.W(XBW), .D(32)) u_rb (
      .clk, .we (rbw_we[c]), .waddr (rbw_addr[c]),
      .wdata ((c < LN && c % 2 == 1) ? rbw_data1[c / RBG] : rbw_data[c / RBG]),
      .raddr ({e_ra4, e_wa}), .rdata (rb_rd[c])
    );
    // the column's 16-byte part of the word: the x stream's walk's, or the run
    // position's
    if (XB > 16) begin : g_prt
      // the bank's word and the part, registered (e_pos's bits in each mode)
      (* max_fanout = 32 *) logic [LW-1:0] e_prt;
      (* max_fanout = 32 *) logic [3:0]    e_war;
      always_ff @(posedge clk) begin
        e_prt <= jxs ? x_col_n[LXB-1:4] : (e_go ? pos_go[LXB-1:4] : pos_stay[LXB-1:4]);
        e_war <= jxs ? x_f_n[3:0] : (e_go ? pos_go[EPW-1:LXB] : pos_stay[EPW-1:LXB]);
      end
      assign e_wa     = e_war;
      assign rb_rs[c] = rb_rd[c][e_prt * BW +: BW];
      logic unused_pos;                    // e_pos's word bits: e_war's
      assign unused_pos = ^e_pos[EPW-1:4];
    end else begin : g_prt16
      assign e_wa     = e_pos[7:4];
      assign rb_rs[c] = rb_rd[c];
    end
    if (c < LN) begin : g_ch
      // the low byte: an int16 lane's (even byte) or the int8 column's; the high
      // byte: the int16 lane's (odd byte) or the x stream's pixel 1 column's;
      // bytes 2.. the x stream's pixel x columns'
      logic [3:0] lsel, hsel;
      logic [8*NPIX-1:0] raw;
      assign lsel = jx16 ? {e_pos[3:1], 1'b0} : e_pos[3:0];
      assign hsel = jx16 ? {e_pos[3:1], 1'b1} : e_b[1];
      assign raw[7:0]  = rb_rs[c][lsel * 8 +: 8];
      assign raw[15:8] = (jx16 || jxs) ? rb_rs[c][hsel * 8 +: 8] : 8'h00;
      for (genvar x = 2; x < NPIX; x++) begin : g_bx
        assign raw[8 * x +: 8] = rb_rs[c][e_b[x] * 8 +: 8];
      end
      assign e_raw[c] = (6'(c) >= chv_sel) ? '0 : raw;
    end else begin : g_d
      assign e_dl = jblk ? rb_rs[c][e_pos[3:0] * 8 +: 3] : 3'd0;
      for (genvar x = 1; x < NPIX; x++) begin : g_dx
        assign e_dlx[x] = jblk ? rb_rs[c][e_b[x] * 8 +: 3] : 3'd0;
      end
    end
  end

  // a half is ready to emit once all its words are in
  logic h_full, a_v, o_v, a_lo;
  logic [LN-1:0][8*NPIX-1:0] a_raw;
  logic [2:0]  a_dl;
  logic [2:0]  a_dlx [1:NPIX-1], o_dlx [1:NPIX-1];
  logic [COLW-1:0] o_d;
  logic [LN*XW-1:0] o_dx [1:NPIX-1];      // the x stream's pixel x lanes
  assign h_full = h_busy[e_half] && !(i_act && i_half == e_half) && !(WIDE && hw_v && hw_h == e_half) &&
                  (h_got[e_half] == h_words[e_half]);
  assign adv       = !o_v || (jxs ? bt_ready : col_ready);
  localparam int NAG = WIDE ? 8 : 1;        // lane groups of the emitter's stage enables
  localparam int LAG = LN / NAG;
  logic [NAG-1:0] adv_l;
  assign e_go      = h_full && adv;
  assign col_valid = o_v && !jxs;
  assign col_data  = o_d;
  assign e_done    = e_go && (e_i + 7'd1 == h_cnt[e_half]);
  // the beat: pixel x's lanes and its code 7 - δ (static x: 7)
  assign bt_valid  = o_v && jxs;
  always_comb begin
    bt_data[0 +: PXW] = {SCW'(3'd7 - o_d[LN * XW +: 3]), o_d[0 +: LN * XW]};
    for (int x = 1; x < NPIX; x++) bt_data[x * PXW +: PXW] = {SCW'(3'd7 - o_dlx[x]), o_dx[x]};
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      a_v <= 1'b0;
      o_v <= 1'b0;
    end else if (adv) begin
      a_v <= e_go || x_go;
      o_v <= a_v;
    end
    if (adv) begin
      a_dl  <= e_dl;
      for (int x = 1; x < NPIX; x++) a_dlx[x] <= e_dlx[x];
      a_lo  <= h_lo[e_half];
      o_d[LN * XW +: 3] <= a_dl;
      for (int x = 1; x < NPIX; x++) o_dlx[x] <= a_dlx[x];
    end
    for (int c = 0; c < LN; c++)
      if (adv_l[c / LAG]) begin
        a_raw[c] <= e_raw[c];
        if (!jx16 || a_lo) o_d[c * XW +: XW] <= {a_raw[c][7], a_raw[c][7:0]};
        else               o_d[c * XW +: XW] <= {a_raw[c][15], a_raw[c][15:8]} + XW'(a_raw[c][7]);
        for (int x = 1; x < NPIX; x++) o_dx[x][c * XW +: XW] <= {a_raw[c][8 * x + 7], a_raw[c][8 * x +: 8]};
      end
  end

  // the lanes' stage enables: adv, or (WIDE: thousands of flip-flops) each lane
  // group's from its own copy of o_v
  if (WIDE) begin : g_advl
    (* keep = "true" *) logic o_vk [NAG];
    always_ff @(posedge clk)
      for (int g = 0; g < NAG; g++) begin
        if (rst)           o_vk[g] <= 1'b0;
        else if (adv_l[g]) o_vk[g] <= a_v;
      end
    for (genvar g = 0; g < NAG; g++) begin : g_g
      assign adv_l[g] = !o_vk[g] || (jxs ? bt_ready : col_ready);
    end
  end else begin : g_advl1
    assign adv_l = adv;
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      e_half <= 1'b0;
      e_i    <= '0;
      h_busy <= '0;
    end else begin
      if (rq_pop) h_busy[i_half] <= 1'b1;
      if (e_go) begin
        if (e_done) begin
          e_i            <= '0;
          e_half         <= !e_half;
          h_busy[e_half] <= 1'b0;
        end else begin
          e_i <= e_i + 7'd1;
        end
      end
    end
  end

  assign idle = !g_act && !rq_valid && !i_act && !arvalid && (outs == '0) && (h_busy == '0) &&
                !a_v && !o_v &&
                // the x stream
                (xi == XI_IDLE) && !xe_v && !x_act && !xr0_v && !xr1_v && !xp_v && !arvalid1 && !x1d_v &&
                (outs1 == '0);

  logic unused;
  assign unused = ^rq_n ^ ^run_n ^ ^j ^ ^gd ^ ^ir ^ ^xr0_n ^ ^xr1_n ^ ^xp_n ^ ^xe_n ^ ^xd ^ ^x1d_n ^ x1d_in_ready;

endmodule
