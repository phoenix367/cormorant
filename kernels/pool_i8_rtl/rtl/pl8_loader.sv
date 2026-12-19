// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// pl8_loader — the DDR reader (gmem0): every input row a chunk needs, as one
// (row, channel) run of words each, in the HLS row_loader's order (rows
// outer, channels inner) and word ranges.
//
//   chunks ─► run generator ─► run FIFO ─► bursts (<= RD_BURST, split at 4 KiB)
//                                            │ AR                 │ run descriptors
//                                            ▼                    ▼
//                                   R ─► word FIFO ───────────► emitter (line buffer)
//
// A burst's AR is only issued when the word FIFO can take all of its beats, so
// RREADY stays high; at most RD_OUTS bursts await their data.  A run's
// descriptor (slot, channel, lane shift, word count) is queued with its first
// burst; the emitter consumes the descriptors and the words in the same order.
//
// The int8 mode (doc/plans/INT8_PLAN.md §10.8): a run's DDR words are bytes,
// (off mod 16 + len + 15) / 16 of them from x + off / 16.  An expander between
// the word FIFO and the emitter makes each DDR word two words of 16-bit lanes
// (bytes 0..7, then 8..15; the value q, or u = q + 128 for an offset x),
// skipping the first half where the run starts at byte 8 or later and stopping
// at the run's line-buffer word count — so the emitter sees an int16 run of the
// same elements (its descriptor's shift and word count are the int16 ones).
// ---------------------------------------------------------------------------
module pl8_loader
  import pl8_pkg::*;
(
  input  logic          clk,
  input  logic          rst,
  input  job_t          j,

  input  logic          cq_valid,
  output logic          cq_ready,
  input  chunk_t        cq,

  output logic          arvalid,
  input  logic          arready,
  output logic [63:0]   araddr,
  output logic [7:0]    arlen,
  input  logic          rvalid,
  output logic          rready,
  input  logic [BW-1:0] rdata,
  input  logic          rlast,

  output logic          dq_valid,
  input  logic          dq_ready,
  output lbd_t          dq_data,
  output logic          wq_valid,
  input  logic          wq_ready,
  output logic [BW-1:0] wq_data,

  output logic          idle
);
  // Run generator -------------------------------------------------------------------
  // run_off = base_in + ih * in_w + c * in_hw, kept incrementally.
  logic        g_act;
  logic [31:0] g_ih, g_row_off, g_run_off;
  logic [2:0]  g_c, g_clast;
  logic [6:0]  g_len;

  typedef struct packed {
    logic [WA-1:0] waddr;
    logic [3:0]  nwd;                      // DDR words (the int16 mode: d.nw)
    logic        skip;                     // int8: the run starts in its first word's upper half
    lbd_t        d;
  } run_t;

  logic  rq_in_valid, rq_in_ready, rq_valid, rq_ready;
  run_t  rq_in, rq;
  logic [2:0] rq_count;

  logic [3:0]  g_nw, g_nwd;
  logic [9:0]  g_sum, g_sum8;
  assign g_sum  = 10'(g_run_off[2:0]) + 10'(g_len) + 10'd7;
  assign g_nw   = g_sum[6:3];
  assign g_sum8 = 10'(g_run_off[3:0]) + 10'(g_len) + 10'd15;
  assign g_nwd  = j.i8 ? g_sum8[7:4] : g_nw;

  assign rq_in_valid = g_act;
  assign rq_in.waddr = j.x_w[WA-1:0] + (j.i8 ? WA'(g_run_off[31:4]) : WA'(g_run_off[31:3]));
  assign rq_in.nwd   = g_nwd;
  assign rq_in.skip  = j.i8 && g_run_off[3];
  assign rq_in.d     = '{slot: g_ih[3:0], ch: g_c, shift: g_run_off[2:0], nw: g_nw,
                         row_last: (g_c == g_clast)};
  assign cq_ready    = !g_act;

  always_ff @(posedge clk) begin
    if (rst) begin
      g_act <= 1'b0;
    end else if (cq_valid && cq_ready) begin
      g_act     <= (j.rows != '0);
      g_ih      <= '0;
      g_c       <= '0;
      g_clast   <= 3'(cq.c_valid - 4'd1);
      g_len     <= cq.run_len;
      g_row_off <= cq.base_in;
      g_run_off <= cq.base_in;
    end else if (rq_in_valid && rq_in_ready) begin
      if (g_c == g_clast) begin
        g_c       <= '0;
        g_ih      <= g_ih + 32'd1;
        g_row_off <= g_row_off + j.in_w;
        g_run_off <= g_row_off + j.in_w;
        if (g_ih + 32'd1 == j.rows) g_act <= 1'b0;
      end else begin
        g_c       <= g_c + 3'd1;
        g_run_off <= g_run_off + j.in_hw;
      end
    end
  end

  pl8_fifo #(.W($bits(run_t)), .D(4), .BRAM(1'b0)) u_rq (
    .clk, .rst,
    .in_valid (rq_in_valid), .in_ready (rq_in_ready), .in_data (rq_in),
    .out_valid(rq_valid),    .out_ready(rq_ready),    .out_data(rq),
    .count    (rq_count)
  );

  // a run (<= LBC columns) is at most LBW + 1 words: one burst unless it crosses 4 KiB
  if (RD_BURST < LBW + 1) begin : g_burst_check
    $error("pl8_loader: RD_BURST must hold a run of LBW + 1 words");
  end

  // Bursts and AR ---------------------------------------------------------------------
  // A run of nw words from waddr: one burst, or two where it crosses 4 KiB.
  // The run FIFO's head is registered with its bursts worked out, so the
  // issue decision reads registers only.
  localparam int SW = $clog2(RD_FIFO_D) + 1;
  localparam int OW = $clog2(RD_OUTS) + 1;

  logic [SW-1:0] space;            // word-FIFO entries not reserved by a burst
  logic [OW-1:0] outs;             // bursts issued, last beat not yet received
  logic          second;           // the run's second burst is next
  logic          h_v, h_split, h_take, h_skip;
  logic [WA-1:0] h_waddr, h_waddr2;
  logic [3:0]    h_len1, h_len2;
  lbd_t          h_d;
  logic [WA-1:0] b_waddr;
  logic [3:0]    b_len;
  logic          b_lastb;          // the run's last burst
  logic          dq_in_ready, xq_in_ready, issue, wf_pop;

  assign rq_ready = !h_v || h_take;

  always_ff @(posedge clk) begin
    if (rst) begin
      h_v <= 1'b0;
    end else if (rq_ready) begin
      h_v <= rq_valid;
    end
    if (rq_ready && rq_valid) begin
      logic [8:0] to_4k;
      to_4k    = 9'd256 - {1'b0, rq.waddr[7:0]};
      h_waddr  <= rq.waddr;
      h_waddr2 <= {rq.waddr[WA-1:8] + (WA-8)'(1), 8'd0};   // = waddr + to_4k
      h_split  <= (9'(rq.nwd) > to_4k);
      h_len1   <= (9'(rq.nwd) > to_4k) ? to_4k[3:0] : rq.nwd;
      h_len2   <= rq.nwd - to_4k[3:0];
      h_d      <= rq.d;
      h_skip   <= rq.skip;
    end
  end

  assign b_waddr = second ? h_waddr2 : h_waddr;
  assign b_len   = second ? h_len2 : h_len1;
  assign b_lastb = second || !h_split;
  // The AXI side is registered both ways: AR leaves through a register slice
  // (ARREADY only enables it) and R is registered before the word FIFO.
  logic          ar_in_ready, rv_q, rl_q;
  logic [BW-1:0] rd_q;
  // sp_ok = (space >= 15), registered beside space: room for the longest burst (b_len <= 15),
  // so the issue reads no compare of b_len (INT8_PLAN §11.12).  It waits only where space
  // < 15 <= b_len would not: the word FIFO (RD_FIFO_D) almost full, its reader behind.
  logic          sp_ok;
  logic [SW-1:0] space_n;
  assign issue   = h_v && ar_in_ready && sp_ok &&
                   (outs != OW'(RD_OUTS)) && (second || (dq_in_ready && xq_in_ready));
  assign h_take  = issue && b_lastb;

  always_ff @(posedge clk) begin
    if (rst) begin
      second  <= 1'b0;
      space   <= SW'(RD_FIFO_D);
      sp_ok   <= 1'b1;
      outs    <= '0;
      rv_q    <= 1'b0;
    end else begin
      if (issue) second <= !b_lastb;
      space <= space_n;
      sp_ok <= (space_n >= SW'(15));
      outs  <= outs + (issue ? OW'(1) : '0) - ((rv_q && rl_q) ? OW'(1) : '0);
      rv_q  <= rvalid;
    end
    rl_q <= rlast;
    rd_q <= rdata;
  end

  assign space_n = space - (issue ? SW'(b_len) : '0) + (wf_pop ? SW'(1) : '0);

  pl8_rs #(.W(72)) u_ar (
    .clk, .rst,
    .in_valid  (issue),   .in_ready  (ar_in_ready), .in_data ({60'(b_waddr), 4'b0, 8'(4'(b_len - 4'd1))}),
    .out_valid (arvalid), .out_ready (arready),     .out_data ({araddr, arlen})
  );

  // Run descriptors and words to the emitter ---------------------------------------------
  logic [6:0] dq_count;
  pl8_fifo #(.W($bits(lbd_t)), .D(64), .BRAM(1'b0)) u_dq (
    .clk, .rst,
    .in_valid (issue && !second), .in_ready (dq_in_ready), .in_data (h_d),
    .out_valid(dq_valid),         .out_ready(dq_ready),    .out_data(dq_data),
    .count    (dq_count)
  );

  assign rready = 1'b1;
  logic          wf_in_ready, wf_valid, wf_ready;
  logic [BW-1:0] wf_data;
  logic [SW-1:0] wf_count;
  pl8_fifo #(.W(BW), .D(RD_FIFO_D), .BRAM(1'b1)) u_wf (
    .clk, .rst,
    .in_valid (rv_q),     .in_ready (wf_in_ready), .in_data (rd_q),
    .out_valid(wf_valid), .out_ready(wf_ready),    .out_data(wf_data),
    .count    (wf_count)
  );
  assign wf_pop = wf_valid && wf_ready;

  // The int8 expander: the head of xq is the run whose words are being expanded
  // (pushed with its descriptor, popped with its last half); x_n counts the
  // halves it has given, x_h is the half of the DDR word at the FIFO's head.
  typedef struct packed {
    logic       skip;
    logic [3:0] nw;                         // the run's line-buffer words
  } xr_t;
  logic       xq_valid, xq_ready;           // (xq_in_ready: declared with the issue)
  xr_t        xq;
  logic [6:0] xq_count;
  logic [3:0] x_n;
  logic       x_h, x_last, x_fire;
  pl8_fifo #(.W($bits(xr_t)), .D(64), .BRAM(1'b0)) u_xq (
    .clk, .rst,
    .in_valid (issue && !second && j.i8), .in_ready (xq_in_ready), .in_data ({h_skip, h_d.nw}),
    .out_valid(xq_valid), .out_ready(xq_ready), .out_data(xq),
    .count    (xq_count)
  );
  assign x_h    = xq.skip ^ x_n[0];
  assign x_last = (x_n + 4'd1 == xq.nw);
  assign x_fire = j.i8 && wq_valid && wq_ready;
  assign xq_ready = x_fire && x_last;
  always_ff @(posedge clk) begin
    if (rst)         x_n <= '0;
    else if (x_fire) x_n <= x_last ? 4'd0 : x_n + 4'd1;
  end

  always_comb begin
    logic [63:0] b;
    b = x_h ? wf_data[127:64] : wf_data[63:0];
    if (!j.i8) begin
      wq_valid = wf_valid;
      wq_data  = wf_data;
      wf_ready = wq_ready;
    end else begin
      wq_valid = wf_valid && xq_valid;
      for (int l = 0; l < E; l++)
        wq_data[l * EW +: EW] = j.xoff ? {8'h00, ~b[8 * l + 7], b[8 * l +: 7]}
                                       : {{8{b[8 * l + 7]}}, b[8 * l +: 8]};
      wf_ready = x_fire && (x_h || x_last);
    end
  end

  assign idle = !g_act && !rq_valid && !h_v && !arvalid && ar_in_ready && (outs == '0) &&
                (space == SW'(RD_FIFO_D)) && !dq_valid && !xq_valid;

  // The word FIFO never fills (every burst reserved its space).
  logic unused;
  assign unused = wf_in_ready ^ ^wf_count ^ ^dq_count ^ ^rq_count ^ ^xq_count;

endmodule
