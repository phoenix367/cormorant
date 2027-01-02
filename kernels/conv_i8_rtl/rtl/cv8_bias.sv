// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_bias — the parameter reader (gmem2): at job start the per-channel
// records, 8 bytes an output channel {int32 bias, uint8 shift, 0, 0, 0}
// (doc/plans/INT8_PLAN.md §10.3; two records a beat, ceil(out_ch / 2) beats in
// bursts of at most 256 that never cross 4 KiB, at most B_OUTS in flight),
// into two RAMs of one word per m-tile:
//   * the biases (TM x 32 bits), which the engine reads as its seeds;
//   * the shifts (TM x 6 bits), which the drain reads per m-tile.
// The records are always read (the kernel's has_bias register is ignored).
// With int16 weights paired (j.pr: at most 8 output channels, a tap's planes on
// a DSP's two fields, the low one in lane 2m) the bias of record m goes to lane
// 2m and lane 2m + 1 holds 0; the shifts stay in lane m.
// ---------------------------------------------------------------------------
module cv8_bias
  import cv8_pkg::*;
#(
  parameter bit WIDE = 1'b0                 // the card's configuration: its timing stages (§6 E4)
)
(
  input  logic          clk,
  input  logic          rst,                // unit reset: the job's start
  input  logic          start,              // load now (comes with rst)
  input  job_t          j,

  output logic          arvalid,
  input  logic          arready,
  output logic [63:0]   araddr,
  output logic [7:0]    arlen,
  input  logic          rvalid,
  output logic          rready,
  input  logic [BW-1:0] rdata,
  input  logic          rlast,

  output logic          ok,                 // loaded
  input  logic [6:0]    tile,
  output logic [TM*32-1:0] vec,             // the biases of the previous cycle's tile
  input  logic [6:0]    s_tile,
  output logic [TM*6-1:0]  s_vec,           // the shifts of the previous cycle's s_tile

  output logic          idle
);
  localparam int OW = $clog2(B_OUTS) + 1;
  logic [9:0]  nw, issued, got;            // nw: ceil(out_ch / 2), latched at the start
  logic [WA-1:0] waddr;
  logic        loading;
  logic        jpr;                        // the paired lanes (latched at the start)
  logic [OW-1:0] outs;

  if (B_BURST < 256 || MAXMT <= 64 || MAXMT > 96) begin : g_check
    $error("cv8_bias: the bursts (<= 256 beats, 4 KiB) or the RAM banks do not cover MAXOC");
  end
  localparam int BD1 = 1 << $clog2(MAXMT - 64);   // the second bank's depth (16)
  localparam int BA1 = $clog2(BD1);

  // the next burst: from waddr + issued, at most 256 beats, not across 4 KiB
  logic [WA-1:0] baddr;
  logic [9:0]    to4k, left, b_len;
  assign baddr = waddr + WA'(issued);
  assign to4k  = 10'd256 - {2'b0, baddr[7:0]};
  assign left  = nw - issued;
  assign b_len = (left > to4k) ? to4k : left;
  logic b_issue;
  assign b_issue = loading && (!arvalid || arready) && issued != nw && outs != OW'(B_OUTS);

  always_ff @(posedge clk) begin
    if (rst) begin
      // j changes when the next job is configured, while this unit may still
      // hold the last one's state: everything it needs is latched here
      loading <= start;
      jpr     <= j.w16 && j.pr;
      waddr   <= j.b_w;
      nw      <= 10'((j.out_ch + 32'd1) >> 1);
      arvalid <= 1'b0;
      got     <= '0;
      issued  <= '0;
      outs    <= '0;
    end else begin
      if (arvalid && arready) arvalid <= 1'b0;
      if (b_issue) begin
        arvalid <= 1'b1;
        araddr  <= {{(60-WA){1'b0}}, baddr, 4'b0};
        arlen   <= 8'(b_len - 10'd1);
        issued  <= issued + b_len;
      end
      outs <= outs + (b_issue ? OW'(1) : '0) - ((rvalid && rlast) ? OW'(1) : '0);
      if (rvalid) got <= got + 10'd1;
    end
  end

  assign rready = 1'b1;
  assign ok     = loading && got == nw;

  // Beat b holds channels 2b, 2b + 1: m-tile b / 8, lane pair b mod 8.  Eight
  // lane-pair RAMs of each kind: the biases in block RAM (64 x 128, the
  // m-tile the address; INT8_PLAN §10.7), the shifts in two banks of LUT RAM,
  // tiles 0..63 and 64..MAXMT-1 (BD1 deep; past MAXMT, where no sweep reads,
  // any value).  The write goes through a register stage (its address
  // replicated: it reaches every LUT of the RAM); the readers register their
  // addresses (the block RAMs in their address registers).  The engine reads
  // at the earliest two cycles after ok (a sweep starts the cycle after it,
  // its first read address is registered), the last word lands one cycle
  // after ok; the drain reads only after a chunk's sweeps.
  // Paired, beat b (b < 4) is lane pairs 2b (record 2b in its low lane) and
  // 2b + 1 (record 2b + 1 in its low lane), the high lanes 0.
  logic [7:0]      w_q;                    // the beat's lane pair, one-hot (the shifts)
  logic [7:0]      w_qb;                   // the bias lane pairs it writes
  logic            w_b1;                   // bank 1
  (* max_fanout = 64 *) logic [5:0] w_addr;
  (* keep = "true" *) logic [6:0] w_baddr [8];   // {w_b1, w_addr}, a copy per bias RAM (INT8_PLAN §11.12)
  logic [63:0]     w_bias, w_bias1;        // the even / odd lane pairs' words
  logic [11:0]     w_sh;
  always_ff @(posedge clk) begin
    for (int q = 0; q < 8; q++) begin
      w_q[q]  <= rvalid && !rst && (got[2:0] == 3'(q));
      w_qb[q] <= rvalid && !rst && (jpr ? (got[1:0] == 2'(q / 2)) : (got[2:0] == 3'(q)));
    end
    w_b1    <= got[9];
    w_addr  <= got[8:3];
    w_bias  <= jpr ? {32'd0, rdata[0 +: 32]}  : {rdata[64 +: 32], rdata[0 +: 32]};
    w_bias1 <= jpr ? {32'd0, rdata[64 +: 32]} : {rdata[64 +: 32], rdata[0 +: 32]};
    w_sh    <= {rdata[96 +: 6], rdata[32 +: 6]};
  end

  // the bias RAMs' write addresses: from got, or (WIDE: the RAMs lie far apart)
  // from a copy of the count per RAM, counted beside it
  if (WIDE) begin : g_gotc
    (* keep = "true" *) logic [9:0] got_c [8];
    always_ff @(posedge clk)
      for (int q = 0; q < 8; q++) begin
        if (rst)         got_c[q] <= '0;
        else if (rvalid) got_c[q] <= got_c[q] + 10'd1;
        w_baddr[q] <= got_c[q][9:3];
      end
  end else begin : g_got1
    always_ff @(posedge clk)
      for (int q = 0; q < 8; q++) w_baddr[q] <= got[9:3];
  end

  (* max_fanout = 64 *) logic [6:0] s_tile_q;
  always_ff @(posedge clk) s_tile_q <= s_tile;

  for (genvar q = 0; q < 8; q++) begin : g_q
    (* ram_style = "block" *) logic [63:0] bmem [128];
    logic [63:0] bq;
    logic [11:0] s0, s1;
    always_ff @(posedge clk) begin
      if (w_qb[q]) bmem[w_baddr[q]] <= (q % 2 == 1) ? w_bias1 : w_bias;
      bq <= bmem[tile];
    end
    cv8_lutram #(.W(12), .D(64)) u_s0 (
      .clk, .we (w_q[q] && !w_b1), .waddr (w_addr), .wdata (w_sh), .raddr (s_tile_q[5:0]), .rdata (s0));
    cv8_lutram #(.W(12), .D(BD1)) u_s1 (
      .clk, .we (w_q[q] && w_b1), .waddr (w_addr[BA1-1:0]), .wdata (w_sh), .raddr (s_tile_q[BA1-1:0]), .rdata (s1));
    assign vec[q * 64 +: 64]   = bq;
    assign s_vec[q * 12 +: 12] = s_tile_q[6] ? s1 : s0;
  end

  assign idle = !arvalid && (outs == '0) && (!loading || got == nw);

  logic unused;
  assign unused = ^j;

endmodule
