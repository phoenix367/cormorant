// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
// ---------------------------------------------------------------------------
// cv8_rdn — one read port XB bytes wide shared by NR readers of 16-byte words
// (the weight loaders) and one reader of XB-byte beats (the x stream's odd
// channels) (doc/plans/CONV8_WIDE_PLAN.md §5 E2).
//
// One AR register: the word readers round robin, then the beat reader, at most
// OUTS bursts in flight.  A word burst goes out as the beats that cover it
// (its address rounded down to XB, the first beat's words before the address
// and the last beat's past the end dropped).  One ID, so
// the beats come back in AR order; a FIFO of the bursts' records (owner, beat
// or word burst, first and last word) routes them.  A word reader's beats go
// into its own FIFO of BD beats, from which its words leave one a cycle, so
// the port moves on to the next reader's burst while they drain: NR readers
// take a beat a cycle together.  RREADY falls while the head beat's reader's
// FIFO is full.  A beat burst's beats leave through one register (the reader
// takes every beat).  The readers keep RREADY high.  Each reader's requests
// enter through a two-entry FIFO with registered ready and valid, so no
// reader's ready depends on another's request (doc/plans/CONV8_WIDE_PLAN.md
// §6 E4).
// ---------------------------------------------------------------------------
module cv8_rdn
  import cv8_pkg::*;
#(
  parameter int XB   = 64,                 // bytes a beat (> 16, a power of two)
  parameter int NR   = 4,                  // word readers (>= 2)
  parameter int OUTS = 16,                 // bursts in flight on the port at most
  parameter int BD   = 32                  // beats buffered per word reader (a power of two)
)
(
  input  logic                clk,
  input  logic                rst,
  input  logic [NR-1:0]       s_arvalid,   // the word readers
  output logic [NR-1:0]       s_arready,
  input  logic [NR-1:0][63:0] s_araddr,
  input  logic [NR-1:0][7:0]  s_arlen,
  input  logic                x_arvalid,   // the beat reader
  output logic                x_arready,
  input  logic [63:0]         x_araddr,
  input  logic [7:0]          x_arlen,
  output logic                m_arvalid,
  input  logic                m_arready,
  output logic [63:0]         m_araddr,
  output logic [7:0]          m_arlen,
  input  logic                m_rvalid,
  output logic                m_rready,
  input  logic [8*XB-1:0]     m_rdata,
  input  logic                m_rlast,
  output logic [NR-1:0]       o_rvalid,    // word reader r's words
  output logic [NR-1:0][BW-1:0] o_rdata,
  output logic [NR-1:0]       o_rlast,     // its burst's last word
  output logic                x_rvalid,    // the beat reader's beats
  output logic [8*XB-1:0]     x_rdata,
  output logic                x_rlast
);
  localparam int W   = XB / 16;            // words a beat
  localparam int LW  = $clog2(W);
  localparam int LXB = $clog2(XB);
  localparam int LNR = $clog2(NR);
  localparam int ON  = $clog2(OUTS) + 1;
  if (XB <= 16 || (1 << LXB) != XB || NR < 2 || (1 << LNR) != NR) begin : g_cfg_check
    $error("cv8_rdn: XB = %0d, NR = %0d: XB a power of two above 16, NR one from 2", XB, NR);
  end

  // ---- AR --------------------------------------------------------------------------------
  // the requests, through their FIFOs
  logic [NR-1:0]       q_v, q_pop;
  logic [NR-1:0][71:0] q_d;                // {address, length}
  logic                xq_v, xq_pop;
  logic [71:0]         xq_d;
  for (genvar r = 0; r < NR; r++) begin : g_q
    logic [1:0] q_n;
    cv8_fifo #(.W(72), .D(2), .BRAM(1'b0), .RREG(1'b1)) u_q (
      .clk, .rst, .in_valid (s_arvalid[r]), .in_ready (s_arready[r]), .in_data ({s_araddr[r], s_arlen[r]}),
      .out_valid (q_v[r]), .out_ready (q_pop[r]), .out_data (q_d[r]), .count (q_n)
    );
    logic unused_q;
    assign unused_q = ^q_n;
  end
  logic [1:0] xq_n;
  cv8_fifo #(.W(72), .D(2), .BRAM(1'b0), .RREG(1'b1)) u_xq (
    .clk, .rst, .in_valid (x_arvalid), .in_ready (x_arready), .in_data ({x_araddr, x_arlen}),
    .out_valid (xq_v), .out_ready (xq_pop), .out_data (xq_d), .count (xq_n)
  );

  typedef struct packed {
    logic           wide;                  // a beat burst
    logic [LNR-1:0] own;                   // a word burst's reader
    logic [LW-1:0]  skip;                  // its first beat's first word
    logic [LW-1:0]  last;                  // its last beat's last word
  } brec_t;
  logic           a_v, a_acc, room, g_any, g_w, g_x;
  logic [LNR-1:0] rr, g_ix;
  logic [ON-1:0]  a_n;                     // bursts granted and not yet complete
  logic [LW-1:0]  g_skip;
  brec_t          b_in, b_hd;
  logic           b_v, b_in_ready, r_fire, r_end;
  logic [ON-1:0]  b_n;
  assign a_acc = !a_v || m_arready;
  assign room  = (a_n < ON'(OUTS));
  // the first requesting word reader from rr on
  always_comb begin
    g_any = 1'b0;
    g_ix  = rr;
    for (int i = NR - 1; i >= 0; i--)
      if (q_v[LNR'(32'(rr) + i)]) begin
        g_any = 1'b1;
        g_ix  = LNR'(32'(rr) + i);
      end
  end
  assign g_w    = a_acc && room && g_any;
  assign g_x    = a_acc && room && !g_any && xq_v;
  assign g_skip = q_d[g_ix][8 + LXB - 1:8 + 4];
  always_comb
    for (int r = 0; r < NR; r++) q_pop[r] = g_w && (g_ix == LNR'(r));
  assign xq_pop = g_x;
  assign b_in = '{wide: g_x, own: g_ix, skip: g_skip, last: LW'(g_skip + LW'(q_d[g_ix][7:0]))};
  assign r_fire = m_rvalid && m_rready;
  assign r_end  = r_fire && m_rlast;
  always_ff @(posedge clk) begin
    if (rst) begin
      a_v <= 1'b0;
      a_n <= '0;
      rr  <= '0;
    end else begin
      if (a_v && m_arready) a_v <= 1'b0;
      if (g_w || g_x) a_v <= 1'b1;
      if (g_w) rr <= g_ix + LNR'(1);
      a_n <= a_n + ON'(g_w || g_x) - ON'(r_end);
    end
    if (g_w || g_x) begin
      m_araddr <= g_x ? xq_d[71:8] : {q_d[g_ix][71:8 + LXB], {LXB{1'b0}}};
      m_arlen  <= g_x ? xq_d[7:0] : 8'((9'(g_skip) + 9'(q_d[g_ix][7:0])) >> LW);
    end
  end
  assign m_arvalid = a_v;
  // the records: OUTS deep, as many as the bursts in flight
  cv8_fifo #(.W($bits(brec_t)), .D(OUTS), .BRAM(1'b0)) u_b (
    .clk, .rst, .in_valid (g_w || g_x), .in_ready (b_in_ready), .in_data (b_in),
    .out_valid (b_v), .out_ready (r_end), .out_data (b_hd), .count (b_n)
  );

  // ---- R ---------------------------------------------------------------------------------
  // a word burst's beat: its words i0 .. ie and whether it is the burst's last
  typedef struct packed {
    logic [8*XB-1:0] d;
    logic [LW-1:0]   i0, ie;
    logic            last;
  } beat_t;
  logic          b_first;                  // the next beat is its burst's first
  beat_t         bt;
  logic [NR-1:0] f_in_ready;
  assign bt = '{d: m_rdata, i0: b_first ? b_hd.skip : '0, ie: m_rlast ? b_hd.last : LW'(W - 1),
                last: m_rlast};
  assign m_rready = b_hd.wide || f_in_ready[b_hd.own];
  always_ff @(posedge clk) begin
    if (rst) b_first <= 1'b1;
    else if (r_fire) b_first <= m_rlast;
    x_rvalid <= r_fire && b_hd.wide && !rst;
    x_rdata  <= m_rdata;
    x_rlast  <= m_rlast;
  end

  for (genvar r = 0; r < NR; r++) begin : g_r
    logic  f_v, f_pop;
    beat_t f_hd;
    logic [$clog2(BD):0] f_n;
    cv8_fifo #(.W($bits(beat_t)), .D(BD), .BRAM(1'b0)) u_f (
      .clk, .rst, .in_valid (r_fire && !b_hd.wide && b_hd.own == LNR'(r)), .in_ready (f_in_ready[r]),
      .in_data (bt), .out_valid (f_v), .out_ready (f_pop), .out_data (f_hd), .count (f_n)
    );
    // the beat held, its words h_i .. h_e one a cycle
    logic            h_v, h_last, h_done;
    logic [8*XB-1:0] h_d;
    logic [LW-1:0]   h_i, h_e;
    assign h_done = h_v && (h_i == h_e);
    assign f_pop  = f_v && (!h_v || h_done);
    always_ff @(posedge clk) begin
      if (rst) h_v <= 1'b0;
      else if (f_pop) begin
        h_v    <= 1'b1;
        h_i    <= f_hd.i0;
        h_e    <= f_hd.ie;
        h_last <= f_hd.last;
      end else if (h_done) h_v <= 1'b0;
      else if (h_v) h_i <= h_i + LW'(1);
      if (f_pop) h_d <= f_hd.d;
    end
    assign o_rvalid[r] = h_v;
    assign o_rdata[r]  = h_d[h_i * BW +: BW];
    assign o_rlast[r]  = h_v && h_last && (h_i == h_e);
    logic unused_r;
    assign unused_r = ^f_n;
  end

`ifdef VERILATOR
  logic sim_rst_seen = 1'b0;
  always_ff @(posedge clk) if (rst) sim_rst_seen <= 1'b1;
  always_ff @(posedge clk)
    if (sim_rst_seen && !rst && m_rvalid && !b_v) $fatal(1, "cv8_rdn: a beat without a burst");
`endif
  logic unused;
  assign unused = b_in_ready ^ ^b_n ^ ^xq_n;
endmodule
