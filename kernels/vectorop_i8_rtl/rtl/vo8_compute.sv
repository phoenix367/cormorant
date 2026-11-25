// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// vo8_compute — the element-wise op on the a / b word streams, 8 lanes per
// cycle (a 6-stage pipeline: input registers, then add / sub / DSP multiply,
// product register, op select + saturation, ReLU / ReLU6 activation), then
// vo8_act (LeakyReLU / SiLU / GELU / GELU tanh, 7 cycles).  OP_DIV is not in
// VectorOPKernel8 (no 8-bit library divides; INT8_PLAN §10.5): op 3 reads b
// and passes a.  Unary ops
// (op >= 4, the activation ops 6..9 among them: the pass op plus their
// activation) take no b words.  Results go to a small FIFO; a word enters a
// pipeline only when the FIFO has room for it and for every word already in
// flight.
//
// The int8 mode (i8; INT8_PLAN §10.4, int8_spec.vop8): 8 lanes, a word's two
// halves in two cycles (the input registers hold it), through a 10-stage
// pipeline beside the Q8.8 one —
//   S2 the loaded integers A, B (signed, or u = q + 128: fmt b1 / b2)
//   S3 A << sa, B << sb; the DSP product A * B (M register)
//   S4 the sum / difference; the product (P register)
//   S5 v: ADD, SUB, MUL or A << sa (any other op: unary, no b words)
//   S6 v against the clamp's bounds (saturated to v's 25 bits)   S7 the clamp
//   S8 + 2^(so-1) - 1 + v[so] (so > 0)   S9 >>> min(so, 25)
//   S10 saturation to int8 or to [0, 255] stored as u - 128 (fmt b3) into the
//       word's half; the bytes of a run's last word past its `size` zeroed
//       (every nw-th word); the word goes out with its second half
//
// The table activation mode (tq: fmt b0 + b4; int8_spec.act8_search; vo8_tab):
// the a words are int16 (8 lanes, one word a cycle: nw = ceil(size / 8)),
// each lane an int8 byte by the job's tables, two a words to an output word
// (a run's last word alone when nw is odd).  The table (128 words) comes on
// b's port first; the a words wait for it.  op, act, alpha, shift, the clamp
// and the offset bits are ignored.
// ---------------------------------------------------------------------------
module vo8_compute
  import vo8_pkg::*;
(
  input  logic          clk,
  input  logic          rst,
  input  logic [31:0]   op,                 // job constants
  input  logic [31:0]   act,
  input  logic [31:0]   alpha,
  input  logic          i8,                 // the int8 mode, and its job constants
  input  logic [31:0]   fmt,
  input  logic [31:0]   shift,
  input  logic [31:0]   clip_lo,
  input  logic [31:0]   clip_hi,
  input  logic [31:0]   split,              // the table mode (fmt b4)
  input  logic [31:0]   nw,                 // words per run (of a)
  input  logic [4:0]    tb8,                // bytes of a run's last word (1..16)

  input  logic          a_valid,
  output logic          a_ready,
  input  logic [BW-1:0] a_data,
  input  logic          b_valid,
  output logic          b_ready,
  input  logic [BW-1:0] b_data,

  output logic          c_valid,
  input  logic          c_ready,
  output logic [BW-1:0] c_data,

  output logic          idle
);
  localparam int FW = $clog2(CF_D);

  // Decoded job constants (op / act do not change during a job).  The job's
  // activation (VectorOP.h job_act): an activation op's own (op - 3), else the
  // act register's (codes past ACT_GELU_TANH: none); ReLU / ReLU6 are applied
  // in the ALU's stage 5, the others by vo8_act.
  logic       binary;
  logic [2:0] sel;                          // 0 add 1 sub 2 mul 3 relu 4 relu6 5 pass
  logic       actop;
  logic [2:0] op3, act3, jact;
  logic [1:0] actc;
  logic [2:0] fnc;                          // vo8_act: 0 none, 3..6
  always_ff @(posedge clk) begin
    binary <= i8 ? (op < OP_DIV) && !fmt[4] : (op < OP_RELU);
    sel    <= (op == OP_ADD) ? 3'd0 : (op == OP_SUB) ? 3'd1 : (op == OP_MUL) ? 3'd2 :
              (op == OP_RELU) ? 3'd3 : (op == OP_RELU6) ? 3'd4 : 3'd5;
    actop  <= (op >= OP_LEAKY_RELU) && (op <= OP_GELU_TANH);
    op3    <= op[2:0];
    act3   <= (act <= ACT_GELU_TANH) ? act[2:0] : 3'd0;
    actc   <= (jact == 3'(ACT_RELU)) ? 2'd1 : (jact == 3'(ACT_RELU6)) ? 2'd2 : 2'd0;
    fnc    <= (jact >= 3'(ACT_LEAKY_RELU)) ? jact : 3'd0;
  end
  assign jact = actop ? op3 - 3'(OP_LEAKY_RELU - ACT_LEAKY_RELU) : act3;   // 6..9 -> 3..6 (mod 8)

  // Output FIFO and credits ----------------------------------------------------------
  logic          cf_in_valid, cf_in_ready;
  logic [BW-1:0] cf_in_data;
  logic [FW:0]   cf_count;
  vo8_fifo #(.W(BW), .D(CF_D), .BRAM(1'b0)) u_cf (
    .clk, .rst,
    .in_valid (cf_in_valid), .in_ready (cf_in_ready), .in_data (cf_in_data),
    .out_valid(c_valid),     .out_ready(c_ready),     .out_data(c_data),
    .count    (cf_count)
  );

  logic [5:0] v;                            // valid bits of ALU stages 1..5 (v[0] unused)
  logic [FW:0] inflight;                    // words taken (ALU or DIV), not yet in the FIFO
  logic       take;
  logic room;
  assign room = (7'(cf_count) + 7'(inflight)) < 7'(CF_D);

  // ALU pipeline -----------------------------------------------------------------------
  logic alu_take;
  // int8 mode: a word's second half (h1) holds the input registers and takes nothing
  // table mode: one a word a cycle once the table is loaded; an output word's
  // first a word (w_in_run even) reserves its FIFO entry
  logic h1;
  logic i8q, tq, t_loaded;                  // the int8 mode, the table mode (job constants)
  logic [31:0] w_in_run;                    // int8 / table modes: words taken in the run
  logic        w_last;
  assign alu_take = a_valid && (b_valid || !binary) && (room || (tq && w_in_run[0])) && !h1 &&
                    (t_loaded || !tq);

  logic [BW-1:0] a1, b1;
  logic [15:0]   sum2 [E], dif2 [E], a2 [E], a3 [E], sum3 [E], dif3 [E], r4 [E], o5 [E];
  logic signed [31:0] p2 [E], p3 [E];

  always_ff @(posedge clk) begin
    if (rst) v <= '0;
    else     v <= {v[4:1], alu_take, 1'b0};
    if (!h1) begin
      a1 <= a_data;
      b1 <= binary ? b_data : '0;
    end
  end

  for (genvar l = 0; l < E; l++) begin : g_lane
    logic signed [15:0] la, lb;
    assign la = a1[EW*l +: EW];
    assign lb = b1[EW*l +: EW];
    always_ff @(posedge clk) begin
      // stage 2
      sum2[l] <= sat17(17'(la) + 17'(lb));
      dif2[l] <= sat17(17'(la) - 17'(lb));
      p2[l]   <= la * lb;
      a2[l]   <= la;
      // stage 3
      p3[l]   <= p2[l];
      sum3[l] <= sum2[l];
      dif3[l] <= dif2[l];
      a3[l]   <= a2[l];
      // stage 4: op select (MUL: floor to Q8.8, then saturate)
      case (sel)
        3'd0: r4[l] <= sum3[l];
        3'd1: r4[l] <= dif3[l];
        3'd2: r4[l] <= (p3[l][31:23] == {9{p3[l][31]}}) ? p3[l][23:8]
                       : (p3[l][31] ? 16'h8000 : 16'h7FFF);
        3'd3: r4[l] <= relu(a3[l]);
        3'd4: r4[l] <= relu6(a3[l]);
        default: r4[l] <= a3[l];
      endcase
      // stage 5: activation
      o5[l]   <= activate(r4[l], actc);
    end
  end

  // Results -> vo8_act -> FIFO --------------------------------------------------------------
  logic [BW-1:0] o5w;
  always_comb for (int l = 0; l < E; l++) o5w[EW*l +: EW] = o5[l];

  logic          ac_valid;
  logic [BW-1:0] ac_data;
  vo8_act u_act (
    .clk, .rst, .fn (fnc), .alpha (alpha[15:0]),
    .in_valid  (v[5] && !i8q),               // one job is either Q8.8 or int8
    .in_data   (o5w),
    .out_valid (ac_valid), .out_data (ac_data)
  );

  // int8 mode -------------------------------------------------------------------------------
  // Job constants, registered (the inputs hold for the job): the kinds, the
  // shifts, the clamp's bounds saturated to v's 25 bits (lo' = min(lo, hi):
  // min(max(v, lo), hi) as one select), the rounding term 2^(so-1) - 1, the
  // right shift min(so, 25) (from 25 on, every v rounds to 0).
  localparam int VW = 25;                   // v: (A << 15) + (B << 15), A * B
  localparam int RW = 26;                   // v + the rounding term
  logic                ka, kb, kc;        // (i8q, tq: declared above)
  logic [3:0]          sa, sb;
  logic [4:0]          so, sr;
  logic signed [31:0]  lo25, hi25;
  logic signed [VW-1:0] clo, chi;
  logic [RW-1:0]       hm;
  logic [1:0]          osel;                // 0 add 1 sub 2 mul 3 a alone
  function automatic logic signed [31:0] sat25(input logic signed [31:0] x);
    if (x > 32'sd16777215)  return 32'sd16777215;
    if (x < -32'sd16777216) return -32'sd16777216;
    return x;
  endfunction
  always_ff @(posedge clk) begin
    i8q  <= i8;
    tq   <= i8 && fmt[4];
    ka   <= fmt[1];
    kb   <= fmt[2];
    kc   <= fmt[3];
    sa   <= shift[3:0];
    sb   <= shift[11:8];
    so   <= shift[20:16];
    sr   <= (so > 5'd25) ? 5'd25 : so;
    hm   <= (so == '0) ? '0 : (RW'(1) << (sr - 5'd1)) - RW'(1);
    lo25 <= sat25(signed'(clip_lo));
    hi25 <= sat25(signed'(clip_hi));
    clo  <= VW'((lo25 > hi25) ? hi25 : lo25);
    chi  <= VW'(hi25);
    osel <= (op == OP_ADD) ? 2'd0 : (op == OP_SUB) ? 2'd1 : (op == OP_MUL) ? 2'd2 : 2'd3;
  end

  // the run's last word (its tail bytes are zeroed): every nw-th word taken
  assign w_last = (w_in_run + 32'd1 == nw);
  always_ff @(posedge clk) begin
    if (rst)          w_in_run <= '0;
    else if (alu_take && i8q) w_in_run <= w_last ? '0 : w_in_run + 32'd1;
  end

  localparam int L8 = 8;                    // lanes: a word's 16 bytes in two halves
  logic [10:2] v8;                          // valid bits of the int8 stages 2..10
  logic [10:2] hb8;                         // ... the half (0: bytes 0-7, 1: 8-15)
  logic [10:2] last8;                       // ... and the run's last word
  logic        s1h;                         // stage 1 holds a word's second half
  logic        l1;                          // stage 1's word is a run's last
  logic        th1;                         // table mode: stage 1's word is a second half
  assign h1 = v[1] && i8q && !tq;           // the cycle after an int8 take
  always_ff @(posedge clk) begin
    if (rst) begin
      v8  <= '0;
      s1h <= 1'b0;
    end else begin
      v8  <= {v8[9:2], (v[1] || s1h) && i8q && !tq};
      s1h <= h1;
    end
    hb8   <= {hb8[9:2], s1h};
    last8 <= {last8[9:2], l1};
    if (alu_take) begin
      l1  <= w_last;
      th1 <= w_in_run[0];
    end
  end

  logic [7:0] o10 [16];
  for (genvar l = 0; l < L8; l++) begin : g_lane8
    logic signed [8:0]    A2, B2;
    logic signed [VW-1:0] as3, bs3, s4, d4, as4, v5, v6, v7;
    (* use_dsp = "yes" *) logic signed [17:0] m3, m4;
    logic                 lt6, gt6;
    logic signed [RW-1:0] v7x, r8, q9;
    assign v7x = RW'(v7);                   // sign-extended: v7x[25] is the sign (so >= 25)
    always_ff @(posedge clk) begin
      // S2: the loaded integers
      A2  <= ka ? {1'b0, a1[64*s1h + 8*l +: 8] ^ 8'h80} : {a1[64*s1h + 8*l + 7], a1[64*s1h + 8*l +: 8]};
      B2  <= kb ? {1'b0, b1[64*s1h + 8*l +: 8] ^ 8'h80} : {b1[64*s1h + 8*l + 7], b1[64*s1h + 8*l +: 8]};
      // S3
      as3 <= VW'(A2) <<< sa;
      bs3 <= VW'(B2) <<< sb;
      m3  <= A2 * B2;
      // S4
      s4  <= as3 + bs3;
      d4  <= as3 - bs3;
      as4 <= as3;
      m4  <= m3;
      // S5
      case (osel)
        2'd0:    v5 <= s4;
        2'd1:    v5 <= d4;
        2'd2:    v5 <= VW'(m4);
        default: v5 <= as4;
      endcase
      // S6, S7: the clamp (lo' <= hi)
      v6  <= v5;
      lt6 <= v5 < clo;
      gt6 <= v5 > chi;
      v7  <= lt6 ? clo : gt6 ? chi : v6;
      // S8: the rounding term (so > 0)
      r8  <= v7x + hm + RW'((sr != '0) && v7x[sr]);
      // S9: the shift
      q9  <= r8 >>> sr;
      // S10: saturation, the store, the tail, into the word's half
      begin
        logic [7:0] ob;
        if (kc) ob = (q9 < 0) ? 8'h80 : (q9 > RW'(255)) ? 8'h7F : 8'(q9) ^ 8'h80;
        else    ob = (q9 < -RW'(128)) ? 8'h80 : (q9 > RW'(127)) ? 8'h7F : 8'(q9);
        if (last8[9] && 5'({hb8[9], 3'(l)}) >= tb8) ob = 8'h00;   // byte 8 * half + l
        if (hb8[9]) o10[8 + l] <= ob;
        else        o10[l]     <= ob;
      end
    end
  end
  logic [BW-1:0] o10w;
  always_comb for (int l = 0; l < 16; l++) o10w[8*l +: 8] = o10[l];

  // table mode ------------------------------------------------------------------------------
  logic          t_ready, to_valid;
  logic [BW-1:0] to_data;
  vo8_tab u_tab (
    .clk, .rst, .split, .tb8,
    .t_valid  (b_valid && tq), .t_ready, .t_data (b_data), .loaded (t_loaded),
    .in_valid (v[1] && tq),    .in_data (a1), .in_half (th1), .in_last (l1),
    .out_valid (to_valid), .out_data (to_data)
  );

  assign cf_in_valid = tq ? to_valid : i8q ? (v8[10] && hb8[10]) : ac_valid;
  assign cf_in_data  = tq ? to_data : i8q ? o10w : ac_data;

  assign take = alu_take && !(tq && w_in_run[0]);
  always_ff @(posedge clk) begin
    if (rst) inflight <= '0;
    else     inflight <= inflight + (FW+1)'(take) - (FW+1)'(cf_in_valid);
  end

  assign a_ready = alu_take;
  assign b_ready = tq ? t_ready : alu_take && binary;

  assign idle = (inflight == '0) && !c_valid;

  logic unused;
  assign unused = ^{cf_in_ready, alpha[31:16]};

endmodule
