// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// vo8_tab — VectorOPKernel8's table activation mode (fmt 0x11; int8_spec.act8 /
// act8_search, doc/plans/INT8_PLAN.md §11.8): each int16 lane x becomes one
// int8 byte by an 8-step binary search over the job's tables T[b][0..255]:
//
//   b   = x < split                    (split saturated to [-32768, 32768])
//   x'  = b ? -x : x                   (17 bits)
//   pos = 0; for s = 7 .. 0: pos += 2^s where T[b][pos + 2^s - 1] <= x'
//   byte = pos - 128
//
// Step s reads only the entries whose index + 1 has s trailing zeros (2^(7-s)
// of them a branch), so each step owns a table, addressed by {b, pos[7:s+1]}:
//   steps 7 .. 2  distributed RAM (2 .. 64 entries): one table, 8 read ports
//                 (lane 7 reads at the write port's address: RAM32M16 / RAM64M8);
//   steps 1, 0    block RAM (128 / 256 entries): a RAMB18 per lane pair and
//                 step, one lane on each port, output registers.
// An entry is saturated to 17 bits at the load ([-65536, 65535]; every x' is
// in [-32768, 32768], so the comparison is the int32 one).  T[b][255] (the
// pad) is never read: the search's last index is 254.
//
// Load: the 2 KiB image (512 int32, T[0] then T[1]) arrives as 128 words on
// b's port, one a cycle; word k holds T[k[6]][4q .. 4q + 3], q = k[5:0]:
//   entry 4q     -> step 0 at {k[6], q, 0}   entry 4q + 1 -> step 1 at {k[6], q}
//   entry 4q + 2 -> step 0 at {k[6], q, 1}   entry 4q + 3 -> step 2 + tz(q + 1)
//                                              at {k[6], q >> (1 + tz(q + 1))}
// (step 0 takes two writes a word: both ports of its RAMs; q = 63's last entry
// is the pad).  `loaded` rises with the last word's writes; the a words wait
// for it.
//
// Search: one input word (8 int16 lanes) a cycle; P1 is the caller's input
// register (in_data):
//   P2  b                    P3  x'               P4 .. P9  steps 7 .. 2
//   P10, P11  step 1's read (block RAM, output register)  P12  its compare
//   P13, P14  step 0's read                                P15  its compare
//   P16  the byte into its output word's half (in_half: bytes 8 * half +
//        lane), 0 in a run's last word (in_last) from byte tb8 on — a run's
//        last word that is a first half zeroes the second half too; the word
//        goes out with its second half or with a run's last word.
// ---------------------------------------------------------------------------
module vo8_tab
  import vo8_pkg::*;
(
  input  logic          clk,
  input  logic          rst,                // the job reset
  input  logic [31:0]   split,              // job constants
  input  logic [4:0]    tb8,                // bytes of a run's last output word (1..16)

  // the table image: 128 words (b's port)
  input  logic          t_valid,
  output logic          t_ready,
  input  logic [BW-1:0] t_data,
  output logic          loaded,

  // the a words, 8 int16 lanes (once loaded)
  input  logic          in_valid,
  input  logic [BW-1:0] in_data,
  input  logic          in_half,            // the word's half of its output word
  input  logic          in_last,            // the run's last a word

  output logic          out_valid,
  output logic [BW-1:0] out_data
);
  localparam int TW = 17;                   // entries and x'

  function automatic logic [TW-1:0] sat17(input logic [31:0] t);
    return (t[31:16] == {16{t[16]}}) ? t[TW-1:0] : (t[31] ? 17'h10000 : 17'h0FFFF);
  endfunction

  function automatic logic le(input logic [TW-1:0] e, input logic [TW-1:0] x);
    return $signed(e) <= $signed(x);
  endfunction

  // split saturated to [-32768, 32768]: x < split for every int16 x the same
  logic [TW-1:0] sp;
  always_ff @(posedge clk)
    sp <= ($signed(split) < -32'sd32768) ? 17'h18000 :
          ($signed(split) > 32'sd32768)  ? 17'h08000 : split[TW-1:0];

  // Load ---------------------------------------------------------------------------------
  // L1 the word, L2 its four entries saturated and the step-2..7 write enables;
  // the writes at L2.
  logic [7:0]    ld_n;                      // words taken (0 .. 128)
  logic          l1v, l2v;
  logic [6:0]    l1k, l2k;
  logic [BW-1:0] l1d;
  logic [TW-1:0] l2e0, l2e1, l2e2, l2e3;
  logic [7:2]    we;                        // entry 4q + 3's step (none: the pad)
  assign t_ready = !ld_n[7];

  always_ff @(posedge clk) begin
    if (rst) begin
      ld_n   <= '0;
      l1v    <= 1'b0;
      l2v    <= 1'b0;
      we     <= '0;
      loaded <= 1'b0;
    end else begin
      if (t_valid && t_ready) ld_n <= ld_n + 8'd1;
      l1v <= t_valid && t_ready;
      l2v <= l1v;
      we[2] <= l1v && !l1k[0];
      we[3] <= l1v && l1k[0] && !l1k[1];
      we[4] <= l1v && (&l1k[1:0]) && !l1k[2];
      we[5] <= l1v && (&l1k[2:0]) && !l1k[3];
      we[6] <= l1v && (&l1k[3:0]) && !l1k[4];
      we[7] <= l1v && (&l1k[4:0]) && !l1k[5];
      if (l2v && l2k == 7'd127) loaded <= 1'b1;
    end
    l1d  <= t_data;
    l1k  <= ld_n[6:0];
    l2k  <= l1k;
    l2e0 <= sat17(l1d[31:0]);
    l2e1 <= sat17(l1d[63:32]);
    l2e2 <= sat17(l1d[95:64]);
    l2e3 <= sat17(l1d[127:96]);
  end

  // Steps 7 .. 2: distributed RAM -----------------------------------------------------------
  // Lane l's read address of step s is a<s>v[l] ({b, pos[7:s+1]}); lane 7
  // reads at h<s>, the write address during the load.
  logic [0:0] a7v [E];
  logic [1:0] a6v [E];
  logic [2:0] a5v [E];
  logic [3:0] a4v [E];
  logic [4:0] a3v [E];
  logic [5:0] a2v [E];
  logic [6:0] a1v [E];                      // steps 1, 0: the block RAMs
  logic [7:0] a0v [E];
  logic [TW-1:0] r7v [E], r6v [E], r5v [E], r4v [E], r3v [E], r2v [E], r1v [E], r0v [E];

  logic [0:0] h7;
  logic [1:0] h6;
  logic [2:0] h5;
  logic [3:0] h4;
  logic [4:0] h3;
  logic [5:0] h2;
  (* max_fanout = 16 *) logic lsel;         // `loaded`, the address selects' copy
  always_ff @(posedge clk) begin
    if (rst)                       lsel <= 1'b0;
    else if (l2v && l2k == 7'd127) lsel <= 1'b1;
  end
  assign h7 = lsel ? a7v[E-1] : l2k[6];
  assign h6 = lsel ? a6v[E-1] : {l2k[6], l2k[5]};
  assign h5 = lsel ? a5v[E-1] : {l2k[6], l2k[5:4]};
  assign h4 = lsel ? a4v[E-1] : {l2k[6], l2k[5:3]};
  assign h3 = lsel ? a3v[E-1] : {l2k[6], l2k[5:2]};
  assign h2 = lsel ? a2v[E-1] : {l2k[6], l2k[5:1]};

  logic [TW-1:0] m7 [2];
  (* ram_style = "distributed" *) logic [TW-1:0] m6 [4];
  (* ram_style = "distributed" *) logic [TW-1:0] m5 [8];
  (* ram_style = "distributed" *) logic [TW-1:0] m4 [16];
  (* ram_style = "distributed" *) logic [TW-1:0] m3 [32];
  (* ram_style = "distributed" *) logic [TW-1:0] m2 [64];
  always_ff @(posedge clk) if (we[7]) m7[h7] <= l2e3;
  always_ff @(posedge clk) if (we[6]) m6[h6] <= l2e3;
  always_ff @(posedge clk) if (we[5]) m5[h5] <= l2e3;
  always_ff @(posedge clk) if (we[4]) m4[h4] <= l2e3;
  always_ff @(posedge clk) if (we[3]) m3[h3] <= l2e3;
  always_ff @(posedge clk) if (we[2]) m2[h2] <= l2e3;

  always_comb begin
    for (int l = 0; l < E - 1; l++) begin
      r7v[l] = m7[a7v[l]];
      r6v[l] = m6[a6v[l]];
      r5v[l] = m5[a5v[l]];
      r4v[l] = m4[a4v[l]];
      r3v[l] = m3[a3v[l]];
      r2v[l] = m2[a2v[l]];
    end
    r7v[E-1] = m7[h7];
    r6v[E-1] = m6[h6];
    r5v[E-1] = m5[h5];
    r4v[E-1] = m4[h4];
    r3v[E-1] = m3[h3];
    r2v[E-1] = m2[h2];
  end

  // Steps 1, 0: block RAM, a lane pair a RAMB18 (port A lane 2p, port B 2p + 1) ---------------
  // Step 0's load writes both ports (entries 4q, 4q + 2), step 1's port A.
  for (genvar p = 0; p < E / 2; p++) begin : g_pair
    (* ram_style = "block" *) logic [TW-1:0] t0 [256];
    (* ram_style = "block" *) logic [TW-1:0] t1 [128];
    logic [7:0]    aa0, ab0;
    logic [6:0]    aa1, ab1;
    logic [TW-1:0] da0, da0q, db0, db0q, da1, da1q, db1, db1q;
    assign aa0 = lsel ? a0v[2*p]   : {l2k, 1'b0};
    assign ab0 = lsel ? a0v[2*p+1] : {l2k, 1'b1};
    assign aa1 = lsel ? a1v[2*p]   : l2k;
    assign ab1 = a1v[2*p+1];
    always_ff @(posedge clk) begin
      if (l2v) t0[aa0] <= l2e0;
      da0  <= t0[aa0];
      da0q <= da0;
    end
    always_ff @(posedge clk) begin
      if (l2v) t0[ab0] <= l2e2;
      db0  <= t0[ab0];
      db0q <= db0;
    end
    always_ff @(posedge clk) begin
      if (l2v) t1[aa1] <= l2e1;
      da1  <= t1[aa1];
      da1q <= da1;
      db1  <= t1[ab1];
      db1q <= db1;
    end
    assign r0v[2*p]   = da0q;
    assign r0v[2*p+1] = db0q;
    assign r1v[2*p]   = da1q;
    assign r1v[2*p+1] = db1q;
  end

  // The control pipeline: valid, half, run's last of P2 .. P15 --------------------------------
  logic [15:2] vq, hq, lq;
  always_ff @(posedge clk) begin
    if (rst) begin
      vq        <= '0;
      out_valid <= 1'b0;
    end else begin
      vq        <= {vq[14:2], in_valid};
      out_valid <= vq[15] && (hq[15] || lq[15]);
    end
    hq <= {hq[14:2], in_half};
    lq <= {lq[14:2], in_last};
  end

  // The lanes ----------------------------------------------------------------------------------
  for (genvar l = 0; l < E; l++) begin : g_lane
    logic [15:0]   x, x2;
    (* shreg_extract = "no" *) logic [TW-1:0] xp [3:14];   // x'
    (* shreg_extract = "no" *) logic          bq [2:12];   // b
    (* shreg_extract = "no" *) logic [7:0]    pq [4:15];   // pos (the bits decided)
    logic [7:0]    ob, olo, ohi;
    assign x = in_data[EW*l +: EW];

    assign a7v[l] = bq[3];
    assign a6v[l] = {bq[4], pq[4][7]};
    assign a5v[l] = {bq[5], pq[5][7:6]};
    assign a4v[l] = {bq[6], pq[6][7:5]};
    assign a3v[l] = {bq[7], pq[7][7:4]};
    assign a2v[l] = {bq[8], pq[8][7:3]};
    assign a1v[l] = {bq[9], pq[9][7:2]};
    assign a0v[l] = {bq[12], pq[12][7:1]};

    always_ff @(posedge clk) begin
      // P2, P3: the branch, x'
      x2    <= x;
      bq[2] <= $signed({x[15], x}) < $signed(sp);
      xp[3] <= bq[2] ? -{x2[15], x2} : {x2[15], x2};
      for (int k = 3; k <= 12; k++) bq[k] <= bq[k-1];
      for (int k = 4; k <= 14; k++) xp[k] <= xp[k-1];
      // P4 .. P9: steps 7 .. 2 (distributed RAM)
      pq[4]  <= {le(r7v[l], xp[3]), 7'b0};
      pq[5]  <= {pq[4][7],   le(r6v[l], xp[4]), 6'b0};
      pq[6]  <= {pq[5][7:6], le(r5v[l], xp[5]), 5'b0};
      pq[7]  <= {pq[6][7:5], le(r4v[l], xp[6]), 4'b0};
      pq[8]  <= {pq[7][7:4], le(r3v[l], xp[7]), 3'b0};
      pq[9]  <= {pq[8][7:3], le(r2v[l], xp[8]), 2'b0};
      // P10 .. P15: steps 1, 0 (block RAM: two cycles to the read, then the compare)
      pq[10] <= pq[9];
      pq[11] <= pq[10];
      pq[12] <= {pq[11][7:2], le(r1v[l], xp[11]), 1'b0};
      pq[13] <= pq[12];
      pq[14] <= pq[13];
      pq[15] <= {pq[14][7:1], le(r0v[l], xp[14])};
    end

    // P16: the byte (pos - 128), the tail, into the word's half
    always_comb begin
      ob = {~pq[15][7], pq[15][6:0]};
      if (lq[15] && 5'({hq[15], 3'(l)}) >= tb8) ob = 8'h00;
    end
    always_ff @(posedge clk) begin
      if (vq[15] && !hq[15])            olo <= ob;
      if (vq[15] && (hq[15] || lq[15])) ohi <= hq[15] ? ob : 8'h00;
    end
    assign out_data[8*l +: 8]      = olo;
    assign out_data[64 + 8*l +: 8] = ohi;
  end

endmodule
