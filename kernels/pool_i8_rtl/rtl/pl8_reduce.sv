// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// pl8_reduce — accumulate window beats and finalise (the HLS
// process_pool_kernel_tile).
//
//   beats ─► R0 ─► R1 (contribution: x · 2^8) ─► accumulate OWP x TC lanes
//                                     └ last tap: snapshot ─► finaliser,
//                                       one channel (OWP lanes) per cycle
//
// Accumulators are ap_fixed<32,16> (raw Q16.16, wrapping).  The first tap of a
// group replaces the accumulator (max(x, -32768) = x for MAX).  The finaliser
// (fixed latency FL) produces, per lane, the RTL PoolingKernel's result (Lp is
// not in PoolingKernel8):
//   MAX            a
//   AVG            floor(a * round(2^23 / d) / 2^23)
// floored to Q8.8 and saturated; or in the int8 mode (doc/plans/INT8_PLAN.md
// §10.8, the lanes hold the bytes' values q or u, so S = a / 2^8 is exact):
//   MAX            S
//   AVG            rne(S * 2^sh / d) (int8_spec.pool8_div_hw): q0 = (S * R(d)) >>
//                  (RK - sh), R(d) = ceil(2^RK / d); r = S 2^max(sh,0) - q0 d 2^max(-sh,0)
//                  brought into [0, den) by one step; up from 2r against den
// saturated to int8 (or to [0, 255] and stored as u - 128), the byte in the
// lane's low half.  The finaliser takes a new snapshot only once the previous
// one is done (TC cycles), so groups of fewer than TC taps wait.
// ---------------------------------------------------------------------------
module pl8_reduce
  import pl8_pkg::*;
(
  input  logic       clk,
  input  logic       rst,
  input  job_t       j,

  input  logic       bt_valid,
  output logic       bt_ready,
  input  beat_t      bt,

  output logic       fb_valid,
  input  logic       fb_ready,
  output logic [OWP*EW-1:0] fb,            // one channel: position p at [p*EW +: EW]

  output logic       idle
);
  localparam int NL = OWP * TC;            // accumulator lanes
  localparam int FD = 32;                  // finalised-bundle FIFO depth
  localparam int FL = 10;                  // finaliser latency

  // AVG reciprocals for d = 0 .. 63 (the contract bounds d by MAXK * MAXK):
  // the Q8.8 mode's round(2^23 / d), the int8 mode's ceil(2^RK / d)
  logic [23:0] INV [64];
  logic [RK:0] RCP [64];
  for (genvar i = 0; i < 64; i++) begin : g_inv
    assign INV[i] = inv_of(6'(i));
    assign RCP[i] = recip8(6'(i));
  end

  // Accumulate ----------------------------------------------------------------------------
  // R0 holds the beat, R1 its contributions; R1 enters the accumulators on adv.
  // A group's last tap needs a free finaliser (its snapshot), else all stall.
  //
  // The 16 lanes spread over the device, so
  // the stall decision is not one net to all of them: each group of LG lanes
  // keeps its own copy of the few registers it depends on (beat valid / last
  // flags, the finaliser's channel count, the FIFO room) and computes an
  // identical adv locally.  Copy NG is the central one (bt_ready, the AVG
  // reciprocals, the finaliser).  The room for the finaliser's output is
  // registered twice (central, then per copy), so it is reserved for two more
  // issues than are in flight: f_issue never overruns the bundle FIFO.
  localparam int NG = 4;                   // lane groups
  localparam int LG = NL / NG;             // lanes per group

  logic [5:0]  fb_count;
  logic [FL-1:0] f_v;
  logic        room_c;
  always_ff @(posedge clk)
    room_c <= !rst && (32'(fb_count) + 32'($countones(f_v)) + 32'd2 < FD);

  // Every register below lives in exactly one always_ff of one generate
  // scope; the scopes only export wires (g_adv, g_r1v, ..., the lanes' next
  // accumulator values) and the shared snapshot accd is written by a single
  // process.  (A variable written from several generate scopes is not
  // synthesised as simulated: Vivado mapped the shared accd array wrongly.)
  wire [NG:0] g_adv, g_snap, g_issue, g_r0v, g_r1v, g_fz;

  for (genvar g = 0; g <= NG; g++) begin : g_ctl
    (* keep = "true" *) logic r0v, r0l, r1v, r1l, room;
    (* keep = "true" *) logic [3:0] frem;
    logic fin_free;
    assign fin_free   = (frem == 4'd0) || ((frem == 4'd1) && room);
    assign g_issue[g] = (frem != 4'd0) && room;
    assign g_adv[g]   = !(r1v && r1l && !fin_free);
    assign g_snap[g]  = g_adv[g] && r1v && r1l;
    assign g_r0v[g]   = r0v;
    assign g_r1v[g]   = r1v;
    assign g_fz[g]    = (frem == 4'd0);
    always_ff @(posedge clk) begin
      if (rst) begin
        r0v  <= 1'b0;
        r1v  <= 1'b0;
        frem <= '0;
        room <= 1'b0;
      end else begin
        if (g_adv[g]) begin
          r0v <= bt_valid;
          r1v <= r0v;
        end
        if (g_snap[g])       frem <= 4'(TC);
        else if (g_issue[g]) frem <= frem - 4'd1;
        room <= room_c;
      end
      if (g_adv[g]) begin
        r0l <= bt.last;
        r1l <= r0l;
      end
    end
  end

  logic adv, snap, f_issue;
  assign adv      = g_adv[NG];
  assign snap     = g_snap[NG];
  assign f_issue  = g_issue[NG];
  assign bt_ready = adv;

  // the lanes, LG per group; nx: each lane's next accumulator value
  wire [NL-1:0][31:0] nx;
  for (genvar g = 0; g < NG; g++) begin : g_lanes
    logic [LG*EW-1:0] r0x;
    logic r0f, r1f;
    logic [31:0] r1y [LG];                 // x * 2^8
    logic [31:0] acc [LG];
    logic [LG-1:0][31:0] n;
    // the job's mode, copied per group; it is stable from long before the
    // job's first beat
    (* keep = "true" *) mode_t mode;
    always_ff @(posedge clk) mode <= j.mode;
    // the contribution c; one adder per lane: AVG's acc + c, MAX's
    // acc + ~c = acc - c - 1, negative iff c >= acc (MAX's values are x * 2^8,
    // below 2^23 in magnitude, so it cannot overflow; at c = acc either is the max)
    always_comb
      for (int i = 0; i < LG; i++) begin
        logic [31:0] c, e;
        c = r1y[i];
        e = acc[i] + (c ^ {32{mode == M_MAX}});
        if (r1f)                n[i] = c;
        else if (mode == M_MAX) n[i] = e[31] ? c : acc[i];
        else                    n[i] = e;
      end
    assign nx[g * LG +: LG] = n;
    always_ff @(posedge clk) begin
      if (g_adv[g]) begin
        r0x <= bt.v[g * LG * EW +: LG * EW];
        r0f <= bt.first;
        r1f <= r0f;
        for (int i = 0; i < LG; i++)
          r1y[i] <= 32'(signed'(r0x[i * EW +: EW])) <<< 8;
      end
      if (g_adv[g] && g_r1v[g])
        for (int i = 0; i < LG; i++) acc[i] <= n[i];
    end
  end

  // the snapshot of a finished group, for the finaliser: one process, one
  // enable (the central copy's; every copy's snap is the same), and a packed
  // vector, so synthesis builds registers and a read mux, not a RAM
  logic [NL-1:0][31:0] accd;
  always_ff @(posedge clk)
    if (snap) accd <= nx;

  // the AVG reciprocals of the group (central)
  logic [5:0]  r0_d0, r0_d1, r1_d0, r1_d1;
  logic [23:0] invd [OWP];
  logic [RK:0] rcpd [OWP];
  logic [5:0]  dd [OWP];
  always_ff @(posedge clk) begin
    if (adv) begin
      r0_d0 <= bt.d0;  r0_d1 <= bt.d1;
      r1_d0 <= r0_d0;  r1_d1 <= r0_d1;
    end
    if (snap) begin
      invd[0] <= INV[r1_d0];
      invd[1] <= INV[r1_d1];
      rcpd[0] <= RCP[r1_d0];
      rcpd[1] <= RCP[r1_d1];
      dd[0]   <= r1_d0;
      dd[1]   <= r1_d1;
    end
  end

  // the int8 mode's job constants (stable from long before the first group):
  // sh, max(sh, 0), max(-sh, 0), the floor shift RK - sh as 17 + (8 - sh)
  logic       ji8, jyoff, javg;
  logic [3:0] jshl, jshr;
  logic [4:0] jfs;                         // 8 - sh, 0 .. 16
  always_ff @(posedge clk) begin
    logic signed [4:0] sh;
    sh    = signed'(j.ash);
    ji8   <= j.i8;
    jyoff <= j.yoff;
    javg  <= (j.mode == M_AVG);
    jshl  <= sh[4] ? 4'd0 : 4'(sh);
    jshr  <= sh[4] ? 4'(-sh) : 4'd0;
    jfs   <= 5'(5'sd8 - sh);
  end

  // Finaliser -------------------------------------------------------------------------------
  logic [2:0]  f_c;

  always_ff @(posedge clk) begin
    if (rst) begin
      f_v <= '0;
    end else begin
      f_v <= {f_v[FL-2:0], f_issue};
    end
    if (snap)         f_c <= '0;
    else if (f_issue) f_c <= f_c + 3'd1;
  end

  // per lane, the Q8.8 modes: 1 operands; 2-3 the AVG product (DSP); 4 the
  // result floored to Q8.8, saturated in 5, delayed to FL.  The int8 mode:
  // 1 S = a / 2^8, R(d); 2-3 S * R (DSP); 4 q0 = floor shift; 5-6 q0 * den
  // (DSP); 7 r = num - q0 den and the step's direction; 8 q1, r1; 9 rne; 10
  // saturation to the byte.
  if (RK - SH_MAX != 17) begin : g_rk_check
    $error("pl8_reduce: the int8 floor shift assumes RK - SH_MAX = 17");
  end
  logic [EW-1:0] f_out [OWP];
  for (genvar p = 0; p < OWP; p++) begin : g_fin
    logic signed [31:0] a1, a2, a3;
    logic        [23:0] inv1;
    logic signed [55:0] pr2, pr3;          // AVG: a * inv
    logic        [23:0] r4;                // the Q8.8 result, bits 31:8 (Q8.8, floored)
    logic        [15:0] r5, r6, r7, r8, r9;   // ... saturated
    // the int8 mode
    logic signed [15:0] s1, s2, s3, s4, s5, s6;   // S = a / 2^8 (|S| < 2^14; MAX >= -2^15)
    logic        [RK:0] rc1;
    logic        [5:0]  d1, d2, d3, d4;
    (* use_dsp = "yes" *) logic signed [41:0] pp2, pp3;   // S * R
    logic signed [23:0] q4, q5, q6, q7, q8;    // q0, then q1
    logic        [13:0] dn5, dn6, dn7, dn8;    // den = d 2^max(-sh,0) (< 2^14)
    logic signed [23:0] nm5, nm6;              // num = S 2^max(sh,0)
    (* use_dsp = "yes" *) logic signed [37:0] m6;       // q0 * den
    logic signed [24:0] rr7, rr8;              // the remainder
    logic               lo7, hi7;
    logic signed [24:0] v9;                    // the value before saturation
    always_ff @(posedge clk) begin
      // 1
      a1   <= signed'(accd[p * TC + int'(f_c)]);
      inv1 <= invd[p];
      s1   <= 16'(signed'(accd[p * TC + int'(f_c)]) >>> 8);
      rc1  <= rcpd[p];
      d1   <= dd[p];
      // 2-3
      pr2 <= a1 * signed'({1'b0, inv1});
      a2  <= a1;
      pp2 <= 42'(s1) * 42'(signed'({1'b0, rc1}));
      s2  <= s1;  d2 <= d1;
      pr3 <= pr2;  a3 <= a2;
      pp3 <= pp2;  s3 <= s2;  d3 <= d2;
      // 4: the Q8.8 result; q0 = floor(S R / 2^(RK - sh))
      r4  <= 24'(((j.mode == M_AVG) ? 32'(pr3 >>> 23) : a3) >> 8);
      q4  <= 24'((pp3 >>> 17) >>> jfs);
      s4  <= s3;  d4 <= d3;
      // 5-6: num, den; q0 * den
      r5  <= sat16({r4, 8'h00});
      nm5 <= 24'(s4) <<< jshl;
      dn5 <= 14'(d4) << jshr;
      q5  <= q4;  s5 <= s4;
      m6  <= 38'(q5) * 38'(signed'({1'b0, dn5}));
      nm6 <= nm5;  dn6 <= dn5;  q6 <= q5;  s6 <= s5;  r6 <= r5;
      // 7: r = num - q0 den, one step towards [0, den)
      begin
        logic signed [24:0] r;
        r   = 25'(nm6) - 25'(m6);
        rr7 <= r;
        lo7 <= r[24];
        hi7 <= !r[24] && (r >= 25'(signed'({1'b0, dn6})));
      end
      q7  <= q6;  dn7 <= dn6;  r7 <= r6;
      // 8: q1, r1
      q8  <= q7 - 24'(lo7) + 24'(hi7);
      rr8 <= rr7 + (lo7 ? 25'(signed'({1'b0, dn7})) : 25'd0) - (hi7 ? 25'(signed'({1'b0, dn7})) : 25'd0);
      dn8 <= dn7;  r8 <= r7;
      // 9: the value: MAX's S, or AVG's rne (2 r1 against den, ties to even);
      // no tap (d = 0) gives 0
      begin
        logic up;
        logic [25:0] r2;
        r2 = {rr8, 1'b0};
        up = (r2 > 26'(dn8)) || ((r2 == 26'(dn8)) && q8[0]);
        if (!javg)          v9 <= 25'(s6_d3);
        else if (dn8 == '0) v9 <= '0;
        else                v9 <= 25'(q8) + 25'(up);
      end
      r9 <= r8;
      // 10: the output: the Q8.8 value, or the byte (saturated; an offset y as u - 128)
      begin
        logic [7:0] b;
        if (jyoff) b = v9[24] ? 8'h80 : (v9 > 25'sd255) ? 8'h7F : (v9[7:0] ^ 8'h80);
        else       b = (v9 < -25'sd128) ? 8'h80 : (v9 > 25'sd127) ? 8'h7F : v9[7:0];
        f_out[p] <= ji8 ? {8'h00, b} : r9;
      end
    end
    // MAX's S, aligned with stage 8 (s6 is stage 6)
    logic signed [15:0] s7, s6_d3;
    always_ff @(posedge clk) begin
      s7    <= s6;
      s6_d3 <= s7;
    end
  end

  logic fb_in_ready;
  pl8_fifo #(.W(OWP * EW), .D(FD), .BRAM(1'b0)) u_fb (
    .clk, .rst,
    .in_valid (f_v[FL-1]), .in_ready (fb_in_ready), .in_data ({f_out[1], f_out[0]}),
    .out_valid(fb_valid),  .out_ready(fb_ready),    .out_data(fb),
    .count    (fb_count)
  );

  assign idle = !g_r0v[NG] && !g_r1v[NG] && g_fz[NG] && (f_v == '0) && !fb_valid;

  logic unused;
  assign unused = fb_in_ready ^ ^j;

endmodule
