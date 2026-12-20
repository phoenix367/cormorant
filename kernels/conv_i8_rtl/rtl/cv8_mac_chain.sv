// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_mac_chain — one column of the MAC grid for one output pixel and two
// output channels (2j, 2j + 1) over LN = 32 input lanes: two cascades of LH =
// 16 DSP48E2s (chain A lanes 0-15, chain B lanes 16-31) that sum the packed
// products of an instant, then per chain two DSP48E2s, one per channel, that
// take its fields apart and shift them by the instant's block shift; chain
// B's add the seed and pass their sums to chain A's through the cascade, which
// sum the window (doc/plans/INT8_PLAN.md §5.1, §5.2, §10.6, §11.10):
//
//   chains:  P_h(E)  = sum_l (b1_l * 2^FIELD + b0_l) * a_l = S1_h * 2^FIELD + S0_h  (h = A, B)
//   fields:  S0_h    = sext(P_h[FIELD-1:0]),  S1_h = sext(P_h[2*FIELD-1:FIELD]) + P_h[FIELD-1]
//   B post k: R_k(E) = (crst ? 0 : c_k) + S_kB(E) * sh_kB(E)
//   A post k: Q_k(E) = (wfb ? Q_k(E-1) : 0) + S_kA(E) * sh_kA(E) + R_k(E)
//
// A packed pair's fields hold 16-term sums only (19 bits: |w| <= 127, |a| <=
// 128), so the 32 lanes are two chains whose fields are summed after the
// split, in the accumulating stage.
//
// sh_kh (shb, shhb: chain B's fields 0 / 1; sha, shha: chain A's) is the one-hot
// 2^code of the block shift of the instant's 16-term sum (int8_spec: the block
// sum enters the accumulator shifted left by DELTA_MAX - δ; a W8A16 sweep's
// high bytes by 8, its low bytes by 0; an int16 weight's high plane by
// 15 - δ, its low plane by 7 - δ; blocked weights add their block's 7 - δ to
// x's, a code per field and chain — up to 2^15 on the 18-bit signed B port,
// the product within 2^34).  The paired planes of an int16 weight (the low
// plane in field 0, the high one in field 1) take field 1's at code + 8.  With weights in [-127, 127] and
// patch lanes in [-128, 128] every product is within ±16 256, so the 16
// products of a field fit FIELD = 19 bits (int8_spec.unpack): both sums are
// exact.  The fields are taken apart by the accumulating DSPs' pre-adders —
// the low one passes P[18:0] sign-extended, the high one adds the low
// field's sign bit (its borrow) to P[37:19] — so the split, the shift (the
// multiplier) and the window's sum cost no fabric logic.
//
// Chain A DSP l: the patch lane a[l] on B (BREG = 1), b0[l] on A (AREG = 1)
// and b1[l] * 2^FIELD on D (DREG = 1), AD = D + A (ADREG = 1); DSP l adds its
// product to DSP l - 1's sum (PCIN).  Chain B DSP l the same with ADREG = 0
// (the pre-adder into the multiplier in one stage) and its patch lanes a cycle
// early: its sums leave a cycle before chain A's with the weight lanes of
// both presented together (one weight-cache read serves both halves).
// Accumulating DSP k: its field on A / D (AREG = DREG = ADREG = 1), its shift on
// B (BREG = 2); chain B's: the seed on C (CREG, its synchronous reset zeroes it
// unless the pixel seeds now), Z = C, W = 0; chain A's (its shift a cycle later,
// a register here): Z = PCIN (chain B's k), W = P unless the instant is a
// window's first (OPMODEREG = 1).
//
// Timing (relative to the instant E):
//   a[l]           presented at E + l (l < LH); a[LH + l] at E + l - 1
//   b0[l], b1[l]   presented at E + (l mod LH) - 1
//   shb, shhb, sha, shha  presented at E + LH + 1 (chain B's sum leaves its last DSP)
//   c0, c1, crst   presented at E + LH + 3
//   wfb            presented at E + LH + 4
//   p0, p1         valid at E + LH + 6 (the sum of instant E and, with wfb,
//                  of the window's earlier instants)
// The sums wrap at 48 bits; their low 40 bits are int8_spec's accumulator
// (wrap-around at ACC_BITS = 40), whatever the order of the terms.
//
// PRIM = 1 builds the DSP48E2 primitives (Vivado synthesis and xsim), PRIM = 0
// an equivalent behavioural model (the Verilator testbench).  The default
// follows the tool; tb/verilator/dsp_check.cpp runs both on the same stimulus
// against the unisim DSP48E2 model and a scalar model of this timing.
// ---------------------------------------------------------------------------
`ifdef VERILATOR
 `ifndef CV_UNISIM_DSP
  `define CV_NO_PRIM
 `endif
`endif

module cv8_mac_chain
  import cv8_pkg::*;
#(
`ifdef CV_NO_PRIM
  parameter bit PRIM = 1'b0
`else
  parameter bit PRIM = 1'b1
`endif
) (
  input  logic                    clk,
  input  logic [LN-1:0][XW-1:0]   a,     // patch lanes: lane l at E + l, lane LH + l at E + l - 1
  input  logic [LN-1:0][WLW-1:0]  b0,    // channel 2j's weights: lane l at E + (l mod LH) - 1
  input  logic [LN-1:0][WLW-1:0]  b1,    // channel 2j + 1's weights: the same
  input  logic [SHW-1:0]          sha,   // the block shifts' 2^code at E + LH + 1: chain A's field 0,
  input  logic [SHW-1:0]          shha,  //   chain A's field 1 (paired: the high plane's, code + 8),
  input  logic [SHW-1:0]          shb,   //   chain B's field 0,
  input  logic [SHW-1:0]          shhb,  //   chain B's field 1
  input  logic [ACW-1:0]          c0,    // seeds, at E + LH + 3
  input  logic [ACW-1:0]          c1,
  input  logic                    crst,  // the seeds are zero (the pixel does not seed now)
  input  logic                    wfb,   // accumulate (0 at a window's first instant), at E + LH + 4
  output logic [ACW-1:0]          p0,    // at E + LH + 6
  output logic [ACW-1:0]          p1
);
  logic [47:0] pc [2][LH];               // PCOUT of each chain DSP
  logic [47:0] pl [2];                   // the chains' sums: their last DSP's P (A: E + LH + 2, B: + 1)

  // ---- the two chains -----------------------------------------------------------------
  for (genvar h = 0; h < 2; h++) begin : g_ch
    localparam bit CB = (h == 1);        // chain B: a cycle early, no AD register
    for (genvar l = 0; l < LH; l++) begin : g_dsp
      localparam bit FIRST = (l == 0);
      localparam int LL = h * LH + l;    // the lane
      logic [47:0] pcin, pout;
      assign pcin = FIRST ? 48'd0 : pc[h][(l == 0) ? 0 : l - 1];

      if (!PRIM) begin : g_beh
      logic signed [XW-1:0]   pb;
      logic signed [WLW-1:0]  w0, w1;
      logic signed [26:0]     ad, adc, adm;
      logic signed [35:0]     m;
      logic        [47:0]     pr;
      assign adc = (27'(w1) <<< FIELD) + 27'(w0);   // the pre-adder
      assign adm = CB ? adc : ad;                   // the multiplier's operand (chain B: AD unregistered)
      always_ff @(posedge clk) begin
        pb <= signed'(a[LL]);              // B2
        w0 <= signed'(b0[LL]);             // A2
        w1 <= signed'(b1[LL]);             // D
        ad <= adc;                         // AD (chain A)
        m  <= adm * pb;                    // M
        pr <= 48'(m) + pcin;               // P
      end
      assign pout     = pr;
      assign pc[h][l] = pr;
      end else begin : g_prim
`ifndef CV_NO_PRIM
      // OPMODE: X = Y = M; Z = PCIN (0 on DSP 0); W = 0.  INMODE: AD = D + A2.
      DSP48E2 #(
        .AMULTSEL ("AD"), .BMULTSEL ("B"), .A_INPUT ("DIRECT"), .B_INPUT ("DIRECT"),
        .PREADDINSEL ("A"), .USE_MULT ("MULTIPLY"), .USE_SIMD ("ONE48"),
        .USE_PATTERN_DETECT ("NO_PATDET"), .AUTORESET_PATDET ("NO_RESET"),
        .AREG (1), .ACASCREG (1), .BREG (1), .BCASCREG (1), .ADREG (CB ? 0 : 1), .DREG (1),
        .MREG (1), .PREG (1), .CREG (0), .OPMODEREG (0), .ALUMODEREG (0),
        .INMODEREG (0), .CARRYINREG (0), .CARRYINSELREG (0)
      ) u_dsp (
        .CLK (clk),
        .A ({{(30-WLW){b0[LL][WLW-1]}}, b0[LL]}),
        .B ({{(18-XW){a[LL][XW-1]}}, a[LL]}),
        .C (48'd0), .D ({b1[LL], {FIELD{1'b0}}}), .PCIN (pcin),
        .ACIN (30'd0), .BCIN (18'd0), .CARRYCASCIN (1'b0), .MULTSIGNIN (1'b0),
        .OPMODE ({2'b00, FIRST ? 3'b000 : 3'b001, 2'b01, 2'b01}), .ALUMODE (4'b0000),
        .INMODE (5'b00100), .CARRYINSEL (3'b000), .CARRYIN (1'b0),
        .CEA1 (1'b0), .CEA2 (1'b1), .CEAD (CB ? 1'b0 : 1'b1), .CEALUMODE (1'b0), .CEB1 (1'b0),
        .CEB2 (1'b1), .CEC (1'b0), .CECARRYIN (1'b0), .CECTRL (1'b0), .CED (1'b1), .CEINMODE (1'b0),
        .CEM (1'b1), .CEP (1'b1),
        .RSTA (1'b0), .RSTALLCARRYIN (1'b0), .RSTALUMODE (1'b0), .RSTB (1'b0), .RSTC (1'b0),
        .RSTCTRL (1'b0), .RSTD (1'b0), .RSTINMODE (1'b0), .RSTM (1'b0), .RSTP (1'b0),
        .P (pout), .PCOUT (pc[h][l]), .ACOUT (), .BCOUT (), .CARRYCASCOUT (), .CARRYOUT (),
        .MULTSIGNOUT (), .OVERFLOW (), .PATTERNBDETECT (), .PATTERNDETECT (), .UNDERFLOW (),
        .XOROUT ()
      );
`else
      assign pout     = '0;
      assign pc[h][l] = '0;
`endif
      end
      if (l == LH - 1) begin : g_out
        assign pl[h] = pout;
      end
    end
  end

  // ---- the accumulating DSPs: field k of a chain's sum, times its shift ------------------
  // Chain B's (h = 1) add the seed and feed chain A's (h = 0) through PCIN a
  // cycle later; chain A's sum the window.  Chain A's shifts take a register
  // here (their sums are a cycle behind chain B's).
  logic [SHW-1:0] sha_q, shha_q;
  always_ff @(posedge clk) begin
    sha_q  <= sha;
    shha_q <= shha;
  end
  logic [47:0] rb [2];                   // chain B's k: its P, chain A's k's PCIN
  logic [1:0][ACW-1:0] q;
  for (genvar h = 0; h < 2; h++) begin : g_acc
    localparam bit CB = (h == 1);
    for (genvar k = 0; k < 2; k++) begin : g_k
      // field 0: A = P[FIELD-1:0] sign-extended, D unused (AD = A2);
      // field 1: A = P[FIELD-1] (the low field's borrow), D = P[2*FIELD-1:FIELD]
      logic [29:0] fa;
      logic [26:0] fd;
      logic [ACW-1:0] cs;
      logic [SHW-1:0] sk;
      if (k == 0) begin : g_lo
        assign fa = {{(30-FIELD){pl[h][FIELD-1]}}, pl[h][FIELD-1:0]};
        assign fd = '0;
        assign cs = c0;
        assign sk = CB ? shb : sha_q;
      end else begin : g_hi
        assign fa = {29'd0, pl[h][FIELD-1]};
        assign fd = {{(27-FIELD){pl[h][2*FIELD-1]}}, pl[h][2*FIELD-1:FIELD]};
        assign cs = c1;
        assign sk = CB ? shhb : shha_q;
      end

      if (!PRIM) begin : g_beh
      logic signed [29:0]  a2;
      logic signed [26:0]  d1, ad;
      logic        [SHW-1:0] sb1, sb2;
      logic signed [44:0]  m;
      logic        [ACW-1:0] cr;
      logic                wr;
      logic        [47:0]  pr;
      always_ff @(posedge clk) begin
        a2  <= signed'(fa);                // A2
        d1  <= signed'(fd);                // D
        ad  <= d1 + 27'(a2);               // AD
        sb1 <= sk;                         // B1
        sb2 <= sb1;                        // B2
        m   <= ad * $signed({1'b0, sb2});  // M
        cr  <= (crst || !CB) ? '0 : cs;    // C (RSTC; chain A's unused)
        wr  <= wfb && !CB;                 // OPMODE
        if (CB) pr <= 48'(m) + 48'(signed'(cr));
        else    pr <= (wr ? pr : 48'd0) + 48'(m) + rb[k];
      end
      if (CB) begin : g_rb
        assign rb[k] = pr;
      end else begin : g_q
        assign q[k] = pr[ACW-1:0];
      end
      end else begin : g_prim
`ifndef CV_NO_PRIM
      // OPMODE: X = Y = M; chain B's Z = C, W = 0; chain A's Z = PCIN, W = P
      // (accumulating) or 0.  INMODE: AD = D + A2 (field 1) or A2 (field 0).
      logic [47:0] pout, pcout;
      DSP48E2 #(
        .AMULTSEL ("AD"), .BMULTSEL ("B"), .A_INPUT ("DIRECT"), .B_INPUT ("DIRECT"),
        .PREADDINSEL ("A"), .USE_MULT ("MULTIPLY"), .USE_SIMD ("ONE48"),
        .USE_PATTERN_DETECT ("NO_PATDET"), .AUTORESET_PATDET ("NO_RESET"),
        .AREG (1), .ACASCREG (1), .BREG (2), .BCASCREG (2), .ADREG (1), .DREG (1),
        .MREG (1), .PREG (1), .CREG (CB ? 1 : 0), .OPMODEREG (1), .ALUMODEREG (0),
        .INMODEREG (0), .CARRYINREG (0), .CARRYINSELREG (0)
      ) u_dsp (
        .CLK (clk),
        .A (fa), .B ({{(18-SHW){1'b0}}, sk}),
        .C (CB ? {{(48-ACW){cs[ACW-1]}}, cs} : 48'd0), .D (fd), .PCIN (CB ? 48'd0 : rb[k]),
        .ACIN (30'd0), .BCIN (18'd0), .CARRYCASCIN (1'b0), .MULTSIGNIN (1'b0),
        .OPMODE (CB ? {2'b00, 3'b011, 2'b01, 2'b01} : {wfb ? 2'b01 : 2'b00, 3'b001, 2'b01, 2'b01}),
        .ALUMODE (4'b0000),
        .INMODE ((k == 0) ? 5'b00000 : 5'b00100), .CARRYINSEL (3'b000), .CARRYIN (1'b0),
        .CEA1 (1'b0), .CEA2 (1'b1), .CEAD (1'b1), .CEALUMODE (1'b0), .CEB1 (1'b1), .CEB2 (1'b1),
        .CEC (CB ? 1'b1 : 1'b0), .CECARRYIN (1'b0), .CECTRL (1'b1), .CED (1'b1), .CEINMODE (1'b0),
        .CEM (1'b1), .CEP (1'b1),
        .RSTA (1'b0), .RSTALLCARRYIN (1'b0), .RSTALUMODE (1'b0), .RSTB (1'b0), .RSTC (CB ? crst : 1'b0),
        .RSTCTRL (1'b0), .RSTD (1'b0), .RSTINMODE (1'b0), .RSTM (1'b0), .RSTP (1'b0),
        .P (pout), .PCOUT (pcout), .ACOUT (), .BCOUT (), .CARRYCASCOUT (), .CARRYOUT (),
        .MULTSIGNOUT (), .OVERFLOW (), .PATTERNBDETECT (), .PATTERNDETECT (), .UNDERFLOW (),
        .XOROUT ()
      );
      if (CB) begin : g_rb
        assign rb[k] = pcout;
      end else begin : g_q
        assign q[k] = pout[ACW-1:0];
      end
`else
      if (CB) begin : g_rb
        assign rb[k] = '0;
      end else begin : g_q
        assign q[k] = '0;
      end
`endif
      end
    end
  end

  assign p0 = q[0];
  assign p1 = q[1];

endmodule
