// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_mac_chain — one column of the MAC grid for one output pixel and two
// output channels (2j, 2j + 1): a cascade of TIC DSP48E2s that sums the
// packed products of an instant, then two accumulating DSP48E2s, one per
// channel, that take its fields apart, shift them by the instant's block
// shift and sum them over the instants of a kernel window
// (doc/plans/INT8_PLAN.md §5.1, §5.2, §10.6):
//
//   chain:  P(E)    = sum_l (b1_l * 2^FIELD + b0_l) * a_l = S1 * 2^FIELD + S0
//   fields: S0      = sext(P[FIELD-1:0]),  S1 = sext(P[2*FIELD-1:FIELD]) + P[FIELD-1]
//   post k: Q_k(E)  = (wfb ? Q_k(E-1) : 0) + (crst ? 0 : c_k) + S_k(E) * sh(E)
//
// sh is the one-hot 2^code of the pixel's block shift (int8_spec: the block
// sum enters the accumulator shifted left by DELTA_MAX - δ; a W8A16 sweep's
// high bytes by 8, its low bytes by 0; an int16 weight's high plane by
// 15 - δ, its low plane by 7 - δ — sh up to 2^15 on the 18-bit signed B
// port, the product within 2^34).  With weights in [-127, 127] and
// patch lanes in [-128, 128] every product is within ±16 256, so the 16
// products of a field fit FIELD = 19 bits (int8_spec.unpack): both sums are
// exact.  The fields are taken apart by the accumulating DSPs' pre-adders —
// the low one passes P[18:0] sign-extended, the high one adds the low
// field's sign bit (its borrow) to P[37:19] — so the split, the shift (the
// multiplier) and the window's sum cost no fabric logic.
//
// Chain DSP l: the patch lane a[l] on B (BREG = 1), b0[l] on A (AREG = 1) and
// b1[l] * 2^FIELD on D (DREG = 1), AD = D + A (ADREG = 1); DSP l adds its
// product to DSP l - 1's sum (PCIN).  Accumulating DSP k: its field on A / D
// (AREG = DREG = ADREG = 1), sh on B (BREG = 2), the seed on C (CREG, its
// synchronous reset zeroes it unless the pixel seeds now), W = P unless the
// instant is a window's first (OPMODEREG = 1).
//
// Timing (relative to the instant E):
//   a[l]           presented at E + l
//   b0[l], b1[l]   presented at E + l - 1
//   sh             presented at E + TIC + 2 (the chain's sum leaves DSP TIC-1)
//   c0, c1, crst   presented at E + TIC + 4
//   wfb            presented at E + TIC + 4
//   p0, p1         valid at E + TIC + 6 (the sum of instant E and, with wfb,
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
  input  logic [TIC-1:0][XW-1:0]  a,     // patch lanes: lane l at E + l
  input  logic [TIC-1:0][WLW-1:0] b0,    // channel 2j's weights: lane l at E + l - 1
  input  logic [TIC-1:0][WLW-1:0] b1,    // channel 2j + 1's weights: lane l at E + l - 1
  input  logic [SHW-1:0]          sh,    // the block shift's 2^code, at E + TIC + 2
  input  logic [ACW-1:0]          c0,    // seeds, at E + TIC + 4
  input  logic [ACW-1:0]          c1,
  input  logic                    crst,  // the seeds are zero (the pixel does not seed now)
  input  logic                    wfb,   // accumulate (0 at a window's first instant)
  output logic [ACW-1:0]          p0,    // at E + TIC + 6
  output logic [ACW-1:0]          p1
);
  logic [47:0] pc [TIC];                 // PCOUT of each chain DSP
  logic [47:0] pl;                       // the chain's sum: DSP TIC-1's P

  // ---- the chain -------------------------------------------------------------------
  for (genvar l = 0; l < TIC; l++) begin : g_dsp
    localparam bit FIRST = (l == 0);
    logic [47:0] pcin, pout;
    assign pcin = FIRST ? 48'd0 : pc[(l == 0) ? 0 : l - 1];

    if (!PRIM) begin : g_beh
    logic signed [XW-1:0]   pb;
    logic signed [WLW-1:0]  w0, w1;
    logic signed [26:0]     ad;
    logic signed [35:0]     m;
    logic        [47:0]     pr;
    always_ff @(posedge clk) begin
      pb <= signed'(a[l]);               // B2
      w0 <= signed'(b0[l]);              // A2
      w1 <= signed'(b1[l]);              // D
      ad <= (27'(w1) <<< FIELD) + 27'(w0);   // AD
      m  <= ad * pb;                     // M
      pr <= 48'(m) + pcin;               // P
    end
    assign pout  = pr;
    assign pc[l] = pr;
    end else begin : g_prim
`ifndef CV_NO_PRIM
    // OPMODE: X = Y = M; Z = PCIN (0 on DSP 0); W = 0.  INMODE: AD = D + A2.
    DSP48E2 #(
      .AMULTSEL ("AD"), .BMULTSEL ("B"), .A_INPUT ("DIRECT"), .B_INPUT ("DIRECT"),
      .PREADDINSEL ("A"), .USE_MULT ("MULTIPLY"), .USE_SIMD ("ONE48"),
      .USE_PATTERN_DETECT ("NO_PATDET"), .AUTORESET_PATDET ("NO_RESET"),
      .AREG (1), .ACASCREG (1), .BREG (1), .BCASCREG (1), .ADREG (1), .DREG (1),
      .MREG (1), .PREG (1), .CREG (0), .OPMODEREG (0), .ALUMODEREG (0),
      .INMODEREG (0), .CARRYINREG (0), .CARRYINSELREG (0)
    ) u_dsp (
      .CLK (clk),
      .A ({{(30-WLW){b0[l][WLW-1]}}, b0[l]}),
      .B ({{(18-XW){a[l][XW-1]}}, a[l]}),
      .C (48'd0), .D ({b1[l], {FIELD{1'b0}}}), .PCIN (pcin),
      .ACIN (30'd0), .BCIN (18'd0), .CARRYCASCIN (1'b0), .MULTSIGNIN (1'b0),
      .OPMODE ({2'b00, FIRST ? 3'b000 : 3'b001, 2'b01, 2'b01}), .ALUMODE (4'b0000),
      .INMODE (5'b00100), .CARRYINSEL (3'b000), .CARRYIN (1'b0),
      .CEA1 (1'b0), .CEA2 (1'b1), .CEAD (1'b1), .CEALUMODE (1'b0), .CEB1 (1'b0), .CEB2 (1'b1),
      .CEC (1'b0), .CECARRYIN (1'b0), .CECTRL (1'b0), .CED (1'b1), .CEINMODE (1'b0),
      .CEM (1'b1), .CEP (1'b1),
      .RSTA (1'b0), .RSTALLCARRYIN (1'b0), .RSTALUMODE (1'b0), .RSTB (1'b0), .RSTC (1'b0),
      .RSTCTRL (1'b0), .RSTD (1'b0), .RSTINMODE (1'b0), .RSTM (1'b0), .RSTP (1'b0),
      .P (pout), .PCOUT (pc[l]), .ACOUT (), .BCOUT (), .CARRYCASCOUT (), .CARRYOUT (),
      .MULTSIGNOUT (), .OVERFLOW (), .PATTERNBDETECT (), .PATTERNDETECT (), .UNDERFLOW (),
      .XOROUT ()
    );
`else
    assign pout  = '0;
    assign pc[l] = '0;
`endif
    end
    if (l == TIC - 1) begin : g_out
      assign pl = pout;
    end
  end

  // ---- the accumulating DSPs: field k of the chain's sum, times sh, summed ----------
  logic [1:0][ACW-1:0] q;
  for (genvar k = 0; k < 2; k++) begin : g_acc
    // field 0: A = P[FIELD-1:0] sign-extended, D unused (AD = A2);
    // field 1: A = P[FIELD-1] (the low field's borrow), D = P[2*FIELD-1:FIELD]
    logic [29:0] fa;
    logic [26:0] fd;
    logic [ACW-1:0] cs;
    if (k == 0) begin : g_lo
      assign fa = {{(30-FIELD){pl[FIELD-1]}}, pl[FIELD-1:0]};
      assign fd = '0;
      assign cs = c0;
    end else begin : g_hi
      assign fa = {29'd0, pl[FIELD-1]};
      assign fd = {{(27-FIELD){pl[2*FIELD-1]}}, pl[2*FIELD-1:FIELD]};
      assign cs = c1;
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
      sb1 <= sh;                         // B1
      sb2 <= sb1;                        // B2
      m   <= ad * $signed({1'b0, sb2});  // M
      cr  <= crst ? '0 : cs;             // C (RSTC)
      wr  <= wfb;                        // OPMODE
      pr  <= (wr ? pr : 48'd0) + 48'(m) + 48'(signed'(cr));
    end
    assign q[k] = pr[ACW-1:0];
    end else begin : g_prim
`ifndef CV_NO_PRIM
    // OPMODE: X = Y = M; Z = C; W = P (accumulating) or 0.  INMODE: AD = D + A2
    // (field 1) or A2 (field 0).
    logic [47:0] pout;
    DSP48E2 #(
      .AMULTSEL ("AD"), .BMULTSEL ("B"), .A_INPUT ("DIRECT"), .B_INPUT ("DIRECT"),
      .PREADDINSEL ("A"), .USE_MULT ("MULTIPLY"), .USE_SIMD ("ONE48"),
      .USE_PATTERN_DETECT ("NO_PATDET"), .AUTORESET_PATDET ("NO_RESET"),
      .AREG (1), .ACASCREG (1), .BREG (2), .BCASCREG (2), .ADREG (1), .DREG (1),
      .MREG (1), .PREG (1), .CREG (1), .OPMODEREG (1), .ALUMODEREG (0),
      .INMODEREG (0), .CARRYINREG (0), .CARRYINSELREG (0)
    ) u_dsp (
      .CLK (clk),
      .A (fa), .B ({{(18-SHW){1'b0}}, sh}),
      .C ({{(48-ACW){cs[ACW-1]}}, cs}), .D (fd), .PCIN (48'd0),
      .ACIN (30'd0), .BCIN (18'd0), .CARRYCASCIN (1'b0), .MULTSIGNIN (1'b0),
      .OPMODE ({wfb ? 2'b01 : 2'b00, 3'b011, 2'b01, 2'b01}), .ALUMODE (4'b0000),
      .INMODE ((k == 0) ? 5'b00000 : 5'b00100), .CARRYINSEL (3'b000), .CARRYIN (1'b0),
      .CEA1 (1'b0), .CEA2 (1'b1), .CEAD (1'b1), .CEALUMODE (1'b0), .CEB1 (1'b1), .CEB2 (1'b1),
      .CEC (1'b1), .CECARRYIN (1'b0), .CECTRL (1'b1), .CED (1'b1), .CEINMODE (1'b0),
      .CEM (1'b1), .CEP (1'b1),
      .RSTA (1'b0), .RSTALLCARRYIN (1'b0), .RSTALUMODE (1'b0), .RSTB (1'b0), .RSTC (crst),
      .RSTCTRL (1'b0), .RSTD (1'b0), .RSTINMODE (1'b0), .RSTM (1'b0), .RSTP (1'b0),
      .P (pout), .PCOUT (), .ACOUT (), .BCOUT (), .CARRYCASCOUT (), .CARRYOUT (),
      .MULTSIGNOUT (), .OVERFLOW (), .PATTERNBDETECT (), .PATTERNDETECT (), .UNDERFLOW (),
      .XOROUT ()
    );
    assign q[k] = pout[ACW-1:0];
`else
    assign q[k] = '0;
`endif
    end
  end

  assign p0 = q[0];
  assign p1 = q[1];

endmodule
