// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// m8_mac — one DSP48E2 multiply-accumulate slice, P = C + A * B, with the
// accumulator kept outside (the lane's LUTRAM).  Every operand arrives from
// a register outside the slice over a long route (the MAC array spans many
// DSP columns), so it enters the DSP's own input registers (AREG = BREG = 2,
// CREG, MREG, PREG):
//
//   a (int8 B beat element, every cycle) -> B port: B1 -> B2
//   b (16-bit tap, held for a B row)     -> A port: A1 -> A2 (b_ce)
//   M  = A2 * B2 -> MREG                   c -> CREG (c_rst: 0 on a run's first row)
//   P  = CREG + MREG -> PREG               (40-bit, wraps as int8_spec's accumulator)
//
// The B beat element is shared by the 4 MACs of a beat lane, so it goes to
// the 18-bit B port; the tap (x · 2^(7 - δ), or an int16 A) is sign-extended
// to 19 bits, which only the A port takes.  |product| < 2^22, so the 40 bits
// of P that are kept wrap exactly as the 48-bit P register does.
//
// Latency: a / b at cycle t -> M register at the end of t + 2; c at t -> C
// register at the end of t; P = C + M at the end of the next cycle.
// ---------------------------------------------------------------------------
module m8_mac
  import m8_pkg::*;
(
  input  logic                   clk,
  input  logic signed [7:0]      a,
  input  logic signed [15:0]     b,
  input  logic                   b_ce,       // A2 enable (A1 loads every cycle)
  input  logic signed [ACCW-1:0] c,
  input  logic                   c_rst,      // CREG synchronous reset (RSTC)
  output logic signed [ACCW-1:0] p
);
  (* use_dsp = "yes" *) logic signed [7:0] a1, a2;
  logic signed [18:0] b1, b2;
  logic signed [ACCW-1:0] m_r, c_r, p_r;

  always_ff @(posedge clk) begin
    a1 <= a;
    a2 <= a1;
    b1 <= 19'(b);
    if (b_ce) b2 <= b1;
    m_r <= ACCW'(a2 * b2);
    if (c_rst) c_r <= '0;
    else       c_r <= c;
    p_r <= c_r + m_r;
  end

  assign p = p_r;

endmodule
