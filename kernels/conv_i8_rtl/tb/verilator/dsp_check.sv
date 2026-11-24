// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// dsp_check — the behavioural cv8_mac_chain against the DSP48E2 primitive
// (Vivado's unisim simulation model), on the same stimulus: the 16-bit patch
// lanes, the int8 weight lanes, the 40-bit seed and sum of ConvKernel8.
module dsp_check
  import cv8_pkg::*;
(
  input  logic                 clk,
  input  logic [TIC-1:0][15:0] a,
  input  logic [TIC-1:0][WLW-1:0] b,
  input  logic [ACW-1:0]       c,
  input  logic                 wfb,
  output logic [ACW-1:0]       p_beh,
  output logic [ACW-1:0]       p_prim
);
  glbl glbl ();
  cv8_mac_chain #(.PRIM (1'b0)) u_beh  (.clk, .a, .b, .c, .wfb, .p (p_beh));
  cv8_mac_chain #(.PRIM (1'b1)) u_prim (.clk, .a, .b, .c, .wfb, .p (p_prim));
endmodule
