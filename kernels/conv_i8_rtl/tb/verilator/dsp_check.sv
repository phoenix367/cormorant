// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// dsp_check — the behavioural cv8_mac_chain against the DSP48E2 primitives
// (Vivado's unisim simulation model), on the same stimulus: the 9-bit patch
// lanes (two chains of 16), the two channels' int8 weight lanes, the block shifts
// (one per chain and field), the 40-bit seeds and the two window sums of ConvKernel8's
// packed pair.
module dsp_check
  import cv8_pkg::*;
(
  input  logic                    clk,
  input  logic [LN-1:0][XW-1:0]   a,
  input  logic [LN-1:0][WLW-1:0]  b0,
  input  logic [LN-1:0][WLW-1:0]  b1,
  input  logic [SHW-1:0]          sha,
  input  logic [SHW-1:0]          shha,
  input  logic [SHW-1:0]          shb,
  input  logic [SHW-1:0]          shhb,
  input  logic [ACW-1:0]          c0,
  input  logic [ACW-1:0]          c1,
  input  logic                    crst,
  input  logic                    wfb,
  output logic [ACW-1:0]          p0_beh,
  output logic [ACW-1:0]          p1_beh,
  output logic [ACW-1:0]          p0_prim,
  output logic [ACW-1:0]          p1_prim
);
  glbl glbl ();
  cv8_mac_chain #(.PRIM (1'b0)) u_beh  (.clk, .a, .b0, .b1, .sha, .shha, .shb, .shhb, .c0, .c1, .crst, .wfb,
                                        .p0 (p0_beh), .p1 (p1_beh));
  cv8_mac_chain #(.PRIM (1'b1)) u_prim (.clk, .a, .b0, .b1, .sha, .shha, .shb, .shhb, .c0, .c1, .crst, .wfb,
                                        .p0 (p0_prim), .p1 (p1_prim));
endmodule
