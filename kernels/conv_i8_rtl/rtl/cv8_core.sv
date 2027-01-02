// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_core — ConvKernel8, the 8-bit ConvKernel (doc/plans/INT8_PLAN.md §10.3):
// a fork of the RTL ConvKernel (kernels/conv_rtl) with its ports and register
// map plus fmt / xpad / d; 1024 MAC/cycle: 2 pixels x 16 output x 32 input
// channels (a sweep's lane tile is two of the layout's 16-channel tiles,
// §11.10 step 2); int8 weights, two output channels per DSP; int8
// (static or blocked) x, each pixel's 16-term sums shifted by its block's
// 7 - δ, or an int16 x as two sweeps per channel tile (its high, then its low
// bytes; §10.6); or int16 weights (fmt b5, §11.5: P4) as two int8 planes per
// tap, each tap two instants of the window (the high plane at 15 - δ), or with
// at most 8 output channels both planes in one instant on a DSP's two fields;
// or int8 weights blocked like an activation (fmt b6, §11.11: P4's int8 A, a δ
// per 32 bytes of a channel's weight row, read beside the weights, its code
// 7 - δ added to x's in the accumulating DSPs); 40-bit accumulators,
// per-channel {bias, shift} records, int8 or int16 y — bit-exact with int8_spec.  GEMV-shaped jobs (1 x kw at stride kw, P4's LLM
// linears and the LM head) read x through both read ports past the line
// buffer: the x stream (j.xs).  ConvKernel8.v is the Verilog-2001 IP top level
// around it.
//
//   ctrl ─► config ─► sweep sequencer ─┬► x loader (gmem0) ─► column FIFO ─► patch producer ─┐
//                                      │   └ x stream (gmem0 + gmem1) ─► beats ─► patch FIFO ┤
//                                      ├► weight loader (gmem1) ─────────────────────────────┤
//                                      ├► engine: weight cache, MAC grid, accumulators ◄──────┘ ◄─ bias (gmem2)
//                                      └► (fill / issue)        └► drain ─► y writer (gmem3)
// ---------------------------------------------------------------------------
module cv8_core
  import cv8_pkg::*;
#(
  // the build's configuration (doc/plans/CONV8_WIDE_PLAN.md §3): bytes per data word on gmem0, gmem1
  // and gmem3 (the bias port stays 16), output pixels per grid instant, an
  // accumulator bank per pixel (1: windows of n_pos instants; 0: one bank, at least NPIX),
  // and chunks of balanced height (1: the rows split evenly; 0: full chunks, then the rest)
  parameter int XB                         = 16,
  parameter int NPIX                       = 2,
  parameter int PBANK                      = 0,
  parameter int CBAL                       = 0,
  parameter int C_S_AXI_CTRL_DATA_WIDTH    = 32,
  parameter int C_S_AXI_CTRL_ADDR_WIDTH    = 9,
  parameter int C_M_AXI_GMEM0_ID_WIDTH    = 1,
  parameter int C_M_AXI_GMEM0_ADDR_WIDTH  = 64,
  parameter int C_M_AXI_GMEM0_DATA_WIDTH  = 8 * XB,
  parameter int C_M_AXI_GMEM0_AWUSER_WIDTH= 1,
  parameter int C_M_AXI_GMEM0_ARUSER_WIDTH= 1,
  parameter int C_M_AXI_GMEM0_WUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM0_RUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM0_BUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM0_USER_VALUE  = 0,
  parameter int C_M_AXI_GMEM0_PROT_VALUE  = 0,
  parameter int C_M_AXI_GMEM0_CACHE_VALUE = 3,
  parameter int C_M_AXI_GMEM1_ID_WIDTH    = 1,
  parameter int C_M_AXI_GMEM1_ADDR_WIDTH  = 64,
  parameter int C_M_AXI_GMEM1_DATA_WIDTH  = 8 * XB,
  parameter int C_M_AXI_GMEM1_AWUSER_WIDTH= 1,
  parameter int C_M_AXI_GMEM1_ARUSER_WIDTH= 1,
  parameter int C_M_AXI_GMEM1_WUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM1_RUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM1_BUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM1_USER_VALUE  = 0,
  parameter int C_M_AXI_GMEM1_PROT_VALUE  = 0,
  parameter int C_M_AXI_GMEM1_CACHE_VALUE = 3,
  parameter int C_M_AXI_GMEM2_ID_WIDTH    = 1,
  parameter int C_M_AXI_GMEM2_ADDR_WIDTH  = 64,
  parameter int C_M_AXI_GMEM2_DATA_WIDTH  = 128,
  parameter int C_M_AXI_GMEM2_AWUSER_WIDTH= 1,
  parameter int C_M_AXI_GMEM2_ARUSER_WIDTH= 1,
  parameter int C_M_AXI_GMEM2_WUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM2_RUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM2_BUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM2_USER_VALUE  = 0,
  parameter int C_M_AXI_GMEM2_PROT_VALUE  = 0,
  parameter int C_M_AXI_GMEM2_CACHE_VALUE = 3,
  parameter int C_M_AXI_GMEM3_ID_WIDTH    = 1,
  parameter int C_M_AXI_GMEM3_ADDR_WIDTH  = 64,
  parameter int C_M_AXI_GMEM3_DATA_WIDTH  = 8 * XB,
  parameter int C_M_AXI_GMEM3_AWUSER_WIDTH= 1,
  parameter int C_M_AXI_GMEM3_ARUSER_WIDTH= 1,
  parameter int C_M_AXI_GMEM3_WUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM3_RUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM3_BUSER_WIDTH = 1,
  parameter int C_M_AXI_GMEM3_USER_VALUE  = 0,
  parameter int C_M_AXI_GMEM3_PROT_VALUE  = 0,
  parameter int C_M_AXI_GMEM3_CACHE_VALUE = 3
) (
  input  logic ap_clk,
  input  logic ap_rst_n,

  // gmem0: x (read only)
  output logic                                  m_axi_gmem0_AWVALID,
  input  logic                                  m_axi_gmem0_AWREADY,
  output logic [C_M_AXI_GMEM0_ADDR_WIDTH-1:0]   m_axi_gmem0_AWADDR,
  output logic [C_M_AXI_GMEM0_ID_WIDTH-1:0]     m_axi_gmem0_AWID,
  output logic [7:0]                            m_axi_gmem0_AWLEN,
  output logic [2:0]                            m_axi_gmem0_AWSIZE,
  output logic [1:0]                            m_axi_gmem0_AWBURST,
  output logic [1:0]                            m_axi_gmem0_AWLOCK,
  output logic [3:0]                            m_axi_gmem0_AWCACHE,
  output logic [2:0]                            m_axi_gmem0_AWPROT,
  output logic [3:0]                            m_axi_gmem0_AWQOS,
  output logic [3:0]                            m_axi_gmem0_AWREGION,
  output logic [C_M_AXI_GMEM0_AWUSER_WIDTH-1:0] m_axi_gmem0_AWUSER,
  output logic                                  m_axi_gmem0_WVALID,
  input  logic                                  m_axi_gmem0_WREADY,
  output logic [C_M_AXI_GMEM0_DATA_WIDTH-1:0]   m_axi_gmem0_WDATA,
  output logic [C_M_AXI_GMEM0_DATA_WIDTH/8-1:0] m_axi_gmem0_WSTRB,
  output logic                                  m_axi_gmem0_WLAST,
  output logic [C_M_AXI_GMEM0_ID_WIDTH-1:0]     m_axi_gmem0_WID,
  output logic [C_M_AXI_GMEM0_WUSER_WIDTH-1:0]  m_axi_gmem0_WUSER,
  output logic                                  m_axi_gmem0_ARVALID,
  input  logic                                  m_axi_gmem0_ARREADY,
  output logic [C_M_AXI_GMEM0_ADDR_WIDTH-1:0]   m_axi_gmem0_ARADDR,
  output logic [C_M_AXI_GMEM0_ID_WIDTH-1:0]     m_axi_gmem0_ARID,
  output logic [7:0]                            m_axi_gmem0_ARLEN,
  output logic [2:0]                            m_axi_gmem0_ARSIZE,
  output logic [1:0]                            m_axi_gmem0_ARBURST,
  output logic [1:0]                            m_axi_gmem0_ARLOCK,
  output logic [3:0]                            m_axi_gmem0_ARCACHE,
  output logic [2:0]                            m_axi_gmem0_ARPROT,
  output logic [3:0]                            m_axi_gmem0_ARQOS,
  output logic [3:0]                            m_axi_gmem0_ARREGION,
  output logic [C_M_AXI_GMEM0_ARUSER_WIDTH-1:0] m_axi_gmem0_ARUSER,
  input  logic                                  m_axi_gmem0_RVALID,
  output logic                                  m_axi_gmem0_RREADY,
  input  logic [C_M_AXI_GMEM0_DATA_WIDTH-1:0]   m_axi_gmem0_RDATA,
  input  logic                                  m_axi_gmem0_RLAST,
  input  logic [C_M_AXI_GMEM0_ID_WIDTH-1:0]     m_axi_gmem0_RID,
  input  logic [C_M_AXI_GMEM0_RUSER_WIDTH-1:0]  m_axi_gmem0_RUSER,
  input  logic [1:0]                            m_axi_gmem0_RRESP,
  input  logic                                  m_axi_gmem0_BVALID,
  output logic                                  m_axi_gmem0_BREADY,
  input  logic [1:0]                            m_axi_gmem0_BRESP,
  input  logic [C_M_AXI_GMEM0_ID_WIDTH-1:0]     m_axi_gmem0_BID,
  input  logic [C_M_AXI_GMEM0_BUSER_WIDTH-1:0]  m_axi_gmem0_BUSER,

  // gmem1: weight (read only)
  output logic                                  m_axi_gmem1_AWVALID,
  input  logic                                  m_axi_gmem1_AWREADY,
  output logic [C_M_AXI_GMEM1_ADDR_WIDTH-1:0]   m_axi_gmem1_AWADDR,
  output logic [C_M_AXI_GMEM1_ID_WIDTH-1:0]     m_axi_gmem1_AWID,
  output logic [7:0]                            m_axi_gmem1_AWLEN,
  output logic [2:0]                            m_axi_gmem1_AWSIZE,
  output logic [1:0]                            m_axi_gmem1_AWBURST,
  output logic [1:0]                            m_axi_gmem1_AWLOCK,
  output logic [3:0]                            m_axi_gmem1_AWCACHE,
  output logic [2:0]                            m_axi_gmem1_AWPROT,
  output logic [3:0]                            m_axi_gmem1_AWQOS,
  output logic [3:0]                            m_axi_gmem1_AWREGION,
  output logic [C_M_AXI_GMEM1_AWUSER_WIDTH-1:0] m_axi_gmem1_AWUSER,
  output logic                                  m_axi_gmem1_WVALID,
  input  logic                                  m_axi_gmem1_WREADY,
  output logic [C_M_AXI_GMEM1_DATA_WIDTH-1:0]   m_axi_gmem1_WDATA,
  output logic [C_M_AXI_GMEM1_DATA_WIDTH/8-1:0] m_axi_gmem1_WSTRB,
  output logic                                  m_axi_gmem1_WLAST,
  output logic [C_M_AXI_GMEM1_ID_WIDTH-1:0]     m_axi_gmem1_WID,
  output logic [C_M_AXI_GMEM1_WUSER_WIDTH-1:0]  m_axi_gmem1_WUSER,
  output logic                                  m_axi_gmem1_ARVALID,
  input  logic                                  m_axi_gmem1_ARREADY,
  output logic [C_M_AXI_GMEM1_ADDR_WIDTH-1:0]   m_axi_gmem1_ARADDR,
  output logic [C_M_AXI_GMEM1_ID_WIDTH-1:0]     m_axi_gmem1_ARID,
  output logic [7:0]                            m_axi_gmem1_ARLEN,
  output logic [2:0]                            m_axi_gmem1_ARSIZE,
  output logic [1:0]                            m_axi_gmem1_ARBURST,
  output logic [1:0]                            m_axi_gmem1_ARLOCK,
  output logic [3:0]                            m_axi_gmem1_ARCACHE,
  output logic [2:0]                            m_axi_gmem1_ARPROT,
  output logic [3:0]                            m_axi_gmem1_ARQOS,
  output logic [3:0]                            m_axi_gmem1_ARREGION,
  output logic [C_M_AXI_GMEM1_ARUSER_WIDTH-1:0] m_axi_gmem1_ARUSER,
  input  logic                                  m_axi_gmem1_RVALID,
  output logic                                  m_axi_gmem1_RREADY,
  input  logic [C_M_AXI_GMEM1_DATA_WIDTH-1:0]   m_axi_gmem1_RDATA,
  input  logic                                  m_axi_gmem1_RLAST,
  input  logic [C_M_AXI_GMEM1_ID_WIDTH-1:0]     m_axi_gmem1_RID,
  input  logic [C_M_AXI_GMEM1_RUSER_WIDTH-1:0]  m_axi_gmem1_RUSER,
  input  logic [1:0]                            m_axi_gmem1_RRESP,
  input  logic                                  m_axi_gmem1_BVALID,
  output logic                                  m_axi_gmem1_BREADY,
  input  logic [1:0]                            m_axi_gmem1_BRESP,
  input  logic [C_M_AXI_GMEM1_ID_WIDTH-1:0]     m_axi_gmem1_BID,
  input  logic [C_M_AXI_GMEM1_BUSER_WIDTH-1:0]  m_axi_gmem1_BUSER,

  // gmem2: bias (read only)
  output logic                                  m_axi_gmem2_AWVALID,
  input  logic                                  m_axi_gmem2_AWREADY,
  output logic [C_M_AXI_GMEM2_ADDR_WIDTH-1:0]   m_axi_gmem2_AWADDR,
  output logic [C_M_AXI_GMEM2_ID_WIDTH-1:0]     m_axi_gmem2_AWID,
  output logic [7:0]                            m_axi_gmem2_AWLEN,
  output logic [2:0]                            m_axi_gmem2_AWSIZE,
  output logic [1:0]                            m_axi_gmem2_AWBURST,
  output logic [1:0]                            m_axi_gmem2_AWLOCK,
  output logic [3:0]                            m_axi_gmem2_AWCACHE,
  output logic [2:0]                            m_axi_gmem2_AWPROT,
  output logic [3:0]                            m_axi_gmem2_AWQOS,
  output logic [3:0]                            m_axi_gmem2_AWREGION,
  output logic [C_M_AXI_GMEM2_AWUSER_WIDTH-1:0] m_axi_gmem2_AWUSER,
  output logic                                  m_axi_gmem2_WVALID,
  input  logic                                  m_axi_gmem2_WREADY,
  output logic [C_M_AXI_GMEM2_DATA_WIDTH-1:0]   m_axi_gmem2_WDATA,
  output logic [C_M_AXI_GMEM2_DATA_WIDTH/8-1:0] m_axi_gmem2_WSTRB,
  output logic                                  m_axi_gmem2_WLAST,
  output logic [C_M_AXI_GMEM2_ID_WIDTH-1:0]     m_axi_gmem2_WID,
  output logic [C_M_AXI_GMEM2_WUSER_WIDTH-1:0]  m_axi_gmem2_WUSER,
  output logic                                  m_axi_gmem2_ARVALID,
  input  logic                                  m_axi_gmem2_ARREADY,
  output logic [C_M_AXI_GMEM2_ADDR_WIDTH-1:0]   m_axi_gmem2_ARADDR,
  output logic [C_M_AXI_GMEM2_ID_WIDTH-1:0]     m_axi_gmem2_ARID,
  output logic [7:0]                            m_axi_gmem2_ARLEN,
  output logic [2:0]                            m_axi_gmem2_ARSIZE,
  output logic [1:0]                            m_axi_gmem2_ARBURST,
  output logic [1:0]                            m_axi_gmem2_ARLOCK,
  output logic [3:0]                            m_axi_gmem2_ARCACHE,
  output logic [2:0]                            m_axi_gmem2_ARPROT,
  output logic [3:0]                            m_axi_gmem2_ARQOS,
  output logic [3:0]                            m_axi_gmem2_ARREGION,
  output logic [C_M_AXI_GMEM2_ARUSER_WIDTH-1:0] m_axi_gmem2_ARUSER,
  input  logic                                  m_axi_gmem2_RVALID,
  output logic                                  m_axi_gmem2_RREADY,
  input  logic [C_M_AXI_GMEM2_DATA_WIDTH-1:0]   m_axi_gmem2_RDATA,
  input  logic                                  m_axi_gmem2_RLAST,
  input  logic [C_M_AXI_GMEM2_ID_WIDTH-1:0]     m_axi_gmem2_RID,
  input  logic [C_M_AXI_GMEM2_RUSER_WIDTH-1:0]  m_axi_gmem2_RUSER,
  input  logic [1:0]                            m_axi_gmem2_RRESP,
  input  logic                                  m_axi_gmem2_BVALID,
  output logic                                  m_axi_gmem2_BREADY,
  input  logic [1:0]                            m_axi_gmem2_BRESP,
  input  logic [C_M_AXI_GMEM2_ID_WIDTH-1:0]     m_axi_gmem2_BID,
  input  logic [C_M_AXI_GMEM2_BUSER_WIDTH-1:0]  m_axi_gmem2_BUSER,

  // gmem3: y (write only)
  output logic                                  m_axi_gmem3_AWVALID,
  input  logic                                  m_axi_gmem3_AWREADY,
  output logic [C_M_AXI_GMEM3_ADDR_WIDTH-1:0]   m_axi_gmem3_AWADDR,
  output logic [C_M_AXI_GMEM3_ID_WIDTH-1:0]     m_axi_gmem3_AWID,
  output logic [7:0]                            m_axi_gmem3_AWLEN,
  output logic [2:0]                            m_axi_gmem3_AWSIZE,
  output logic [1:0]                            m_axi_gmem3_AWBURST,
  output logic [1:0]                            m_axi_gmem3_AWLOCK,
  output logic [3:0]                            m_axi_gmem3_AWCACHE,
  output logic [2:0]                            m_axi_gmem3_AWPROT,
  output logic [3:0]                            m_axi_gmem3_AWQOS,
  output logic [3:0]                            m_axi_gmem3_AWREGION,
  output logic [C_M_AXI_GMEM3_AWUSER_WIDTH-1:0] m_axi_gmem3_AWUSER,
  output logic                                  m_axi_gmem3_WVALID,
  input  logic                                  m_axi_gmem3_WREADY,
  output logic [C_M_AXI_GMEM3_DATA_WIDTH-1:0]   m_axi_gmem3_WDATA,
  output logic [C_M_AXI_GMEM3_DATA_WIDTH/8-1:0] m_axi_gmem3_WSTRB,
  output logic                                  m_axi_gmem3_WLAST,
  output logic [C_M_AXI_GMEM3_ID_WIDTH-1:0]     m_axi_gmem3_WID,
  output logic [C_M_AXI_GMEM3_WUSER_WIDTH-1:0]  m_axi_gmem3_WUSER,
  output logic                                  m_axi_gmem3_ARVALID,
  input  logic                                  m_axi_gmem3_ARREADY,
  output logic [C_M_AXI_GMEM3_ADDR_WIDTH-1:0]   m_axi_gmem3_ARADDR,
  output logic [C_M_AXI_GMEM3_ID_WIDTH-1:0]     m_axi_gmem3_ARID,
  output logic [7:0]                            m_axi_gmem3_ARLEN,
  output logic [2:0]                            m_axi_gmem3_ARSIZE,
  output logic [1:0]                            m_axi_gmem3_ARBURST,
  output logic [1:0]                            m_axi_gmem3_ARLOCK,
  output logic [3:0]                            m_axi_gmem3_ARCACHE,
  output logic [2:0]                            m_axi_gmem3_ARPROT,
  output logic [3:0]                            m_axi_gmem3_ARQOS,
  output logic [3:0]                            m_axi_gmem3_ARREGION,
  output logic [C_M_AXI_GMEM3_ARUSER_WIDTH-1:0] m_axi_gmem3_ARUSER,
  input  logic                                  m_axi_gmem3_RVALID,
  output logic                                  m_axi_gmem3_RREADY,
  input  logic [C_M_AXI_GMEM3_DATA_WIDTH-1:0]   m_axi_gmem3_RDATA,
  input  logic                                  m_axi_gmem3_RLAST,
  input  logic [C_M_AXI_GMEM3_ID_WIDTH-1:0]     m_axi_gmem3_RID,
  input  logic [C_M_AXI_GMEM3_RUSER_WIDTH-1:0]  m_axi_gmem3_RUSER,
  input  logic [1:0]                            m_axi_gmem3_RRESP,
  input  logic                                  m_axi_gmem3_BVALID,
  output logic                                  m_axi_gmem3_BREADY,
  input  logic [1:0]                            m_axi_gmem3_BRESP,
  input  logic [C_M_AXI_GMEM3_ID_WIDTH-1:0]     m_axi_gmem3_BID,
  input  logic [C_M_AXI_GMEM3_BUSER_WIDTH-1:0]  m_axi_gmem3_BUSER,

  // AXI4-Lite control
  input  logic                                  s_axi_ctrl_AWVALID,
  output logic                                  s_axi_ctrl_AWREADY,
  input  logic [C_S_AXI_CTRL_ADDR_WIDTH-1:0]    s_axi_ctrl_AWADDR,
  input  logic                                  s_axi_ctrl_WVALID,
  output logic                                  s_axi_ctrl_WREADY,
  input  logic [C_S_AXI_CTRL_DATA_WIDTH-1:0]    s_axi_ctrl_WDATA,
  input  logic [C_S_AXI_CTRL_DATA_WIDTH/8-1:0]  s_axi_ctrl_WSTRB,
  input  logic                                  s_axi_ctrl_ARVALID,
  output logic                                  s_axi_ctrl_ARREADY,
  input  logic [C_S_AXI_CTRL_ADDR_WIDTH-1:0]    s_axi_ctrl_ARADDR,
  output logic                                  s_axi_ctrl_RVALID,
  input  logic                                  s_axi_ctrl_RREADY,
  output logic [C_S_AXI_CTRL_DATA_WIDTH-1:0]    s_axi_ctrl_RDATA,
  output logic [1:0]                            s_axi_ctrl_RRESP,
  output logic                                  s_axi_ctrl_BVALID,
  input  logic                                  s_axi_ctrl_BREADY,
  output logic [1:0]                            s_axi_ctrl_BRESP,
  output logic                                  interrupt
);

  // The configuration (doc/plans/CONV8_WIDE_PLAN.md §3): NPIX output pixels per
  // grid instant, a power of two; the x stream's pixel group (NPIX columns of kw
  // bytes, kw <= 4) lies in one memory word.  The units take XB = 16 until the
  // memory words are generalised (§4 R3); the data ports' widths follow XB.
  localparam int LPX = $clog2(NPIX);
  // the ports wider than 16 bytes (the card's configuration, §5): its timing
  // stages (§6 E4) — the KV260's XB = 16 elaborates without them
  localparam bit WIDE = (XB > 16);
  if (XB < 16 || XB > 64 || (1 << $clog2(XB)) != XB) begin : g_cfg_check
    $error("cv8_core: XB = %0d: 16, 32 or 64", XB);
  end
  if (NPIX < 2 || (1 << LPX) != NPIX || 4 * NPIX > XB) begin : g_npix_check
    $error("cv8_core: NPIX = %0d: a power of two from 2 to XB / 4", NPIX);
  end
  if (C_M_AXI_GMEM0_DATA_WIDTH != 8 * XB || C_M_AXI_GMEM1_DATA_WIDTH != 8 * XB ||
      C_M_AXI_GMEM3_DATA_WIDTH != 8 * XB || C_M_AXI_GMEM2_DATA_WIDTH != 128) begin : g_width_check
    $error("cv8_core: gmem0, gmem1 and gmem3 are 8 * XB bits wide, gmem2 128");
  end

  // ===========================================================================
  // Control slave and the job's registers
  // ===========================================================================
  // the reset, registered (the block design's reset drives the four
  // kernels): one copy for the control slave, one for the rest (the units
  // take their own copies of urst)
  // keep: the four kernels' copies are equivalent registers, and the block
  // design's global synthesis would otherwise merge them (FMAX_250_PLAN)
  logic        clk;
  (* keep = "true" *) logic rst;
  (* keep = "true", max_fanout = 128 *) logic rst_c;
  assign clk = ap_clk;
  always_ff @(posedge clk) begin
    rst   <= !ap_rst_n;
    rst_c <= !ap_rst_n;
  end

  logic        ap_start, ap_done, ap_idle, ap_ready;
  logic [63:0] r_x, r_w, r_b, r_y;
  logic [31:0] r_batch, r_in_ch, r_in_h, r_in_w, r_out_ch, r_out_h, r_out_w, r_kh, r_kw;
  logic [31:0] r_sh, r_sw, r_dh, r_dw, r_pt, r_pl, r_has_bias, r_dwm;
  logic [31:0] r_ycs, r_ycn, r_ygs, r_fmt, r_xpad;
  logic [63:0] r_d, r_dy, r_wd;

  cv8_ctrl_s_axi u_ctrl (
    .clk, .rst (rst_c),
    .awvalid (s_axi_ctrl_AWVALID), .awready (s_axi_ctrl_AWREADY), .awaddr (s_axi_ctrl_AWADDR),
    .wvalid  (s_axi_ctrl_WVALID),  .wready  (s_axi_ctrl_WREADY),  .wdata  (s_axi_ctrl_WDATA),
    .wstrb   (s_axi_ctrl_WSTRB),
    .bvalid  (s_axi_ctrl_BVALID),  .bready  (s_axi_ctrl_BREADY),  .bresp  (s_axi_ctrl_BRESP),
    .arvalid (s_axi_ctrl_ARVALID), .arready (s_axi_ctrl_ARREADY), .araddr (s_axi_ctrl_ARADDR),
    .rvalid  (s_axi_ctrl_RVALID),  .rready  (s_axi_ctrl_RREADY),  .rdata  (s_axi_ctrl_RDATA),
    .rresp   (s_axi_ctrl_RRESP),
    .interrupt,
    .ap_start, .ap_done, .ap_ready, .ap_idle,
    .x (r_x), .weight (r_w), .bias (r_b), .y (r_y), .batch (r_batch), .in_ch (r_in_ch),
    .in_h (r_in_h), .in_w (r_in_w), .out_ch (r_out_ch), .out_h (r_out_h), .out_w (r_out_w),
    .kh (r_kh), .kw (r_kw), .stride_h (r_sh), .stride_w (r_sw), .dilation_h (r_dh),
    .dilation_w (r_dw), .pad_top (r_pt), .pad_left (r_pl), .has_bias (r_has_bias),
    .is_depthwise (r_dwm), .y_cs (r_ycs), .y_cn (r_ycn), .y_gs (r_ygs),
    .fmt (r_fmt), .xpad (r_xpad), .d (r_d), .dy (r_dy), .wd (r_wd)
  );

  // ===========================================================================
  // Job configuration (the HLS compute_conv_geometry): the contract, the
  // products the sweeps need (one pipelined multiplier: operands registered
  // in cycle i, product in mp3 in cycle i + 3), and three divisions — the
  // chunk height, the ow-tile width and the m-group residency cap.
  // ===========================================================================
  typedef enum logic [3:0] {T_IDLE, T_PA, T_PB, T_DIV, T_GEO, T_GEO2, T_BAL, T_PC, T_SEQ, T_WAIT, T_DONE} tst_t;
  tst_t        tstate;
  logic [3:0]  ci;
  job_t        j;
  logic [31:0] q_batch, q_in_ch, q_in_h, q_in_w, q_out_ch, q_out_h, q_out_w;
  logic [31:0] q_sh, q_sw, q_dh, q_dw, q_pt, q_pl;
  logic [2:0]  q_kh, q_kw;
  logic        q_bias, q_dwm, q_kh_ok, q_kw_ok;
  logic [WA-1:0] q_x, q_w, q_b, q_y, q_d, q_dy, q_wd;
  logic [31:0] q_ycs, q_ycn, q_ygs;
  logic [1:0]  q_xfmt;
  logic        q_y16, q_yblk, q_ycblk, q_w16, q_wblk, q_wbr;
  logic        w16_bad;                    // int16 weights outside their contract
  logic        wb_bad;                     // blocked weights outside theirs
  logic [15:0] q_xpad;
  logic [31:0] d_img, dy_img;
  logic [31:0] ma, mb, ma_q, mb_q, mp1, mp2, mp3;
  logic [31:0] in_hw, out_hw, row_words, lastw, reach_h, reach_w, n_pos, ch_in, ch_out, pmw;
  logic [31:0] per_sh, per_ow, owpt_sw, owpt_mt, gstep_q;
  // for the sweep sequencer: reach_w - pad_left, the last input column of
  // the first ow-tile and of the last one, in_w - 1
  logic [31:0] q_rpl, q_iwe0, q_iwl, q_inw1;
  logic [12:0] per;                        // output rows per chunk
  logic [16:0] geo_p;                      // per before the line-buffer cap
  logic [8:0]  owpt;                       // output columns per ow-tile (the x stream's up to 256)
  logic [6:0]  m_tiles, ic_tiles;
  logic [5:0]  lt_tiles;                   // lane tiles: ceil(in_ch / LN)
  logic [2:0]  mtpg;                       // m-tiles per group
  logic        job_start, start_q, urst, seq_done, all_idle;
  logic        idle_q, wait_q;             // all_idle and T_WAIT, a cycle late (WIDE)
  logic        urst_s;                     // the sweep sequencer's reset

  // registers: the tile counts a cycle after the q_* registers, mtpg two
  // (first used in T_PA cycle 2, T_PB, T_PC)
  always_ff @(posedge clk) begin
    m_tiles   <= 7'((q_out_ch + 32'd15) >> 4);
    ic_tiles  <= 7'((q_in_ch + 32'd15) >> 4);
    lt_tiles  <= 6'((q_in_ch + 32'(LN - 1)) >> $clog2(LN));
    mtpg      <= (m_tiles > 7'(MPG)) ? 3'(MPG) : m_tiles[2:0];
  end

  // T_GEO's operands, registered (reach_w holds from T_PA, q_out_w from T_IDLE):
  // the window wider than the line buffer; out_w as a 7-bit cap (from 128 on,
  // no ow-tile reaches it)
  logic       rw_big;
  logic [6:0] ow_cap;
  always_ff @(posedge clk) begin
    rw_big <= (reach_w >= 32'(LBC) - 32'd1);
    ow_cap <= (q_out_w < 32'd128) ? 7'(q_out_w) : 7'd127;
  end

  // The x stream (xs: x read through both ports past the line buffer, every
  // column used once) and the paired planes (pr), from the latched registers —
  // registered in steps, valid from T_PA's fourth cycle (m_tiles is a cycle
  // behind the q_* registers), used from T_GEO on:
  //   xs: standard, 1 x kw with kw in {1, 2, 4} at stride (1, kw), dilation 1, no
  //       padding, every row of whole words (in_w a multiple of 16, so with x and
  //       d word addresses every row run starts on a word), the output inside the
  //       input, an int8 x, and the engine taking a beat at least every second
  //       instant: one m-tile, or two with int8 weights and kw > 1 (a beat serves
  //       g_n m-tiles, two instants with unpaired int16 weights or kw = 1; where
  //       it serves more the line buffer keeps up, and the weight slabs would
  //       share gmem1 with x for nothing); with ports of XB > 16 bytes up to one
  //       m-group (MPG m-tiles: the weights stay resident, and the line buffer's
  //       column a cycle is below the grid's NPIX);
  //   pr: int16 weights with at most 8 output channels (one m-tile of 8 pairs).
  // Its ow-tile is the whole output row, or XS_ROW bytes of the input row.
  // With ports of XB > 16 bytes the x stream reads XB-byte words: x, its rows
  // and (blocked x) the δ plane on XB-byte boundaries too (xs_al), else the
  // line buffer reads the job.
  logic       q_xs, q_pr, xs_kw, xs_geo, xs_win, xs_al;
  if (XB > 16) begin : g_xs_al
    localparam int LW = $clog2(XB) - 4;
    always_ff @(posedge clk)
      xs_al <= (q_in_w[LW+3:4] == '0) && (q_x[LW-1:0] == '0) && ((q_xfmt != 2'd1) || (q_d[LW-1:0] == '0));
  end else begin : g_xs_al16
    assign xs_al = 1'b1;
  end
  logic [1:0] q_kwl;
  logic [8:0] xs_cap;
  always_ff @(posedge clk) begin
    q_kwl  <= (q_kw == 3'd4) ? 2'd2 : (q_kw == 3'd2) ? 2'd1 : 2'd0;
    xs_kw  <= (q_kw == 3'd1) || (q_kw == 3'd2) || (q_kw == 3'd4);
    xs_geo <= !q_dwm && (q_kh == 3'd1) && (q_sw == {29'b0, q_kw}) && ((q_kw == 3'd1) || (q_dw == 32'd1)) &&
              (q_pt == '0) && (q_pl == '0) && (q_sh == 32'd1) && (q_in_w[3:0] == 4'd0) &&
              (q_out_h <= q_in_h) && (q_xfmt != 2'd2);
    xs_win <= ((q_out_w << q_kwl) <= q_in_w);
    q_xs   <= xs_kw && xs_geo && xs_win && xs_al &&
              ((m_tiles == 7'd1) || (m_tiles == 7'd2 && q_kw != 3'd1 && !q_w16) ||
               (XB > 16 && m_tiles <= 7'(MPG)));
    q_pr   <= q_w16 && (q_out_ch <= 32'd8);
    xs_cap <= (q_out_w < (32'(XS_ROW) >> q_kwl)) ? 9'(q_out_w) : 9'(XS_ROW >> q_kwl);
  end

  always_ff @(posedge clk) begin
    ma_q <= ma;
    mb_q <= mb;
    mp1  <= ma_q * mb_q;
    mp2  <= mp1;
    mp3  <= mp2;
  end

  always_comb begin
    ma = '0; mb = '0;
    case (tstate)
      T_PA: case (ci)
        4'd0: begin ma = q_in_h;                   mb = q_in_w;               end
        4'd1: begin ma = q_out_h;                  mb = q_out_w;              end
        4'd2: begin ma = q_out_w;                  mb = {25'b0, m_tiles};     end
        4'd3: begin ma = q_out_w - 32'd1;          mb = q_sw;                 end
        4'd4: begin ma = {29'b0, q_kh} - 32'd1;    mb = q_dh;                 end
        4'd5: begin ma = {29'b0, q_kw} - 32'd1;    mb = q_dw;                 end
        4'd6: begin ma = {29'b0, q_kh};            mb = {29'b0, q_kw};        end
        default: ;
      endcase
      T_PB: case (ci)
        4'd0: begin ma = q_in_ch;                  mb = in_hw;                end
        4'd1: begin ma = q_out_ch;                 mb = out_hw;               end
        4'd2: begin ma = (q_w16 || q_wbr) ? {n_pos[30:0], 1'b0} : n_pos;  mb = {25'b0, ic_tiles};  end
        4'd3: begin ma = (q_in_ch + 32'd31) >> 5;  mb = in_hw;                end
        4'd4: begin ma = (q_out_ch + 32'd31) >> 5; mb = out_hw;               end
        default: ;
      endcase
      T_PC: case (ci)
        4'd0: begin ma = {19'b0, per};             mb = q_sh;                 end
        4'd1: begin ma = {19'b0, per};             mb = q_out_w;              end
        4'd2: begin ma = {23'b0, owpt};            mb = q_sw;                 end
        4'd3: begin ma = {23'b0, owpt};            mb = {25'b0, m_tiles};     end
        4'd4: begin ma = {29'b0, mtpg};            mb = pmw;                  end
        default: ;
      endcase
      default: ;
    endcase
  end

  // divisions: chunk rows 65536 / (out_w * m_tiles * TM) on u_dv0 (18 cycles to
  // its done); the ow-tile (LBC - window_w) / stride_w and then the residency
  // cap (LBR - window_h) / stride_h on u_dv1 (8 cycles each, so T_DIV still
  // ends with u_dv0).  The divisors fit 17 / 7 bits: row_words <= ACCN / TM
  // (checked before T_DIV), and the line-buffer dividends are below LBC, so
  // a stride from LBC on is taken as LBC (the quotient is 0 either way).
  logic        dv_start, dv0_done, dv1_start, dv1_done, dv_ph;
  logic [16:0] dv0_q;
  logic [6:0]  dv1_r, dv1_q;               // u_dv1's quotient; the ow-tile's, kept
  logic [4:0]  dv2_q;
  logic        dv_pend0, dv_pend1, dv_pend2;
  logic        dv1_d1, dv1_d2;             // u_dv1's first / second division done
  logic [6:0]  dv1_dividend, dv1_divisor;

  // a divisor of the line-buffer divisions: from LBC on the quotient is 0
  function automatic logic [6:0] dv_clamp(input logic [31:0] d);
    return (d >= 32'(LBC)) ? 7'(LBC) : 7'(d);
  endfunction

  assign dv1_start    = dv_start || dv1_d1;
  assign dv1_d1       = dv1_done && !dv_ph;
  assign dv1_d2       = dv1_done && dv_ph;
  assign dv1_dividend = dv_start ? 7'(32'(LBC) - reach_w - 32'd1) : 7'(32'(LBR) - reach_h - 32'd1);
  assign dv1_divisor  = dv_ph ? dv_clamp(q_sh) : dv_clamp(q_sw);
  assign dv2_q        = dv1_r[4:0];
  always_ff @(posedge clk) begin
    if (dv_start) dv_ph <= 1'b0;
    else if (dv1_d1) begin
      dv_ph <= 1'b1;
      dv1_q <= dv1_r;
    end
  end

  cv8_div #(.N(17), .DW(17)) u_dv0 (.clk, .start (dv_start), .dividend (17'h10000),
                                   .divisor ({row_words[12:0], 4'b0}), .quotient (dv0_q), .done (dv0_done));
  cv8_div #(.N(7), .DW(7))   u_dv1 (.clk, .start (dv1_start), .dividend (dv1_dividend),
                                   .divisor (dv1_divisor), .quotient (dv1_r), .done (dv1_done));

  // Balanced chunks (CBAL): per = ceil(out_h / ceil(out_h / per)) rows, so the
  // last chunk is no short tail — a chunk's sweeps must outlast the next
  // slab's weight fill, which a tail's sweeps of several m-groups expose
  // (doc/plans/CONV8_WIDE_PLAN.md §5 E2); with one m-group a short last chunk
  // is cheaper (a shorter final drain).  T_BAL's two divisions on u_dvb
  // (14 cycles each), only for a job of more than one chunk and m-group and
  // out_h < 2^13.
  logic        bal_start, bal_done, bal_ph;
  logic [1:0]  bal_st;
  logic [13:0] bal_dividend, bal_q;
  logic [12:0] bal_divisor, bal_n;         // the divisor: per, then the chunk count
  assign bal_divisor  = bal_ph ? bal_n : per;
  assign bal_dividend = 14'(q_out_h[12:0]) + 14'(bal_divisor) - 14'd1;
  if (CBAL != 0) begin : g_bal
    cv8_div #(.N(14), .DW(13)) u_dvb (.clk, .start (bal_start), .dividend (bal_dividend),
                                      .divisor (bal_divisor), .quotient (bal_q), .done (bal_done));
  end else begin : g_nobal
    assign bal_q    = '0;
    assign bal_done = 1'b0;
    logic unused_bal;
    assign unused_bal = bal_start ^ ^bal_dividend ^ ^bal_st ^ ^bal_n;
  end

  // the contract (beyond it the job reads and writes nothing)
  logic contract;
  assign contract = (q_batch != '0) && (q_in_ch != '0) && (q_in_ch <= 32'(MAXIC)) &&
                    (q_out_ch != '0) && (q_out_ch <= 32'(MAXOC)) && (q_out_h != '0) &&
                    (q_out_w != '0) && (q_out_w <= 32'(ACCN / TM)) && q_kh_ok && q_kw_ok &&
                    (q_sh != '0) && (q_sw != '0) && (q_dh != '0) && (q_dw != '0) &&
                    // the y pattern: whole m-tiles per group, one image
                    (q_ycn[3:0] == '0) && (q_ycn <= 32'(MAXOC)) &&
                    ((q_ycs == '0 && q_ycn == '0) || q_batch == 32'd1) &&
                    // a y blocked along channels: dense
                    (!q_ycblk || (q_ycs == '0 && q_ycn == '0));

  // int16 conv weights (fmt b5): an int8 x, standard, kh * kw <= W16_MAXPOS (n_pos
  // holds from T_PA's cycle 10, so the register is valid in T_PB)
  always_ff @(posedge clk)
    w16_bad <= q_w16 && ((q_xfmt == 2'd2) || q_dwm || (n_pos > 32'(W16_MAXPOS)));

  // blocked int8 weights (fmt b6): int8 weights (b5 clear) or int16 ones rounded on
  // load (b5 + b6: q_wbr, q_w16 clear), an int8 x (static or blocked: x's code 7 - δ
  // plus the weights' stays within 14), standard, kh * kw <= WB_MAXPOS (a run's δ
  // bytes within two words; n_pos holds from T_PA's cycle 10).
  // Their δ row: one byte per two weight words of a channel, ceil(pmw / 2) (pmw from
  // T_PB's cycle 6); an m-group's rows: mtpg of 16 (mtpg <= MPG, no multiplier).
  logic [11:0] wnb;
  logic [13:0] gstepd;                     // mtpg * wnb: the δ bytes of an m-group's 16-row tiles / 16
  always_ff @(posedge clk) begin
    wb_bad <= q_wblk && (q_w16 || (q_xfmt == 2'd2) || q_dwm || (n_pos > 32'(WB_MAXPOS)));
    wnb    <= 12'((pmw[12:0] + 13'd1) >> 1);
    gstepd <= (mtpg[0] ? {2'b0, wnb} : 14'd0) + (mtpg[1] ? {1'b0, wnb, 1'b0} : 14'd0) +
              (mtpg[2] ? {wnb, 2'b0} : 14'd0);
  end

  // the registers, taken every cycle while idle: the job runs on the values
  // of the ap_start cycle (the enable is a state bit, not a function of
  // ap_start — it reaches several hundred registers)
  always_ff @(posedge clk) begin
    if (tstate == T_IDLE) begin
      q_x <= r_x[WA+3:4];  q_w <= r_w[WA+3:4];  q_b <= r_b[WA+3:4];  q_y <= r_y[WA+3:4];
      q_d <= r_d[WA+3:4];
      q_dy <= r_dy[WA+3:4];
      q_yblk <= r_fmt[3] && !r_fmt[2];
      q_ycblk <= r_fmt[4] && !r_fmt[3] && !r_fmt[2];
      q_xfmt <= (r_fmt[1:0] == 2'd3) ? 2'd2 : r_fmt[1:0];
      q_y16  <= r_fmt[2];
      q_w16  <= r_fmt[5] && !r_fmt[6];       // two planes in the engine
      q_wblk <= r_fmt[6];
      q_wbr  <= r_fmt[5] && r_fmt[6];        // int16 in memory, blocked int8 in the engine
      q_wd   <= r_wd[WA+3:4];
      q_xpad <= r_xpad[15:0];
      {q_batch, q_in_ch, q_in_h, q_in_w} <= {r_batch, r_in_ch, r_in_h, r_in_w};
      {q_out_ch, q_out_h, q_out_w}       <= {r_out_ch, r_out_h, r_out_w};
      {q_sh, q_sw, q_dh, q_dw, q_pt, q_pl} <= {r_sh, r_sw, r_dh, r_dw, r_pt, r_pl};
      q_kh    <= r_kh[2:0];
      q_kw    <= r_kw[2:0];
      // kh, kw in 1..MAXK; a multi-tap dilated window within the line buffer
      q_kh_ok <= (r_kh != '0) && (r_kh <= 32'(MAXK)) && ((r_kh == 32'd1) || (r_dh < 32'(LBR)));
      q_kw_ok <= (r_kw != '0) && (r_kw <= 32'(MAXK)) && ((r_kw == 32'd1) || (r_dw < 32'(LBC)));
      q_bias  <= (r_has_bias != '0);
      q_dwm   <= (r_dwm != '0);
      {q_ycs, q_ycn, q_ygs} <= {r_ycs, r_ycn, r_ygs};
    end
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      tstate    <= T_IDLE;
      job_start <= 1'b0;
      dv_start  <= 1'b0;
      bal_start <= 1'b0;
    end else begin
      job_start <= 1'b0;
      dv_start  <= 1'b0;
      bal_start <= 1'b0;
      case (tstate)
        T_IDLE: if (ap_start) begin
          ci      <= '0;
          tstate  <= T_PA;
        end
        T_PA: begin
          ci <= ci + 4'd1;
          case (ci)
            4'd4: in_hw     <= mp3;
            4'd5: out_hw    <= mp3;
            4'd6: row_words <= mp3;
            4'd7: lastw     <= mp3;
            4'd8: reach_h   <= mp3;
            4'd9: reach_w   <= mp3;
            4'd10: begin
              n_pos  <= mp3;
              ci     <= '0;
              tstate <= T_PB;
            end
            default: ;
          endcase
        end
        T_PB: begin
          ci <= ci + 4'd1;
          case (ci)
            4'd4: ch_in  <= mp3;
            4'd5: ch_out <= mp3;
            4'd6: pmw <= mp3;
            4'd7: d_img <= mp3;
            4'd8: begin
              dy_img <= mp3;
              if (contract && !w16_bad && !wb_bad && reach_h < 32'(LBR) && reach_w < 32'(LBC) &&
                  row_words <= 32'(ACCN / TM)) begin
                dv_start <= 1'b1;
                {dv_pend0, dv_pend1, dv_pend2} <= 3'b111;
                tstate   <= T_DIV;
              end else begin
                tstate <= T_DONE;
              end
            end
            default: ;
          endcase
        end
        T_DIV: begin
          if (dv0_done) dv_pend0 <= 1'b0;
          if (dv1_d1)   dv_pend1 <= 1'b0;
          if (dv1_d2)   dv_pend2 <= 1'b0;
          if (!(dv_pend0 && !dv0_done) && !(dv_pend1 && !dv1_d1) && !(dv_pend2 && !dv1_d2) &&
              !dv_start)
            tstate <= T_GEO;
        end
        T_GEO: begin
          // chunk rows: at least 1, at most out_h (T_GEO2: capped by the line
          // buffer when more than one m-group replays the chunk, standard)
          logic [16:0] p;
          logic [6:0]  w;
          p = (dv0_q == '0) ? 17'd1 : dv0_q;
          if (32'(p) > q_out_h) p = 17'(q_out_h);
          geo_p <= p;
          // ow-tile: (LBC - window_w) / stride_w + 1, a multiple of NPIX (when
          // at least NPIX), at most out_w; the x stream's: the output row, or
          // XS_ROW / kw (a multiple of NPIX)
          w = rw_big ? 7'd1 : dv1_q + 7'd1;
          if (w >= 7'(NPIX)) w = w & ~7'(NPIX - 1);
          if (w > ow_cap) w = ow_cap;
          owpt   <= q_xs ? xs_cap : {2'b0, w};
          tstate <= T_GEO2;
        end
        T_GEO2: begin
          per    <= (!q_dwm && m_tiles > 7'(MPG) && 17'(dv2_q) + 17'd1 < geo_p) ? 13'(dv2_q) + 13'd1
                                                                                : 13'(geo_p);
          ci     <= '0;
          bal_st <= '0;
          tstate <= (CBAL != 0) ? T_BAL : T_PC;
        end
        T_BAL: begin
          // (CBAL) the chunk count n = ceil(out_h / per), then per = ceil(out_h / n)
          case (bal_st)
            2'd0: if (q_out_h <= 32'(per) || q_out_h >= 32'd8192 || m_tiles <= 7'(MPG)) tstate <= T_PC;
                  else begin
                    bal_start <= 1'b1;
                    bal_ph    <= 1'b0;
                    bal_st    <= 2'd1;
                  end
            2'd1: if (bal_done) begin
                    bal_n     <= bal_q[12:0];
                    bal_start <= 1'b1;
                    bal_ph    <= 1'b1;
                    bal_st    <= 2'd2;
                  end
            default: if (bal_done) begin
                    per    <= bal_q[12:0];
                    tstate <= T_PC;
                  end
          endcase
        end
        T_PC: begin
          ci <= ci + 4'd1;
          case (ci)
            4'd0: begin
              q_rpl  <= reach_w - q_pl;
              q_inw1 <= q_in_w - 32'd1;
            end
            4'd1: q_iwl   <= lastw + q_rpl;
            4'd4: per_sh  <= mp3;
            4'd5: per_ow  <= mp3;
            4'd6: owpt_sw <= mp3;
            4'd7: begin
              owpt_mt <= mp3;
              q_iwe0  <= owpt_sw + q_rpl;
            end
            4'd8: begin
              gstep_q   <= mp3;
              q_iwe0    <= q_iwe0 - q_sw;
              tstate    <= T_SEQ;
              job_start <= 1'b1;
            end
            default: ;
          endcase
        end
        T_SEQ:  if (seq_done && !job_start) tstate <= T_WAIT;
        T_WAIT: if (WIDE ? (idle_q && wait_q) : all_idle) tstate <= T_DONE;
        T_DONE: tstate <= T_IDLE;
        default: tstate <= T_IDLE;
      endcase
    end
  end

  // wider ports (the card): the units' idle AND reaches the job FSM through a
  // register — T_DONE a cycle later, from a cycle the units were idle in T_WAIT
  // (nothing starts in T_WAIT; doc/plans/CONV8_WIDE_PLAN.md §6 E4)
  always_ff @(posedge clk) begin
    idle_q <= all_idle;
    wait_q <= (tstate == T_WAIT);
  end

  assign ap_done  = (tstate == T_DONE);
  assign ap_idle  = (tstate == T_IDLE);
  assign ap_ready = ap_done;

  // the job's constants.  The registers they come from hold from T_PA (q_*)
  // or their T_PA / T_PB cycle (the products) until the next job's T_PA, and
  // the units read j only between their reset at job_start and ap_done, so j
  // is wires; the four fields computed from them are registered at j_ld (a
  // cycle ahead of T_SEQ: ci counts up in T_PC).
  logic        j_ld;
  logic [6:0]  j_n_win, j_wpos;
  logic [3:0]  j_dw_words;
  logic [31:0] j_y_cs, j_y_cs16;
  logic        j_xs, j_pr;
  logic [1:0]  j_kwl;
  always_ff @(posedge clk) j_ld <= (tstate == T_PC) && (ci == 4'd7);
  always_ff @(posedge clk) begin
    if (j_ld) begin
      // int16 weights: each tap's two planes are two instants of the window, or
      // (paired) one instant on a DSP's two fields
      // (one accumulator bank: at least NPIX instants, pixel x seeds at position x
      // and the stores take one a cycle; a bank per pixel: n_pos)
      if (PBANK != 0)
        j_n_win  <= (q_w16 && !q_pr) ? {n_pos[5:0], 1'b0} : {1'b0, n_pos[5:0]};
      else
        j_n_win  <= (q_w16 && !q_pr) ? ((NPIX > 2 && {n_pos[5:0], 1'b0} < 7'(NPIX)) ? 7'(NPIX)
                                                                                   : {n_pos[5:0], 1'b0})
                                     : ((n_pos[5:0] < 6'(NPIX)) ? 7'(NPIX) : {1'b0, n_pos[5:0]});
      j_wpos     <= (q_w16 || q_wbr) ? {n_pos[5:0], 1'b0} : {1'b0, n_pos[5:0]};   // words in memory
      j_xs       <= q_xs;
      j_pr       <= q_pr;
      j_kwl      <= q_kwl;
      j_dw_words <= 4'((7'(n_pos[5:0]) + 7'd15) >> 4);   // 7 bits: 49 + 15 overflows 6
      j_y_cs     <= (q_ycs != '0) ? q_ycs : out_hw;
      j_y_cs16   <= {((q_ycs != '0) ? q_ycs[27:0] : out_hw[27:0]), 4'b0};
    end
  end
  always_comb begin
    j.x_w = q_x;  j.w_w = q_w;  j.b_w = q_b;  j.y_w = q_y;  j.d_w = q_d;
    j.xfmt = q_xfmt;  j.x16 = (q_xfmt == 2'd2);  j.y16 = q_y16;  j.xpad = q_xpad;  j.w16 = q_w16;
    j.wblk = q_wblk;  j.wbr = q_wbr;  j.wd_w = q_wd;  j.wnb = wnb;
    j.pr = j_pr;  j.xs = j_xs;  j.kwl = j_kwl;
    j.d_img = d_img;
    j.yblk = q_yblk;  j.ycblk = q_ycblk;  j.dy_w = q_dy;  j.dy_img = dy_img;
    j.batch = q_batch;  j.in_ch = q_in_ch;  j.in_h = q_in_h;  j.in_w = q_in_w;
    j.out_ch = q_out_ch;  j.out_h = q_out_h;  j.out_w = q_out_w;
    j.sh = q_sh;  j.sw = q_sw;  j.dh = q_dh;  j.dw = q_dw;  j.pt = q_pt;  j.pl = q_pl;
    j.kh = q_kh;  j.kw = q_kw;
    j.has_bias    = q_bias;
    j.dwm         = q_dwm;
    j.in_hw       = in_hw;
    j.out_hw      = out_hw;
    j.ch_out      = ch_out;
    j.m_tiles     = m_tiles;
    j.ic_tiles    = ic_tiles;
    j.lt_tiles    = lt_tiles;
    j.n_pos       = n_pos[5:0];
    j.n_win       = j_n_win;
    j.wpos        = j_wpos;
    j.reach_h     = reach_h[3:0];
    j.row_words   = row_words[12:0];
    j.per_m_words = pmw[12:0];
    j.dw_words    = j_dw_words;
    j.y_cs        = j_y_cs;
    j.y_cs16      = j_y_cs16;
    j.y_tpg       = 7'(q_ycn >> 4);
    j.y_gs        = q_ygs;
  end

  always_ff @(posedge clk) start_q <= job_start;
  always_ff @(posedge clk) urst <= rst || job_start;
  // wider ports (the card): the sweep sequencer takes its own copy (its
  // counters are hundreds of flip-flops), replicated where its loads lie
  if (WIDE) begin : g_urs
    (* keep = "true", max_fanout = 64 *) logic urst_q;
    always_ff @(posedge clk) urst_q <= rst || job_start;
    assign urst_s = urst_q;
  end else begin : g_urs1
    assign urst_s = urst;
  end
  // the units' resets: a copy per unit (each reaches its unit only)
  (* keep = "true" *) logic urst_x, urst_p, urst_w, urst_b, urst_e, urst_d, urst_y;
  always_ff @(posedge clk) begin
    urst_x <= rst || job_start;
    urst_p <= rst || job_start;
    urst_w <= rst || job_start;
    urst_b <= rst || job_start;
    urst_e <= rst || job_start;
    urst_d <= rst || job_start;
    urst_y <= rst || job_start;
  end

  // ===========================================================================
  // Sweep sequencer: (ni, chunk, input tile, ow-tile, m-group) for standard,
  // (ni, chunk, m-tile, ow-tile) for depthwise — the HLS loop nest — every
  // quantity by increments.  Each sweep goes to the five units at once.
  // ===========================================================================
  // Three stages per sweep (at most one carry chain per value and stage), then
  // the push: a sweep is at least 2 instants, the shortest real ones dozens.
  if (MAXIC > MAXOC) begin : g_chb_check
    $error("cv8_core: s_chrem (CHB bits) assumes MAXIC <= MAXOC");
  end
  typedef enum logic [2:0] {Q_OFF, Q_K1, Q_K2, Q_K3, Q_PUSH} qst_t;
  qst_t        qs;
  logic [31:0] s_ni, s_xn, s_yn;           // image: index, x / y element offsets
  logic [31:0] s_oh, s_ih0, s_yoh;         // chunk: first row, its input row, y offset
  logic        s_par;
  logic [6:0]  s_ct;                       // channel tile (standard: input tile, depthwise: m-tile)
  logic        s_lo;                       // int16 x: the tile's second sweep, its low bytes
  logic [31:0] s_xct, s_cwo;               // its x offset, weight offset
  logic [31:0] s_dn, s_dct;                // the δ plane: the image's offset, the tile's block offset
  logic [31:0] s_dyn;                      // a channel-blocked y's δ plane: the image's offset
  logic [CHB-1:0] s_chrem;                 // its channels left (<= MAXOC inside the contract)
  logic [12:0] s_ow, s_owe;                // ow-tile: first column, s_ow + owpt
  logic [31:0] s_iws, s_iwe, s_owm;        // its first and (not the last tile) last input column (signed), accumulator word
  logic [6:0]  s_mtb;                      // m-group: first m-tile
  logic [31:0] s_mgw;                      // its weight offset (standard)
  logic [31:0] s_mgd;                      // its weight δ offset (blocked weights: mt_base * 16 * wnb)
  logic        k_last_mg, k_last_owt, k_last_ct, k_last_chunk;
  logic [12:0] k_owe;                      // the tile's end column
  logic [31:0] k_iwe, k_hi;                // its last input column, clamped to the input
  logic [31:0] k_ohrem, k_yrem;            // output rows / y elements from the chunk on
  logic [6:0]  k_mrem;                     // m-tiles from the group on
  sweep_t      k;

  // (ow mod NPIX) * v: the tile's first column past its group's
  function automatic logic [31:0] grp_off(input logic [12:0] ow, input logic [31:0] v);
    grp_off = '0;
    for (int b = 0; b < LPX; b++) if (ow[b]) grp_off = grp_off + (v << b);
  endfunction

  logic sq_x_rdy, sq_p_rdy, sq_w_rdy, sq_f_rdy, sq_e_rdy, s_push;
  assign s_push = (qs == Q_PUSH) && sq_x_rdy && sq_p_rdy && sq_w_rdy && sq_f_rdy && sq_e_rdy;

  always_ff @(posedge clk) begin
    if (urst_s) begin
      qs       <= start_q ? Q_K1 : Q_OFF;
      seq_done <= 1'b0;
      {s_ni, s_xn, s_yn, s_oh, s_yoh, s_xct, s_cwo, s_owm, s_mgw, s_mgd, s_dn, s_dct, s_dyn} <= '0;
      s_ih0    <= 32'd0 - q_pt;
      s_par    <= 1'b0;
      s_ct     <= '0;
      s_lo     <= 1'b0;
      s_chrem  <= CHB'(q_dwm ? q_out_ch : q_in_ch);
      s_ow     <= '0;
      s_owe    <= {4'b0, owpt};
      s_iws    <= 32'd0 - q_pl;
      s_iwe    <= q_iwe0;
      s_mtb    <= '0;
    end else if (job_start) begin
      seq_done <= 1'b0;
    end else if (start_q) begin
      qs <= Q_K1;
    end else begin
      case (qs)
        Q_K1: begin
          logic last_owt;
          last_owt = ({19'b0, s_owe} >= j.out_w);
          k_last_owt    <= last_owt;
          k_owe         <= last_owt ? 13'(j.out_w) : s_owe;
          // the tile's last input column: (ow_end - 1) * stride_w + reach_w - pad_left
          k_iwe         <= last_owt ? q_iwl : s_iwe;
          k_ohrem       <= j.out_h - s_oh;
          k_yrem        <= j.out_hw - s_yoh;
          k_mrem        <= j.m_tiles - s_mtb;
          k.iw_lo       <= $signed(s_iws) < 0 ? 32'd0 : s_iws;
          k.load        <= j.dwm || (s_mtb == '0);
          k.seed_bias   <= (j.dwm || (s_ct == '0)) && !s_lo;
          k.par         <= s_par;
          k.lo          <= s_lo;
          k.x_cbase     <= s_xn + s_xct;
          k.d_cbase     <= s_dn + s_dct;
          // a lane tile: LN channels (two of the layout's tiles), depthwise an m-tile's TIC
          k.ch_valid    <= j.dwm ? ((s_chrem >= CHB'(TIC)) ? 6'(TIC) : s_chrem[5:0])
                                 : ((s_chrem >= CHB'(LN))  ? 6'(LN)  : s_chrem[5:0]);
          k.ih0         <= s_ih0;
          k.ow_start    <= s_ow;
          // the tile's first pixel group starts at s_ow rounded down to NPIX:
          // its column, input column and accumulator word
          k.grp_base    <= s_ow & ~13'(NPIX - 1);
          k.iwb0        <= s_iws - grp_off(s_ow, j.sw);
          k.mt_base     <= j.dwm ? s_ct : s_mtb;
          k.wrow0       <= 13'(s_owm - grp_off(s_ow, {25'b0, j.m_tiles})) + (j.dwm ? {6'b0, s_ct} : {6'b0, s_mtb});
          k.w_off       <= j.dwm ? s_cwo : s_mgw + s_cwo;
          // a lane tile's two tiles are 2 n_pos weight words, n_pos δ bytes
          k.wd_off      <= s_mgd + {1'b0, s_cwo[31:1]};
          k.y_cbase     <= s_yn + s_yoh;
          k.dy_cbase    <= s_dyn + s_yoh;
          k_last_mg     <= j.dwm || (s_mtb + {4'b0, mtpg} >= j.m_tiles);
          k_last_ct     <= (j.dwm ? (s_ct + 7'd1 == j.m_tiles) : (s_ct + 7'd1 == {1'b0, j.lt_tiles})) &&
                           (!j.x16 || s_lo);
          k.chunk_first <= (s_ct == '0) && !s_lo && (s_ow == '0) && (j.dwm || s_mtb == '0);
          qs            <= Q_K2;
        end
        Q_K2: begin
          k_hi          <= ($signed(k_iwe) >= $signed(j.in_w)) ? q_inw1 : k_iwe;
          k.ow_end      <= k_owe;
          k.n_grps      <= ((k_owe - 13'd1) >> LPX) - (s_ow >> LPX) + 13'd1;
          k.coh         <= (k_ohrem >= {19'b0, per}) ? per : 13'(k_ohrem);
          k.run_len     <= (k_ohrem >= {19'b0, per}) ? 13'(per_ow) : 13'(k_yrem);
          k.g_n         <= j.dwm ? 3'd1 : ((k_mrem >= {4'b0, mtpg}) ? mtpg : 3'(k_mrem));
          k_last_chunk  <= (k_ohrem <= {19'b0, per});
          k.chunk_last  <= k_last_ct && k_last_owt && k_last_mg;
          qs            <= Q_K3;
        end
        Q_K3: begin
          k.iw_cnt      <= ($signed(k_hi) >= $signed(k.iw_lo)) ? 7'(k_hi - k.iw_lo + 32'd1) : 7'd0;
          qs            <= Q_PUSH;
        end
        Q_PUSH: if (s_push) begin
          qs <= Q_K1;
          if (!k_last_mg) begin
            s_mtb <= s_mtb + {4'b0, mtpg};
            s_mgw <= s_mgw + {gstep_q[27:0], 4'b0};
            s_mgd <= s_mgd + {14'b0, gstepd, 4'b0};
          end else begin
            s_mtb <= '0;
            s_mgw <= '0;
            s_mgd <= '0;
            if (!k_last_owt) begin
              s_ow  <= s_ow + {4'b0, owpt};
              s_owe <= s_owe + {4'b0, owpt};
              s_iws <= s_iws + owpt_sw;
              s_iwe <= s_iwe + owpt_sw;
              s_owm <= s_owm + owpt_mt;
            end else begin
              s_ow  <= '0;
              s_owe <= {4'b0, owpt};
              s_iws <= 32'd0 - j.pl;
              s_iwe <= q_iwe0;
              s_owm <= '0;
              if (!k_last_ct && j.x16 && !s_lo) begin
                s_lo    <= 1'b1;                   // the same tile again: its low bytes
              end else if (!k_last_ct) begin
                s_lo    <= 1'b0;
                s_ct    <= s_ct + 7'd1;
                // standard: a lane tile of two tiles (LN channels, its δ block,
                // the two tiles' weight words); depthwise: an m-tile of TIC
                s_xct   <= s_xct + (j.dwm ? {j.in_hw[27:0], 4'b0} : {j.in_hw[26:0], 5'b0});
                if (!j.dwm || s_ct[0]) s_dct <= s_dct + j.in_hw;   // a δ block is 32 channels
                s_cwo   <= s_cwo + (j.dwm ? {24'b0, j.dw_words, 4'b0} : {24'b0, j.wpos, 1'b0});
                s_chrem <= s_chrem - (j.dwm ? CHB'(TIC) : CHB'(LN));
              end else begin
                s_lo    <= 1'b0;
                s_ct    <= '0;
                s_xct   <= '0;
                s_dct   <= '0;
                s_cwo   <= '0;
                s_chrem <= CHB'(j.dwm ? j.out_ch : j.in_ch);
                s_par   <= !s_par;
                if (!k_last_chunk) begin
                  s_oh  <= s_oh + {19'b0, per};
                  s_ih0 <= s_ih0 + per_sh;
                  s_yoh <= s_yoh + per_ow;
                end else begin
                  s_oh  <= '0;
                  s_ih0 <= 32'd0 - j.pt;
                  s_yoh <= '0;
                  if (s_ni + 32'd1 == j.batch) begin
                    seq_done <= 1'b1;
                    qs       <= Q_OFF;
                  end else begin
                    s_ni <= s_ni + 32'd1;
                    s_xn <= s_xn + ch_in;
                    s_dn <= s_dn + j.d_img;
                    s_dyn <= s_dyn + j.dy_img;
                    s_yn <= s_yn + j.ch_out;
                  end
                end
              end
            end
          end
        end
        default: ;
      endcase
    end
  end

  // ===========================================================================
  // Units
  // ===========================================================================
  // the weight loaders' fill streams (doc/plans/CONV8_WIDE_PLAN.md §5 E2): a
  // loader per 16 bytes of gmem1's word
  localparam int NV = XB / 16;
  logic   xq_v, pq_v, fq_v, eq_v, xq_r, pq_r, fq_r, eq_r;
  logic [NV-1:0] wq_v, wq_r, wq_in_r;
  sweep_t xq, pq, fq, eq;
  sweep_t wq [NV];
  logic [2:0] xq_n, pq_n, fq_n, eq_n;
  logic [NV-1:0][2:0] wq_n;
  cv8_fifo #(.W($bits(sweep_t)), .D(4), .BRAM(1'b0)) u_xq (.clk, .rst (urst_x),
    .in_valid (s_push), .in_ready (sq_x_rdy), .in_data (k), .out_valid (xq_v), .out_ready (xq_r), .out_data (xq), .count (xq_n));
  cv8_fifo #(.W($bits(sweep_t)), .D(4), .BRAM(1'b0)) u_pq (.clk, .rst (urst_p),
    .in_valid (s_push), .in_ready (sq_p_rdy), .in_data (k), .out_valid (pq_v), .out_ready (pq_r), .out_data (pq), .count (pq_n));
  for (genvar v = 0; v < NV; v++) begin : g_wq
    cv8_fifo #(.W($bits(sweep_t)), .D(4), .BRAM(1'b0)) u_wq (.clk, .rst (urst_w),
      .in_valid (s_push), .in_ready (wq_in_r[v]), .in_data (k), .out_valid (wq_v[v]), .out_ready (wq_r[v]),
      .out_data (wq[v]), .count (wq_n[v]));
  end
  assign sq_w_rdy = &wq_in_r;
  cv8_fifo #(.W($bits(sweep_t)), .D(4), .BRAM(1'b0)) u_fq (.clk, .rst (urst_e),
    .in_valid (s_push), .in_ready (sq_f_rdy), .in_data (k), .out_valid (fq_v), .out_ready (fq_r), .out_data (fq), .count (fq_n));
  cv8_fifo #(.W($bits(sweep_t)), .D(4), .BRAM(1'b0), .OREG(WIDE)) u_eq (.clk, .rst (urst_e),
    .in_valid (s_push), .in_ready (sq_e_rdy), .in_data (k), .out_valid (eq_v), .out_ready (eq_r), .out_data (eq), .count (eq_n));

  logic                 col_v, col_r, colq_v, colq_r;
  logic [COLW-1:0]      col_d, colq_d;
  logic [8:0]           colq_n;
  logic                 pt_v, pt_r;
  logic [NPIX*PXW-1:0]  pt_d;
  logic [NV-1:0]        wv_v, wv_r;
  logic [NV-1:0][TIC*WLW+WCW-1:0] wv_d;  // a weight vector and its block code, per loader
  logic                 bias_ok;
  logic [6:0]           bias_tile;
  logic [TM*32-1:0]     bias_vec;
  logic [6:0]           sh_tile;
  logic [TM*6-1:0]      sh_vec;
  logic                 dr_v, dr_r;
  dreq_t                dr;
  logic                 d_ren, d_par, d_free, d_free_par;
  localparam int DBK = (PBANK != 0) ? NPIX : 1;   // the accumulator banks the drain reads
  logic [DBK-1:0][11:0]       d_addr;
  logic [DBK-1:0][TM*ACW-1:0] d_rdata;
  logic                 run_v, run_r, yw_v, yw_r;
  logic [31:0]          run_e;
  logic [9:0]           run_len;
  logic                 run_dl;
  logic [8*XB-1:0]      yw_d;
  logic xl_idle, pa_idle, wl_idle, bi_idle, en_idle, dr_idle, yw_idle;
  logic [NV-1:0] wl_idlev;
  assign wl_idle = &wl_idlev;

  // The read channels, registered at the kernel's boundary: every reader
  // keeps RREADY high (its buffer has room for each beat it requests), so the
  // register is a pure delay — the outstanding-burst counts only fall a
  // cycle later.  gmem0's readers (the line buffer's runs, the x stream) read
  // XB-byte beats; with ports of XB > 16 bytes gmem1's register is the router's
  // (cv8_rdn, below): the weight loaders read 16-byte words, the x stream beats.
  logic          x_rv, x_rl, b_rv, b_rl;
  logic [8*XB-1:0] x_rd;
  logic [BW-1:0] b_rd;
  // the readers' AR on gmem0
  logic          g0_arvalid, g0_arready;
  logic [63:0]   g0_araddr;
  logic [7:0]    g0_arlen;
  logic          xl_rready;
  always_ff @(posedge clk) begin
    b_rv <= m_axi_gmem2_RVALID && !rst;
    b_rl <= m_axi_gmem2_RLAST;
    b_rd <= m_axi_gmem2_RDATA;
    x_rv <= m_axi_gmem0_RVALID && !rst;
    x_rl <= m_axi_gmem0_RLAST;
    x_rd <= m_axi_gmem0_RDATA;
  end
  if (WIDE) begin : g_ar0
    // wider ports (the card): gmem0's AR through a two-entry skid, registered on
    // both sides — the interconnect's ARREADY reaches only these registers, the
    // x loader's issue a registered ready (a cycle more to the request;
    // doc/plans/CONV8_WIDE_PLAN.md §6 E4)
    logic        m_v, s_v;
    logic [71:0] m_d, s_d;
    assign g0_arready = !s_v;
    always_ff @(posedge clk) begin
      if (rst) begin
        m_v <= 1'b0;
        s_v <= 1'b0;
      end else if (!m_v || m_axi_gmem0_ARREADY) begin
        // the output register is free: the skid entry first, else the input
        if (s_v) begin
          m_v <= 1'b1;
          s_v <= 1'b0;
        end else begin
          m_v <= g0_arvalid;
        end
      end else if (g0_arvalid && !s_v) begin
        s_v <= 1'b1;                     // the output holds: the input into the skid
      end
      if (!m_v || m_axi_gmem0_ARREADY) m_d <= s_v ? s_d : {g0_araddr, g0_arlen};
      if (!s_v) s_d <= {g0_araddr, g0_arlen};
    end
    assign m_axi_gmem0_ARVALID = m_v;
    assign m_axi_gmem0_ARADDR  = m_d[71:8];
    assign m_axi_gmem0_ARLEN   = m_d[7:0];
  end else begin : g_ar0_16
    assign m_axi_gmem0_ARVALID = g0_arvalid;
    assign g0_arready          = m_axi_gmem0_ARREADY;
    assign m_axi_gmem0_ARADDR  = g0_araddr;
    assign m_axi_gmem0_ARLEN   = g0_arlen;
  end
  assign m_axi_gmem0_RREADY  = xl_rready;
  // gmem1's readers: the weight loaders (16-byte words) and, with the x stream,
  // the x loader's runs of the odd channels (XB-byte beats)
  logic [NV-1:0] wl_arvalid, wl_arready, wl_rv, wl_rl, wl_rready;
  logic [NV-1:0][63:0] wl_araddr;
  logic [NV-1:0][7:0]  wl_arlen;
  logic [NV-1:0][BW-1:0] wl_rd;
  logic          x1_arvalid, x1_arready, x1_rv, x1_rl;
  logic [63:0]   x1_araddr;
  logic [7:0]    x1_arlen;
  logic [8*XB-1:0] x1_rd;
  if (XB == 16) begin : g_r16
    logic          jxs1;                     // the job streams x (stable while it runs)
    always_ff @(posedge clk) jxs1 <= j.xs;
    logic          w_rv, w_rl;
    logic [BW-1:0] w_rd;
    always_ff @(posedge clk) begin
      w_rv <= m_axi_gmem1_RVALID && !rst;
      w_rl <= m_axi_gmem1_RLAST;
      w_rd <= m_axi_gmem1_RDATA;
    end

    // gmem1: the weight loader's reads and, with the x stream, the x loader's
    // runs of the odd channels.  Without it the weight loader drives the port as
    // before.  With it one AR register takes the weight loader's request first,
    // then the x loader's, with at most G1_OUTS bursts in flight on the port (its
    // declared count; the weight loader's own at most W_OUTS); one ID, so the R
    // beats come back in AR order, and a FIFO of the bursts' owners routes them.
    logic          a1_v, a1_x, a1_acc, g1_w, g1_x, o1_head, o1_v, o1_in_ready;
    logic [63:0]   a1_addr;
    logic [7:0]    a1_len;
    logic [$clog2(G1_OUTS):0] o1_n, o1_fn;   // bursts granted and not yet complete
    assign a1_acc = !a1_v || m_axi_gmem1_ARREADY;
    assign g1_w   = jxs1 && a1_acc && wl_arvalid[0] && (o1_n < ($clog2(G1_OUTS)+1)'(G1_OUTS));
    assign g1_x   = jxs1 && a1_acc && !wl_arvalid[0] && x1_arvalid && (o1_n < ($clog2(G1_OUTS)+1)'(G1_OUTS));
    always_ff @(posedge clk) begin
      if (urst) begin
        a1_v <= 1'b0;
        o1_n <= '0;
      end else begin
        if (a1_v && m_axi_gmem1_ARREADY) a1_v <= 1'b0;
        if (g1_w || g1_x) a1_v <= 1'b1;
        o1_n <= o1_n + (($clog2(G1_OUTS)+1)'(g1_w || g1_x)) - (($clog2(G1_OUTS)+1)'(jxs1 && w_rv && w_rl));
      end
      if (g1_w || g1_x) begin
        a1_addr <= g1_x ? x1_araddr : wl_araddr[0];
        a1_len  <= g1_x ? x1_arlen : wl_arlen[0];
        a1_x    <= g1_x;
      end
    end
    assign wl_arready[0]       = jxs1 ? g1_w : m_axi_gmem1_ARREADY;
    assign x1_arready          = g1_x;
    assign m_axi_gmem1_ARVALID = jxs1 ? a1_v : wl_arvalid[0];
    assign m_axi_gmem1_ARADDR  = jxs1 ? a1_addr : wl_araddr[0];
    assign m_axi_gmem1_ARLEN   = jxs1 ? a1_len : wl_arlen[0];
    assign m_axi_gmem1_RREADY  = wl_rready[0];
    cv8_fifo #(.W(1), .D(G1_OUTS), .BRAM(1'b0)) u_o1 (
      .clk, .rst (urst), .in_valid (g1_w || g1_x), .in_ready (o1_in_ready), .in_data (g1_x),
      .out_valid (o1_v), .out_ready (jxs1 && w_rv && w_rl), .out_data (o1_head), .count (o1_fn)
    );
    assign wl_rv[0] = w_rv && (!jxs1 || !o1_head);
    assign wl_rd[0] = w_rd;
    assign wl_rl[0] = w_rl;
    assign x1_rv    = w_rv && jxs1 && o1_head;
    assign x1_rd    = w_rd;
    assign x1_rl    = w_rl;
    logic unused_r16;
    assign unused_r16 = o1_v ^ ^o1_fn ^ o1_in_ready ^ a1_x;
  end else begin : g_rw
    // gmem1: the NV weight loaders' words a beat a cycle together, the x
    // stream's beats after them, at most G1_OUTS bursts in flight
    cv8_rdn #(.XB(XB), .NR(NV), .OUTS(G1_OUTS), .BD(32)) u_r1 (
      .clk, .rst (urst),
      .s_arvalid (wl_arvalid), .s_arready (wl_arready), .s_araddr (wl_araddr), .s_arlen (wl_arlen),
      .x_arvalid (x1_arvalid), .x_arready (x1_arready), .x_araddr (x1_araddr), .x_arlen (x1_arlen),
      .m_arvalid (m_axi_gmem1_ARVALID), .m_arready (m_axi_gmem1_ARREADY),
      .m_araddr (m_axi_gmem1_ARADDR), .m_arlen (m_axi_gmem1_ARLEN),
      .m_rvalid (m_axi_gmem1_RVALID), .m_rready (m_axi_gmem1_RREADY),
      .m_rdata (m_axi_gmem1_RDATA), .m_rlast (m_axi_gmem1_RLAST),
      .o_rvalid (wl_rv), .o_rdata (wl_rd), .o_rlast (wl_rl),
      .x_rvalid (x1_rv), .x_rdata (x1_rd), .x_rlast (x1_rl)
    );
  end

  logic                 bt_v, bt_r;          // the x stream's beats, into the patch FIFO
  logic [NPIX*PXW-1:0]  bt_d;

  cv8_xload #(.NPIX(NPIX), .XB(XB)) u_xl (
    .clk, .rst (urst_x), .j,
    .xq_valid (xq_v), .xq_ready (xq_r), .xq,
    .arvalid (g0_arvalid), .arready (g0_arready),
    .araddr  (g0_araddr),  .arlen   (g0_arlen),
    .rvalid  (x_rv),  .rready  (xl_rready),
    .rdata   (x_rd),  .rlast   (x_rl),
    .arvalid1 (x1_arvalid), .arready1 (x1_arready), .araddr1 (x1_araddr), .arlen1 (x1_arlen),
    .rvalid1  (x1_rv), .rdata1 (x1_rd), .rlast1 (x1_rl),
    .col_valid (col_v), .col_ready (col_r), .col_data (col_d),
    .bt_valid (bt_v), .bt_ready (bt_r), .bt_data (bt_d),
    .idle (xl_idle)
  );

  // the column FIFO: the loader runs up to 4 rows ahead of the producer
  cv8_fifo #(.W(COLW), .D(256), .BRAM(1'b1), .RREG(1'b1)) u_colq (   // in_ready: the x loader's emitter
    .clk, .rst (urst_x), .in_valid (col_v), .in_ready (col_r), .in_data (col_d),
    .out_valid (colq_v), .out_ready (colq_r), .out_data (colq_d), .count (colq_n)
  );

  cv8_patch #(.NPIX(NPIX), .WIDE(WIDE)) u_pa (
    .clk, .rst (urst_p), .j,
    .pq_valid (pq_v), .pq_ready (pq_r), .pq,
    .col_valid (colq_v), .col_ready (colq_r), .col_data (colq_d),
    .bt_valid (bt_v), .bt_ready (bt_r), .bt_data (bt_d),
    .pt_valid (pt_v), .pt_ready (pt_r), .pt_data (pt_d),
    .idle (pa_idle)
  );

  for (genvar v = 0; v < NV; v++) begin : g_wl
    cv8_wload #(.NV(NV), .K(v)) u_wl (
      .clk, .rst (urst_w), .j,
      .wq_valid (wq_v[v]), .wq_ready (wq_r[v]), .wq (wq[v]),
      .arvalid (wl_arvalid[v]), .arready (wl_arready[v]),
      .araddr  (wl_araddr[v]),  .arlen   (wl_arlen[v]),
      .rvalid  (wl_rv[v]),  .rready  (wl_rready[v]),
      .rdata   (wl_rd[v]),  .rlast   (wl_rl[v]),
      .wv_valid (wv_v[v]), .wv_ready (wv_r[v]), .wv_data (wv_d[v]),
      .idle (wl_idlev[v])
    );
  end

  cv8_bias #(.WIDE(WIDE)) u_bi (
    .clk, .rst (urst_b), .start (start_q), .j,
    .arvalid (m_axi_gmem2_ARVALID), .arready (m_axi_gmem2_ARREADY),
    .araddr  (m_axi_gmem2_ARADDR),  .arlen   (m_axi_gmem2_ARLEN),
    .rvalid  (b_rv),  .rready  (m_axi_gmem2_RREADY),
    .rdata   (b_rd),  .rlast   (b_rl),
    .ok (bias_ok), .tile (bias_tile), .vec (bias_vec), .s_tile (sh_tile), .s_vec (sh_vec),
    .idle (bi_idle)
  );

  cv8_engine #(.NPIX(NPIX), .PBANK(PBANK != 0), .NV(NV)) u_en (
    .clk, .rst (urst_e), .j,
    .fq_valid (fq_v), .fq_ready (fq_r), .fq,
    .wv_valid (wv_v), .wv_ready (wv_r), .wv_data (wv_d),
    .eq_valid (eq_v), .eq_ready (eq_r), .eq,
    .pt_valid (pt_v), .pt_ready (pt_r), .pt_data (pt_d),
    .bias_ok, .bias_tile, .bias_vec,
    .dr_valid (dr_v), .dr_ready (dr_r), .dr,
    .d_ren, .d_par, .d_addr, .d_rdata, .d_free, .d_free_par,
    .idle (en_idle)
  );

  cv8_drain #(.NPIX(NPIX), .PBANK(PBANK != 0), .XB(XB)) u_dr (
    .clk, .rst (urst_d), .j,
    .dr_valid (dr_v), .dr_ready (dr_r), .dr,
    .d_ren, .d_par, .d_addr, .d_rdata, .d_free, .d_free_par,
    .sh_tile, .sh_vec,
    .run_valid (run_v), .run_ready (run_r), .run_e, .run_len, .run_dl,
    .yw_valid (yw_v), .yw_ready (yw_r), .yw_data (yw_d),
    .idle (dr_idle)
  );

  // The y writer writes XB-byte words (gmem3's beats) at XB-aligned addresses.
  cv8_ywriter #(.XB(XB)) u_yw (
    .clk, .rst (urst_y), .j,
    .run_valid (run_v), .run_ready (run_r), .run_e, .run_len, .run_dl,
    .yw_valid (yw_v), .yw_ready (yw_r), .yw_data (yw_d),
    .awvalid (m_axi_gmem3_AWVALID), .awready (m_axi_gmem3_AWREADY),
    .awaddr  (m_axi_gmem3_AWADDR),  .awlen   (m_axi_gmem3_AWLEN),
    .wvalid  (m_axi_gmem3_WVALID),  .wready  (m_axi_gmem3_WREADY),
    .wdata   (m_axi_gmem3_WDATA),   .wstrb   (m_axi_gmem3_WSTRB),
    .wlast   (m_axi_gmem3_WLAST),   .bvalid  (m_axi_gmem3_BVALID),
    .bready  (m_axi_gmem3_BREADY),
    .idle (yw_idle)
  );

  assign all_idle = !xq_v && !pq_v && !(|wq_v) && !fq_v && !eq_v && !colq_v &&
                    xl_idle && pa_idle && wl_idle && bi_idle && en_idle && dr_idle && yw_idle;

  // AXI constants and unused channels --------------------------------------------------------
  localparam logic [2:0] XSIZE = 3'($clog2(XB));   // AxSIZE of the XB-byte ports
  assign m_axi_gmem0_ARID     = '0;
  assign m_axi_gmem0_ARSIZE   = XSIZE;
  assign m_axi_gmem0_ARBURST  = 2'b01;
  assign m_axi_gmem0_ARLOCK   = 2'b00;
  assign m_axi_gmem0_ARCACHE  = 4'(C_M_AXI_GMEM0_CACHE_VALUE);
  assign m_axi_gmem0_ARPROT   = 3'(C_M_AXI_GMEM0_PROT_VALUE);
  assign m_axi_gmem0_ARQOS    = 4'b0;
  assign m_axi_gmem0_ARREGION = 4'b0;
  assign m_axi_gmem0_ARUSER   = C_M_AXI_GMEM0_ARUSER_WIDTH'(C_M_AXI_GMEM0_USER_VALUE);
  assign m_axi_gmem0_AWVALID  = 1'b0;
  assign m_axi_gmem0_AWADDR   = '0;
  assign m_axi_gmem0_AWID     = '0;
  assign m_axi_gmem0_AWLEN    = '0;
  assign m_axi_gmem0_AWSIZE   = XSIZE;
  assign m_axi_gmem0_AWBURST  = 2'b01;
  assign m_axi_gmem0_AWLOCK   = 2'b00;
  assign m_axi_gmem0_AWCACHE  = 4'(C_M_AXI_GMEM0_CACHE_VALUE);
  assign m_axi_gmem0_AWPROT   = 3'(C_M_AXI_GMEM0_PROT_VALUE);
  assign m_axi_gmem0_AWQOS    = 4'b0;
  assign m_axi_gmem0_AWREGION = 4'b0;
  assign m_axi_gmem0_AWUSER   = C_M_AXI_GMEM0_AWUSER_WIDTH'(C_M_AXI_GMEM0_USER_VALUE);
  assign m_axi_gmem0_WVALID   = 1'b0;
  assign m_axi_gmem0_WDATA    = '0;
  assign m_axi_gmem0_WSTRB    = '0;
  assign m_axi_gmem0_WLAST    = 1'b0;
  assign m_axi_gmem0_WID      = '0;
  assign m_axi_gmem0_WUSER    = C_M_AXI_GMEM0_WUSER_WIDTH'(C_M_AXI_GMEM0_USER_VALUE);
  assign m_axi_gmem0_BREADY   = 1'b1;

  assign m_axi_gmem1_ARID     = '0;
  assign m_axi_gmem1_ARSIZE   = XSIZE;
  assign m_axi_gmem1_ARBURST  = 2'b01;
  assign m_axi_gmem1_ARLOCK   = 2'b00;
  assign m_axi_gmem1_ARCACHE  = 4'(C_M_AXI_GMEM1_CACHE_VALUE);
  assign m_axi_gmem1_ARPROT   = 3'(C_M_AXI_GMEM1_PROT_VALUE);
  assign m_axi_gmem1_ARQOS    = 4'b0;
  assign m_axi_gmem1_ARREGION = 4'b0;
  assign m_axi_gmem1_ARUSER   = C_M_AXI_GMEM1_ARUSER_WIDTH'(C_M_AXI_GMEM1_USER_VALUE);
  assign m_axi_gmem1_AWVALID  = 1'b0;
  assign m_axi_gmem1_AWADDR   = '0;
  assign m_axi_gmem1_AWID     = '0;
  assign m_axi_gmem1_AWLEN    = '0;
  assign m_axi_gmem1_AWSIZE   = XSIZE;
  assign m_axi_gmem1_AWBURST  = 2'b01;
  assign m_axi_gmem1_AWLOCK   = 2'b00;
  assign m_axi_gmem1_AWCACHE  = 4'(C_M_AXI_GMEM1_CACHE_VALUE);
  assign m_axi_gmem1_AWPROT   = 3'(C_M_AXI_GMEM1_PROT_VALUE);
  assign m_axi_gmem1_AWQOS    = 4'b0;
  assign m_axi_gmem1_AWREGION = 4'b0;
  assign m_axi_gmem1_AWUSER   = C_M_AXI_GMEM1_AWUSER_WIDTH'(C_M_AXI_GMEM1_USER_VALUE);
  assign m_axi_gmem1_WVALID   = 1'b0;
  assign m_axi_gmem1_WDATA    = '0;
  assign m_axi_gmem1_WSTRB    = '0;
  assign m_axi_gmem1_WLAST    = 1'b0;
  assign m_axi_gmem1_WID      = '0;
  assign m_axi_gmem1_WUSER    = C_M_AXI_GMEM1_WUSER_WIDTH'(C_M_AXI_GMEM1_USER_VALUE);
  assign m_axi_gmem1_BREADY   = 1'b1;

  assign m_axi_gmem2_ARID     = '0;
  assign m_axi_gmem2_ARSIZE   = 3'b100;
  assign m_axi_gmem2_ARBURST  = 2'b01;
  assign m_axi_gmem2_ARLOCK   = 2'b00;
  assign m_axi_gmem2_ARCACHE  = 4'(C_M_AXI_GMEM2_CACHE_VALUE);
  assign m_axi_gmem2_ARPROT   = 3'(C_M_AXI_GMEM2_PROT_VALUE);
  assign m_axi_gmem2_ARQOS    = 4'b0;
  assign m_axi_gmem2_ARREGION = 4'b0;
  assign m_axi_gmem2_ARUSER   = C_M_AXI_GMEM2_ARUSER_WIDTH'(C_M_AXI_GMEM2_USER_VALUE);
  assign m_axi_gmem2_AWVALID  = 1'b0;
  assign m_axi_gmem2_AWADDR   = '0;
  assign m_axi_gmem2_AWID     = '0;
  assign m_axi_gmem2_AWLEN    = '0;
  assign m_axi_gmem2_AWSIZE   = 3'b100;
  assign m_axi_gmem2_AWBURST  = 2'b01;
  assign m_axi_gmem2_AWLOCK   = 2'b00;
  assign m_axi_gmem2_AWCACHE  = 4'(C_M_AXI_GMEM2_CACHE_VALUE);
  assign m_axi_gmem2_AWPROT   = 3'(C_M_AXI_GMEM2_PROT_VALUE);
  assign m_axi_gmem2_AWQOS    = 4'b0;
  assign m_axi_gmem2_AWREGION = 4'b0;
  assign m_axi_gmem2_AWUSER   = C_M_AXI_GMEM2_AWUSER_WIDTH'(C_M_AXI_GMEM2_USER_VALUE);
  assign m_axi_gmem2_WVALID   = 1'b0;
  assign m_axi_gmem2_WDATA    = '0;
  assign m_axi_gmem2_WSTRB    = '0;
  assign m_axi_gmem2_WLAST    = 1'b0;
  assign m_axi_gmem2_WID      = '0;
  assign m_axi_gmem2_WUSER    = C_M_AXI_GMEM2_WUSER_WIDTH'(C_M_AXI_GMEM2_USER_VALUE);
  assign m_axi_gmem2_BREADY   = 1'b1;

  assign m_axi_gmem3_AWID     = '0;
  assign m_axi_gmem3_AWSIZE   = XSIZE;
  assign m_axi_gmem3_AWBURST  = 2'b01;
  assign m_axi_gmem3_AWLOCK   = 2'b00;
  assign m_axi_gmem3_AWCACHE  = 4'(C_M_AXI_GMEM3_CACHE_VALUE);
  assign m_axi_gmem3_AWPROT   = 3'(C_M_AXI_GMEM3_PROT_VALUE);
  assign m_axi_gmem3_AWQOS    = 4'b0;
  assign m_axi_gmem3_AWREGION = 4'b0;
  assign m_axi_gmem3_AWUSER   = C_M_AXI_GMEM3_AWUSER_WIDTH'(C_M_AXI_GMEM3_USER_VALUE);
  assign m_axi_gmem3_WID      = '0;
  assign m_axi_gmem3_WUSER    = C_M_AXI_GMEM3_WUSER_WIDTH'(C_M_AXI_GMEM3_USER_VALUE);
  assign m_axi_gmem3_ARVALID  = 1'b0;
  assign m_axi_gmem3_ARADDR   = '0;
  assign m_axi_gmem3_ARID     = '0;
  assign m_axi_gmem3_ARLEN    = '0;
  assign m_axi_gmem3_ARSIZE   = XSIZE;
  assign m_axi_gmem3_ARBURST  = 2'b01;
  assign m_axi_gmem3_ARLOCK   = 2'b00;
  assign m_axi_gmem3_ARCACHE  = 4'(C_M_AXI_GMEM3_CACHE_VALUE);
  assign m_axi_gmem3_ARPROT   = 3'(C_M_AXI_GMEM3_PROT_VALUE);
  assign m_axi_gmem3_ARQOS    = 4'b0;
  assign m_axi_gmem3_ARREGION = 4'b0;
  assign m_axi_gmem3_ARUSER   = C_M_AXI_GMEM3_ARUSER_WIDTH'(C_M_AXI_GMEM3_USER_VALUE);
  assign m_axi_gmem3_RREADY   = 1'b1;

  logic unused_top;
  assign unused_top = ^{m_axi_gmem0_AWREADY, m_axi_gmem0_WREADY, m_axi_gmem0_RID,
                        m_axi_gmem0_RUSER, m_axi_gmem0_RRESP, m_axi_gmem0_BVALID,
                        m_axi_gmem0_BRESP, m_axi_gmem0_BID, m_axi_gmem0_BUSER, m_axi_gmem1_AWREADY,
                        m_axi_gmem1_WREADY, m_axi_gmem1_RID, m_axi_gmem1_RUSER, m_axi_gmem1_RRESP,
                        m_axi_gmem1_BVALID, m_axi_gmem1_BRESP, m_axi_gmem1_BID, m_axi_gmem1_BUSER,
                        m_axi_gmem2_AWREADY, m_axi_gmem2_WREADY, m_axi_gmem2_RID,
                        m_axi_gmem2_RUSER, m_axi_gmem2_RRESP, m_axi_gmem2_BVALID,
                        m_axi_gmem2_BRESP, m_axi_gmem2_BID, m_axi_gmem2_BUSER, m_axi_gmem3_ARREADY,
                        m_axi_gmem3_RVALID, m_axi_gmem3_RDATA, m_axi_gmem3_RLAST, m_axi_gmem3_RID,
                        m_axi_gmem3_RUSER, m_axi_gmem3_RRESP, m_axi_gmem3_BRESP, m_axi_gmem3_BID,
                        m_axi_gmem3_BUSER, xq_n, pq_n, wq_n, fq_n, eq_n, colq_n,
                        xl_rready, wl_rready};

endmodule
