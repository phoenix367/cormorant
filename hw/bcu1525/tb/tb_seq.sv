// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
// ---------------------------------------------------------------------------
// tb_seq — the command sequencer (hw/bcu1525/rtl/bcu_seq.sv) with five
// tb_kernel stubs on its lanes.  The C++ side (tb_main.cpp) drives the
// control block, the host's path to one lane at a time (hl) and the card
// memory, and checks everything the stubs report.
// ---------------------------------------------------------------------------
module tb_seq #(
  parameter logic [15:0] LANES = 16'h001D
) (
  input  logic         clk,
  input  logic         rst_n,
  // control block
  input  logic         c_awvalid, output logic c_awready, input logic [15:0] c_awaddr,
  input  logic         c_wvalid,  output logic c_wready,  input logic [31:0] c_wdata,
  output logic         c_bvalid,  input  logic c_bready,  output logic [1:0] c_bresp,
  input  logic         c_arvalid, output logic c_arready, input logic [15:0] c_araddr,
  output logic         c_rvalid,  input  logic c_rready,  output logic [31:0] c_rdata, output logic [1:0] c_rresp,
  // the host's path to lane hl
  input  logic [2:0]   hl,
  input  logic         p_awvalid, output logic p_awready, input logic [11:0] p_awaddr,
  input  logic         p_wvalid,  output logic p_wready,  input logic [31:0] p_wdata,
  output logic         p_bvalid,  input  logic p_bready,  output logic [1:0] p_bresp,
  input  logic         p_arvalid, output logic p_arready, input logic [11:0] p_araddr,
  output logic         p_rvalid,  input  logic p_rready,  output logic [31:0] p_rdata, output logic [1:0] p_rresp,
  // card memory
  output logic         m_arvalid, input  logic m_arready, output logic [63:0] m_araddr, output logic [7:0] m_arlen,
  input  logic         m_rvalid,  output logic m_rready,  input  logic [127:0] m_rdata, input logic [1:0] m_rresp,
  output logic         m_awvalid, input  logic m_awready, output logic [63:0] m_awaddr, output logic [7:0] m_awlen,
  output logic         m_wvalid,  input  logic m_wready,  output logic [127:0] m_wdata, output logic [15:0] m_wstrb,
  output logic         m_wlast,
  input  logic         m_bvalid,  output logic m_bready,  input  logic [1:0] m_bresp,
  // interrupts and ownership, for the checks
  output logic         irq_host,
  output logic [4:0]   kirq_host,
  output logic [4:0]   irq_k,
  output logic [4:0]   own_o,
  input  logic [4:0]   k_spur       // a stub's ap_done with no job, for one cycle (directed tests)
);
  localparam int NL = 5, KAW = 12;

  logic [NL-1:0]          h_awvalid, h_awready, h_wvalid, h_wready, h_bvalid, h_bready;
  logic [NL-1:0]          h_arvalid, h_arready, h_rvalid, h_rready;
  logic [NL-1:0][KAW-1:0] h_awaddr, h_araddr;
  logic [NL-1:0][31:0]    h_wdata, h_rdata;
  logic [NL-1:0][3:0]     h_wstrb;
  logic [NL-1:0][1:0]     h_bresp, h_rresp;
  logic [NL-1:0]          k_awvalid, k_awready, k_wvalid, k_wready, k_bvalid, k_bready;
  logic [NL-1:0]          k_arvalid, k_arready, k_rvalid, k_rready;
  logic [NL-1:0][KAW-1:0] k_awaddr, k_araddr;
  logic [NL-1:0][31:0]    k_wdata, k_rdata;
  logic [NL-1:0][3:0]     k_wstrb;
  logic [NL-1:0][1:0]     k_bresp, k_rresp;

  always_comb begin
    for (int l = 0; l < NL; l++) begin
      h_awvalid[l] = p_awvalid && (int'(hl) == l);
      h_wvalid[l]  = p_wvalid  && (int'(hl) == l);
      h_bready[l]  = p_bready  && (int'(hl) == l);
      h_arvalid[l] = p_arvalid && (int'(hl) == l);
      h_rready[l]  = p_rready  && (int'(hl) == l);
      h_awaddr[l]  = p_awaddr;
      h_araddr[l]  = p_araddr;
      h_wdata[l]   = p_wdata;
      h_wstrb[l]   = 4'hF;
    end
    p_awready = h_awready[hl];
    p_wready  = h_wready[hl];
    p_bvalid  = h_bvalid[hl];
    p_bresp   = h_bresp[hl];
    p_arready = h_arready[hl];
    p_rvalid  = h_rvalid[hl];
    p_rdata   = h_rdata[hl];
    p_rresp   = h_rresp[hl];
  end

  logic rst;
  always_ff @(posedge clk) rst <= !rst_n;

  bcu_seq #(.NL(NL), .LANES(LANES), .KAW(KAW)) u_seq (
    .clk, .rst_n,
    .c_awvalid, .c_awready, .c_awaddr, .c_wvalid, .c_wready, .c_wdata, .c_bvalid, .c_bready, .c_bresp,
    .c_arvalid, .c_arready, .c_araddr, .c_rvalid, .c_rready, .c_rdata, .c_rresp,
    .h_awvalid, .h_awready, .h_awaddr, .h_wvalid, .h_wready, .h_wdata, .h_wstrb, .h_bvalid, .h_bready, .h_bresp,
    .h_arvalid, .h_arready, .h_araddr, .h_rvalid, .h_rready, .h_rdata, .h_rresp,
    .k_awvalid, .k_awready, .k_awaddr, .k_wvalid, .k_wready, .k_wdata, .k_wstrb, .k_bvalid, .k_bready, .k_bresp,
    .k_arvalid, .k_arready, .k_araddr, .k_rvalid, .k_rready, .k_rdata, .k_rresp,
    .irq_in(irq_k), .kirq_host, .irq_host,
    .m_arvalid, .m_arready, .m_araddr, .m_arlen, .m_rvalid, .m_rready, .m_rdata, .m_rresp,
    .m_awvalid, .m_awready, .m_awaddr, .m_awlen, .m_wvalid, .m_wready, .m_wdata, .m_wstrb, .m_wlast,
    .m_bvalid, .m_bready, .m_bresp
  );
  assign own_o = u_seq.own[NL-1:0];

  for (genvar l = 0; l < NL; l++) begin : g_k
    tb_kernel #(.LANE(l), .KAW(KAW)) u_k (
      .clk, .rst,
      .awvalid(k_awvalid[l]), .awready(k_awready[l]), .awaddr(k_awaddr[l]),
      .wvalid(k_wvalid[l]),   .wready(k_wready[l]),   .wdata(k_wdata[l]), .wstrb(k_wstrb[l]),
      .bvalid(k_bvalid[l]),   .bready(k_bready[l]),   .bresp(k_bresp[l]),
      .arvalid(k_arvalid[l]), .arready(k_arready[l]), .araddr(k_araddr[l]),
      .rvalid(k_rvalid[l]),   .rready(k_rready[l]),   .rdata(k_rdata[l]), .rresp(k_rresp[l]),
      .interrupt(irq_k[l]), .spur(k_spur[l])
    );
  end
endmodule
