// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
//
// The command sequencer (bcu_seq.sv) as a block-design cell: a Verilog top, since a module reference's top can't be
// SystemVerilog.  One AXI4-Lite pair per lane: s_hostN from ic_lite (the host's path, BAR0 slot N + 1) and m_kernN to
// kernel N's s_axi_ctrl (16 address bits on both, the kernels' 64 KiB register blocks; a kernel's port takes the low
// ones); the control block s_ctrl (BAR0 0xC0000) and the card-memory master m_mem (AXI4, 128 bits, INCR bursts of
// 16-byte beats).  An unbuilt lane (LANES bit clear: lane 1 in the 8-bit set) passes its host port through to its
// kernel port, which the block design leaves open.  doc/plans/BCU1525_SEQ_PLAN.md §4.
module bcu_seq_bd #(
    parameter integer LANES = 31      // lanes built, bit l = lane l = BAR0 slot l + 1 (int16 31; i8 29: no Matmul)
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_ctrl:s_host0:s_host1:s_host2:s_host3:s_host4:m_kern0:m_kern1:m_kern2:m_kern3:m_kern4:m_mem, ASSOCIATED_RESET rst_n" *)
    input  wire clk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire rst_n,
    // s_ctrl
    input  wire [15:0] s_ctrl_awaddr,  input  wire s_ctrl_awvalid, output wire s_ctrl_awready,
    input  wire [31:0] s_ctrl_wdata,   input  wire [3:0] s_ctrl_wstrb, input wire s_ctrl_wvalid, output wire s_ctrl_wready,
    output wire [1:0]  s_ctrl_bresp,   output wire s_ctrl_bvalid,  input  wire s_ctrl_bready,
    input  wire [15:0] s_ctrl_araddr,  input  wire s_ctrl_arvalid, output wire s_ctrl_arready,
    output wire [31:0] s_ctrl_rdata,   output wire [1:0] s_ctrl_rresp, output wire s_ctrl_rvalid, input wire s_ctrl_rready,
    // s_host0
    input  wire [15:0] s_host0_awaddr,  input  wire s_host0_awvalid, output wire s_host0_awready,
    input  wire [31:0] s_host0_wdata,   input  wire [3:0] s_host0_wstrb, input wire s_host0_wvalid, output wire s_host0_wready,
    output wire [1:0]  s_host0_bresp,   output wire s_host0_bvalid,  input  wire s_host0_bready,
    input  wire [15:0] s_host0_araddr,  input  wire s_host0_arvalid, output wire s_host0_arready,
    output wire [31:0] s_host0_rdata,   output wire [1:0] s_host0_rresp, output wire s_host0_rvalid, input wire s_host0_rready,
    // s_host1
    input  wire [15:0] s_host1_awaddr,  input  wire s_host1_awvalid, output wire s_host1_awready,
    input  wire [31:0] s_host1_wdata,   input  wire [3:0] s_host1_wstrb, input wire s_host1_wvalid, output wire s_host1_wready,
    output wire [1:0]  s_host1_bresp,   output wire s_host1_bvalid,  input  wire s_host1_bready,
    input  wire [15:0] s_host1_araddr,  input  wire s_host1_arvalid, output wire s_host1_arready,
    output wire [31:0] s_host1_rdata,   output wire [1:0] s_host1_rresp, output wire s_host1_rvalid, input wire s_host1_rready,
    // s_host2
    input  wire [15:0] s_host2_awaddr,  input  wire s_host2_awvalid, output wire s_host2_awready,
    input  wire [31:0] s_host2_wdata,   input  wire [3:0] s_host2_wstrb, input wire s_host2_wvalid, output wire s_host2_wready,
    output wire [1:0]  s_host2_bresp,   output wire s_host2_bvalid,  input  wire s_host2_bready,
    input  wire [15:0] s_host2_araddr,  input  wire s_host2_arvalid, output wire s_host2_arready,
    output wire [31:0] s_host2_rdata,   output wire [1:0] s_host2_rresp, output wire s_host2_rvalid, input wire s_host2_rready,
    // s_host3
    input  wire [15:0] s_host3_awaddr,  input  wire s_host3_awvalid, output wire s_host3_awready,
    input  wire [31:0] s_host3_wdata,   input  wire [3:0] s_host3_wstrb, input wire s_host3_wvalid, output wire s_host3_wready,
    output wire [1:0]  s_host3_bresp,   output wire s_host3_bvalid,  input  wire s_host3_bready,
    input  wire [15:0] s_host3_araddr,  input  wire s_host3_arvalid, output wire s_host3_arready,
    output wire [31:0] s_host3_rdata,   output wire [1:0] s_host3_rresp, output wire s_host3_rvalid, input wire s_host3_rready,
    // s_host4
    input  wire [15:0] s_host4_awaddr,  input  wire s_host4_awvalid, output wire s_host4_awready,
    input  wire [31:0] s_host4_wdata,   input  wire [3:0] s_host4_wstrb, input wire s_host4_wvalid, output wire s_host4_wready,
    output wire [1:0]  s_host4_bresp,   output wire s_host4_bvalid,  input  wire s_host4_bready,
    input  wire [15:0] s_host4_araddr,  input  wire s_host4_arvalid, output wire s_host4_arready,
    output wire [31:0] s_host4_rdata,   output wire [1:0] s_host4_rresp, output wire s_host4_rvalid, input wire s_host4_rready,
    // m_kern0
    output wire [15:0] m_kern0_awaddr,  output wire m_kern0_awvalid, input  wire m_kern0_awready,
    output wire [31:0] m_kern0_wdata,   output wire [3:0] m_kern0_wstrb, output wire m_kern0_wvalid, input wire m_kern0_wready,
    input  wire [1:0]  m_kern0_bresp,   input  wire m_kern0_bvalid,  output wire m_kern0_bready,
    output wire [15:0] m_kern0_araddr,  output wire m_kern0_arvalid, input  wire m_kern0_arready,
    input  wire [31:0] m_kern0_rdata,   input  wire [1:0] m_kern0_rresp, input  wire m_kern0_rvalid, output wire m_kern0_rready,
    // m_kern1
    output wire [15:0] m_kern1_awaddr,  output wire m_kern1_awvalid, input  wire m_kern1_awready,
    output wire [31:0] m_kern1_wdata,   output wire [3:0] m_kern1_wstrb, output wire m_kern1_wvalid, input wire m_kern1_wready,
    input  wire [1:0]  m_kern1_bresp,   input  wire m_kern1_bvalid,  output wire m_kern1_bready,
    output wire [15:0] m_kern1_araddr,  output wire m_kern1_arvalid, input  wire m_kern1_arready,
    input  wire [31:0] m_kern1_rdata,   input  wire [1:0] m_kern1_rresp, input  wire m_kern1_rvalid, output wire m_kern1_rready,
    // m_kern2
    output wire [15:0] m_kern2_awaddr,  output wire m_kern2_awvalid, input  wire m_kern2_awready,
    output wire [31:0] m_kern2_wdata,   output wire [3:0] m_kern2_wstrb, output wire m_kern2_wvalid, input wire m_kern2_wready,
    input  wire [1:0]  m_kern2_bresp,   input  wire m_kern2_bvalid,  output wire m_kern2_bready,
    output wire [15:0] m_kern2_araddr,  output wire m_kern2_arvalid, input  wire m_kern2_arready,
    input  wire [31:0] m_kern2_rdata,   input  wire [1:0] m_kern2_rresp, input  wire m_kern2_rvalid, output wire m_kern2_rready,
    // m_kern3
    output wire [15:0] m_kern3_awaddr,  output wire m_kern3_awvalid, input  wire m_kern3_awready,
    output wire [31:0] m_kern3_wdata,   output wire [3:0] m_kern3_wstrb, output wire m_kern3_wvalid, input wire m_kern3_wready,
    input  wire [1:0]  m_kern3_bresp,   input  wire m_kern3_bvalid,  output wire m_kern3_bready,
    output wire [15:0] m_kern3_araddr,  output wire m_kern3_arvalid, input  wire m_kern3_arready,
    input  wire [31:0] m_kern3_rdata,   input  wire [1:0] m_kern3_rresp, input  wire m_kern3_rvalid, output wire m_kern3_rready,
    // m_kern4
    output wire [15:0] m_kern4_awaddr,  output wire m_kern4_awvalid, input  wire m_kern4_awready,
    output wire [31:0] m_kern4_wdata,   output wire [3:0] m_kern4_wstrb, output wire m_kern4_wvalid, input wire m_kern4_wready,
    input  wire [1:0]  m_kern4_bresp,   input  wire m_kern4_bvalid,  output wire m_kern4_bready,
    output wire [15:0] m_kern4_araddr,  output wire m_kern4_arvalid, input  wire m_kern4_arready,
    input  wire [31:0] m_kern4_rdata,   input  wire [1:0] m_kern4_rresp, input  wire m_kern4_rvalid, output wire m_kern4_rready,
    // m_mem: declared port by port so that its limits reach the interconnect (a module reference's interface
    // parameters are read-only in the block design): program reads of at most 16 beats, as many in flight as
    // the 512-beat fetch FIFO has room for (bcu_seq_fetch.sv); trace lines of 4 beats, at most 4 awaiting B
    // (bcu_seq_trace.sv)
    (* X_INTERFACE_PARAMETER = "NUM_READ_OUTSTANDING 32, NUM_WRITE_OUTSTANDING 4, MAX_BURST_LENGTH 16, SUPPORTS_NARROW_BURST 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem AWADDR" *) output wire [63:0] m_mem_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem AWLEN" *) output wire [7:0] m_mem_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem AWSIZE" *) output wire [2:0] m_mem_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem AWBURST" *) output wire [1:0] m_mem_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem AWCACHE" *) output wire [3:0] m_mem_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem AWPROT" *) output wire [2:0] m_mem_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem AWVALID" *) output wire m_mem_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem AWREADY" *) input  wire m_mem_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem WDATA" *) output wire [127:0] m_mem_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem WSTRB" *) output wire [15:0] m_mem_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem WLAST" *) output wire m_mem_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem WVALID" *) output wire m_mem_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem WREADY" *) input  wire m_mem_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem BRESP" *) input  wire [1:0] m_mem_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem BVALID" *) input  wire m_mem_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem BREADY" *) output wire m_mem_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem ARADDR" *) output wire [63:0] m_mem_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem ARLEN" *) output wire [7:0] m_mem_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem ARSIZE" *) output wire [2:0] m_mem_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem ARBURST" *) output wire [1:0] m_mem_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem ARCACHE" *) output wire [3:0] m_mem_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem ARPROT" *) output wire [2:0] m_mem_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem ARVALID" *) output wire m_mem_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem ARREADY" *) input  wire m_mem_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem RDATA" *) input  wire [127:0] m_mem_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem RRESP" *) input  wire [1:0] m_mem_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem RLAST" *) input  wire m_mem_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem RVALID" *) input  wire m_mem_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_mem RREADY" *) output wire m_mem_rready,
    // interrupts: the kernels' lines in, theirs to the host while the sequencer doesn't own the lane, its own
    input  wire [4:0]   irq_in,
    output wire [4:0]   kirq_host,
    (* X_INTERFACE_INFO = "xilinx.com:signal:interrupt:1.0 irq_host INTERRUPT" *)
    (* X_INTERFACE_PARAMETER = "SENSITIVITY LEVEL_HIGH" *)
    output wire         irq_host
);
    // 16-byte beats, INCR, normal non-cacheable bufferable (modifiable: the interconnect may pack and split), data
    assign m_mem_awsize = 3'b100;  assign m_mem_awburst = 2'b01;  assign m_mem_awcache = 4'b0011;
    assign m_mem_awprot = 3'b000;
    assign m_mem_arsize = 3'b100;  assign m_mem_arburst = 2'b01;  assign m_mem_arcache = 4'b0011;
    assign m_mem_arprot = 3'b000;

    bcu_seq #(.NL(5), .LANES(LANES[15:0]), .KAW(16)) u_seq (
        .clk(clk), .rst_n(rst_n),
        .c_awvalid(s_ctrl_awvalid), .c_awready(s_ctrl_awready), .c_awaddr(s_ctrl_awaddr),
        .c_wvalid(s_ctrl_wvalid),   .c_wready(s_ctrl_wready),   .c_wdata(s_ctrl_wdata),
        .c_bvalid(s_ctrl_bvalid),   .c_bready(s_ctrl_bready),   .c_bresp(s_ctrl_bresp),
        .c_arvalid(s_ctrl_arvalid), .c_arready(s_ctrl_arready), .c_araddr(s_ctrl_araddr),
        .c_rvalid(s_ctrl_rvalid),   .c_rready(s_ctrl_rready),   .c_rdata(s_ctrl_rdata), .c_rresp(s_ctrl_rresp),
        .h_awvalid({s_host4_awvalid, s_host3_awvalid, s_host2_awvalid, s_host1_awvalid, s_host0_awvalid}),
        .h_awready({s_host4_awready, s_host3_awready, s_host2_awready, s_host1_awready, s_host0_awready}),
        .h_awaddr({s_host4_awaddr, s_host3_awaddr, s_host2_awaddr, s_host1_awaddr, s_host0_awaddr}),
        .h_wvalid({s_host4_wvalid, s_host3_wvalid, s_host2_wvalid, s_host1_wvalid, s_host0_wvalid}),
        .h_wready({s_host4_wready, s_host3_wready, s_host2_wready, s_host1_wready, s_host0_wready}),
        .h_wdata({s_host4_wdata, s_host3_wdata, s_host2_wdata, s_host1_wdata, s_host0_wdata}),
        .h_wstrb({s_host4_wstrb, s_host3_wstrb, s_host2_wstrb, s_host1_wstrb, s_host0_wstrb}),
        .h_bvalid({s_host4_bvalid, s_host3_bvalid, s_host2_bvalid, s_host1_bvalid, s_host0_bvalid}),
        .h_bready({s_host4_bready, s_host3_bready, s_host2_bready, s_host1_bready, s_host0_bready}),
        .h_bresp({s_host4_bresp, s_host3_bresp, s_host2_bresp, s_host1_bresp, s_host0_bresp}),
        .h_arvalid({s_host4_arvalid, s_host3_arvalid, s_host2_arvalid, s_host1_arvalid, s_host0_arvalid}),
        .h_arready({s_host4_arready, s_host3_arready, s_host2_arready, s_host1_arready, s_host0_arready}),
        .h_araddr({s_host4_araddr, s_host3_araddr, s_host2_araddr, s_host1_araddr, s_host0_araddr}),
        .h_rvalid({s_host4_rvalid, s_host3_rvalid, s_host2_rvalid, s_host1_rvalid, s_host0_rvalid}),
        .h_rready({s_host4_rready, s_host3_rready, s_host2_rready, s_host1_rready, s_host0_rready}),
        .h_rdata({s_host4_rdata, s_host3_rdata, s_host2_rdata, s_host1_rdata, s_host0_rdata}),
        .h_rresp({s_host4_rresp, s_host3_rresp, s_host2_rresp, s_host1_rresp, s_host0_rresp}),
        .k_awvalid({m_kern4_awvalid, m_kern3_awvalid, m_kern2_awvalid, m_kern1_awvalid, m_kern0_awvalid}),
        .k_awready({m_kern4_awready, m_kern3_awready, m_kern2_awready, m_kern1_awready, m_kern0_awready}),
        .k_awaddr({m_kern4_awaddr, m_kern3_awaddr, m_kern2_awaddr, m_kern1_awaddr, m_kern0_awaddr}),
        .k_wvalid({m_kern4_wvalid, m_kern3_wvalid, m_kern2_wvalid, m_kern1_wvalid, m_kern0_wvalid}),
        .k_wready({m_kern4_wready, m_kern3_wready, m_kern2_wready, m_kern1_wready, m_kern0_wready}),
        .k_wdata({m_kern4_wdata, m_kern3_wdata, m_kern2_wdata, m_kern1_wdata, m_kern0_wdata}),
        .k_wstrb({m_kern4_wstrb, m_kern3_wstrb, m_kern2_wstrb, m_kern1_wstrb, m_kern0_wstrb}),
        .k_bvalid({m_kern4_bvalid, m_kern3_bvalid, m_kern2_bvalid, m_kern1_bvalid, m_kern0_bvalid}),
        .k_bready({m_kern4_bready, m_kern3_bready, m_kern2_bready, m_kern1_bready, m_kern0_bready}),
        .k_bresp({m_kern4_bresp, m_kern3_bresp, m_kern2_bresp, m_kern1_bresp, m_kern0_bresp}),
        .k_arvalid({m_kern4_arvalid, m_kern3_arvalid, m_kern2_arvalid, m_kern1_arvalid, m_kern0_arvalid}),
        .k_arready({m_kern4_arready, m_kern3_arready, m_kern2_arready, m_kern1_arready, m_kern0_arready}),
        .k_araddr({m_kern4_araddr, m_kern3_araddr, m_kern2_araddr, m_kern1_araddr, m_kern0_araddr}),
        .k_rvalid({m_kern4_rvalid, m_kern3_rvalid, m_kern2_rvalid, m_kern1_rvalid, m_kern0_rvalid}),
        .k_rready({m_kern4_rready, m_kern3_rready, m_kern2_rready, m_kern1_rready, m_kern0_rready}),
        .k_rdata({m_kern4_rdata, m_kern3_rdata, m_kern2_rdata, m_kern1_rdata, m_kern0_rdata}),
        .k_rresp({m_kern4_rresp, m_kern3_rresp, m_kern2_rresp, m_kern1_rresp, m_kern0_rresp}),
        .irq_in(irq_in), .kirq_host(kirq_host), .irq_host(irq_host),
        .m_arvalid(m_mem_arvalid), .m_arready(m_mem_arready), .m_araddr(m_mem_araddr), .m_arlen(m_mem_arlen),
        .m_rvalid(m_mem_rvalid),   .m_rready(m_mem_rready),   .m_rdata(m_mem_rdata),   .m_rresp(m_mem_rresp),
        .m_awvalid(m_mem_awvalid), .m_awready(m_mem_awready), .m_awaddr(m_mem_awaddr), .m_awlen(m_mem_awlen),
        .m_wvalid(m_mem_wvalid),   .m_wready(m_mem_wready),   .m_wdata(m_mem_wdata),   .m_wstrb(m_mem_wstrb),
        .m_wlast(m_mem_wlast),
        .m_bvalid(m_mem_bvalid),   .m_bready(m_mem_bready),   .m_bresp(m_mem_bresp)
    );
endmodule
