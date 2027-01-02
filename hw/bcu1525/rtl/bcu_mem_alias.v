// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
//
// The interleaved alias of card memory (layout 3): one per memory master, between the master and ic_mem.  An address
// below bit 38 passes unchanged (channel c at c << 36, as before); an address with bit 38 set is a page of the
// interleaved window, whose 4 KiB pages go round robin over the 2^CH_BITS channels:
//
//     alias offset a (bits 37:0)  ->  channel a[12 +: CH_BITS], in-channel offset {a[37:12 + CH_BITS], a[11:0]}
//
// a permutation of the address bits, so every page of the window is one page of one channel and the window holds
// 2^CH_BITS times the smallest channel.  An AXI burst never crosses 4 KiB, so each burst stays on one channel; a
// stream through the window spreads its bursts over every channel, which one channel's bandwidth bounded before
// (doc/plans/CONV8_WIDE_PLAN.md §7).  AW and AR go through a register slice (two entries, full rate; the address
// remapped on the way in), which cuts the master's address and ready paths from ic_mem's decode: the card's design
// closes 214 MHz at 0.72 V with no slack to spare.  W, B and R pass through.  One copy per set of master
// declarations (bd.tcl: a module reference's interface parameters are read-only), hence one top module with the
// slice written twice.  A Verilog top, since a module reference's top can't be SystemVerilog.
module bcu_mem_alias #(
    parameter integer DATA_W  = 128,
    parameter integer ID_W    = 1,
    parameter integer CH_BITS = 2     // 1: channels 0-1, 2: channels 0-3
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:m_axi, ASSOCIATED_RESET rst_n" *)
    input  wire clk,                  // the master's clock
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_n RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire rst_n,                // the master's reset

    // s_axi: from the master
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWID" *)
    input  wire [ID_W-1:0]      s_axi_awid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWADDR" *)
    input  wire [63:0]          s_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWLEN" *)
    input  wire [7:0]           s_axi_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWSIZE" *)
    input  wire [2:0]           s_axi_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWBURST" *)
    input  wire [1:0]           s_axi_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWLOCK" *)
    input  wire                 s_axi_awlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWCACHE" *)
    input  wire [3:0]           s_axi_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWPROT" *)
    input  wire [2:0]           s_axi_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWQOS" *)
    input  wire [3:0]           s_axi_awqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWREGION" *)
    input  wire [3:0]           s_axi_awregion,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWVALID" *)
    input  wire                 s_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi AWREADY" *)
    output wire                 s_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi WDATA" *)
    input  wire [DATA_W-1:0]    s_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi WSTRB" *)
    input  wire [DATA_W/8-1:0]  s_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi WLAST" *)
    input  wire                 s_axi_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi WVALID" *)
    input  wire                 s_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi WREADY" *)
    output wire                 s_axi_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi BID" *)
    output wire [ID_W-1:0]      s_axi_bid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi BRESP" *)
    output wire [1:0]           s_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi BVALID" *)
    output wire                 s_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi BREADY" *)
    input  wire                 s_axi_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARID" *)
    input  wire [ID_W-1:0]      s_axi_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARADDR" *)
    input  wire [63:0]          s_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARLEN" *)
    input  wire [7:0]           s_axi_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARSIZE" *)
    input  wire [2:0]           s_axi_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARBURST" *)
    input  wire [1:0]           s_axi_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARLOCK" *)
    input  wire                 s_axi_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARCACHE" *)
    input  wire [3:0]           s_axi_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARPROT" *)
    input  wire [2:0]           s_axi_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARQOS" *)
    input  wire [3:0]           s_axi_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARREGION" *)
    input  wire [3:0]           s_axi_arregion,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARVALID" *)
    input  wire                 s_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi ARREADY" *)
    output wire                 s_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi RID" *)
    output wire [ID_W-1:0]      s_axi_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi RDATA" *)
    output wire [DATA_W-1:0]    s_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi RRESP" *)
    output wire [1:0]           s_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi RLAST" *)
    output wire                 s_axi_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi RVALID" *)
    output wire                 s_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi RREADY" *)
    input  wire                 s_axi_rready,
    // m_axi: to ic_mem; bd.tcl's copy declares the master's parameters here (BCU_ALIAS_M_PARAMS)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWID" *)
    (* X_INTERFACE_PARAMETER = "PROTOCOL AXI4, READ_WRITE_MODE READ_WRITE, NUM_READ_OUTSTANDING 16, NUM_WRITE_OUTSTANDING 16, MAX_BURST_LENGTH 256, NUM_READ_THREADS 1, NUM_WRITE_THREADS 1, SUPPORTS_NARROW_BURST 0" *)  // BCU_ALIAS_M_PARAMS
    output wire [ID_W-1:0]      m_axi_awid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWADDR" *)
    output wire [63:0]          m_axi_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWLEN" *)
    output wire [7:0]           m_axi_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWSIZE" *)
    output wire [2:0]           m_axi_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWBURST" *)
    output wire [1:0]           m_axi_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWLOCK" *)
    output wire                 m_axi_awlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWCACHE" *)
    output wire [3:0]           m_axi_awcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWPROT" *)
    output wire [2:0]           m_axi_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWQOS" *)
    output wire [3:0]           m_axi_awqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWREGION" *)
    output wire [3:0]           m_axi_awregion,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWVALID" *)
    output wire                 m_axi_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi AWREADY" *)
    input  wire                 m_axi_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi WDATA" *)
    output wire [DATA_W-1:0]    m_axi_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi WSTRB" *)
    output wire [DATA_W/8-1:0]  m_axi_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi WLAST" *)
    output wire                 m_axi_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi WVALID" *)
    output wire                 m_axi_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi WREADY" *)
    input  wire                 m_axi_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi BID" *)
    input  wire [ID_W-1:0]      m_axi_bid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi BRESP" *)
    input  wire [1:0]           m_axi_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi BVALID" *)
    input  wire                 m_axi_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi BREADY" *)
    output wire                 m_axi_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARID" *)
    output wire [ID_W-1:0]      m_axi_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARADDR" *)
    output wire [63:0]          m_axi_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARLEN" *)
    output wire [7:0]           m_axi_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARSIZE" *)
    output wire [2:0]           m_axi_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARBURST" *)
    output wire [1:0]           m_axi_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARLOCK" *)
    output wire                 m_axi_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARCACHE" *)
    output wire [3:0]           m_axi_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARPROT" *)
    output wire [2:0]           m_axi_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARQOS" *)
    output wire [3:0]           m_axi_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARREGION" *)
    output wire [3:0]           m_axi_arregion,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARVALID" *)
    output wire                 m_axi_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi ARREADY" *)
    input  wire                 m_axi_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi RID" *)
    input  wire [ID_W-1:0]      m_axi_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi RDATA" *)
    input  wire [DATA_W-1:0]    m_axi_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi RRESP" *)
    input  wire [1:0]           m_axi_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi RLAST" *)
    input  wire                 m_axi_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi RVALID" *)
    input  wire                 m_axi_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi RREADY" *)
    output wire                 m_axi_rready
);
    // the window's page of alias offset a: channel a[12 +: CH_BITS] at {a[37:12 + CH_BITS], a[11:0]}
    function [63:0] remap;
        input [63:0] a;
        begin
            if (!a[38])
                remap = a;
            else if (CH_BITS == 2)
                remap = {26'd0, a[13:12], a[37:14], a[11:0]};
            else
                remap = {26'd0, 1'b0, a[12], a[36:13], a[11:0]};
        end
    endfunction

    // --- AW and AR: a two-entry slice each.  The output register m_* takes the input when it is empty or drained;
    // while it stalls, one more beat waits in the skid register, and ready drops until it moves on.
    localparam integer AP = ID_W + 64 + 8 + 3 + 2 + 1 + 4 + 3 + 4 + 4;     // id addr len size burst lock cache prot qos region
    wire [AP-1:0] aw_in = {s_axi_awid, remap(s_axi_awaddr), s_axi_awlen, s_axi_awsize, s_axi_awburst, s_axi_awlock,
                           s_axi_awcache, s_axi_awprot, s_axi_awqos, s_axi_awregion};
    wire [AP-1:0] ar_in = {s_axi_arid, remap(s_axi_araddr), s_axi_arlen, s_axi_arsize, s_axi_arburst, s_axi_arlock,
                           s_axi_arcache, s_axi_arprot, s_axi_arqos, s_axi_arregion};
    reg  [AP-1:0] aw_q, aw_skid, ar_q, ar_skid;
    reg           aw_v, aw_sv, ar_v, ar_sv;

    always @(posedge clk) begin
        if (!rst_n) begin
            aw_v <= 1'b0;
            aw_sv <= 1'b0;
        end else if (!aw_v || m_axi_awready) begin
            aw_v  <= aw_sv | s_axi_awvalid;
            aw_q  <= aw_sv ? aw_skid : aw_in;
            aw_sv <= 1'b0;
        end else if (s_axi_awvalid && !aw_sv) begin
            aw_sv   <= 1'b1;
            aw_skid <= aw_in;
        end
    end
    always @(posedge clk) begin
        if (!rst_n) begin
            ar_v <= 1'b0;
            ar_sv <= 1'b0;
        end else if (!ar_v || m_axi_arready) begin
            ar_v  <= ar_sv | s_axi_arvalid;
            ar_q  <= ar_sv ? ar_skid : ar_in;
            ar_sv <= 1'b0;
        end else if (s_axi_arvalid && !ar_sv) begin
            ar_sv   <= 1'b1;
            ar_skid <= ar_in;
        end
    end

    assign s_axi_awready = !aw_sv;
    assign m_axi_awvalid = aw_v;
    assign {m_axi_awid, m_axi_awaddr, m_axi_awlen, m_axi_awsize, m_axi_awburst, m_axi_awlock, m_axi_awcache,
            m_axi_awprot, m_axi_awqos, m_axi_awregion} = aw_q;
    assign s_axi_arready = !ar_sv;
    assign m_axi_arvalid = ar_v;
    assign {m_axi_arid, m_axi_araddr, m_axi_arlen, m_axi_arsize, m_axi_arburst, m_axi_arlock, m_axi_arcache,
            m_axi_arprot, m_axi_arqos, m_axi_arregion} = ar_q;

    // --- W, B, R: through
    assign m_axi_wdata    = s_axi_wdata;     assign m_axi_wstrb    = s_axi_wstrb;
    assign m_axi_wlast    = s_axi_wlast;     assign m_axi_wvalid   = s_axi_wvalid;
    assign s_axi_wready   = m_axi_wready;
    assign s_axi_bid      = m_axi_bid;       assign s_axi_bresp    = m_axi_bresp;
    assign s_axi_bvalid   = m_axi_bvalid;    assign m_axi_bready   = s_axi_bready;
    assign s_axi_rid      = m_axi_rid;       assign s_axi_rdata    = m_axi_rdata;
    assign s_axi_rresp    = m_axi_rresp;     assign s_axi_rlast    = m_axi_rlast;
    assign s_axi_rvalid   = m_axi_rvalid;    assign m_axi_rready   = s_axi_rready;
endmodule
