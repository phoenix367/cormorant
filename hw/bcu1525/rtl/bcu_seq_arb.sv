// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
// ---------------------------------------------------------------------------
// bcu_seq_arb — one kernel's control port shared by the host (BAR0 through
// ic_lite) and the command sequencer (doc/plans/BCU1525_SEQ_PLAN.md §3.2).
//
// Writes: the port belongs to the host until the sequencer asks for it (own).
// New host writes are then held back; once the host's write in progress has
// its response, the port switches to the sequencer (granted).  While it is
// granted every host write is answered here with SLVERR and never reaches the
// kernel (rej pulses once per rejected write).  When own drops and the
// sequencer has no write open, the port goes back to the host.
//
// Reads: either side may read at any time, one read at a time; the sequencer
// goes first when both ask.
//
// The kernels' control slaves (the HLS ap_ctrl_hs slaves) take one write at a
// time, AW then W, so neither side ever has two writes open.  The channels are
// passed through combinationally (the grants are registered): one LUT level
// between the masters' registered outputs and the slave.
// ---------------------------------------------------------------------------
module bcu_seq_arb #(
  parameter int KAW = 12
) (
  input  logic           clk,
  input  logic           rst,
  input  logic           own,
  output logic           granted,
  output logic           rej,
  // host (slave side)
  input  logic           h_awvalid, output logic h_awready, input logic [KAW-1:0] h_awaddr,
  input  logic           h_wvalid,  output logic h_wready,  input logic [31:0] h_wdata, input logic [3:0] h_wstrb,
  output logic           h_bvalid,  input  logic h_bready,  output logic [1:0] h_bresp,
  input  logic           h_arvalid, output logic h_arready, input logic [KAW-1:0] h_araddr,
  output logic           h_rvalid,  input  logic h_rready,  output logic [31:0] h_rdata, output logic [1:0] h_rresp,
  // sequencer (slave side)
  input  logic           s_awvalid, output logic s_awready, input logic [KAW-1:0] s_awaddr,
  input  logic           s_wvalid,  output logic s_wready,  input logic [31:0] s_wdata,
  output logic           s_bvalid,  input  logic s_bready,  output logic [1:0] s_bresp,
  input  logic           s_arvalid, output logic s_arready, input logic [KAW-1:0] s_araddr,
  output logic           s_rvalid,  input  logic s_rready,  output logic [31:0] s_rdata, output logic [1:0] s_rresp,
  // kernel (master side)
  output logic           k_awvalid, input  logic k_awready, output logic [KAW-1:0] k_awaddr,
  output logic           k_wvalid,  input  logic k_wready,  output logic [31:0] k_wdata, output logic [3:0] k_wstrb,
  input  logic           k_bvalid,  output logic k_bready,  input  logic [1:0] k_bresp,
  output logic           k_arvalid, input  logic k_arready, output logic [KAW-1:0] k_araddr,
  input  logic           k_rvalid,  output logic k_rready,  input  logic [31:0] k_rdata, input logic [1:0] k_rresp
);
  localparam logic [1:0] SLVERR = 2'b10;

  // Write path --------------------------------------------------------------
  logic wsel;            // 0 host, 1 sequencer
  logic h_open, s_open;  // a write accepted by the kernel without its response yet
  typedef enum logic [1:0] {RJ_IDLE, RJ_W, RJ_B} rj_t;
  rj_t  rj;
  logic rel;             // the port goes back to the host at this clock edge

  assign granted = wsel;
  assign rel = wsel && !own && !s_open && rj == RJ_IDLE && !(s_awvalid && k_awready);

  always_comb begin
    if (!wsel) begin
      k_awvalid = h_awvalid && !own;
      h_awready = k_awready && !own;
      k_awaddr  = h_awaddr;
      k_wvalid  = h_wvalid;
      h_wready  = k_wready;
      k_wdata   = h_wdata;
      k_wstrb   = h_wstrb;
      h_bvalid  = k_bvalid;
      h_bresp   = k_bresp;
      k_bready  = h_bready;
      s_awready = 1'b0;
      s_wready  = 1'b0;
      s_bvalid  = 1'b0;
      s_bresp   = 2'b00;
    end else begin
      k_awvalid = s_awvalid;
      s_awready = k_awready;
      k_awaddr  = s_awaddr;
      k_wvalid  = s_wvalid;
      s_wready  = k_wready;
      k_wdata   = s_wdata;
      k_wstrb   = 4'hF;
      s_bvalid  = k_bvalid;
      s_bresp   = k_bresp;
      k_bready  = s_bready;
      h_awready = (rj == RJ_IDLE) && !rel;
      h_wready  = (rj == RJ_W);
      h_bvalid  = (rj == RJ_B);
      h_bresp   = SLVERR;
    end
  end

  assign rej = wsel && (rj == RJ_B) && h_bready;

  always_ff @(posedge clk) begin
    if (rst) begin
      wsel   <= 1'b0;
      h_open <= 1'b0;
      s_open <= 1'b0;
      rj     <= RJ_IDLE;
    end else begin
      if (!wsel) begin
        if (k_awvalid && k_awready)    h_open <= 1'b1;
        else if (k_bvalid && k_bready) h_open <= 1'b0;
        if (own && !h_open) wsel <= 1'b1;
      end else begin
        if (k_awvalid && k_awready)    s_open <= 1'b1;
        else if (k_bvalid && k_bready) s_open <= 1'b0;
        case (rj)
          RJ_IDLE: if (h_awvalid && !rel) rj <= RJ_W;
          RJ_W:    if (h_wvalid)  rj <= RJ_B;
          RJ_B:    if (h_bready)  rj <= RJ_IDLE;
          default: rj <= RJ_IDLE;
        endcase
        if (rel) wsel <= 1'b0;
      end
    end
  end

  // Read path ---------------------------------------------------------------
  typedef enum logic [1:0] {RS_NONE, RS_HOST, RS_SEQ} rs_t;
  rs_t rsel;

  always_comb begin
    k_arvalid = 1'b0;
    k_araddr  = h_araddr;
    k_rready  = 1'b0;
    h_arready = 1'b0;
    h_rvalid  = 1'b0;
    s_arready = 1'b0;
    s_rvalid  = 1'b0;
    case (rsel)
      RS_HOST: begin
        k_arvalid = h_arvalid;
        h_arready = k_arready;
        h_rvalid  = k_rvalid;
        k_rready  = h_rready;
      end
      RS_SEQ: begin
        k_arvalid = s_arvalid;
        k_araddr  = s_araddr;
        s_arready = k_arready;
        s_rvalid  = k_rvalid;
        k_rready  = s_rready;
      end
      default: ;
    endcase
  end
  assign h_rdata = k_rdata;
  assign h_rresp = k_rresp;
  assign s_rdata = k_rdata;
  assign s_rresp = k_rresp;

  always_ff @(posedge clk) begin
    if (rst) rsel <= RS_NONE;
    else case (rsel)
      RS_NONE: if (s_arvalid)      rsel <= RS_SEQ;
               else if (h_arvalid) rsel <= RS_HOST;
      default: if (k_rvalid && k_rready) rsel <= RS_NONE;
    endcase
  end
endmodule
