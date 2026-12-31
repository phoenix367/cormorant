// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
// ---------------------------------------------------------------------------
// tb_kernel — a kernel's control port for the command sequencer's testbench.
//
// The AXI4-Lite slave and the ap_ctrl_hs / GIE / IER / ISR / interrupt logic
// are the RTL kernels' (kernels/vectorop_rtl/rtl/vo_ctrl_s_axi.sv): AW, then
// W, then B, one write at a time, every register updated the cycle after its
// W handshake, the interrupt registered from GIE and ISR.  Argument registers:
// 124 words from 0x10 (RPU_REG_WORDS_MAX) and a scratch word at 0x3F0 for the
// host's writes.  The core is a counter: a Start takes a job of tb_klat()
// cycles, then ap_done for one cycle.
//
// Reported to the C++ side (DPI): each job's start (with its 124 argument
// words) and done, every scratch write, and every write of an argument
// register or a Start while a job is pending (the sequencer must never).
// Faults the C++ side arms for the directed tests: SLVERR on one access
// (tb_kerr) and an ap_done with no job (the spur input: a DPI call in that
// condition ran outside the clock edge, so the C++ side drives a port).
// ---------------------------------------------------------------------------
module tb_kernel #(
  parameter int LANE = 0,
  parameter int KAW  = 12
) (
  input  logic           clk,
  input  logic           rst,
  input  logic           awvalid, output logic awready, input logic [KAW-1:0] awaddr,
  input  logic           wvalid,  output logic wready,  input logic [31:0] wdata, input logic [3:0] wstrb,
  output logic           bvalid,  input  logic bready,  output logic [1:0] bresp,
  input  logic           arvalid, output logic arready, input logic [KAW-1:0] araddr,
  output logic           rvalid,  input  logic rready,  output logic [31:0] rdata, output logic [1:0] rresp,
  output logic           interrupt,
  input  logic           spur
);
  import "DPI-C" function int  tb_klat(input int lane);
  import "DPI-C" function void tb_kreg(input int lane, input int idx, input int value);
  import "DPI-C" function void tb_kstart(input int lane);
  import "DPI-C" function void tb_kdone(input int lane);
  import "DPI-C" function void tb_kviol(input int lane, input int code, input int addr);
  import "DPI-C" function void tb_kscratch(input int lane, input int value);
  import "DPI-C" function int  tb_kerr(input int lane, input int is_read, input int addr);

  localparam logic [KAW-1:0] A_CTRL = KAW'('h00), A_GIE = KAW'('h04), A_IER = KAW'('h08), A_ISR = KAW'('h0C),
                             A_SCRATCH = KAW'('h3F0);

  // Write channel (vo_ctrl_s_axi's)
  typedef enum logic [1:0] {WR_IDLE, WR_DATA, WR_RESP} wst_t;
  wst_t           wst;
  logic [KAW-1:0] waddr;
  logic           w_hs;
  logic [31:0]    wdata_q;
  logic [3:0]     wstrb_q;
  logic           werr;

  assign awready = (wst == WR_IDLE);
  assign wready  = (wst == WR_DATA);
  assign bvalid  = (wst == WR_RESP);
  assign bresp   = werr ? 2'b10 : 2'b00;

  always_ff @(posedge clk) begin
    if (rst) begin
      wst  <= WR_IDLE;
      w_hs <= 1'b0;
    end else begin
      w_hs <= wvalid && wready;
      case (wst)
        WR_IDLE: if (awvalid) wst <= WR_DATA;
        WR_DATA: if (wvalid)  wst <= WR_RESP;
        WR_RESP: if (bready)  wst <= WR_IDLE;
        default: wst <= WR_IDLE;
      endcase
    end
    if (awvalid && awready) begin
      waddr <= {awaddr[KAW-1:2], 2'b00};
      werr  <= tb_kerr(LANE, 0, int'({awaddr[KAW-1:2], 2'b00})) != 0;
    end
    if (wvalid && wready) begin
      wdata_q <= wdata;
      wstrb_q <= wstrb;
    end
  end

  // Control / status, arguments, the core
  logic        int_ap_start, int_task_done, int_ap_idle, int_ap_ready, int_gie, int_irq;
  logic [1:0]  int_ier, int_isr;
  logic        ar_hs;
  logic [KAW-1:0] raddr;
  logic [31:0] regs [124];
  logic [31:0] scratch;
  logic        busy, ap_done, accept;
  int          cnt;

  assign accept    = int_ap_start && !busy;      // ap_ready

  initial for (int i = 0; i < 124; i++) regs[i] = '0;   // the C++ side's shadow starts at 0
  assign interrupt = int_irq;

  always_ff @(posedge clk) begin
    if (rst) begin
      int_ap_start  <= 1'b0;
      int_task_done <= 1'b0;
      int_ap_idle   <= 1'b1;
      int_ap_ready  <= 1'b0;
      int_gie       <= 1'b0;
      int_ier       <= 2'b0;
      int_isr       <= 2'b0;
      int_irq       <= 1'b0;
      busy          <= 1'b0;
      ap_done       <= 1'b0;
      scratch       <= '0;
    end else begin
      int_irq <= int_gie && (|int_isr);

      if (w_hs && waddr == A_CTRL && wstrb_q[0] && wdata_q[0]) begin
        if (busy || int_ap_start) tb_kviol(LANE, 2, 0);
        int_ap_start <= 1'b1;
      end else if (accept) begin
        int_ap_start <= 1'b0;
      end

      ap_done <= 1'b0;
      if (!busy && !accept && spur) begin
        ap_done <= 1'b1;                          // a completion nobody issued
      end else if (accept) begin
        busy <= 1'b1;
        cnt  <= tb_klat(LANE);
        for (int i = 0; i < 124; i++) tb_kreg(LANE, i, regs[i]);
        tb_kstart(LANE);
      end else if (busy) begin
        if (cnt == 0) begin
          busy    <= 1'b0;
          ap_done <= 1'b1;
          tb_kdone(LANE);
        end else begin
          cnt <= cnt - 1;
        end
      end

      if (ap_done)                       int_task_done <= 1'b1;
      else if (ar_hs && raddr == A_CTRL) int_task_done <= 1'b0;
      int_ap_idle <= !busy && !accept;
      if (accept)                        int_ap_ready <= 1'b1;
      else if (ar_hs && raddr == A_CTRL) int_ap_ready <= 1'b0;

      if (w_hs && waddr == A_GIE && wstrb_q[0]) int_gie <= wdata_q[0];
      if (w_hs && waddr == A_IER && wstrb_q[0]) int_ier <= wdata_q[1:0];
      if (int_ier[0] && ap_done)                     int_isr[0] <= 1'b1;
      else if (w_hs && waddr == A_ISR && wstrb_q[0]) int_isr[0] <= int_isr[0] ^ wdata_q[0];
      if (int_ier[1] && accept)                      int_isr[1] <= 1'b1;
      else if (w_hs && waddr == A_ISR && wstrb_q[0]) int_isr[1] <= int_isr[1] ^ wdata_q[1];

      if (w_hs && waddr >= KAW'('h10) && waddr < KAW'('h200)) begin
        if (busy || int_ap_start) tb_kviol(LANE, 1, int'(waddr));
        for (int b = 0; b < 4; b++)
          if (wstrb_q[b]) regs[(int'(waddr) - 16) / 4][8*b +: 8] <= wdata_q[8*b +: 8];
      end
      if (w_hs && waddr == A_SCRATCH) begin
        scratch <= wdata_q;
        tb_kscratch(LANE, int'(wdata_q));
      end
    end
  end

  // Read channel (vo_ctrl_s_axi's)
  typedef enum logic [1:0] {RD_IDLE, RD_ADDR, RD_DATA} rs_t;
  rs_t rs;
  assign arready = (rs == RD_IDLE);
  assign rvalid  = (rs == RD_DATA);
  logic  rerr;
  assign rresp   = rerr ? 2'b10 : 2'b00;
  assign ar_hs   = (rs == RD_ADDR);

  always_ff @(posedge clk) begin
    if (rst) rs <= RD_IDLE;
    else case (rs)
      RD_IDLE: if (arvalid) rs <= RD_ADDR;
      RD_ADDR: rs <= RD_DATA;
      RD_DATA: if (rready)  rs <= RD_IDLE;
      default: rs <= RD_IDLE;
    endcase
    if (arvalid && arready) raddr <= {araddr[KAW-1:2], 2'b00};
    if (ar_hs) begin
      rerr  <= tb_kerr(LANE, 1, int'(raddr)) != 0;
      rdata <= '0;
      if (raddr == A_CTRL)
        rdata <= {22'd0, int_irq, 5'd0, int_ap_ready, int_ap_idle, int_task_done, int_ap_start};
      else if (raddr == A_GIE)     rdata <= {31'd0, int_gie};
      else if (raddr == A_IER)     rdata <= {30'd0, int_ier};
      else if (raddr == A_ISR)     rdata <= {30'd0, int_isr};
      else if (raddr == A_SCRATCH) rdata <= scratch;
      else if (raddr >= KAW'('h10) && raddr < KAW'('h200)) rdata <= regs[(int'(raddr) - 16) / 4];
    end
  end
endmodule
