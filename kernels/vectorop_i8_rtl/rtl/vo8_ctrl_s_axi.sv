// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// vo8_ctrl_s_axi — AXI4-Lite control slave of VectorOPKernel8: the register map
// and ap_ctrl_hs behaviour of the Vitis-HLS VectorOPKernel (xvectoropkernel_hw.h),
// widened to 8 address bits for the int8 mode's registers (INT8_PLAN §10.4):
//
//   0x00 ctrl  b0 ap_start (R/W, cleared on ap_ready unless auto_restart)
//              b1 ap_done (clear on read)  b2 ap_idle  b3 ap_ready (COR)
//              b7 auto_restart  b9 interrupt
//   0x04 GIE   0x08 IER (b0 done, b1 ready)   0x0C ISR (toggle on write)
//   0x10/14 a  0x1C/20 b  0x28/2C c  0x34 size  0x3C op  0x44 outer
//   0x4C a_inc  0x54 b_inc  0x5C act  0x64 alpha
//   0x6C smx_cm  0x74 smx_cfg  0x7C smx_mask  (the softmax ops, SOFTMAX_PLAN)
//   0x84 fmt (b0 int8 mode; b1 / b2 / b3 a / b / c offset uint8, u - 128; b4 with b0:
//        the table activation mode, int8_spec.act8)
//   0x8C shift (b3:0 sa, b11:8 sb: the operands' pre-shifts; b20:16 so: the output's
//        right shift)   0x94 clip_lo   0x9C clip_hi (int32, the clamp)
//   0xA4/A8 tab (the table mode's 2 KiB image, int8_spec.act8_image)   0xB0 split (int32)
//   0xB8 smx_ncol (b31 the softmax's narrow column mode, b3q+2..3q column q's Cs offset;
//        read by SMX_NARROW builds only — doc/plans/CONV8_WIDE_PLAN.md §9)
//
// Like the HLS slave, AW and W are taken one after the other and every
// access gets an OKAY response.  (Derived from the RTL MatmulKernel's
// mm_ctrl_s_axi.)
// ---------------------------------------------------------------------------
module vo8_ctrl_s_axi (
  input  logic        clk,
  input  logic        rst,

  input  logic        awvalid,
  output logic        awready,
  input  logic [7:0]  awaddr,
  input  logic        wvalid,
  output logic        wready,
  input  logic [31:0] wdata,
  input  logic [3:0]  wstrb,
  output logic        bvalid,
  input  logic        bready,
  output logic [1:0]  bresp,
  input  logic        arvalid,
  output logic        arready,
  input  logic [7:0]  araddr,
  output logic        rvalid,
  input  logic        rready,
  output logic [31:0] rdata,
  output logic [1:0]  rresp,

  output logic        interrupt,

  // Kernel handshake.
  output logic        ap_start,
  input  logic        ap_done,
  input  logic        ap_ready,
  input  logic        ap_idle,

  // Arguments.
  output logic [63:0] a,
  output logic [63:0] b,
  output logic [63:0] c,
  output logic [31:0] size,
  output logic [31:0] op,
  output logic [31:0] outer,
  output logic [31:0] a_inc,
  output logic [31:0] b_inc,
  output logic [31:0] act,
  output logic [31:0] alpha,
  output logic [31:0] smx_cm,
  output logic [31:0] smx_cfg,
  output logic [31:0] smx_mask,
  output logic [31:0] fmt,
  output logic [31:0] shift,
  output logic [31:0] clip_lo,
  output logic [31:0] clip_hi,
  output logic [63:0] tab,
  output logic [31:0] split,
  output logic [31:0] smx_ncol
);
  localparam logic [7:0] A_CTRL = 8'h00, A_GIE = 8'h04, A_IER = 8'h08, A_ISR = 8'h0C,
                         A_A0 = 8'h10, A_A1 = 8'h14, A_B0 = 8'h1C, A_B1 = 8'h20,
                         A_C0 = 8'h28, A_C1 = 8'h2C, A_SIZE = 8'h34, A_OP = 8'h3C,
                         A_OUTER = 8'h44, A_AINC = 8'h4C, A_BINC = 8'h54, A_ACT = 8'h5C,
                         A_ALPHA = 8'h64, A_SCM = 8'h6C, A_SCFG = 8'h74, A_SMASK = 8'h7C,
                         A_FMT = 8'h84, A_SHIFT = 8'h8C, A_CLO = 8'h94, A_CHI = 8'h9C,
                         A_TAB0 = 8'hA4, A_TAB1 = 8'hA8, A_SPLIT = 8'hB0,
                         A_SNCOL = 8'hB8;

  // Write channel ------------------------------------------------------------------
  // Every AXI-Lite input is registered before it is decoded: the address and
  // the write data are captured on their handshakes and the register update
  // (w_hs) happens the cycle after the W handshake, together with BVALID; a
  // read address is decoded the cycle after its handshake (RD_ADDR).
  typedef enum logic [1:0] {WR_IDLE, WR_DATA, WR_RESP} wst_t;
  wst_t        wst;
  logic [7:0]  waddr;
  logic        w_hs;                 // registered W handshake: apply wdata / wstrb
  logic [31:0] wdata_q;
  logic [3:0]  wstrb_q;

  assign awready = (wst == WR_IDLE);
  assign wready  = (wst == WR_DATA);
  assign bvalid  = (wst == WR_RESP);
  assign bresp   = 2'b00;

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
    if (awvalid && awready) waddr <= {awaddr[7:2], 2'b00};
    if (wvalid && wready) begin
      wdata_q <= wdata;
      wstrb_q <= wstrb;
    end
  end



  // The argument registers take a write one cycle later, from a second copy of it
  // (INT8_PLAN §11.12: they sit by the units that read them, far from the AXI-Lite
  // port).  A write takes at least three cycles (AW, W, B), so this update lands
  // before the next write's — ap_start's among them.
  logic        w_hs2;
  logic [7:0]  waddr2;
  logic [31:0] wdata2;
  logic [3:0]  wstrb2;
  always_ff @(posedge clk) begin
    w_hs2  <= w_hs && !rst;
    waddr2 <= waddr;
    wdata2 <= wdata_q;
    wstrb2 <= wstrb_q;
  end

  // Control / status -------------------------------------------------------------
  logic       int_ap_start, int_task_done, int_ap_idle, int_ap_ready;
  logic       int_auto_restart, auto_restart_status, int_gie, int_irq;
  logic [1:0] int_ier, int_isr;
  logic       ar_hs;               // registered AR handshake: decode raddr
  logic [7:0] raddr;
  logic       task_ap_done, task_ap_ready, auto_restart_done;

  assign auto_restart_done = auto_restart_status && ap_idle && !int_ap_idle;
  assign task_ap_done      = (ap_done && !auto_restart_status) || auto_restart_done;
  assign task_ap_ready     = ap_ready && !int_auto_restart;

  assign ap_start  = int_ap_start;
  assign interrupt = int_irq;

  always_ff @(posedge clk) begin
    if (rst) begin
      int_ap_start        <= 1'b0;
      int_task_done       <= 1'b0;
      int_ap_idle         <= 1'b0;
      int_ap_ready        <= 1'b0;
      int_auto_restart    <= 1'b0;
      auto_restart_status <= 1'b0;
      int_gie             <= 1'b0;
      int_ier             <= 2'b0;
      int_isr             <= 2'b0;
      int_irq             <= 1'b0;
      a <= '0; b <= '0; c <= '0; size <= '0; op <= '0; outer <= '0;
      a_inc <= '0; b_inc <= '0; act <= '0; alpha <= '0;
      smx_cm <= '0; smx_cfg <= '0; smx_mask <= '0;
      fmt <= '0; shift <= '0; clip_lo <= 32'h8000_0000; clip_hi <= 32'h7FFF_FFFF;
      tab <= '0; split <= '0; smx_ncol <= '0;
    end else begin
      int_irq <= int_gie && (|int_isr);

      if (w_hs && waddr == A_CTRL && wstrb_q[0] && wdata_q[0]) int_ap_start <= 1'b1;
      else if (ap_ready)                                  int_ap_start <= int_auto_restart;

      if (task_ap_done)                   int_task_done <= 1'b1;
      else if (ar_hs && raddr == A_CTRL)  int_task_done <= 1'b0;

      int_ap_idle <= ap_idle;

      if (task_ap_ready)                  int_ap_ready <= 1'b1;
      else if (ar_hs && raddr == A_CTRL)  int_ap_ready <= 1'b0;

      if (w_hs && waddr == A_CTRL && wstrb_q[0]) int_auto_restart <= wdata_q[7];

      if (int_auto_restart) auto_restart_status <= 1'b1;
      else if (ap_idle)     auto_restart_status <= 1'b0;

      if (w_hs && waddr == A_GIE && wstrb_q[0]) int_gie <= wdata_q[0];
      if (w_hs && waddr == A_IER && wstrb_q[0]) int_ier <= wdata_q[1:0];

      if (int_ier[0] && ap_done)                    int_isr[0] <= 1'b1;
      else if (w_hs && waddr == A_ISR && wstrb_q[0])  int_isr[0] <= int_isr[0] ^ wdata_q[0];
      if (int_ier[1] && ap_ready)                   int_isr[1] <= 1'b1;
      else if (w_hs && waddr == A_ISR && wstrb_q[0])  int_isr[1] <= int_isr[1] ^ wdata_q[1];

      if (w_hs2) begin
        case (waddr2)
          A_A0: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) a[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_A1: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) a[32 + 8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_B0: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) b[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_B1: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) b[32 + 8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_C0: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) c[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_C1: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) c[32 + 8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_SIZE: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) size[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_OP: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) op[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_OUTER: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) outer[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_AINC: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) a_inc[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_BINC: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) b_inc[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_ACT: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) act[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_ALPHA: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) alpha[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_SCM: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) smx_cm[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_SCFG: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) smx_cfg[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_SMASK: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) smx_mask[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_FMT: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) fmt[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_SHIFT: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) shift[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_CLO: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) clip_lo[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_CHI: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) clip_hi[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_TAB0: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) tab[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_TAB1: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) tab[32 + 8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_SPLIT: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) split[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          A_SNCOL: for (int k_ = 0; k_ < 4; k_++) if (wstrb2[k_]) smx_ncol[8*k_ +: 8] <= wdata2[8*k_ +: 8];
          default: ;
        endcase
      end
    end
  end

  // Read channel -------------------------------------------------------------------
  typedef enum logic [1:0] {RD_IDLE, RD_ADDR, RD_DATA} rst_t;
  rst_t rst_q;

  assign arready = (rst_q == RD_IDLE);
  assign rvalid  = (rst_q == RD_DATA);
  assign rresp   = 2'b00;
  assign ar_hs   = (rst_q == RD_ADDR);

  always_ff @(posedge clk) begin
    if (rst) rst_q <= RD_IDLE;
    else case (rst_q)
      RD_IDLE: if (arvalid) rst_q <= RD_ADDR;
      RD_ADDR: rst_q <= RD_DATA;
      RD_DATA: if (rready)  rst_q <= RD_IDLE;
      default: rst_q <= RD_IDLE;
    endcase
    if (arvalid && arready) raddr <= araddr;
    if (ar_hs) begin
      rdata <= '0;
      case (raddr)
        A_CTRL:  begin
                   rdata[0] <= int_ap_start;
                   rdata[1] <= int_task_done;
                   rdata[2] <= int_ap_idle;
                   rdata[3] <= int_ap_ready;
                   rdata[7] <= int_auto_restart;
                   rdata[9] <= int_irq;
                 end
        A_GIE:   rdata <= {31'b0, int_gie};
        A_IER:   rdata <= {30'b0, int_ier};
        A_ISR:   rdata <= {30'b0, int_isr};
        A_A0:    rdata <= a[31:0];
        A_A1:    rdata <= a[63:32];
        A_B0:    rdata <= b[31:0];
        A_B1:    rdata <= b[63:32];
        A_C0:    rdata <= c[31:0];
        A_C1:    rdata <= c[63:32];
        A_SIZE:  rdata <= size;
        A_OP:    rdata <= op;
        A_OUTER: rdata <= outer;
        A_AINC:  rdata <= a_inc;
        A_BINC:  rdata <= b_inc;
        A_ACT:   rdata <= act;
        A_ALPHA: rdata <= alpha;
        A_SCM:   rdata <= smx_cm;
        A_SCFG:  rdata <= smx_cfg;
        A_SMASK: rdata <= smx_mask;
        A_FMT:   rdata <= fmt;
        A_SHIFT: rdata <= shift;
        A_CLO:   rdata <= clip_lo;
        A_CHI:   rdata <= clip_hi;
        A_TAB0:  rdata <= tab[31:0];
        A_TAB1:  rdata <= tab[63:32];
        A_SPLIT: rdata <= split;
        A_SNCOL: rdata <= smx_ncol;
        default: ;
      endcase
    end
  end

endmodule
