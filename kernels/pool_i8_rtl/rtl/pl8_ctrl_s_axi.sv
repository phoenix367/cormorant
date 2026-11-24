// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// pl8_ctrl_s_axi — AXI4-Lite control slave of PoolingKernel8: the RTL
// PoolingKernel's register map and ap_ctrl_hs behaviour (xpoolingkernel_hw.h)
// plus the int8 mode's two registers (doc/plans/INT8_PLAN.md §10.8):
//
//   0x00 ctrl  b0 ap_start (R/W, cleared on ap_ready unless auto_restart)
//              b1 ap_done (clear on read)  b2 ap_idle  b3 ap_ready (COR)
//              b7 auto_restart  b9 interrupt
//   0x04 GIE   0x08 IER (b0 done, b1 ready)   0x0C ISR (toggle on write)
//   0x10/14 x  0x1C/20 y  0x28 batch  0x30 channels  0x38 in_h  0x40 in_w
//   0x48 out_h  0x50 out_w  0x58 pool_h  0x60 pool_w  0x68 stride_h
//   0x70 stride_w  0x78 pad_top  0x80 pad_left  0x88 dil_h  0x90 dil_w
//   0x98 pool_type  0xA0 lp_order (ignored: no Lp)  0xA8 count_include_pad
//   0xB0 fmt (b0 int8, b1 x offset, b2 y offset)  0xB8 shift (AVG: the output's
//   exponent minus the input's, signed, int8 only)
//
// Like the HLS slave, AW and W are taken one after the other and every
// access gets an OKAY response.  (Derived from the RTL VectorOPKernel's
// vo_ctrl_s_axi.)
// ---------------------------------------------------------------------------
module pl8_ctrl_s_axi (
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
  output logic [63:0] x,
  output logic [63:0] y,
  output logic [31:0] batch,
  output logic [31:0] channels,
  output logic [31:0] in_h,
  output logic [31:0] in_w,
  output logic [31:0] out_h,
  output logic [31:0] out_w,
  output logic [31:0] pool_h,
  output logic [31:0] pool_w,
  output logic [31:0] stride_h,
  output logic [31:0] stride_w,
  output logic [31:0] pad_top,
  output logic [31:0] pad_left,
  output logic [31:0] dil_h,
  output logic [31:0] dil_w,
  output logic [31:0] pool_type,
  output logic [31:0] lp_order,
  output logic [31:0] count_include_pad,
  output logic [31:0] fmt,
  output logic [31:0] shift
);
  localparam logic [7:0] A_CTRL = 8'h00, A_GIE = 8'h04, A_IER = 8'h08, A_ISR = 8'h0C,
                          A_X0 = 8'h10, A_X1 = 8'h14, A_Y0 = 8'h1C, A_Y1 = 8'h20,
                          A_BATCH = 8'h28, A_CHANNELS = 8'h30, A_IN_H = 8'h38,
                          A_IN_W = 8'h40, A_OUT_H = 8'h48, A_OUT_W = 8'h50,
                          A_POOL_H = 8'h58, A_POOL_W = 8'h60, A_STRIDE_H = 8'h68,
                          A_STRIDE_W = 8'h70, A_PAD_TOP = 8'h78, A_PAD_LEFT = 8'h80,
                          A_DIL_H = 8'h88, A_DIL_W = 8'h90, A_POOL_TYPE = 8'h98,
                          A_LP_ORDER = 8'hA0, A_CIP = 8'hA8, A_FMT = 8'hB0, A_SHIFT = 8'hB8;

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
      x <= '0; y <= '0;
      batch <= '0;
      channels <= '0;
      in_h <= '0;
      in_w <= '0;
      out_h <= '0;
      out_w <= '0;
      pool_h <= '0;
      pool_w <= '0;
      stride_h <= '0;
      stride_w <= '0;
      pad_top <= '0;
      pad_left <= '0;
      dil_h <= '0;
      dil_w <= '0;
      pool_type <= '0;
      lp_order <= '0;
      count_include_pad <= '0;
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

      if (w_hs) begin
        case (waddr)
          A_X0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) x[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_X1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) x[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_Y0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) y[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_Y1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) y[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_BATCH: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) batch[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_CHANNELS: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) channels[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_IN_H: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) in_h[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_IN_W: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) in_w[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_OUT_H: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) out_h[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_OUT_W: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) out_w[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_POOL_H: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) pool_h[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_POOL_W: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) pool_w[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_STRIDE_H: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) stride_h[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_STRIDE_W: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) stride_w[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_PAD_TOP: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) pad_top[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_PAD_LEFT: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) pad_left[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_DIL_H: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) dil_h[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_DIL_W: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) dil_w[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_POOL_TYPE: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) pool_type[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_LP_ORDER: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) lp_order[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_CIP: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) count_include_pad[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_FMT: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) fmt[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_SHIFT: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) shift[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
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
        A_X0: rdata <= x[31:0];
        A_X1: rdata <= x[63:32];
        A_Y0: rdata <= y[31:0];
        A_Y1: rdata <= y[63:32];
        A_BATCH: rdata <= batch;
        A_CHANNELS: rdata <= channels;
        A_IN_H: rdata <= in_h;
        A_IN_W: rdata <= in_w;
        A_OUT_H: rdata <= out_h;
        A_OUT_W: rdata <= out_w;
        A_POOL_H: rdata <= pool_h;
        A_POOL_W: rdata <= pool_w;
        A_STRIDE_H: rdata <= stride_h;
        A_STRIDE_W: rdata <= stride_w;
        A_PAD_TOP: rdata <= pad_top;
        A_PAD_LEFT: rdata <= pad_left;
        A_DIL_H: rdata <= dil_h;
        A_DIL_W: rdata <= dil_w;
        A_POOL_TYPE: rdata <= pool_type;
        A_LP_ORDER: rdata <= lp_order;
        A_CIP: rdata <= count_include_pad;
        A_FMT: rdata <= fmt;
        A_SHIFT: rdata <= shift;
        default: ;
      endcase
    end
  end

endmodule
