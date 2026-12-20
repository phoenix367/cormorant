// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_ctrl_s_axi — AXI4-Lite control slave of ConvKernel8: the register map
// and ap_ctrl_hs behaviour of the Vitis-HLS ConvKernel (xconvkernel_hw.h) plus
// the 8-bit kernel's registers (doc/plans/INT8_PLAN.md §10.3):
//
//   0x00 ctrl  b0 ap_start (R/W, cleared on ap_ready unless auto_restart)
//              b1 ap_done (clear on read)  b2 ap_idle  b3 ap_ready (COR)
//              b7 auto_restart  b9 interrupt
//   0x04 GIE   0x08 IER (b0 done, b1 ready)   0x0C ISR (toggle on write)
//   0x10/14 x  0x1C/20 weight  0x28/2C bias  0x34/38 y  0x40 batch  0x48 in_ch
//   0x50 in_h  0x58 in_w  0x60 out_ch  0x68 out_h  0x70 out_w  0x78 kh  0x80 kw
//   0x88 stride_h  0x90 stride_w  0x98 dilation_h  0xA0 dilation_w
//   0xA8 pad_top  0xB0 pad_left  0xB8 has_bias  0xC0 is_depthwise
//   0xC8 y_cs  0xD0 y_cn  0xD8 y_gs — the y channel pattern (RPU_PLAN §13.2;
//   0 = the dense NCHW output of the HLS kernel)
//   0xE0 fmt (b1:0 x: 0 int8, 1 int8 blocked, 2 int16; b2 y int16; b3 / b4 y blocked along
//        pixels / channels; b5 conv weights int16; b6 conv weights int8 blocked; b5 + b6
//        int16 conv weights rounded into int8 blocks on load: INT8_PLAN §11.11 step 3)
//   0xE8 xpad (a tap outside the input, in the widened domain)  0xF0/F4 d (δ plane)
//   0xF8/FC dy (the δ plane of a blocked y: fmt b3, blocks of 32 pixels; b4, of 32 channels)
//   0x100/104 wd (the δ plane of blocked conv weights, fmt b6 alone: INT8_PLAN §11.11) — past
//        0xFF, so the address is 9 bits (an IP of the 8-bit map aliases 0x100 to ap_ctrl)
//   (bias: the per-channel parameter records; has_bias is ignored)
//
// Like the HLS slave, AW and W are taken one after the other and every
// access gets an OKAY response.  The AXI inputs only reach a few registers:
// a write's data and strobes are registered at the W handshake and written
// the cycle after (with BVALID), a read's address at the AR handshake and
// its data taken the cycle after (RVALID one cycle later).  (Derived from the RTL PoolingKernel's
// pl_ctrl_s_axi.)
// ---------------------------------------------------------------------------
module cv8_ctrl_s_axi (
  input  logic        clk,
  input  logic        rst,

  input  logic        awvalid,
  output logic        awready,
  input  logic [8:0]  awaddr,
  input  logic        wvalid,
  output logic        wready,
  input  logic [31:0] wdata,
  input  logic [3:0]  wstrb,
  output logic        bvalid,
  input  logic        bready,
  output logic [1:0]  bresp,
  input  logic        arvalid,
  output logic        arready,
  input  logic [8:0]  araddr,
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
  output logic [63:0] weight,
  output logic [63:0] bias,
  output logic [63:0] y,
  output logic [31:0] batch,
  output logic [31:0] in_ch,
  output logic [31:0] in_h,
  output logic [31:0] in_w,
  output logic [31:0] out_ch,
  output logic [31:0] out_h,
  output logic [31:0] out_w,
  output logic [31:0] kh,
  output logic [31:0] kw,
  output logic [31:0] stride_h,
  output logic [31:0] stride_w,
  output logic [31:0] dilation_h,
  output logic [31:0] dilation_w,
  output logic [31:0] pad_top,
  output logic [31:0] pad_left,
  output logic [31:0] has_bias,
  output logic [31:0] is_depthwise,
  output logic [31:0] y_cs,
  output logic [31:0] y_cn,
  output logic [31:0] y_gs,
  output logic [31:0] fmt,
  output logic [31:0] xpad,
  output logic [63:0] d,
  output logic [63:0] dy,
  output logic [63:0] wd
);
  localparam logic [8:0] A_CTRL = 9'h00, A_GIE = 9'h04, A_IER = 9'h08, A_ISR = 9'h0C,
                          A_X0 = 9'h10, A_X1 = 9'h14, A_WEIGHT0 = 9'h1C, A_WEIGHT1 = 9'h20,
                          A_BIAS0 = 9'h28, A_BIAS1 = 9'h2C, A_Y0 = 9'h34, A_Y1 = 9'h38,
                          A_BATCH = 9'h40, A_IN_CH = 9'h48, A_IN_H = 9'h50, A_IN_W = 9'h58,
                          A_OUT_CH = 9'h60, A_OUT_H = 9'h68, A_OUT_W = 9'h70, A_KH = 9'h78,
                          A_KW = 9'h80, A_STRIDE_H = 9'h88, A_STRIDE_W = 9'h90,
                          A_DIL_H = 9'h98, A_DIL_W = 9'hA0, A_PAD_TOP = 9'hA8,
                          A_PAD_LEFT = 9'hB0, A_HAS_BIAS = 9'hB8, A_IS_DW = 9'hC0,
                          A_Y_CS = 9'hC8, A_Y_CN = 9'hD0, A_Y_GS = 9'hD8,
                          A_FMT = 9'hE0, A_XPAD = 9'hE8, A_D0 = 9'hF0, A_D1 = 9'hF4,
                          A_DY0 = 9'hF8, A_DY1 = 9'hFC, A_WD0 = 9'h100, A_WD1 = 9'h104;

  // Write channel ------------------------------------------------------------------
  typedef enum logic [1:0] {WR_IDLE, WR_DATA, WR_RESP} wst_t;
  wst_t       wst;
  logic [8:0] waddr;
  logic       w_hs;                        // the W handshake (inputs: wvalid)
  logic       w_do;                        // the write lands (first WR_RESP cycle)
  logic [31:0] wdata_q;                    // the W channel, registered at the handshake
  logic [3:0]  wstrb_q;

  assign awready = (wst == WR_IDLE);
  assign wready  = (wst == WR_DATA);
  assign bvalid  = (wst == WR_RESP);
  assign bresp   = 2'b00;
  assign w_hs    = wvalid && wready;

  always_ff @(posedge clk) begin
    if (rst) wst <= WR_IDLE;
    else case (wst)
      WR_IDLE: if (awvalid) wst <= WR_DATA;
      WR_DATA: if (wvalid)  wst <= WR_RESP;
      WR_RESP: if (bready)  wst <= WR_IDLE;
      default: wst <= WR_IDLE;
    endcase
    if (awvalid && awready) waddr <= {awaddr[8:2], 2'b00};
    if (w_hs) begin
      wdata_q <= wdata;
      wstrb_q <= wstrb;
    end
    w_do <= w_hs && !rst;
  end



  // Control / status -------------------------------------------------------------
  logic       int_ap_start, int_task_done, int_ap_idle, int_ap_ready;
  logic       int_auto_restart, auto_restart_status, int_gie, int_irq;
  logic [1:0] int_ier, int_isr;
  logic       ar_hs;                       // the AR handshake (inputs: arvalid)
  logic       rd_do;                       // the read is taken (the cycle after ar_hs)
  logic [8:0] raddr;                       // araddr, registered at the handshake
  logic       task_ap_done, task_ap_ready, auto_restart_done;

  assign ar_hs             = arvalid && arready;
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
      x <= '0;
      weight <= '0;
      bias <= '0;
      y <= '0;
      batch <= '0;
      in_ch <= '0;
      in_h <= '0;
      in_w <= '0;
      out_ch <= '0;
      out_h <= '0;
      out_w <= '0;
      kh <= '0;
      kw <= '0;
      stride_h <= '0;
      stride_w <= '0;
      dilation_h <= '0;
      dilation_w <= '0;
      pad_top <= '0;
      pad_left <= '0;
      has_bias <= '0;
      is_depthwise <= '0;
      y_cs <= '0;
      y_cn <= '0;
      y_gs <= '0;
      fmt <= '0;
      xpad <= '0;
      d <= '0;
      dy <= '0;
      wd <= '0;
    end else begin
      int_irq <= int_gie && (|int_isr);

      if (w_do && waddr == A_CTRL && wstrb_q[0] && wdata_q[0]) int_ap_start <= 1'b1;
      else if (ap_ready)                                  int_ap_start <= int_auto_restart;

      if (task_ap_done)                   int_task_done <= 1'b1;
      else if (rd_do && raddr == A_CTRL)  int_task_done <= 1'b0;

      int_ap_idle <= ap_idle;

      if (task_ap_ready)                  int_ap_ready <= 1'b1;
      else if (rd_do && raddr == A_CTRL)  int_ap_ready <= 1'b0;

      if (w_do && waddr == A_CTRL && wstrb_q[0]) int_auto_restart <= wdata_q[7];

      if (int_auto_restart) auto_restart_status <= 1'b1;
      else if (ap_idle)     auto_restart_status <= 1'b0;

      if (w_do && waddr == A_GIE && wstrb_q[0]) int_gie <= wdata_q[0];
      if (w_do && waddr == A_IER && wstrb_q[0]) int_ier <= wdata_q[1:0];

      if (int_ier[0] && ap_done)                    int_isr[0] <= 1'b1;
      else if (w_do && waddr == A_ISR && wstrb_q[0])  int_isr[0] <= int_isr[0] ^ wdata_q[0];
      if (int_ier[1] && ap_ready)                   int_isr[1] <= 1'b1;
      else if (w_do && waddr == A_ISR && wstrb_q[0])  int_isr[1] <= int_isr[1] ^ wdata_q[1];

      if (w_do) begin
        case (waddr)
          A_X0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) x[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_X1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) x[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_WEIGHT0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) weight[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_WEIGHT1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) weight[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_BIAS0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) bias[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_BIAS1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) bias[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_Y0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) y[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_Y1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) y[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_BATCH: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) batch[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_IN_CH: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) in_ch[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_IN_H: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) in_h[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_IN_W: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) in_w[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_OUT_CH: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) out_ch[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_OUT_H: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) out_h[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_OUT_W: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) out_w[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_KH: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) kh[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_KW: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) kw[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_STRIDE_H: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) stride_h[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_STRIDE_W: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) stride_w[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_DIL_H: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) dilation_h[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_DIL_W: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) dilation_w[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_PAD_TOP: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) pad_top[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_PAD_LEFT: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) pad_left[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_HAS_BIAS: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) has_bias[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_IS_DW: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) is_depthwise[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_Y_CS: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) y_cs[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_Y_CN: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) y_cn[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_Y_GS: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) y_gs[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_FMT: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) fmt[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_XPAD: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) xpad[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_D0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) d[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_D1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) d[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_DY0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) dy[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_DY1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) dy[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_WD0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) wd[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_WD1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) wd[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          default: ;
        endcase
      end
    end
  end

  // Read channel -------------------------------------------------------------------
  // reads: the address is registered at the handshake (RD_ADDR), the data
  // and the clear-on-read side effects are taken the cycle after (rd_do)
  typedef enum logic [1:0] {RD_IDLE, RD_ADDR, RD_DATA} rst_t;
  rst_t rst_q;

  assign arready = (rst_q == RD_IDLE);
  assign rvalid  = (rst_q == RD_DATA);
  assign rresp   = 2'b00;
  assign rd_do   = (rst_q == RD_ADDR);

  always_ff @(posedge clk) begin
    if (rst) rst_q <= RD_IDLE;
    else case (rst_q)
      RD_IDLE: if (arvalid) rst_q <= RD_ADDR;
      RD_ADDR: rst_q <= RD_DATA;
      RD_DATA: if (rready)  rst_q <= RD_IDLE;
      default: rst_q <= RD_IDLE;
    endcase
    if (ar_hs) raddr <= araddr;
    if (rd_do) begin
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
        A_WEIGHT0: rdata <= weight[31:0];
        A_WEIGHT1: rdata <= weight[63:32];
        A_BIAS0: rdata <= bias[31:0];
        A_BIAS1: rdata <= bias[63:32];
        A_Y0: rdata <= y[31:0];
        A_Y1: rdata <= y[63:32];
        A_BATCH: rdata <= batch;
        A_IN_CH: rdata <= in_ch;
        A_IN_H: rdata <= in_h;
        A_IN_W: rdata <= in_w;
        A_OUT_CH: rdata <= out_ch;
        A_OUT_H: rdata <= out_h;
        A_OUT_W: rdata <= out_w;
        A_KH: rdata <= kh;
        A_KW: rdata <= kw;
        A_STRIDE_H: rdata <= stride_h;
        A_STRIDE_W: rdata <= stride_w;
        A_DIL_H: rdata <= dilation_h;
        A_DIL_W: rdata <= dilation_w;
        A_PAD_TOP: rdata <= pad_top;
        A_PAD_LEFT: rdata <= pad_left;
        A_HAS_BIAS: rdata <= has_bias;
        A_IS_DW: rdata <= is_depthwise;
        A_Y_CS: rdata <= y_cs;
        A_Y_CN: rdata <= y_cn;
        A_Y_GS: rdata <= y_gs;
        A_FMT: rdata <= fmt;
        A_XPAD: rdata <= xpad;
        A_D0: rdata <= d[31:0];
        A_D1: rdata <= d[63:32];
        A_DY0: rdata <= dy[31:0];
        A_DY1: rdata <= dy[63:32];
        A_WD0: rdata <= wd[31:0];
        A_WD1: rdata <= wd[63:32];
        default: ;
      endcase
    end
  end

endmodule
