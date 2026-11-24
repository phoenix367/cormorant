// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// m8_ctrl_s_axi — AXI4-Lite control slave of MatmulKernel8: the register map
// and ap_ctrl_hs behaviour of the Vitis-HLS MatmulKernel (xmatmulkernel_hw.h),
// a_to_b replaced by the 8-bit kernel's registers (doc/plans/INT8_PLAN.md §10.1):
//
//   0x00 ctrl  b0 ap_start (R/W, cleared on ap_ready unless auto_restart)
//              b1 ap_done (clear on read)  b2 ap_idle  b3 ap_ready (COR)
//              b7 auto_restart  b9 interrupt
//   0x04 GIE   0x08 IER (b0 done, b1 ready)   0x0C ISR (toggle on write)
//   0x10/14 a  0x1C/20 b  0x28/2C c  0x34 n  0x3C k  0x44 m  0x4C batch
//   0x54 a_batch_stride  0x5C b_batch_stride  0x64 c_batch_stride
//   0x6C b_packed  0x74 gemv_kw  0x7C/80 d (δ plane)  0x88 d_batch_stride
//   0x90/94 p (column parameters)  0x9C p_batch_stride  0xA4 fmt
//
// Like the HLS slave, AW and W are taken one after the other and every
// access gets an OKAY response.
// ---------------------------------------------------------------------------
module m8_ctrl_s_axi (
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
  output logic [31:0] n,
  output logic [31:0] k,
  output logic [31:0] m,
  output logic [31:0] batch,
  output logic [31:0] a_batch_stride,
  output logic [31:0] b_batch_stride,
  output logic [31:0] c_batch_stride,
  output logic [31:0] b_packed,
  output logic [31:0] gemv_kw,
  output logic [63:0] d,
  output logic [31:0] d_batch_stride,
  output logic [63:0] p,
  output logic [31:0] p_batch_stride,
  output logic [31:0] fmt
);
  localparam logic [7:0] A_CTRL = 8'h00, A_GIE = 8'h04, A_IER = 8'h08, A_ISR = 8'h0C,
                         A_A0 = 8'h10, A_A1 = 8'h14, A_B0 = 8'h1C, A_B1 = 8'h20,
                         A_C0 = 8'h28, A_C1 = 8'h2C, A_N = 8'h34, A_K = 8'h3C,
                         A_M = 8'h44, A_BATCH = 8'h4C, A_AS = 8'h54, A_BS = 8'h5C,
                         A_CS = 8'h64, A_BP = 8'h6C, A_KW = 8'h74,
                         A_D0 = 8'h7C, A_D1 = 8'h80, A_DS = 8'h88, A_P0 = 8'h90,
                         A_P1 = 8'h94, A_PS = 8'h9C, A_FMT = 8'hA4;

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
      a <= '0; b <= '0; c <= '0; n <= '0; k <= '0; m <= '0; batch <= '0;
      a_batch_stride <= '0; b_batch_stride <= '0; c_batch_stride <= '0;
      b_packed <= '0; gemv_kw <= '0; d <= '0; d_batch_stride <= '0; p <= '0;
      p_batch_stride <= '0; fmt <= '0;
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
          A_A0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) a[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_A1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) a[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_B0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) b[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_B1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) b[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_C0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) c[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_C1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) c[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_N: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) n[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_K: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) k[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_M: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) m[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_BATCH: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) batch[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_AS: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) a_batch_stride[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_BS: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) b_batch_stride[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_CS: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) c_batch_stride[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_BP: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) b_packed[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_KW: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) gemv_kw[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_D0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) d[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_D1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) d[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_DS: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) d_batch_stride[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_P0: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) p[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_P1: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) p[32 + 8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_PS: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) p_batch_stride[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
          A_FMT: for (int k_ = 0; k_ < 4; k_++) if (wstrb_q[k_]) fmt[8*k_ +: 8] <= wdata_q[8*k_ +: 8];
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
        A_N:     rdata <= n;
        A_K:     rdata <= k;
        A_M:     rdata <= m;
        A_BATCH: rdata <= batch;
        A_AS:    rdata <= a_batch_stride;
        A_BS:    rdata <= b_batch_stride;
        A_CS:    rdata <= c_batch_stride;
        A_BP:    rdata <= b_packed;
        A_KW:    rdata <= gemv_kw;
        A_D0:    rdata <= d[31:0];
        A_D1:    rdata <= d[63:32];
        A_DS:    rdata <= d_batch_stride;
        A_P0:    rdata <= p[31:0];
        A_P1:    rdata <= p[63:32];
        A_PS:    rdata <= p_batch_stride;
        A_FMT:   rdata <= fmt;
        default: ;
      endcase
    end
  end

endmodule
