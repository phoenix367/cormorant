// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
// ---------------------------------------------------------------------------
// bcu_seq — the BCU-1525's command sequencer (doc/plans/BCU1525_SEQ_PLAN.md).
//
// Executes a program of 32-bit words from card memory: the R5's command
// stream (inference-scheduler/runtime/rpu/rpu_ctrl.h, protocol v5 — REGS,
// REGSO, START, WAIT) plus YIELD, END, WAITALL, MARK and NOP.  A command is a
// header op[7:0] | lane[15:8] | n[31:16] followed by its operands; lane l is
// the kernel in BAR0 slot l + 1.
//
// ISA 2 (doc/plans/CONV8_WIDE_PLAN.md §9): CALC writes argument registers
// computed from the variables VAR0..VAR3 (BAR0 0x60..0x6C, the host's: a decode
// step's position), so one program in card memory serves every step.  n entries
// of four words each:
//   w0  [6:0] register word r (0x10 + 4r), [7] 64-bit (r + 1 the high word),
//       [9:8] the variable, [13:10] q, [31:16] A (signed)
//   w1  [15:0] M, [31:16] C (0: no clamp)
//   w2  B[31:0], w3 B[63:32]
//   value = min(roundup(VAR + A, 2^q), C) * M + B   (t = VAR + A as 32 bits;
//   q = 0: no rounding; the product t[25:0] * M)
//
// The kernels' control ports pass through one bcu_seq_arb each.  On a lane's
// first command in a program the sequencer takes the port over: it checks
// that the kernel is idle, writes IER = 1, clears ISR and writes GIE = 1, so
// the kernel's interrupt line becomes the lane's done signal.  A wait is on
// levels (RPU_PLAN §10.2): the line high, ISR bit 0 toggled off, the line low.
// END waits for every lane, writes GIE = 0 to the lanes it took and hands
// them back.  A lane's registers are written only while it has no job.
//
// Single clock (the kernels'); one kernel register access at a time (the
// HLS control slaves take one write at a time: AW, W, B — 3 cycles a word).
// ---------------------------------------------------------------------------
module bcu_seq #(
  parameter int          NL        = 5,           // lanes (1..16)
  parameter logic [15:0] LANES     = 16'h001F,    // lanes built
  parameter int          KAW       = 12,          // kernel control address bits (>= 9)
  parameter int          FIFO_LOG2 = 9            // program FIFO: 2^FIFO_LOG2 beats of 16 bytes
) (
  input  logic clk,
  input  logic rst_n,
  // Control block (BAR0 0xC0000, 64 KiB)
  input  logic        c_awvalid, output logic c_awready, input logic [15:0] c_awaddr,
  input  logic        c_wvalid,  output logic c_wready,  input logic [31:0] c_wdata,
  output logic        c_bvalid,  input  logic c_bready,  output logic [1:0] c_bresp,
  input  logic        c_arvalid, output logic c_arready, input logic [15:0] c_araddr,
  output logic        c_rvalid,  input  logic c_rready,  output logic [31:0] c_rdata, output logic [1:0] c_rresp,
  // The host's side of the kernels' control ports (from ic_lite)
  input  logic [NL-1:0]          h_awvalid, output logic [NL-1:0] h_awready, input logic [NL-1:0][KAW-1:0] h_awaddr,
  input  logic [NL-1:0]          h_wvalid,  output logic [NL-1:0] h_wready,  input logic [NL-1:0][31:0] h_wdata,
  input  logic [NL-1:0][3:0]     h_wstrb,
  output logic [NL-1:0]          h_bvalid,  input  logic [NL-1:0] h_bready,  output logic [NL-1:0][1:0] h_bresp,
  input  logic [NL-1:0]          h_arvalid, output logic [NL-1:0] h_arready, input logic [NL-1:0][KAW-1:0] h_araddr,
  output logic [NL-1:0]          h_rvalid,  input  logic [NL-1:0] h_rready,  output logic [NL-1:0][31:0] h_rdata,
  output logic [NL-1:0][1:0]     h_rresp,
  // The kernels' control ports
  output logic [NL-1:0]          k_awvalid, input  logic [NL-1:0] k_awready, output logic [NL-1:0][KAW-1:0] k_awaddr,
  output logic [NL-1:0]          k_wvalid,  input  logic [NL-1:0] k_wready,  output logic [NL-1:0][31:0] k_wdata,
  output logic [NL-1:0][3:0]     k_wstrb,
  input  logic [NL-1:0]          k_bvalid,  output logic [NL-1:0] k_bready,  input  logic [NL-1:0][1:0] k_bresp,
  output logic [NL-1:0]          k_arvalid, input  logic [NL-1:0] k_arready, output logic [NL-1:0][KAW-1:0] k_araddr,
  input  logic [NL-1:0]          k_rvalid,  output logic [NL-1:0] k_rready,  input  logic [NL-1:0][31:0] k_rdata,
  input  logic [NL-1:0][1:0]     k_rresp,
  // Interrupts
  input  logic [NL-1:0]          irq_in,      // the kernels' lines
  output logic [NL-1:0]          kirq_host,   // to the host: the lanes the sequencer does not own
  output logic                   irq_host,    // the sequencer's own (DONE / YIELD / ERROR)
  // Card memory (128-bit; INCR bursts of 16-byte beats)
  output logic         m_arvalid, input  logic m_arready, output logic [63:0] m_araddr, output logic [7:0] m_arlen,
  input  logic         m_rvalid,  output logic m_rready,  input  logic [127:0] m_rdata, input logic [1:0] m_rresp,
  output logic         m_awvalid, input  logic m_awready, output logic [63:0] m_awaddr, output logic [7:0] m_awlen,
  output logic         m_wvalid,  input  logic m_wready,  output logic [127:0] m_wdata, output logic [15:0] m_wstrb,
  output logic         m_wlast,
  input  logic         m_bvalid,  output logic m_bready,  input  logic [1:0] m_bresp
);
  // ------------------------------------------------------------------------
  // Constants
  // ------------------------------------------------------------------------
  localparam logic [31:0] SEQ_ID      = 32'h5345_5131;              // "SEQ1"
  localparam logic [31:0] SEQ_VERSION = {LANES, 8'(NL), 8'd2};      // lanes built, lanes, ISA 2 (CALC)
  localparam int          REGS_MAX    = 124;                        // RPU_REG_WORDS_MAX: 0x10..0x1FF

  localparam logic [7:0] OP_NOP = 8'd0, OP_REGS = 8'd1, OP_START = 8'd2, OP_WAIT = 8'd3, OP_REGSO = 8'd4,
                         OP_YIELD = 8'd5, OP_END = 8'd6, OP_WAITALL = 8'd7, OP_MARK = 8'd8, OP_CALC = 8'd9;

  localparam logic [KAW-1:0] KA_CTRL = KAW'('h00), KA_GIE = KAW'('h04), KA_IER = KAW'('h08), KA_ISR = KAW'('h0C);

  localparam logic [3:0] EV_START = 4'd1, EV_DONE = 4'd2, EV_YIELD = 4'd3, EV_RESUME = 4'd4, EV_MARK = 4'd5,
                         EV_END = 4'd6, EV_ERROR = 4'd7, EV_BEGIN = 4'd8;

  localparam logic [7:0] E_OPCODE = 8'd1, E_LANE = 8'd2, E_RANGE = 8'd3, E_KACCESS = 8'd4, E_FETCH = 8'd5,
                         E_WATCHDOG = 8'd6, E_PASTEND = 8'd7, E_ABORT = 8'd8, E_TRACE = 8'd9, E_BUSY = 8'd10,
                         E_IRQ = 8'd11;

  localparam logic [2:0] ST_IDLE = 3'd0, ST_RUN = 3'd1, ST_YIELD = 3'd2, ST_DONE = 3'd3, ST_ERROR = 3'd4;

  localparam int IRQ_DONE = 0, IRQ_YIELD = 1, IRQ_ERROR = 2;

  logic rst;
  always_ff @(posedge clk) rst <= !rst_n;

  logic [47:0] now;
  always_ff @(posedge clk) now <= rst ? 48'd0 : now + 48'd1;

  // ------------------------------------------------------------------------
  // Lanes: arbiters, and 16-wide views of the sequencer's side
  // ------------------------------------------------------------------------
  logic [15:0]       own, granted, rej;
  logic [15:0]       rej_q;          // rej a cycle late (n_rej's adder; none across a start)
  logic [15:0]       s_awvalid, s_awready, s_wvalid, s_wready, s_bvalid, s_bready;
  logic [15:0]       s_arvalid, s_arready, s_rvalid, s_rready;
  logic [1:0]        s_bresp [16];
  logic [1:0]        s_rresp [16];
  logic [31:0]       s_rdata [16];
  logic [15:0]       irq;

  logic              e_busy, e_wr, e_aw, e_w, e_ar;
  logic [3:0]        e_lane;
  logic [KAW-1:0]    e_addr;
  logic [31:0]       e_data;

  always_comb begin
    irq = '0;
    irq[NL-1:0] = irq_in;
  end

  for (genvar l = 0; l < 16; l++) begin : g_lane
    if (l < NL && LANES[l]) begin : g_built
      bcu_seq_arb #(.KAW(KAW)) u_arb (
        .clk, .rst, .own(own[l]), .granted(granted[l]), .rej(rej[l]),
        .h_awvalid(h_awvalid[l]), .h_awready(h_awready[l]), .h_awaddr(h_awaddr[l]),
        .h_wvalid(h_wvalid[l]),   .h_wready(h_wready[l]),   .h_wdata(h_wdata[l]), .h_wstrb(h_wstrb[l]),
        .h_bvalid(h_bvalid[l]),   .h_bready(h_bready[l]),   .h_bresp(h_bresp[l]),
        .h_arvalid(h_arvalid[l]), .h_arready(h_arready[l]), .h_araddr(h_araddr[l]),
        .h_rvalid(h_rvalid[l]),   .h_rready(h_rready[l]),   .h_rdata(h_rdata[l]), .h_rresp(h_rresp[l]),
        .s_awvalid(s_awvalid[l]), .s_awready(s_awready[l]), .s_awaddr(e_addr),
        .s_wvalid(s_wvalid[l]),   .s_wready(s_wready[l]),   .s_wdata(e_data),
        .s_bvalid(s_bvalid[l]),   .s_bready(s_bready[l]),   .s_bresp(s_bresp[l]),
        .s_arvalid(s_arvalid[l]), .s_arready(s_arready[l]), .s_araddr(e_addr),
        .s_rvalid(s_rvalid[l]),   .s_rready(s_rready[l]),   .s_rdata(s_rdata[l]), .s_rresp(s_rresp[l]),
        .k_awvalid(k_awvalid[l]), .k_awready(k_awready[l]), .k_awaddr(k_awaddr[l]),
        .k_wvalid(k_wvalid[l]),   .k_wready(k_wready[l]),   .k_wdata(k_wdata[l]), .k_wstrb(k_wstrb[l]),
        .k_bvalid(k_bvalid[l]),   .k_bready(k_bready[l]),   .k_bresp(k_bresp[l]),
        .k_arvalid(k_arvalid[l]), .k_arready(k_arready[l]), .k_araddr(k_araddr[l]),
        .k_rvalid(k_rvalid[l]),   .k_rready(k_rready[l]),   .k_rdata(k_rdata[l]), .k_rresp(k_rresp[l])
      );
      assign kirq_host[l] = irq_in[l] && !own[l];
    end else begin : g_none
      if (l < NL) begin : g_pass        // a slot without a built lane: the host's alone
        assign k_awvalid[l] = h_awvalid[l]; assign h_awready[l] = k_awready[l]; assign k_awaddr[l] = h_awaddr[l];
        assign k_wvalid[l]  = h_wvalid[l];  assign h_wready[l]  = k_wready[l];  assign k_wdata[l]  = h_wdata[l];
        assign k_wstrb[l]   = h_wstrb[l];
        assign h_bvalid[l]  = k_bvalid[l];  assign k_bready[l]  = h_bready[l];  assign h_bresp[l]  = k_bresp[l];
        assign k_arvalid[l] = h_arvalid[l]; assign h_arready[l] = k_arready[l]; assign k_araddr[l] = h_araddr[l];
        assign h_rvalid[l]  = k_rvalid[l];  assign k_rready[l]  = h_rready[l];  assign h_rdata[l]  = k_rdata[l];
        assign h_rresp[l]   = k_rresp[l];
        assign kirq_host[l] = irq_in[l];
      end
      assign granted[l]   = 1'b0;
      assign rej[l]       = 1'b0;
      assign s_awready[l] = 1'b0;
      assign s_wready[l]  = 1'b0;
      assign s_bvalid[l]  = 1'b0;
      assign s_bresp[l]   = 2'b00;
      assign s_arready[l] = 1'b0;
      assign s_rvalid[l]  = 1'b0;
      assign s_rdata[l]   = '0;
      assign s_rresp[l]   = 2'b00;
    end
  end

  function automatic logic lane_ok(input logic [7:0] ln);
    return (ln < 8'(NL)) && LANES[ln[3:0]];
  endfunction

  // ------------------------------------------------------------------------
  // Register engine: one kernel register access at a time
  // ------------------------------------------------------------------------
  logic           rq_valid, rq_wr, rq_ready;
  logic [3:0]     rq_lane;
  logic [KAW-1:0] rq_addr;
  logic [31:0]    rq_data;
  logic           e_fin, e_rdone, e_err;
  logic [31:0]    e_rdata;
  logic [17:0]    e_err_info;
  logic           e_clear;

  always_comb begin
    s_awvalid = '0; s_wvalid = '0; s_bready = '0; s_arvalid = '0; s_rready = '0;
    s_awvalid[e_lane] = e_busy && e_wr && e_aw;
    s_wvalid[e_lane]  = e_busy && e_wr && e_w;
    s_bready[e_lane]  = e_busy && e_wr && !e_aw && !e_w;
    s_arvalid[e_lane] = e_busy && !e_wr && e_ar;
    s_rready[e_lane]  = e_busy && !e_wr && !e_ar;
  end
  assign e_fin    = e_busy && (e_wr ? (!e_aw && !e_w && s_bvalid[e_lane]) : (!e_ar && s_rvalid[e_lane]));
  assign rq_ready = !e_busy || e_fin;

  always_ff @(posedge clk) begin
    e_rdone <= 1'b0;
    if (rst) begin
      e_busy <= 1'b0;
      e_err  <= 1'b0;
    end else begin
      if (e_busy) begin
        if (s_awvalid[e_lane] && s_awready[e_lane]) e_aw <= 1'b0;
        if (s_wvalid[e_lane] && s_wready[e_lane])   e_w  <= 1'b0;
        if (s_arvalid[e_lane] && s_arready[e_lane]) e_ar <= 1'b0;
      end
      if (e_fin) begin
        e_busy <= 1'b0;
        if (!e_wr) begin
          e_rdone <= 1'b1;
          e_rdata <= s_rdata[e_lane];
        end
        if ((e_wr ? s_bresp[e_lane] : s_rresp[e_lane]) != 2'b00 && !e_err) begin
          e_err      <= 1'b1;
          e_err_info <= {e_wr ? s_bresp[e_lane] : s_rresp[e_lane], 12'(e_addr), e_lane};
        end
      end
      if (rq_valid && rq_ready) begin
        e_busy <= 1'b1;
        e_wr   <= rq_wr;
        e_aw   <= rq_wr;
        e_w    <= rq_wr;
        e_ar   <= !rq_wr;
        e_lane <= rq_lane;
        e_addr <= rq_addr;
        e_data <= rq_data;
      end
      if (e_clear) e_err <= 1'b0;
    end
  end

  // ------------------------------------------------------------------------
  // Control block registers
  // ------------------------------------------------------------------------
  logic [63:0] prog_addr, trace_addr;
  logic [31:0] prog_words, trace_words, wait_timeout;
  logic [31:0] var_r [4];             // VAR0..VAR3 (CALC's variables)
  logic [2:0]  irq_en, irq_st, irq_set;
  logic        c_start, c_resume, c_abort, c_reset;

  // Program fetch and trace
  logic        f_start, f_flush, f_valid, f_end, f_ready, f_err;
  logic [31:0] f_data, f_idx;
  logic        t_clear, t_ev_valid, t_flush, t_idle, t_err;
  logic [63:0] t_ev_data;
  logic [31:0] t_head, t_lost;

  // ------------------------------------------------------------------------
  // The sequencer
  // ------------------------------------------------------------------------
  typedef enum logic [5:0] {
    S_IDLE, S_DONE, S_ERROR, S_BEGIN, S_HDR, S_OPND, S_PREP,
    S_TK_GRANT, S_TK_RDC, S_TK_RDCW, S_TK_IER, S_TK_RDI, S_TK_RDIW, S_TK_CLR, S_TK_GIE,
    S_REGW, S_START, S_WL_HI, S_WL_CLR, S_WL_LO, S_WALL,
    S_C0, S_C1, S_C2, S_C3, S_CX1, S_CX2, S_CX3, S_CX4, S_CW_LO, S_CW_HI,
    S_YLD, S_YLD_FL, S_YIELD, S_END_WALL, S_END_EV, S_END_FL, S_AB_WALL, S_ERR_EV, S_ERR_FL,
    S_REL, S_REL_IER, S_REL_RDI, S_REL_RDIW, S_REL_CLR, S_REL_GIE, S_REL_WAIT, S_REL_DROP
  } st_t;
  st_t         st, nxt, wret, rret;
  logic [3:0]  cl, wl, rl;            // the command's lane / the lane waited on / the lane released
  logic [6:0]  cnt, ri;               // register words left / the next register index
  logic [15:0] wm, yid;               // WAITALL mask / YIELD id
  logic [1:0]  tk_v;                  // ISR read at takeover / release
  logic        rel_reset, abort_q;
  logic [15:0] inflight, seen;
  logic [47:0] start_cyc [16];
  logic [47:0] done_cyc  [16];
  logic [31:0] pc;
  logic [7:0]  err_code;
  logic [17:0] err_info;
  logic [63:0] cyc_run, cyc_wait, cyc_fetch, cyc_yield, n_calls, n_regw, n_rej;
  // CALC: the entry's words, its pipeline (t = VAR + A, rounded, clamped; p = t * M; v = p + B)
  logic [31:0] c_w0, c_w1;
  logic [63:0] c_b, c_v;
  logic [31:0] c_t;
  logic [41:0] c_p;
  logic [6:0]  c_r;
  logic        c_w64;
  logic [3:0]  c_q;

  // Header fields
  logic [7:0]  h_op, h_lane;
  logic [15:0] h_n;
  assign h_op   = f_data[7:0];
  assign h_lane = f_data[15:8];
  assign h_n    = f_data[31:16];

  logic [15:0] lanes_built;
  assign lanes_built = LANES & 16'((32'd1 << NL) - 32'd1);

  function automatic logic [3:0] lowest(input logic [15:0] m);
    for (int i = 0; i < 16; i++) if (m[i]) return 4'(i);
    return 4'd0;
  endfunction

  logic [15:0] wall_pend;
  assign wall_pend = wm & inflight;

  logic run_state, err_watch, trace_quiet, wdog;
  assign run_state   = !(st inside {S_IDLE, S_DONE, S_ERROR});
  assign err_watch   = run_state && !(st inside {S_ERR_EV, S_ERR_FL}) && !rel_reset;
  assign trace_quiet = t_idle && !t_ev_valid && !t_flush;
  // The waited lane's start time as a register: wl is only set on the way
  // into S_WL_HI (to the lane wl_c names in the state it leaves) and the start
  // times do not change during a wait, so wl_sc is start_cyc[wl] throughout
  // S_WL_HI (timing, doc/plans/CONV8_WIDE_PLAN.md §6 E4: the register file's
  // read off the watchdog's path).
  logic [3:0]  wl_c;
  logic [47:0] wl_sc;
  assign wl_c = (st == S_HDR) ? h_lane[3:0] : (st == S_PREP) ? cl
              : (st == S_WALL) ? lowest(wall_pend) : lowest(inflight);
  always_ff @(posedge clk) if (st != S_WL_HI) wl_sc <= start_cyc[wl_c];
  assign wdog        = (wait_timeout != 32'd0) && (now - wl_sc > {16'd0, wait_timeout});

  // Register requests, by state.
  always_comb begin
    rq_valid = 1'b0;
    rq_wr    = 1'b1;
    rq_lane  = cl;
    rq_addr  = KA_CTRL;
    rq_data  = 32'd0;
    f_ready  = 1'b0;
    case (st)
      S_HDR, S_OPND, S_C0, S_C1, S_C2, S_C3: f_ready = f_valid;
      S_CW_LO:   begin rq_valid = 1'b1; rq_addr = KAW'(16 + 4 * int'(c_r)); rq_data = c_v[31:0]; end
      S_CW_HI:   begin rq_valid = 1'b1; rq_addr = KAW'(20 + 4 * int'(c_r)); rq_data = c_v[63:32]; end
      S_REGW: begin
        rq_valid = f_valid && (cnt != 7'd0);
        rq_addr  = KAW'(16 + 4 * int'(ri));
        rq_data  = f_data;
        f_ready  = f_valid && (cnt != 7'd0) && rq_ready;
      end
      S_START:   begin rq_valid = !irq[cl]; rq_data = 32'd1; end
      S_TK_RDC:  begin rq_valid = 1'b1; rq_wr = 1'b0; end
      S_TK_IER:  begin rq_valid = 1'b1; rq_addr = KA_IER; rq_data = 32'd1; end
      S_TK_RDI:  begin rq_valid = 1'b1; rq_wr = 1'b0; rq_addr = KA_ISR; end
      S_TK_CLR:  begin rq_valid = 1'b1; rq_addr = KA_ISR; rq_data = {30'd0, tk_v}; end
      S_TK_GIE:  begin rq_valid = 1'b1; rq_addr = KA_GIE; rq_data = 32'd1; end
      S_WL_CLR:  begin rq_valid = 1'b1; rq_lane = wl; rq_addr = KA_ISR; rq_data = 32'd1; end
      S_REL_IER: begin rq_valid = 1'b1; rq_lane = rl; rq_addr = KA_IER; end
      S_REL_RDI: begin rq_valid = 1'b1; rq_lane = rl; rq_wr = 1'b0; rq_addr = KA_ISR; end
      S_REL_CLR: begin rq_valid = 1'b1; rq_lane = rl; rq_addr = KA_ISR; rq_data = {30'd0, tk_v}; end
      S_REL_GIE: begin rq_valid = 1'b1; rq_lane = rl; rq_addr = KA_GIE; end
      default: ;
    endcase
  end
  logic rq_go;
  assign rq_go = rq_valid && rq_ready;

  assign f_start = (st == S_IDLE || st == S_DONE) && c_start;
  always_ff @(posedge clk) rej_q <= (rst || f_start) ? 16'd0 : rej;
  assign t_clear = f_start;
  assign e_clear = f_start || (st == S_REL && rel_reset);

  always_ff @(posedge clk) begin
    t_ev_valid <= 1'b0;
    t_flush    <= 1'b0;
    f_flush    <= 1'b0;
    irq_set    <= '0;
    if (rst) begin
      st        <= S_IDLE;
      own       <= '0;
      inflight  <= '0;
      seen      <= '0;
      rel_reset <= 1'b0;
      abort_q   <= 1'b0;
      pc        <= '0;
      err_code  <= '0;
      err_info  <= '0;
      yid       <= '0;
      cyc_run   <= '0; cyc_wait <= '0; cyc_fetch <= '0; cyc_yield <= '0;
      n_calls   <= '0; n_regw   <= '0; n_rej     <= '0;
    end else begin
      // Done times, for the trace: the first cycle a lane's line is high.
      for (int l = 0; l < 16; l++)
        if (inflight[l] && irq[l] && !seen[l]) begin
          seen[l]     <= 1'b1;
          done_cyc[l] <= now;
        end

      // ABORT is taken while the program runs (not once it ends or fails);
      // the decoder acts on it between commands.
      if (c_abort && run_state && !(st inside {S_END_WALL, S_END_EV, S_END_FL, S_AB_WALL, S_ERR_EV, S_ERR_FL,
                                                S_REL, S_REL_IER, S_REL_RDI, S_REL_RDIW, S_REL_CLR, S_REL_GIE,
                                                S_REL_WAIT, S_REL_DROP}))
        abort_q <= 1'b1;

      // Counters
      if (st inside {S_WL_HI, S_WL_CLR, S_WL_LO}) cyc_wait <= cyc_wait + 64'd1;
      if (st == S_YIELD) cyc_yield <= cyc_yield + 64'd1;
      else if (run_state) cyc_run <= cyc_run + 64'd1;
      if ((st inside {S_HDR, S_OPND, S_C0, S_C1, S_C2, S_C3} || (st == S_REGW && cnt != 7'd0)) && !f_valid)
        cyc_fetch <= cyc_fetch + 64'd1;
      n_rej <= n_rej + 64'($countones(rej_q));

      case (st)
        S_IDLE, S_DONE: if (c_start) begin
          st       <= S_BEGIN;
          inflight <= '0;
          seen     <= '0;
          abort_q  <= 1'b0;
          pc       <= '0;
          err_code <= '0;
          err_info <= '0;
          cyc_run  <= '0; cyc_wait <= '0; cyc_fetch <= '0; cyc_yield <= '0;
          n_calls  <= '0; n_regw   <= '0; n_rej     <= '0;
        end else if (c_reset) begin
          rel_reset <= 1'b1;
          rret      <= S_IDLE;
          st        <= S_REL;
        end

        S_ERROR: if (c_reset) begin
          rel_reset <= 1'b1;
          rret      <= S_IDLE;
          st        <= S_REL;
        end

        S_BEGIN: begin
          t_ev_valid <= 1'b1;
          t_ev_data  <= {EV_BEGIN, 12'd0, now};
          st         <= S_HDR;
        end

        S_HDR: if (abort_q) begin
          st <= S_AB_WALL;
        end else if (f_valid) begin
          pc <= f_idx;
          cl <= h_lane[3:0];
          case (h_op)
            OP_NOP: ;
            OP_REGS, OP_REGSO, OP_START, OP_WAIT:
              if (!lane_ok(h_lane)) begin
                err_code <= E_LANE; err_info <= {14'd0, h_lane[3:0]}; st <= S_ERR_EV;
              end else if (h_op == OP_REGS && h_n > 16'(REGS_MAX)) begin
                err_code <= E_RANGE; err_info <= {14'd0, h_lane[3:0]}; st <= S_ERR_EV;
              end else if (h_op == OP_REGS) begin
                cnt <= h_n[6:0]; ri <= '0; nxt <= S_REGW; st <= S_PREP;
              end else if (h_op == OP_REGSO) begin
                if (h_n > 16'(REGS_MAX)) begin
                  err_code <= E_RANGE; err_info <= {14'd0, h_lane[3:0]}; st <= S_ERR_EV;
                end else begin
                  cnt <= h_n[6:0]; st <= S_OPND;
                end
              end else if (h_op == OP_START) begin
                nxt <= S_START; st <= S_PREP;
              end else if (inflight[h_lane[3:0]]) begin         // WAIT
                wl <= h_lane[3:0]; wret <= S_HDR; st <= S_WL_HI;
              end
            OP_CALC:
              if (!lane_ok(h_lane)) begin
                err_code <= E_LANE; err_info <= {14'd0, h_lane[3:0]}; st <= S_ERR_EV;
              end else if (h_n > 16'(REGS_MAX)) begin
                err_code <= E_RANGE; err_info <= {14'd0, h_lane[3:0]}; st <= S_ERR_EV;
              end else if (h_n != 16'd0) begin
                cnt <= h_n[6:0]; nxt <= S_C0; st <= S_PREP;
              end
            OP_YIELD: begin yid <= h_n; st <= S_YLD; end
            OP_END:   st <= S_END_WALL;
            OP_WAITALL:
              if ((h_n & ~lanes_built) != 16'd0) begin
                err_code <= E_LANE; err_info <= '0; st <= S_ERR_EV;
              end else begin
                wm <= h_n; st <= S_WALL;
              end
            OP_MARK: begin
              t_ev_valid <= 1'b1;
              t_ev_data  <= {EV_MARK, h_n[11:0], now};
            end
            default: begin err_code <= E_OPCODE; err_info <= '0; st <= S_ERR_EV; end
          endcase
        end else if (f_end) begin
          err_code <= E_PASTEND; err_info <= '0; st <= S_ERR_EV;
        end

        S_OPND: if (abort_q) begin
          st <= S_AB_WALL;
        end else if (f_valid) begin
          if (33'(f_data) + 33'(cnt) > 33'(REGS_MAX)) begin
            err_code <= E_RANGE; err_info <= {14'd0, cl}; st <= S_ERR_EV;
          end else begin
            ri <= f_data[6:0]; nxt <= S_REGW; st <= S_PREP;
          end
        end else if (f_end) begin
          err_code <= E_PASTEND; err_info <= '0; st <= S_ERR_EV;
        end

        S_PREP:
          if (!own[cl]) begin
            own[cl] <= 1'b1;
            st      <= S_TK_GRANT;
          end else if (inflight[cl]) begin
            wl <= cl; wret <= S_PREP; st <= S_WL_HI;
          end else begin
            st <= nxt;
          end

        // Takeover: idle check, IER = 1, ISR cleared, GIE = 1.
        S_TK_GRANT: if (granted[cl]) st <= S_TK_RDC;
        S_TK_RDC:   if (rq_go) st <= S_TK_RDCW;
        S_TK_RDCW:  if (e_rdone) begin
          if (!e_rdata[2]) begin
            err_code <= E_BUSY; err_info <= {14'd0, cl}; st <= S_ERR_EV;
          end else begin
            st <= S_TK_IER;
          end
        end
        S_TK_IER:   if (rq_go) st <= S_TK_RDI;
        S_TK_RDI:   if (rq_go) st <= S_TK_RDIW;
        S_TK_RDIW:  if (e_rdone) begin
          tk_v <= e_rdata[1:0];
          st   <= (e_rdata[1:0] != 2'b00) ? S_TK_CLR : S_TK_GIE;
        end
        S_TK_CLR:   if (rq_go) st <= S_TK_GIE;
        S_TK_GIE:   if (rq_go) st <= S_PREP;

        S_REGW: if (cnt == 7'd0) begin
          st <= S_HDR;
        end else if (rq_go) begin
          cnt    <= cnt - 7'd1;
          ri     <= ri + 7'd1;
          n_regw <= n_regw + 64'd1;
          if (cnt == 7'd1) st <= S_HDR;
        end else if (abort_q && !f_valid) begin
          st <= S_AB_WALL;
        end else if (f_end) begin
          err_code <= E_PASTEND; err_info <= '0; st <= S_ERR_EV;
        end

        // CALC: an entry's four words, then t, p, v, then its one or two register writes.
        S_C0, S_C1, S_C2, S_C3: if (abort_q && !f_valid) begin
          st <= S_AB_WALL;
        end else if (f_valid) begin
          case (st)
            S_C0: begin c_w0 <= f_data; st <= S_C1; end
            S_C1: begin c_w1 <= f_data; st <= S_C2; end
            S_C2: begin c_b[31:0] <= f_data; st <= S_C3; end
            default: begin c_b[63:32] <= f_data; st <= S_CX1; end
          endcase
        end else if (f_end) begin
          err_code <= E_PASTEND; err_info <= '0; st <= S_ERR_EV;
        end
        S_CX1: begin
          c_r   <= c_w0[6:0];
          c_w64 <= c_w0[7];
          c_q   <= c_w0[13:10];
          c_t   <= var_r[c_w0[9:8]] + {{16{c_w0[31]}}, c_w0[31:16]};
          if (8'(c_w0[6:0]) + 8'(c_w0[7]) >= 8'(REGS_MAX)) begin
            err_code <= E_RANGE; err_info <= {14'd0, cl}; st <= S_ERR_EV;
          end else begin
            st <= S_CX2;
          end
        end
        S_CX2: begin                                   // round up to 2^q, then clamp at C
          logic [31:0] u, m;
          m = (32'd1 << c_q) - 32'd1;
          u = (c_t + m) & ~m;
          c_t <= (c_w1[31:16] != 16'd0 && u > {16'd0, c_w1[31:16]}) ? {16'd0, c_w1[31:16]} : u;
          st  <= S_CX3;
        end
        S_CX3: begin c_p <= c_t[25:0] * c_w1[15:0]; st <= S_CX4; end
        S_CX4: begin c_v <= {22'd0, c_p} + c_b; st <= S_CW_LO; end
        S_CW_LO: if (rq_go) begin
          n_regw <= n_regw + 64'd1;
          if (c_w64) begin
            st <= S_CW_HI;
          end else begin
            cnt <= cnt - 7'd1;
            st  <= (cnt == 7'd1) ? S_HDR : S_C0;
          end
        end
        S_CW_HI: if (rq_go) begin
          n_regw <= n_regw + 64'd1;
          cnt    <= cnt - 7'd1;
          st     <= (cnt == 7'd1) ? S_HDR : S_C0;
        end

        S_START: if (irq[cl]) begin
          err_code <= E_IRQ; err_info <= {14'd0, cl}; st <= S_ERR_EV;
        end else if (rq_go) begin
          inflight[cl]  <= 1'b1;
          seen[cl]      <= 1'b0;
          start_cyc[cl] <= now;
          n_calls       <= n_calls + 64'd1;
          t_ev_valid    <= 1'b1;
          t_ev_data     <= {EV_START, 8'd0, cl, now};
          st            <= S_HDR;
        end

        // Wait for lane wl: its line high, ISR toggled off, its line low.
        S_WL_HI: if (irq[wl]) begin
          st <= S_WL_CLR;
        end else if (wdog) begin
          err_code <= E_WATCHDOG; err_info <= {14'd0, wl}; st <= S_ERR_EV;
        end
        S_WL_CLR: if (rq_go) st <= S_WL_LO;
        S_WL_LO: if (!irq[wl]) begin
          inflight[wl] <= 1'b0;
          t_ev_valid   <= 1'b1;
          t_ev_data    <= {EV_DONE, 8'd0, wl, done_cyc[wl]};
          st           <= wret;
        end

        S_WALL: if (wall_pend == 16'd0) begin
          st <= S_HDR;
        end else begin
          wl <= lowest(wall_pend); wret <= S_WALL; st <= S_WL_HI;
        end

        S_YLD: begin
          t_ev_valid <= 1'b1;
          t_ev_data  <= {EV_YIELD, yid[11:0], now};
          t_flush    <= 1'b1;
          st         <= S_YLD_FL;
        end
        S_YLD_FL: if (trace_quiet && !e_busy) begin       // every Start before it has landed
          irq_set[IRQ_YIELD] <= 1'b1;
          st                 <= S_YIELD;
        end
        S_YIELD: if (abort_q || c_abort) begin
          st <= S_AB_WALL;
        end else if (c_resume) begin
          t_ev_valid <= 1'b1;
          t_ev_data  <= {EV_RESUME, yid[11:0], now};
          st         <= S_HDR;
        end

        S_END_WALL: if (inflight == 16'd0) begin
          rel_reset <= 1'b0;
          rret      <= S_END_EV;
          st        <= S_REL;
        end else begin
          wl <= lowest(inflight); wret <= S_END_WALL; st <= S_WL_HI;
        end
        S_END_EV: begin
          t_ev_valid <= 1'b1;
          t_ev_data  <= {EV_END, 12'd0, now};
          t_flush    <= 1'b1;
          f_flush    <= 1'b1;
          st         <= S_END_FL;
        end
        S_END_FL: if (trace_quiet && !e_busy) begin
          irq_set[IRQ_DONE] <= 1'b1;
          st                <= S_DONE;
        end

        S_AB_WALL: if (inflight == 16'd0) begin
          err_code <= E_ABORT; err_info <= '0; st <= S_ERR_EV;
        end else begin
          wl <= lowest(inflight); wret <= S_AB_WALL; st <= S_WL_HI;
        end

        S_ERR_EV: begin
          t_ev_valid <= 1'b1;
          t_ev_data  <= {EV_ERROR, 4'd0, err_code, now};
          t_flush    <= 1'b1;
          f_flush    <= 1'b1;
          st         <= S_ERR_FL;
        end
        S_ERR_FL: if (trace_quiet && !e_busy) begin
          irq_set[IRQ_ERROR] <= 1'b1;
          st                 <= S_ERROR;
        end

        // Hand the lanes back: (reset only: IER = 0, ISR cleared) GIE = 0.
        S_REL: if (own == 16'd0) begin
          if (rret == S_IDLE) inflight <= '0;
          rel_reset <= 1'b0;
          st        <= rret;
        end else begin
          rl <= lowest(own);
          st <= rel_reset ? S_REL_IER : S_REL_GIE;
        end
        S_REL_IER:  if (rq_go) st <= S_REL_RDI;
        S_REL_RDI:  if (rq_go) st <= S_REL_RDIW;
        S_REL_RDIW: if (e_rdone) begin
          tk_v <= e_rdata[1:0];
          st   <= (e_rdata[1:0] != 2'b00) ? S_REL_CLR : S_REL_GIE;
        end
        S_REL_CLR:  if (rq_go) st <= S_REL_GIE;
        S_REL_GIE:  if (rq_go) st <= S_REL_WAIT;
        S_REL_WAIT: if (!e_busy) begin
          own[rl] <= 1'b0;
          st      <= S_REL_DROP;
        end
        S_REL_DROP: if (!granted[rl]) st <= S_REL;

        default: st <= S_IDLE;
      endcase

      // Errors found outside the decoder.  (The release after END reports one
      // too; a reset's release ignores them.)
      // An error found in the cycle the program reaches DONE or a YIELD wins:
      // that interrupt is not raised.
      if (err_watch && st != S_ERR_EV && err_code == 8'd0 && (e_err || f_err || t_err)) begin
        irq_set <= '0;
        st      <= S_ERR_EV;
        if (e_err) begin
          err_code <= E_KACCESS; err_info <= e_err_info;
        end else if (f_err) begin
          err_code <= E_FETCH; err_info <= '0;
        end else begin
          err_code <= E_TRACE; err_info <= '0;
        end
      end
    end
  end

  // ------------------------------------------------------------------------
  // Program fetch and trace
  // ------------------------------------------------------------------------
  bcu_seq_fetch #(.LOG2(FIFO_LOG2)) u_fetch (
    .clk, .rst, .start(f_start), .flush(f_flush), .addr(prog_addr), .words(prog_words),
    .w_valid(f_valid), .w_data(f_data), .w_idx(f_idx), .w_end(f_end), .w_ready(f_ready), .err(f_err),
    .m_arvalid, .m_arready, .m_araddr, .m_arlen, .m_rvalid, .m_rready, .m_rdata, .m_rresp
  );

  bcu_seq_trace u_trace (
    .clk, .rst, .clear(t_clear), .base(trace_addr), .words(trace_words),
    .ev_valid(t_ev_valid), .ev_data(t_ev_data), .flush(t_flush),
    .idle(t_idle), .head(t_head), .lost(t_lost), .err(t_err),
    .m_awvalid, .m_awready, .m_awaddr, .m_wvalid, .m_wready, .m_wdata, .m_wlast,
    .m_bvalid, .m_bready, .m_bresp
  );
  assign m_awlen = 8'd3;
  assign m_wstrb = 16'hFFFF;

  // ------------------------------------------------------------------------
  // Control block: AXI4-Lite slave (32-bit accesses)
  // ------------------------------------------------------------------------
  logic [2:0] st_code;
  always_comb begin
    case (st)
      S_IDLE:  st_code = ST_IDLE;
      S_DONE:  st_code = ST_DONE;
      S_ERROR: st_code = ST_ERROR;
      S_YIELD: st_code = ST_YIELD;
      default: st_code = ST_RUN;
    endcase
  end

  logic c_whs;
  assign c_awready = c_awvalid && c_wvalid && !c_bvalid;
  assign c_wready  = c_awready;
  assign c_whs     = c_awready;
  assign c_bresp   = 2'b00;
  assign c_rresp   = 2'b00;
  assign c_arready = !c_rvalid;
  assign irq_host  = |(irq_st & irq_en);

  always_ff @(posedge clk) begin
    c_start  <= 1'b0;
    c_resume <= 1'b0;
    c_abort  <= 1'b0;
    c_reset  <= 1'b0;
    if (rst) begin
      c_bvalid     <= 1'b0;
      c_rvalid     <= 1'b0;
      prog_addr    <= '0;
      prog_words   <= '0;
      trace_addr   <= '0;
      trace_words  <= '0;
      wait_timeout <= '0;
      for (int i = 0; i < 4; i++) var_r[i] <= '0;
      irq_en       <= '0;
      irq_st       <= '0;
    end else begin
      irq_st <= irq_st | irq_set;
      if (c_bvalid && c_bready) c_bvalid <= 1'b0;
      if (c_whs) begin
        c_bvalid <= 1'b1;
        case (c_awaddr[15:2])
          14'h002: begin                                                   // CTRL
            c_start  <= c_wdata[0];
            c_resume <= c_wdata[1];
            c_abort  <= c_wdata[2];
            c_reset  <= c_wdata[3];
          end
          14'h004: irq_st <= (irq_st & ~c_wdata[2:0]) | irq_set;          // IRQ_STATUS: W1C
          14'h005: irq_en <= c_wdata[2:0];
          14'h006: prog_addr[31:0]  <= {c_wdata[31:4], 4'b0};
          14'h007: prog_addr[63:32] <= c_wdata;
          14'h008: prog_words       <= c_wdata;
          14'h00D: wait_timeout     <= c_wdata;
          14'h010: trace_addr[31:0]  <= {c_wdata[31:6], 6'b0};
          14'h011: trace_addr[63:32] <= c_wdata;
          14'h012: trace_words       <= c_wdata;
          14'h018, 14'h019, 14'h01A, 14'h01B: var_r[c_awaddr[3:2]] <= c_wdata;   // VAR0..3
          default: ;
        endcase
      end
      if (c_rvalid && c_rready) c_rvalid <= 1'b0;
      if (c_arvalid && c_arready) begin
        c_rvalid <= 1'b1;
        case (c_araddr[15:2])
          14'h000: c_rdata <= SEQ_ID;
          14'h001: c_rdata <= SEQ_VERSION;
          14'h003: c_rdata <= {8'd0, inflight, 5'd0, st_code};
          14'h004: c_rdata <= {29'd0, irq_st};
          14'h005: c_rdata <= {29'd0, irq_en};
          14'h006: c_rdata <= prog_addr[31:0];
          14'h007: c_rdata <= prog_addr[63:32];
          14'h008: c_rdata <= prog_words;
          14'h009: c_rdata <= pc;
          14'h00A: c_rdata <= {16'd0, yid};
          14'h00B: c_rdata <= {24'd0, err_code};
          14'h00C: c_rdata <= {14'd0, err_info};
          14'h00D: c_rdata <= wait_timeout;
          14'h00E: c_rdata <= {own, irq};
          14'h010: c_rdata <= trace_addr[31:0];
          14'h011: c_rdata <= trace_addr[63:32];
          14'h012: c_rdata <= trace_words;
          14'h013: c_rdata <= t_head;
          14'h014: c_rdata <= t_lost;
          14'h018, 14'h019, 14'h01A, 14'h01B: c_rdata <= var_r[c_araddr[3:2]];
          14'h020: c_rdata <= cyc_run[31:0];
          14'h021: c_rdata <= cyc_run[63:32];
          14'h022: c_rdata <= cyc_wait[31:0];
          14'h023: c_rdata <= cyc_wait[63:32];
          14'h024: c_rdata <= cyc_fetch[31:0];
          14'h025: c_rdata <= cyc_fetch[63:32];
          14'h026: c_rdata <= cyc_yield[31:0];
          14'h027: c_rdata <= cyc_yield[63:32];
          14'h028: c_rdata <= n_calls[31:0];
          14'h029: c_rdata <= n_calls[63:32];
          14'h02A: c_rdata <= n_regw[31:0];
          14'h02B: c_rdata <= n_regw[63:32];
          14'h02C: c_rdata <= n_rej[31:0];
          14'h02D: c_rdata <= n_rej[63:32];
          default: c_rdata <= 32'd0;
        endcase
      end
    end
  end
endmodule
