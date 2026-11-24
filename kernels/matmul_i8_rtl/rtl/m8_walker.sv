// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// m8_walker — walks the job's loop nest and emits one step descriptor per
// (batch slice, panel of R rows, column chunk):
//
//   for bi < batch:  for n_off < n step R:  for c0 < m step mc_max:  step
//
// Every step goes to both run generators and to the drain (three FIFOs, all
// pushed together).  Byte addresses advance incrementally (no multipliers):
// A rows are k or 2k bytes, δ rows k / 32, C elements 1 or 2 bytes, column
// parameters 8 bytes.  The column parameters are loaded by every step into
// alternating banks, or once for the job when it has one column chunk and
// one set of parameters (cfg.p_once).
// ---------------------------------------------------------------------------
module m8_walker
  import m8_pkg::*;
(
  input  logic        clk,
  input  logic        rst,

  input  logic        start,       // pulse: cfg and base addresses are valid
  input  cfg_t        cfg,
  input  logic [63:0] a_base,
  input  logic [63:0] b_base,
  input  logic [63:0] c_base,
  input  logic [63:0] d_base,
  input  logic [63:0] p_base,
  input  logic [31:0] a_stride,    // A elements
  input  logic [31:0] b_stride,    // bytes
  input  logic [31:0] c_stride,    // C elements
  input  logic [31:0] d_stride,    // bytes
  input  logic [31:0] p_stride,    // records (8 bytes)

  output logic        step_valid,
  input  logic        step_ready,  // all three consumers have room
  output step_t       step,

  output logic        done,        // all steps emitted
  output logic [HS-1:0] n_steps    // steps emitted so far (mod 2^HS)
);
  logic        run;
  logic [31:0] bi_left, n_left, m_left;  // batch slices / panel rows / chunk columns left, the current one included
  logic        ch_first, bi_first;  // the panel's first chunk, the job's first batch slice
  logic        job_first;           // the job's first step
  logic        bank;                // parameter bank of the next step
  logic [AB-1:0] a_bi, b_bi, c_bi, d_bi, p_bi;  // batch slice bases
  logic [AB-1:0] a_pn, c_pn, d_pn;  // panel bases
  logic [AB-1:0] b_ch, c_st, p_ch;  // chunk bases
  logic [AB-1:0] b_inc;             // B bytes from a chunk to the next: packed 16 tiles of 64 x k, image mc_max << lk
  logic [AB-1:0] c_inc;             // C bytes of a chunk (mc_max elements)
  logic [AB-1:0] a_rows, c_rows, d_rows;  // bytes of R rows of A / C / δ
  logic [AB-1:0] a_bs, c_bs, d_bs, p_bs;  // batch strides in bytes
  logic        reuse;               // A is identical for every batch slice

  logic        last_bi, last_pn, last_ch;
  assign last_bi = (bi_left <= 32'd1);
  assign last_pn = (n_left <= R);
  assign last_ch = (m_left <= {21'b0, cfg.mc_max});

  always_comb begin
    step.a_addr      = a_pn;
    step.d_addr      = d_pn;
    step.b_addr      = b_ch;
    step.c_addr      = c_st;
    step.p_addr      = p_ch;
    step.mcc         = last_ch ? m_left[10:0] : cfg.mc_max;
    step.n_valid     = last_pn ? n_left[2:0] : 3'(R);
    step.panel_first = ch_first;
    step.panel_last  = last_ch;
    step.a_load      = ch_first && !(reuse && !bi_first);
    step.p_load      = !cfg.p_once || job_first;
    step.p_bank      = cfg.p_once ? 1'b0 : bank;
    step.last        = last_bi && last_pn && last_ch;
  end

  assign step_valid = run;

  always_ff @(posedge clk) begin
    if (rst) begin
      run     <= 1'b0;
      done    <= 1'b0;
      n_steps <= '0;
    end else if (start) begin
      run     <= (cfg.batch != '0) && (cfg.n != '0) && (cfg.m != '0);
      done    <= (cfg.batch == '0) || (cfg.n == '0) || (cfg.m == '0);
      n_steps <= '0;
      bi_left <= cfg.batch;
      n_left  <= cfg.n;
      m_left  <= cfg.m;
      ch_first  <= 1'b1;
      bi_first  <= 1'b1;
      job_first <= 1'b1;
      bank      <= 1'b0;
      a_bi    <= a_base[AB-1:0];  a_pn <= a_base[AB-1:0];
      b_bi    <= b_base[AB-1:0];  b_ch <= b_base[AB-1:0];
      c_bi    <= c_base[AB-1:0];  c_pn <= c_base[AB-1:0];  c_st <= c_base[AB-1:0];
      d_bi    <= d_base[AB-1:0];  d_pn <= d_base[AB-1:0];
      p_bi    <= p_base[AB-1:0];  p_ch <= p_base[AB-1:0];
      b_inc   <= cfg.pk ? AB'(cfg.k) << 10 : AB'(cfg.mc_max) << cfg.lk;
      c_inc   <= AB'(cfg.mc_max) << cfg.c16;
      // R = 4 rows: k * 4 bytes (int8) / k * 8 (int16); m * 4 / m * 8; kd * 4
      a_rows  <= AB'(cfg.kb) << 2;
      c_rows  <= AB'(cfg.m) << (2 + 32'(cfg.c16));
      d_rows  <= AB'(cfg.kd) << 2;
      a_bs    <= AB'(a_stride) << cfg.a16;
      c_bs    <= AB'(c_stride) << cfg.c16;
      d_bs    <= AB'(d_stride);
      p_bs    <= AB'(p_stride) << 3;
      reuse   <= (a_stride == '0) && (cfg.n <= R);
    end else if (run && step_ready) begin
      n_steps   <= n_steps + HS'(1);
      job_first <= 1'b0;
      bank      <= !bank;
      if (!last_ch) begin
        m_left   <= m_left - {21'b0, cfg.mc_max};
        ch_first <= 1'b0;
        b_ch     <= b_ch + b_inc;
        c_st     <= c_st + c_inc;
        p_ch     <= p_ch + (AB'(cfg.mc_max) << 3);
      end else begin
        m_left   <= cfg.m;
        ch_first <= 1'b1;
        b_ch     <= b_bi;
        p_ch     <= p_bi;
        if (!last_pn) begin
          n_left <= n_left - 32'(R);
          // next panel: R rows further in A, δ and C
          a_pn  <= a_pn + a_rows;
          d_pn  <= d_pn + d_rows;
          c_pn  <= c_pn + c_rows;
          c_st  <= c_pn + c_rows;
        end else begin
          n_left <= cfg.n;
          if (!last_bi) begin
            bi_left  <= bi_left - 32'd1;
            bi_first <= 1'b0;
            a_bi <= a_bi + a_bs;  a_pn <= a_bi + a_bs;
            d_bi <= d_bi + d_bs;  d_pn <= d_bi + d_bs;
            b_bi <= b_bi + AB'(b_stride);  b_ch <= b_bi + AB'(b_stride);
            c_bi <= c_bi + c_bs;  c_pn <= c_bi + c_bs;  c_st <= c_bi + c_bs;
            p_bi <= p_bi + p_bs;  p_ch <= p_bi + p_bs;
          end else begin
            run  <= 1'b0;
            done <= 1'b1;
          end
        end
      end
    end
  end

endmodule
