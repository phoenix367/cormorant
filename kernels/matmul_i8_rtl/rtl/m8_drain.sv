// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// m8_drain — empties the accumulators after every step and produces C.
//
// Waits until both lanes have finished step s (= drn_cnt) and, when the step
// loads its column parameters, until port 0 has written them; then reads the
// accumulator words of every valid panel row from both lanes in lockstep:
//
//   sum[l]  = lane0[l] + lane1[l]       (a lane that had no K block adds 0)
//   col[g]  = sum of the kw lanes of column g (GEMV image), else sum[l]
//   acc     = col[g] + bias[column]     (40 bits, wrapping)
//   C       = sat(rne(acc / 2^shift))   (int8 or int16; int8_spec.requant)
//
// All adds wrap modulo 2^40, so the result is bit-identical to int8_spec's
// single accumulator.  Four columns a request (INT8_PLAN §10.5: half the
// requantizer's area for twice the drain's time, under 2 % of a GEMV step): a
// word of up to 16 columns is read in quarters h = 0 .. 3.  The output groups
// are bytes (4 int8 or 8 of 4 int16); C runs go to the packer: one run for the whole panel
// when the chunk spans all m columns (the rows are contiguous), else one run
// per row.
//
// Column parameters: port 0's P runs (8 bytes a column: int32 bias, uint8
// shift) are written into one of two banks, column c of the chunk at word
// c >> (4 - lk), lane c & ((16 >> lk) - 1) — so the drain reads one address
// per request.  prm_cnt counts the P runs written.
// ---------------------------------------------------------------------------
module m8_drain
  import m8_pkg::*;
(
  input  logic              clk,
  input  logic              rst,
  input  logic              start,
  input  cfg_t              cfg,

  input  logic              step_valid,
  output logic              step_ready,
  input  step_t             step,

  input  logic [1:0][HS-1:0] cmp_cnt,
  input  logic [1:0]        lane_active,
  output logic [HS-1:0]     drn_cnt,

  // column parameters: P-run beats of port 0
  input  logic              prm_valid,
  input  logic [BW-1:0]     prm_data,
  input  logic [8:0]        prm_beat,
  input  logic              prm_bank,
  input  logic              prm_last,

  output logic              drd_en,
  output logic [ACC_AW-1:0] drd_addr,
  output logic [2:0]        drd_row,
  input  logic [1:0][E-1:0][ACCW-1:0] drd_data,

  output logic              crun_valid,
  input  logic              crun_ready,
  output logic [63:0]       crun_addr,
  output logic [13:0]       crun_n,

  output logic              el_valid,
  input  logic              el_ready,
  output logic [BW-1:0]     el_data,
  output logic [4:0]        el_cnt,      // bytes, 1..16

  output logic              idle
);
  typedef enum logic [1:0] {S_IDLE, S_WAIT, S_RUN} st_t;
  st_t   state;
  step_t st;

  // Column parameters ---------------------------------------------------------------
  // Two records a beat, at adjacent lanes 2q, 2q + 1 of one word: eight lane-pair
  // RAMs of {shift, bias} x 2, 128 deep (bank, word).
  localparam int PRW = 38;     // {shift[5:0], bias[31:0]}
  logic [HS-1:0] prm_cnt, drp_cnt;
  logic [9:0]    pc;           // column of the beat's first record
  logic [3:0]    p_lane;       // its lane (even)
  logic [5:0]    p_word;
  assign pc     = {prm_beat, 1'b0};
  assign p_lane = 4'(pc & ((10'd16 >> cfg.lk) - 10'd1));
  assign p_word = 6'(pc >> (3'd4 - {1'b0, cfg.lk}));
  logic [6:0] p_ra;            // read address {bank, word}

  logic [E-1:0][PRW-1:0] prm_rd;
  for (genvar q = 0; q < E / 2; q++) begin : g_prm
    (* ram_style = "distributed" *) logic [2*PRW-1:0] mem [2 * ACC_D];
    logic [2*PRW-1:0] wd;
    assign wd = {prm_data[96 +: 6], prm_data[64 +: 32], prm_data[32 +: 6], prm_data[0 +: 32]};
    always_ff @(posedge clk)
      if (prm_valid && p_lane[3:1] == 3'(q)) mem[{prm_bank, p_word}] <= wd;
    assign prm_rd[2*q]     = mem[p_ra][0 +: PRW];
    assign prm_rd[2*q + 1] = mem[p_ra][PRW +: PRW];
  end

  always_ff @(posedge clk) begin
    if (rst || start) prm_cnt <= '0;
    else if (prm_valid && prm_last) prm_cnt <= prm_cnt + HS'(1);
  end

  // Request sequencer ------------------------------------------------------------------
  logic        act0, act1, contig;
  logic [2:0]  r;
  logic [6:0]  w, dw;         // word within the row / words per row
  logic [1:0]  h;             // quarter of the word: columns 4h .. 4h + 3
  logic [4:0]  per_w;         // columns of a full word: 16 >> lk
  logic [4:0]  last_cnt;      // columns of the last word
  logic [AB-1:0] row_addr, row_inc;
  logic        run_pushed;    // this row's C run is queued

  // Output FIFO and credits.
  localparam int OD = 16;
  logic       of_in_valid, of_in_ready;
  logic [4:0] of_count;
  localparam int PIPE = 12;    // request -> output FIFO (see the arithmetic pipeline)
  logic [PIPE-1:0] pipe_v;    // requests in the read / arithmetic pipeline
  logic [3:0] inflight;
  always_comb begin
    inflight = '0;
    for (int i = 0; i < PIPE; i++) inflight += {3'b0, pipe_v[i]};
  end

  logic [4:0] cnt_w;          // columns of word w
  logic [4:0] cnt_q;          // columns of quarter h: min(4, cnt_w - 4h)
  logic       w_last, h_last;
  assign w_last = (w + 7'd1 == dw);
  assign cnt_w  = w_last ? last_cnt : per_w;
  assign cnt_q  = (cnt_w - {1'b0, h, 2'b0} > 5'd4) ? 5'd4 : cnt_w - {1'b0, h, 2'b0};
  assign h_last = ({1'b0, h, 2'b0} + 5'd4 >= cnt_w);

  logic need_run, run_ok, credit_ok, rd_fire, last_rd;
  assign need_run  = (w == '0) && (h == '0) && !run_pushed && (!contig || r == 3'd0);
  assign run_ok    = !need_run || crun_ready;
  assign credit_ok = ({1'b0, of_count} + {2'b0, inflight} < 6'(OD - 1));
  assign rd_fire   = (state == S_RUN) && run_ok && credit_ok;
  assign last_rd   = w_last && h_last && ({1'b0, r} + 4'd1 == {1'b0, st.n_valid});

  // C bytes: a run of the whole panel (n_valid rows of mcc) or of one row
  logic [13:0] row_bytes;
  assign row_bytes  = cfg.c16 ? {2'b0, st.mcc, 1'b0} : {3'b0, st.mcc};
  assign crun_valid = (state == S_RUN) && need_run && credit_ok;
  assign crun_addr  = 64'(row_addr);
  assign crun_n     = contig ? 14'(row_bytes * st.n_valid) : row_bytes;

  assign drd_en   = rd_fire;
  assign drd_addr = w[ACC_AW-1:0];
  assign drd_row  = r;

  assign step_ready = (state == S_IDLE);

  always_ff @(posedge clk) begin
    if (rst || start) begin
      state   <= S_IDLE;
      drn_cnt <= '0;
      drp_cnt <= '0;
    end else begin
      case (state)
        S_IDLE: if (step_valid) begin
          st    <= step;
          state <= S_WAIT;
        end
        S_WAIT: if (cmp_cnt[0] != drn_cnt && cmp_cnt[1] != drn_cnt &&
                    (!st.p_load || prm_cnt != drp_cnt)) begin
          logic [4:0]  pw;
          logic [10:0] full;
          pw          = 5'(5'd16 >> cfg.lk);
          // words of the row: ceil(mcc / per_w); columns of the last one
          dw          <= 7'((12'(st.mcc) + 12'(pw) - 12'd1) >> (3'd4 - {1'b0, cfg.lk}));
          full        = 11'((12'(st.mcc) - 12'd1) >> (3'd4 - {1'b0, cfg.lk})) << (3'd4 - {1'b0, cfg.lk});
          last_cnt    <= 5'(st.mcc - full);
          per_w       <= pw;
          if (st.p_load) drp_cnt <= drp_cnt + HS'(1);
          act0       <= lane_active[0];
          act1       <= lane_active[1];
          contig     <= ({21'b0, st.mcc} == cfg.m);
          r          <= '0;
          w          <= '0;
          h          <= '0;
          row_addr   <= st.c_addr;
          row_inc    <= AB'(cfg.m) << cfg.c16;
          run_pushed <= 1'b0;
          state      <= S_RUN;
        end
        S_RUN: begin
          if (crun_valid && crun_ready) run_pushed <= 1'b1;
          if (rd_fire) begin
            if (!h_last) begin
              h <= h + 2'd1;
            end else begin
              h <= '0;
              if (w_last) begin
                w          <= '0;
                r          <= r + 3'd1;
                row_addr   <= row_addr + row_inc;
                run_pushed <= 1'b0;
              end else begin
                w <= w + 7'd1;
              end
            end
            if (last_rd) begin
              state   <= S_IDLE;
              drn_cnt <= drn_cnt + HS'(1);
            end
          end
        end
        default: state <= S_IDLE;
      endcase
    end
  end

  // Arithmetic pipeline ---------------------------------------------------------------
  // request (0) -> the lanes' address copies (1, 2) -> accumulator read and
  // row select next to each beat lane's DSPs (3) -> lane word in drd_data
  // (4) -> registered here (5) -> lane sum (6) -> pair / quad / octet sums
  // (7) -> column select, parameter read (8) -> + bias (9) -> + rounding
  // bias (10) -> shift (11) -> saturate, bytes (12) -> FIFO.  Stage k
  // holds a request made k cycles earlier; the lane words cross the MAC array
  // between two registers (m8_lane's drd_data and a DSP48E2's input registers:
  // stages 5 and 6 are one adder slice per beat lane, A:B and C zeroed through
  // their resets when a lane had no K block, P its PREG; drd_data is kept out
  // of the DSP, see m8_lane).
  // tags, aligned with the data stages: the request's column count, half, word
  // and the lanes' activity (act0 / act1 change at the next step's S_WAIT,
  // while this step's words are still in the pipeline)
  logic [PIPE:1][4:0] cnt;
  logic [PIPE:1][1:0] hq;
  logic [PIPE:1][1:0] act;
  logic [8:1][5:0]    wq;
  logic [8:1]         bq;
  always_ff @(posedge clk) begin
    if (rst || start) pipe_v <= '0;
    else pipe_v <= {pipe_v[PIPE-2:0], rd_fire};
    cnt <= {cnt[PIPE-1:1], cnt_q};
    hq  <= {hq[PIPE-1:1], h};
    act <= {act[PIPE-1:1], {act1, act0}};
    wq  <= {wq[7:1], w[5:0]};
    bq  <= {bq[7:1], st.p_bank};
  end

  (* use_dsp = "yes" *) logic [E-1:0][ACCW-1:0] ab5, c5, sum6;
  (* use_dsp = "no" *)  logic [E-1:0][ACCW-1:0] sum7;     // the tap sums in fabric:
  (* use_dsp = "no" *)  logic [7:0][ACCW-1:0]   t1_7;     // a DSP after sum6's would
  (* use_dsp = "no" *)  logic [3:0][ACCW-1:0]   t2_7;     // chain two ALUs in a cycle
  logic [3:0][ACCW-1:0] col8, acc9;

  // stage 5: the lane words, registered on this side of the MAC array (0 for
  // an inactive lane); stage 6: lane sum
  always_ff @(posedge clk)
    for (int l = 0; l < E; l++) begin
      if (!act[4][0]) ab5[l] <= '0;          // the DSP's RSTA / RSTB
      else            ab5[l] <= drd_data[0][l];
      if (!act[4][1]) c5[l] <= '0;           // RSTC
      else            c5[l] <= drd_data[1][l];
      sum6[l] <= ab5[l] + c5[l];
    end

  // stages 7-8: GEMV tap reduction (sums of 2 / 4 / 8 neighbouring lanes)
  (* use_dsp = "no" *) logic [7:0][ACCW-1:0] t1;
  always_comb for (int g = 0; g < 8; g++) t1[g] = sum6[2*g] + sum6[2*g+1];
  always_ff @(posedge clk) begin
    sum7 <= sum6;
    t1_7 <= t1;
    for (int g = 0; g < 4; g++) t2_7[g] <= t1[2*g] + t1[2*g+1];
  end
  always_ff @(posedge clk) begin
    case (cfg.lk)
      2'd0: for (int g = 0; g < 4; g++) col8[g] <= sum7[{hq[7], 2'(g)}];
      2'd1: for (int g = 0; g < 4; g++) col8[g] <= t1_7[{hq[7][0], 2'(g)}];
      2'd2: col8 <= t2_7;
      default: for (int g = 0; g < 2; g++) col8[g] <= t2_7[2*g] + t2_7[2*g+1];
    endcase
  end

  // stage 8: the request's column parameters (LUTRAM, read with the word's
  // address; lanes 4h.. of the word), registered
  assign p_ra = {bq[7], wq[7]};
  logic [3:0][PRW-1:0] prm8;
  always_ff @(posedge clk)
    for (int g = 0; g < 4; g++) prm8[g] <= prm_rd[{hq[7], 2'(g)}];

  // stage 9: + bias; the shift, clamped to 40 (any larger one rounds a 40-bit
  // value to 0, as 40 does)
  logic [3:0][5:0] sh9;
  always_ff @(posedge clk)
    for (int g = 0; g < 4; g++) begin
      acc9[g] <= col8[g] + ACCW'(signed'(prm8[g][31:0]));
      sh9[g]  <= (prm8[g][37:32] > 6'd40) ? 6'd40 : prm8[g][37:32];
    end

  // stages 10-12: rne(acc / 2^s), saturated (int8_spec.rne_shr, requant), as
  //   q = (acc >>> s) + r,  r = acc[s-1] & (acc[s-2:0] != 0 | q[0])
  // (s >= 1; q = acc for s = 0): the floor plus the round bit, half to even.
  // Stage 10 takes the guard bit acc[s-1] and the sticky bit (acc's trailing
  // zeros below s - 1); stage 11 keeps the floor's low 16 bits and u = L(acc)
  // + s, L the leading sign bits (1 .. QW): the floor's bits QW-1 .. j are all
  // equal iff u >= QW - j, so it fits int16 when u >= QW - 15 and int8 when
  // u >= QW - 7; stage 12 adds r (the top + 1 saturates to the top).
  localparam int QW = ACCW + 2;
  logic [3:0][QW-1:0] b10;
  logic [3:0]         gd10, st10, gd11, st11;

  function automatic logic [6:0] tz_count(input logic [QW-1:0] b);
    logic [6:0] n;
    n = 7'(QW);
    for (int i = QW - 1; i >= 0; i--) if (b[i]) n = 7'(i);
    return n;
  endfunction
  logic [3:0][15:0]   q11;
  logic [3:0][6:0]    u11;
  logic [3:0]         sg11;
  logic [3:0][5:0]    sh10;

  function automatic logic [6:0] lsb_count(input logic [QW-1:0] b);
    logic [QW-2:0] x;
    logic [6:0]    n;
    x = b[QW-2:0] ^ {(QW-1){b[QW-1]}};
    n = 7'(QW);
    for (int i = 0; i < QW - 1; i++) if (x[i]) n = 7'(QW - 1 - i);
    return n;
  endfunction
  always_ff @(posedge clk)
    for (int g = 0; g < 4; g++) begin
      logic signed [QW-1:0] a;
      a   = QW'(signed'(acc9[g]));
      b10[g]  <= a;
      gd10[g] <= (sh9[g] != 6'd0) && a[sh9[g] - 6'd1];
      st10[g] <= (sh9[g] > 6'd1) && (tz_count(a) < 7'(sh9[g] - 6'd1));
      sh10[g] <= sh9[g];
    end
  always_ff @(posedge clk)
    for (int g = 0; g < 4; g++) begin
      q11[g]  <= 16'(signed'(b10[g]) >>> sh10[g]);
      u11[g]  <= lsb_count(b10[g]) + {1'b0, sh10[g]};
      sg11[g] <= b10[g][QW-1];
      gd11[g] <= gd10[g];
      st11[g] <= st10[g];
    end

  localparam int OW = 64;      // a request's bytes: 4 int8 or 4 int16
  logic [OW-1:0] out12;
  always_ff @(posedge clk)
    for (int g = 0; g < 4; g++) begin
      logic signed [15:0]   q16;
      logic signed [7:0]    q8;
      logic                 rb;
      rb  = gd11[g] && (st11[g] || q11[g][0]);
      q16 = (u11[g] < 7'(QW - 15)) ? (sg11[g] ? 16'sh8000 : 16'sh7FFF)
          : (q11[g] == 16'h7FFF) ? 16'sh7FFF : q11[g] + 16'(rb);
      q8  = (u11[g] < 7'(QW - 7))  ? (sg11[g] ? 8'sh80 : 8'sh7F)
          : (q11[g][7:0] == 8'h7F) ? 8'sh7F : q11[g][7:0] + 8'(rb);
      if (cfg.c16) out12[16*g +: 16] <= q16;
      else begin
        out12[8*g +: 8]      <= q8;
        out12[32 + 8*g +: 8] <= 8'h00;
      end
    end

  logic [4:0] bytes_q;
  assign bytes_q = cfg.c16 ? {cnt[PIPE][3:0], 1'b0} : cnt[PIPE];
  assign of_in_valid = pipe_v[PIPE-1];   // out12 of a request made PIPE cycles ago

  logic [OW-1:0] el_lo;
  assign el_data = {(BW - OW)'(0), el_lo};
  m8_fifo #(.W(OW + 5), .D(OD), .BRAM(1'b0)) u_of (
    .clk, .rst,
    .in_valid (of_in_valid), .in_ready (of_in_ready), .in_data ({bytes_q, out12}),
    .out_valid(el_valid),    .out_ready(el_ready),    .out_data({el_cnt, el_lo}),
    .count    (of_count)
  );

  assign idle = (state == S_IDLE) && (pipe_v == '0) && !el_valid;

  logic unused;
  assign unused = of_in_ready ^ ^hq[PIPE:8];

endmodule
