// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// m8_awr — A writer of read port P: stores the port's A-panel rows (gearbox
// beats of A runs) into the A buffer as 16-bit words, splitting K between the
// two lanes.
//
//   * δ runs (blocked A, DST_D): the panel rows' block shifts, 16 a beat, into
//     a table per row;
//   * int8 A beats (16 elements): two panel words, x · 2^(7 - δ) with δ the
//     element's block shift (0 for a static A), in two cycles;
//   * int16 A beats (8 elements, W8A16): one panel word, each element read as
//     int8_spec.w16_operand reads it — saturated to [-32 639, 32 639], a low byte
//     0x80 one higher (the W8A16 operand's rule, INT8_PLAN §11.5).
//
// Panel word i of a row (elements 8i..8i+7, never straddling a K block of
// 16 << lk elements) goes, as in MatmulKernel's A writer, to
//     lane  (i >> (lk + 1)) & 1
//     word  ((i >> (lk + 2)) << (lk + 1)) | (i & ((2 << lk) - 1)),
// or with a split last block (cfg.split, words from cfg.bsplit on) to lane
// i & 1 at the same word.
//
// Panel handshake: the A buffer is single-buffered, so panel p may only be
// written after both lanes' x prefetchers have finished reading panel p - 1
// (xpf_cnt == awr_cnt).  Every panel has exactly one A run or A marker per
// port (a δ run before it does not count); awr_cnt counts the panels this
// port has finished.
// ---------------------------------------------------------------------------
module m8_awr
  import m8_pkg::*;
(
  input  logic            clk,
  input  logic            rst,
  input  cfg_t            cfg,

  input  logic            in_valid,
  output logic            in_ready,
  input  logic [BW-1:0]   in_data,
  input  logic            in_delta,     // a δ run's beat (else an A run's)
  input  logic            in_marker,
  input  logic            in_run_last,
  input  logic [8:0]      in_beat,
  input  logic [4:0]      in_row,

  input  logic [1:0][HS-1:0] xpf_cnt,
  output logic [HS-1:0]   awr_cnt,

  output logic            we,
  output logic            wrow,
  output logic            wlane,
  output logic [A_AW-1:0] waddr,
  output logic [BW-1:0]   wdata
);
  logic passed;               // this panel's barrier has been passed
  logic bar_q, last_q;
  logic lastpend;             // an A run's last beat is accepted, its panel not yet announced

  // Holding register: the accepted beat, emitted as one or two panel words.
  logic          hv, hh;      // valid; the half emitted next (int8)
  logic [BW-1:0] h_data;
  logic [8:0]    h_beat;
  logic          h_row, h_mk, h_last, h_dl;
  logic [2:0]    h_d;         // the beat's block shift
  logic          h_done;      // the holding register empties this cycle
  assign h_done   = hv && (h_dl || h_mk || cfg.a16 || hh);
  assign in_ready = (!hv || h_done) && !lastpend && !last_q && (passed || bar_q);

  // Registered barrier, evaluated against awr_cnt's next value: it can only
  // open late (xpf_cnt only grows), never early.
  logic [HS-1:0] awr_cnt_n;
  assign awr_cnt_n = awr_cnt + HS'(last_q);
  always_ff @(posedge clk)
    bar_q <= !rst && (xpf_cnt[0] == awr_cnt_n) && (xpf_cnt[1] == awr_cnt_n);

  logic fire;
  assign fire = in_valid && in_ready;

  // δ tables: per row of the port, 8 words of 16 block shifts (K_MAX / 32 blocks).
  logic [15:0][2:0] dtab [RH][D_D / 16];
  always_ff @(posedge clk)
    if (fire && in_delta && !in_marker)
      for (int i = 0; i < 16; i++) dtab[in_row[0]][in_beat[2:0]][i] <= in_data[8*i +: 3];

  // element block of an int8 beat: 16 * beat / 32 = beat >> 1
  logic [2:0] d_lk;
  assign d_lk = (cfg.afmt == AF_I8B) ? dtab[in_row[0]][in_beat[7:5]][in_beat[4:1]] : 3'd0;

  always_ff @(posedge clk) begin
    if (rst) begin
      hv <= 1'b0;
    end else begin
      if (fire)        hv <= 1'b1;
      else if (h_done) hv <= 1'b0;
    end
    if (fire) begin
      h_data <= in_data;
      h_beat <= in_beat;
      h_row  <= in_row[0];
      h_mk   <= in_marker;
      h_last <= in_run_last;
      h_dl   <= in_delta;
      h_d    <= d_lk;
      hh     <= 1'b0;
    end else if (hv && !h_done) begin
      hh     <= 1'b1;
    end
  end

  // Emission: a panel word per cycle from the holding register.
  logic          emit, emit_last;
  logic [9:0]    wi;          // panel word index within the row
  logic [BW-1:0] wd;
  assign emit      = hv && !h_dl && !h_mk;
  assign emit_last = h_done && !h_dl && h_last;   // the A run's (or marker's) last word
  assign wi        = cfg.a16 ? {1'b0, h_beat} : {h_beat, hh};
  logic [BW-1:0] w8;          // the half's 8 int8 elements, x · 2^(7 - δ)
  logic [BW-1:0] w16;         // the beat's 8 int16 elements as the W8A16 operand
  always_comb begin
    for (int i = 0; i < EA; i++) begin
      logic signed [15:0] x;
      x = 16'(signed'(h_data[(8*hh + i) * 8 +: 8]));
      w8[i*16 +: 16] = 16'(x <<< (3'd7 - h_d));
    end
    for (int i = 0; i < BW / 16; i++) begin
      logic signed [15:0] v, c;
      v = signed'(h_data[i*16 +: 16]);
      c = (v > 16'sd32639) ? 16'sd32639 : (v < -16'sd32639) ? -16'sd32639 : v;
      w16[i*16 +: 16] = (c[7:0] == 8'h80) ? c + 16'sd1 : c;
    end
    wd = cfg.a16 ? w16 : w8;
  end

  // The panel is only announced once its last write (registered below) has
  // reached the RAM, so the x prefetchers never read a stale word.
  always_ff @(posedge clk) begin
    if (rst) begin
      passed   <= 1'b0;
      awr_cnt  <= '0;
      we       <= 1'b0;
      last_q   <= 1'b0;
      lastpend <= 1'b0;
    end else begin
      we     <= emit;
      last_q <= emit_last;
      if (fire) passed <= !in_run_last;
      if (fire && in_run_last && !in_delta) lastpend <= 1'b1;
      else if (last_q)                      lastpend <= 1'b0;
      if (last_q) awr_cnt <= awr_cnt + HS'(1);
    end
  end

  always_ff @(posedge clk) begin
    if (emit) begin
      wrow  <= h_row;
      wlane <= (cfg.split && wi >= cfg.bsplit) ? wi[0] : wi[{2'b0, cfg.lk} + 4'd1];
      waddr <= A_AW'(((wi >> ({2'b0, cfg.lk} + 4'd2)) << ({2'b0, cfg.lk} + 4'd1)) |
                     (wi & ((10'd2 << cfg.lk) - 10'd1)));
      wdata <= wd;
    end
  end

endmodule
