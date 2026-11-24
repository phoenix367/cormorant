// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// m8_gearbox — turns the raw 128-bit words of one read port into row-aligned
// beats, in byte lanes (MatmulKernel's gearbox with 16 lanes of 8 bits).
//
// Each run descriptor (m8_pkg::gb_run_t) covers `rows` consecutive rows of
// `len` bytes starting at byte lane `s` of its first word; the run occupies
// exactly `nw` words of the input stream.  Every output beat carries up to 16
// bytes of ONE row, byte i of the beat being row byte 16 * out_beat + i
// (lanes past the row end are don't-care).  A marker run
// (rows == 0) consumes no words and yields one beat with `out_marker` set.
//
// Data path: a two-word window {w1, w0} and one 16-way byte rotate by the
// offset of the next output byte.  At most one input word is
// consumed per output beat, so long rows stream at one beat per cycle.  The
// next descriptor is held in a lookahead register and its first words enter
// the window behind the current run's last word, so back-to-back runs do not
// leave bubbles.
// ---------------------------------------------------------------------------
module m8_gearbox
  import m8_pkg::*;
(
  input  logic          clk,
  input  logic          rst,

  input  logic          run_valid,
  output logic          run_ready,
  input  gb_run_t       run,

  input  logic          in_valid,
  output logic          in_ready,
  input  logic [BW-1:0] in_data,

  output logic          out_valid,
  input  logic          out_ready,
  output logic [BW-1:0] out_data,
  output logic          out_marker,
  output logic          out_row_first,
  output logic          out_row_last,
  output logic          out_run_first,
  output logic          out_run_last,
  output logic [8:0]    out_beat,      // beat index within the row
  output logic [4:0]    out_row,       // row index within the run
  output gb_run_t       out_meta
);

  // Current run and lookahead descriptor ---------------------------------------
  logic          active, nxt_v;
  gb_run_t       cur, nxt;
  logic [3:0]    off;         // byte offset in w0 of the next output byte
  logic [13:0]   row_rem;     // bytes left in the current row
  logic [4:0]    rows_left;   // rows left including the current one
  logic [11:0]   words_in;    // words of `cur` taken into the window
  logic [11:0]   words_nx;    // words of `nxt` taken into the window
  logic [8:0]    beat_i;
  logic [4:0]    row_i;
  logic          first_beat;

  logic [BW-1:0] w0, w1;
  logic          v0, v1;

  // Output register stage ------------------------------------------------------
  logic          o_valid;
  logic          adv;
  assign adv = !o_valid || out_ready;

  // Beat production ------------------------------------------------------------
  // The beat's size and its end conditions are kept in registers beside the
  // counters they derive from, so the window's consume / refill decision
  // (whose enables reach 256 window bits) starts from registers:
  //   off_end = off + min(row_rem, 16)   (the beat takes min(row_rem, 16) bytes)
  //   rlast   = row_rem <= 16            (the row's last beat)
  //   rl1     = rows_left == 1
  logic [4:0]  off_end;
  logic        rlast, rl1;
  logic [4:0]  need_len;      // min(cur.len, 16): need at a row start
  logic        rlast_len;     // cur.len <= 16
  logic        data_ok, fire, fire_mk, pop0, row_end, run_end;

  function automatic logic [4:0] f_need(input logic [13:0] n);
    return (n >= 14'd16) ? 5'd16 : n[4:0];
  endfunction

  assign data_ok = v0 && (off_end <= 5'd16 || v1);
  assign fire_mk = active && cur.marker && adv;
  assign fire    = active && !cur.marker && data_ok && adv;
  assign pop0    = fire && (off_end >= 5'd16);
  assign row_end = fire && rlast;
  assign run_end = fire_mk || (row_end && rl1);

  logic [2*BW-1:0] win;
  logic [BW-1:0]   rot;
  assign win = {w1, w0};
  assign rot = win[off * EW +: BW];

  // Window after this cycle's consumption.
  logic          v0_c, v1_c, sh_c;   // sh_c: w0 <= w1
  always_comb begin
    v0_c = v0; v1_c = v1; sh_c = 1'b0;
    if (fire && run_end) begin
      // Drop the finished run's words: w0 always, w1 too when the last beat
      // reached into it; otherwise w1 (if valid) is the next run's first word.
      if (off_end > 5'd16) begin
        v0_c = 1'b0; v1_c = 1'b0;
      end else begin
        v0_c = v1; v1_c = 1'b0; sh_c = 1'b1;
      end
    end else if (pop0) begin
      v0_c = v1; v1_c = 1'b0; sh_c = 1'b1;
    end
  end

  // Which run the next input word belongs to.
  logic cur_wants, nxt_wants, room, take, take_nx;
  assign cur_wants = active && !cur.marker && (words_in != cur.nw);
  assign nxt_wants = nxt_v && !nxt.marker && (words_nx != nxt.nw);
  assign room      = !(v0_c && v1_c);
  assign in_ready  = room && (cur_wants || nxt_wants);
  assign take      = in_ready && in_valid;
  assign take_nx   = take && !cur_wants;

  // Promote the lookahead descriptor.
  logic promote;
  assign promote   = nxt_v && (!active || run_end);
  assign run_ready = !nxt_v;

  // Control state (reset).
  always_ff @(posedge clk) begin
    if (rst) begin
      active  <= 1'b0;
      nxt_v   <= 1'b0;
      v0      <= 1'b0;
      v1      <= 1'b0;
      o_valid <= 1'b0;
    end else begin
      if (run_valid && run_ready) nxt_v <= 1'b1;
      else if (promote)           nxt_v <= 1'b0;
      if (promote)      active <= 1'b1;
      else if (run_end) active <= 1'b0;
      v0 <= v0_c || (take && !v0_c);
      v1 <= v1_c || (take && v0_c);
      if (adv) o_valid <= fire || fire_mk;
    end
  end

  // Descriptors, counters, window and output data: no reset (each is loaded
  // by its own event before it is used), so the job reset only reaches the
  // control bits above.
  always_ff @(posedge clk) begin
    // Lookahead descriptor.
    if (run_valid && run_ready) begin
      nxt      <= run;
      words_nx <= '0;
    end
    if (take_nx && !promote) words_nx <= words_nx + 12'd1;

    // Current run.
    if (promote) begin
      cur        <= nxt;
      off        <= nxt.s;
      row_rem    <= nxt.len;
      rows_left  <= nxt.rows;
      off_end    <= {1'b0, nxt.s} + f_need(nxt.len);
      rlast      <= (nxt.len <= 14'd16);
      rl1        <= (nxt.rows == 5'd1);
      need_len   <= f_need(nxt.len);
      rlast_len  <= (nxt.len <= 14'd16);
      words_in   <= words_nx + (take_nx ? 12'd1 : 12'd0);
      beat_i     <= '0;
      row_i      <= '0;
      first_beat <= 1'b1;
    end else begin
      if (take && !take_nx) words_in <= words_in + 12'd1;
      if (fire || fire_mk) first_beat <= 1'b0;
      if (fire) begin
        off <= off_end[3:0];
        if (rlast) begin
          // the next row: row_rem = cur.len
          row_rem   <= cur.len;
          rows_left <= rows_left - 5'd1;
          off_end   <= {1'b0, off_end[3:0]} + need_len;
          rlast     <= rlast_len;
          rl1       <= (rows_left == 5'd2);
          beat_i    <= '0;
          row_i     <= row_i + 5'd1;
        end else begin
          // row_rem > 16, the beat took 16: row_rem - 16 left, off unchanged
          logic [4:0] nn;
          nn = (row_rem >= 14'd32) ? 5'd16 : {1'b0, row_rem[3:0]};
          row_rem   <= row_rem - 14'd16;
          off_end   <= {1'b0, off_end[3:0]} + nn;
          rlast     <= (row_rem <= 14'd32);
          beat_i    <= beat_i + 9'd1;
        end
      end
    end

    // Window.
    if (sh_c) w0 <= w1;
    if (take) begin
      if (!v0_c) w0 <= in_data;
      else       w1 <= in_data;
    end

    // Output register.
    if (adv && (fire || fire_mk)) begin
      out_data      <= rot;
      out_marker    <= cur.marker;
      out_row_first <= fire && (beat_i == '0);
      out_row_last  <= fire && row_end;
      out_run_first <= first_beat;
      out_run_last  <= run_end;
      out_beat      <= beat_i;
      out_row       <= row_i;
      out_meta      <= cur;
    end
  end

  assign out_valid = o_valid;

endmodule
