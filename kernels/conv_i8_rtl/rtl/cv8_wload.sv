// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_wload — the weight reader (gmem1, the HLS stream_load_weights).
//
// Per sweep, one run per output channel of the slab (the m-group's channels,
// in order): standard, the channel's n_pos kernel positions of the lane tile's
// tiles (one 16-lane int8 beat per position; the two tiles of a lane tile are
// adjacent in the layout, so a run is 2 n_pos beats); depthwise, the channel's
// dw_words beats of 16 positions.  Each run is one burst (two where
// it crosses 4 KiB); at most W_OUTS bursts await their data and a run is only
// requested when the vector FIFO has room for all of it, so RREADY stays
// high.  Out come TIC-lane int8 vectors (standard) or 16-position beats
// (depthwise): every beat is one entry.
//
// int16 weights (fmt b5, doc/plans/INT8_PLAN.md §11.5): a position is two
// beats, lanes 0-7 and 8-15 (2-byte little-endian elements), and the run the
// channel's 2 * n_pos.  Each weight is read as int8_spec.w16_operand does
// (saturated to [-32 639, 32 639], a low byte 0x80 read one higher) and split
// into its planes (w16_planes: hi = w[15:8] + w[7], lo = w[7:0], both in
// [-127, 127]); the position's two beats become its two entries, the high
// plane, then the low one — still one entry per beat.
// ---------------------------------------------------------------------------
module cv8_wload
  import cv8_pkg::*;
(
  input  logic          clk,
  input  logic          rst,
  input  job_t          j,

  input  logic          wq_valid,
  output logic          wq_ready,
  input  sweep_t        wq,

  output logic          arvalid,
  input  logic          arready,
  output logic [63:0]   araddr,
  output logic [7:0]    arlen,
  input  logic          rvalid,
  output logic          rready,
  input  logic [BW-1:0] rdata,
  input  logic          rlast,

  output logic          wv_valid,
  input  logic          wv_ready,
  output logic [TIC*WLW-1:0] wv_data,

  output logic          idle
);
  localparam int FD = 512;                 // vector FIFO depth
  localparam int FW = $clog2(FD) + 1;
  localparam int OW = $clog2(W_OUTS) + 1;

  // a standard run (one beat per kernel position, two with int16 weights, for
  // each of a lane tile's two tiles) is one burst unless it crosses 4 KiB
  if (W_BURST < 2 * MAXK * MAXK || W_BURST < 2 * MAXWIN) begin : g_burst_check
    $error("cv8_wload: W_BURST must hold a run of 2 * MAXK * MAXK (4 * W16_MAXPOS) words");
  end

  // ---- runs -------------------------------------------------------------------------
  logic        s_act;
  logic [10:0] s_nruns, s_r;               // runs of the sweep (<= MPG * TM), run index
  logic [WA-1:0] s_waddr;                    // word address of run s_r
  logic [12:0] s_stride;                   // words between consecutive channels
  logic [7:0]  s_len;                      // beats per run (<= 2 * MAXWIN) = FIFO entries
  logic        s_second;                   // the run's second burst (4 KiB split) is next
  logic [FW-1:0] credit;                   // FIFO entries not reserved
  logic [OW-1:0] outs;

  // the sweep's descriptor through a register first (sq): the FIFO's read
  // reaches only it, the address arithmetic starts from it a cycle later
  logic   s_ld;                            // sq holds the next sweep
  sweep_t sq;
  assign wq_ready = !s_act && !s_ld;

  logic [CHB-1:0] nrem;                    // out_ch <= MAXOC inside the contract
  assign nrem = CHB'(j.out_ch) - CHB'({sq.mt_base, 4'b0});

  logic [8:0] to4k;
  logic [7:0] b_len;
  logic       b_last;
  always_comb begin
    to4k = 9'd256 - {1'b0, s_waddr[7:0]};
    if (!s_second) begin
      b_len  = (9'(s_len) > to4k) ? to4k[7:0] : s_len;
      b_last = (9'(s_len) <= to4k);
    end else begin
      b_len  = s_len - to4k[7:0];
      b_last = 1'b1;
    end
  end

  logic rq_in_ready, issue;
  assign issue = s_act && (!arvalid || arready) && (outs != OW'(W_OUTS)) &&
                 (s_second || (rq_in_ready && credit >= FW'(s_len)));

  logic fifo_pop;
  always_ff @(posedge clk) begin
    if (rst) begin
      s_act    <= 1'b0;
      s_ld     <= 1'b0;
      arvalid  <= 1'b0;
      outs     <= '0;
      credit   <= FW'(FD);
      s_second <= 1'b0;
    end else begin
      if (arvalid && arready) arvalid <= 1'b0;
      if (!s_act && !s_ld && wq_valid) begin
        s_ld <= 1'b1;
        sq   <= wq;
      end
      if (s_ld) begin
        s_ld     <= 1'b0;
        s_act    <= 1'b1;
        s_r      <= '0;
        s_nruns  <= (nrem >= CHB'({sq.g_n, 4'b0})) ? {4'b0, sq.g_n, 4'b0} : 11'(nrem);
        s_waddr  <= j.w_w + WA'(sq.w_off);
        s_stride <= j.dwm ? {9'b0, j.dw_words} : j.per_m_words;
        s_len    <= j.dwm ? {4'b0, j.dw_words} : (sq.ch_valid > 6'(TIC)) ? {j.wpos, 1'b0} : {1'b0, j.wpos};
      end
      if (issue) begin
        arvalid  <= 1'b1;
        araddr   <= {{(60-WA){1'b0}}, (s_second ? s_waddr + WA'(to4k) : s_waddr), 4'b0};
        arlen    <= b_len - 8'd1;
        s_second <= !b_last;
        if (b_last) begin
          s_waddr <= s_waddr + WA'(s_stride);
          if (s_r + 11'd1 == s_nruns) s_act <= 1'b0;
          s_r <= s_r + 11'd1;
        end
      end
      credit <= credit - ((issue && !s_second) ? FW'(s_len) : '0) + (fifo_pop ? FW'(1) : '0);
      outs   <= outs + (issue ? OW'(1) : '0) - ((rvalid && rlast) ? OW'(1) : '0);
    end
  end

  // run queue: the arriving beats' runs (their lengths)
  typedef struct packed {
    logic [7:0] len;
  } run_t;
  run_t run_in, run_out;
  logic run_valid, run_pop;
  assign run_in = '{len: s_len};
  logic [4:0] run_n;
  cv8_fifo #(.W($bits(run_t)), .D(16), .BRAM(1'b0)) u_run (
    .clk, .rst, .in_valid (issue && !s_second), .in_ready (rq_in_ready),
    .in_data (run_in),
    .out_valid (run_valid), .out_ready (run_pop), .out_data (run_out), .count (run_n)
  );

  // ---- data: beats to entries ----------------------------------------------------------
  logic [7:0]    d_b;                      // beat within the run
  assign rready  = 1'b1;
  assign run_pop = rvalid && run_valid && (d_b + 8'd1 == run_out.len);

  always_ff @(posedge clk) begin
    if (rst) d_b <= '0;
    else if (rvalid) d_b <= run_pop ? 8'd0 : d_b + 8'd1;
  end

  // the beat through a register into the FIFO: the credits reserved its room
  // when the run was requested.  int16 weights: a position's first beat (d_b
  // even: lanes 0-7) is held as its planes; at its second the high plane's
  // entry is pushed, the low plane's the cycle after (the next first beat
  // pushes nothing, so the FIFO still takes at most one entry a cycle).
  localparam int HL = TIC / 2;             // int16 lanes per beat
  function automatic logic [15:0] w16_split(input logic [15:0] w);   // {hi, lo}
    logic [7:0] h, l;
    h = w[15:8];
    l = w[7:0];
    if (h == 8'h7F && l[7])          return {8'h7F, 8'h7F};   // >= 32 640: 32 639
    else if (h == 8'h80 && l <= 8'h80) return {8'h81, 8'h81}; // <= -32 640: -32 639
    else return {h + {7'b0, l[7]}, (l == 8'h80) ? 8'h81 : l};  // a low byte 0x80 read one higher
  endfunction

  logic          jw16;                     // the job's weights are int16 (stable while it runs)
  logic [HL*WLW-1:0] hold_hi, hold_lo;     // a position's first beat: its planes
  logic [HL*WLW-1:0] bh, bl;               // this beat's planes
  logic          lo_pend;                  // the low plane's entry is next
  logic [TIC*WLW-1:0] lo_q;
  always_comb begin
    for (int i = 0; i < HL; i++) begin
      logic [15:0] hl;
      hl = w16_split(rdata[16 * i +: 16]);
      bh[WLW * i +: WLW] = hl[15:8];
      bl[WLW * i +: WLW] = hl[7:0];
    end
  end

  logic          push_q;
  logic [TIC*WLW-1:0] push_data_q;
  always_ff @(posedge clk) begin
    jw16 <= j.w16;
    if (rst) begin
      push_q  <= 1'b0;
      lo_pend <= 1'b0;
    end else if (!jw16) begin
      push_q  <= rvalid;
      lo_pend <= 1'b0;
    end else begin
      push_q  <= (rvalid && d_b[0]) || lo_pend;
      lo_pend <= rvalid && d_b[0];
    end
    if (!jw16) push_data_q <= rdata;
    else if (rvalid && d_b[0]) push_data_q <= {bh, hold_hi};
    else                        push_data_q <= lo_q;
    if (rvalid && !d_b[0]) begin
      hold_hi <= bh;
      hold_lo <= bl;
    end
    if (rvalid && d_b[0]) lo_q <= {bl, hold_lo};
  end

  logic fifo_in_ready;
  logic [FW-1:0] fifo_n;
  cv8_fifo #(.W(TIC * WLW), .D(FD), .BRAM(1'b1)) u_vf (
    .clk, .rst, .in_valid (push_q), .in_ready (fifo_in_ready), .in_data (push_data_q),
    .out_valid (wv_valid), .out_ready (wv_ready), .out_data (wv_data), .count (fifo_n)
  );
  assign fifo_pop = wv_valid && wv_ready;

  assign idle = !s_act && !s_ld && !arvalid && (outs == '0) && !push_q && !lo_pend && !wv_valid;

  logic unused;
  assign unused = fifo_in_ready ^ ^fifo_n ^ ^run_n ^ ^j ^ ^sq;

endmodule
