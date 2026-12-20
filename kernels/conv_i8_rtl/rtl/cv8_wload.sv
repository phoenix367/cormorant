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
//
// Blocked int8 weights (fmt b6, doc/plans/INT8_PLAN.md §11.11, int8_spec.matmul_wblk):
// a channel's row is in blocks of two words, a δ byte each in the plane at wd
// ([out_ch][wnb]).  A run's words w..w + len - 1 of the row (w = 2 n_pos per lane
// tile) take the bytes w / 2 .. (w + len - 1) / 2 of its δ row: n_pos (a lone
// tile ceil(n_pos / 2)) bytes, in one or two 16-byte words (n_pos <= WB_MAXPOS).
// Each run is a δ burst (one or two beats; two one-beat bursts across 4 KiB),
// then its weight burst; the δ beats' low three bits of each byte are held, and
// each weight beat b of the run goes into the FIFO with its block's code 7 - δ
// (byte b / 2 of the run) beside its lanes, -128 read as -127 (wblk_operand).
// Up to WB_OUTS bursts are in flight (a run is two).  Other jobs push code 0.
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
  output logic [TIC*WLW+WCW-1:0] wv_data,  // 16 int8 lanes, their block's code (blocked weights)

  output logic          idle
);
  localparam int FD = 512;                 // vector FIFO depth
  localparam int FW = $clog2(FD) + 1;
  localparam int OW = $clog2(WB_OUTS) + 1;
  localparam int VW = TIC * WLW + WCW;     // a vector FIFO entry: the lanes and the block code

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
  logic [OW-1:0] outs, outs_max;
  // blocked weights: the run's δ burst comes first
  logic        jwb;                        // the job's weights are blocked (stable while it runs)
  logic        s_dph;                      // the run's δ burst is next
  logic        s_dsec;                     // its second word (the 4 KiB split) is next
  logic [WA+3:0] s_dbyte;                  // byte address of run s_r's δ bytes
  logic [4:0]  s_dlen;                     // δ bytes per run: ceil(s_len / 2) <= WB_MAXPOS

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

  // a run's first burst reserves its FIFO entries and enters the run queue: its
  // weight burst, or with blocked weights its δ burst
  logic rq_in_ready, issue, r_first;
  logic [4:0] d_end;                       // the δ run's last byte from the word's start
  logic       d_two, d_split;              // it takes two words; across 4 KiB
  assign r_first = jwb ? (s_dph && !s_dsec) : !s_second;
  assign issue   = s_act && (!arvalid || arready) && (outs != outs_max) &&
                   (!r_first || (rq_in_ready && credit >= FW'(s_len)));
  assign d_end   = {1'b0, s_dbyte[3:0]} + s_dlen - 5'd1;
  assign d_two   = d_end[4];
  assign d_split = d_two && (s_dbyte[11:4] == 8'hFF);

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
        s_dph    <= jwb;
        s_dsec   <= 1'b0;
        s_dbyte  <= {j.wd_w, 4'b0} + (WA+4)'(sq.wd_off);
        // (int8 weights: wpos = n_pos <= WB_MAXPOS inside the contract)
        s_dlen   <= (sq.ch_valid > 6'(TIC)) ? j.wpos[4:0] : 5'((j.wpos[5:0] + 6'd1) >> 1);
      end
      if (issue) begin
        arvalid  <= 1'b1;
        if (jwb && s_dph) begin
          // the δ word(s): both in one burst, or one each across 4 KiB
          araddr <= {{(60-WA){1'b0}}, s_dbyte[WA+3:4] + WA'(s_dsec), 4'b0};
          arlen  <= (d_two && !d_split && !s_dsec) ? 8'd1 : 8'd0;
          s_dsec <= d_split && !s_dsec;
          s_dph  <= d_split && !s_dsec;
        end else begin
          araddr   <= {{(60-WA){1'b0}}, (s_second ? s_waddr + WA'(to4k) : s_waddr), 4'b0};
          arlen    <= b_len - 8'd1;
          s_second <= !b_last;
          if (b_last) begin
            s_waddr <= s_waddr + WA'(s_stride);
            s_dbyte <= s_dbyte + (WA+4)'(j.wnb);
            s_dph   <= jwb;
            if (s_r + 11'd1 == s_nruns) s_act <= 1'b0;
            s_r <= s_r + 11'd1;
          end
        end
      end
      credit <= credit - ((issue && r_first) ? FW'(s_len) : '0) + (fifo_pop ? FW'(1) : '0);
      outs   <= outs + (issue ? OW'(1) : '0) - ((rvalid && rlast) ? OW'(1) : '0);
    end
  end

  // run queue: the arriving beats' runs (their beats: the δ words first, nd of
  // them, then the weight words; the δ bytes' offset in the first δ word)
  typedef struct packed {
    logic [7:0] len;                       // nd + the weight beats
    logic [1:0] nd;
    logic [3:0] doff;
  } run_t;
  run_t run_in, run_out;
  logic run_valid, run_pop;
  assign run_in = jwb ? '{len: s_len + 8'd1 + 8'(d_two), nd: {d_two, !d_two}, doff: s_dbyte[3:0]}
                      : '{len: s_len, nd: 2'd0, doff: 4'd0};
  logic [4:0] run_n;
  cv8_fifo #(.W($bits(run_t)), .D(16), .BRAM(1'b0)) u_run (
    .clk, .rst, .in_valid (issue && r_first), .in_ready (rq_in_ready),
    .in_data (run_in),
    .out_valid (run_valid), .out_ready (run_pop), .out_data (run_out), .count (run_n)
  );

  // ---- data: beats to entries ----------------------------------------------------------
  logic [7:0]    d_b;                      // beat within the run
  logic          d_dbeat;                  // this beat is one of the run's δ words
  assign rready  = 1'b1;
  assign run_pop = rvalid && run_valid && (d_b + 8'd1 == run_out.len);
  assign d_dbeat = (d_b < {6'b0, run_out.nd});

  always_ff @(posedge clk) begin
    if (rst) d_b <= '0;
    else if (rvalid) d_b <= run_pop ? 8'd0 : d_b + 8'd1;
  end

  // blocked weights: the δ words' low three bits a byte (word 0 then 1), the
  // position of the current weight pair's byte in them (from the run's offset,
  // one up every second weight beat), its code 7 - δ
  logic [2*EB*3-1:0] dwin;
  logic [4:0]    d_ix;
  logic          d_odd;
  logic [2:0]    d_dl;
  always_ff @(posedge clk) begin
    if (rvalid && d_dbeat)
      for (int i = 0; i < EB; i++) dwin[(EB * int'(d_b[0]) + i) * 3 +: 3] <= rdata[8 * i +: 3];
    if (rvalid && d_b == 8'd0) begin
      d_ix  <= {1'b0, run_out.doff};
      d_odd <= 1'b0;
    end else if (rvalid && !d_dbeat) begin
      d_odd <= !d_odd;
      if (d_odd) d_ix <= d_ix + 5'd1;
    end
  end
  assign d_dl = dwin[d_ix * 3 +: 3];

  // -128 read as -127 (blocked weights: the packed pair's range)
  logic [TIC*WLW-1:0] rd_wb;
  always_comb
    for (int i = 0; i < TIC; i++)
      rd_wb[WLW * i +: WLW] = rdata[WLW * i +: WLW] | {7'b0, rdata[WLW * i +: WLW] == 8'h80};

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
  logic [VW-1:0] push_data_q;
  always_ff @(posedge clk) begin
    jw16 <= j.w16;
    jwb  <= j.wblk;
    outs_max <= j.wblk ? OW'(WB_OUTS) : OW'(W_OUTS);
    if (rst) begin
      push_q  <= 1'b0;
      lo_pend <= 1'b0;
    end else if (!jw16) begin
      push_q  <= rvalid && !d_dbeat;
      lo_pend <= 1'b0;
    end else begin
      push_q  <= (rvalid && d_b[0]) || lo_pend;
      lo_pend <= rvalid && d_b[0];
    end
    if (jwb)        push_data_q <= {~d_dl, rd_wb};
    else if (!jw16) push_data_q <= {3'b0, rdata};
    else if (rvalid && d_b[0]) push_data_q <= {3'b0, bh, hold_hi};
    else                        push_data_q <= {3'b0, lo_q};
    if (rvalid && !d_b[0]) begin
      hold_hi <= bh;
      hold_lo <= bl;
    end
    if (rvalid && d_b[0]) lo_q <= {bl, hold_lo};
  end

  logic fifo_in_ready;
  logic [FW-1:0] fifo_n;
  cv8_fifo #(.W(VW), .D(FD), .BRAM(1'b1)) u_vf (
    .clk, .rst, .in_valid (push_q), .in_ready (fifo_in_ready), .in_data (push_data_q),
    .out_valid (wv_valid), .out_ready (wv_ready), .out_data (wv_data), .count (fifo_n)
  );
  assign fifo_pop = wv_valid && wv_ready;

  assign idle = !s_act && !s_ld && !arvalid && (outs == '0) && !push_q && !lo_pend && !wv_valid;

  logic unused;
  assign unused = fifo_in_ready ^ ^fifo_n ^ ^run_n ^ ^j ^ ^sq;

endmodule
