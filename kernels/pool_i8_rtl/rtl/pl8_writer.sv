// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// pl8_writer — the output writer (the HLS write_output_tile, gmem1).
//
// Fill: an output row's bundles (OWP adjacent columns of one channel, TC
// channels per group) go into one of two row buffers, E column banks of
// 2 x TC x LBW entries (LUTRAM), each column at its lane in DDR; positions past
// the W-tile and channels past c_valid are dropped.  Drain: the other buffer's
// previous row, as one run per channel — word k of a run holds local columns
// k*E + l - shift, bank l of the buffer's word k — written with byte strobes
// for the run's own lanes only (other lanes zero, strobe off).
// A run is one AXI burst, split where it crosses 4 KiB; at most WR_OUTS
// bursts await their B.  The job is done when every B has arrived.
//
// The int8 mode (doc/plans/INT8_PLAN.md §10.8): the fill is the same (a
// column's byte in its 16-bit entry, at the int16 layout: u = col + e mod 8).
// A DDR word k of a run holds bytes 16k + b - (e mod 16), which are the
// buffer's words 2k - e[3] (b < 8) and 2k + 1 - e[3] (b >= 8): the drain reads
// them in two cycles (d_h) and writes the word after the second.
// ---------------------------------------------------------------------------
module pl8_writer
  import pl8_pkg::*;
(
  input  logic          clk,
  input  logic          rst,
  input  job_t          j,

  input  logic          cq_valid,
  output logic          cq_ready,
  input  chunk_t        cq,

  input  logic          fb_valid,
  output logic          fb_ready,
  input  logic [OWP*EW-1:0] fb,

  output logic          awvalid,
  input  logic          awready,
  output logic [63:0]   awaddr,
  output logic [7:0]    awlen,
  output logic          wvalid,
  input  logic          wready,
  output logic [BW-1:0] wdata,
  output logic [E*2-1:0] wstrb,
  output logic          wlast,
  input  logic          bvalid,
  output logic          bready,

  output logic          idle
);
  // Fill ------------------------------------------------------------------------------------
  typedef struct packed {
    logic        buf_i;                    // row buffer
    logic [3:0]  c_valid;
    logic [6:0]  span;
    logic [31:0] e;                        // element of (channel 0, column 0)
  } row_t;

  logic        f_act;                      // a chunk is being filled
  chunk_t      fck;
  logic [31:0] f_oh, f_e;
  logic [6:0]  f_g, f_gpos;
  logic [2:0]  f_c;
  logic [2:0]  f_s;                        // channel f_c's run shift: (f_e + f_c * out_hw) mod E
  logic        f_buf;
  logic [1:0]  full;                       // row buffer holds a row not yet drained
  logic        drq_in_ready, drq_valid, drq_ready, f_take, f_row_end;
  row_t        drq;
  logic [1:0]  drq_count;

  assign cq_ready  = !f_act;
  assign f_take    = f_act && fb_valid && !full[f_buf] && drq_in_ready;
  assign fb_ready  = f_take;
  assign f_row_end = f_take && (f_c == 3'd7) && (f_g + 7'd1 == fck.n_groups);

  // row-buffer write ports: column col of channel c at its place in the run,
  // u = col + shift: bank (u mod E), entry {buffer, channel, (u / E) mod LBW}.
  // u reaches LBC + E - 2, so word LBW wraps onto word 0 — in banks below the
  // shift, where word 0 holds no column.  The OWP positions are consecutive:
  // a bank below the first one's takes the next word.
  logic          rb_we [E];
  logic [6:0]    rb_wa [E];
  logic [EW-1:0] rb_wd [E];
  always_comb begin
    logic [6:0] u0;
    u0 = f_gpos + 7'(f_s);
    for (int b = 0; b < E; b++) begin
      rb_we[b] = 1'b0;
      rb_wa[b] = {f_buf, f_c, (3'(b) >= u0[2:0]) ? u0[5:3] : u0[5:3] + 3'd1};
      rb_wd[b] = '0;
    end
    for (int p = 0; p < OWP; p++) begin
      logic [6:0] col;
      logic [2:0] bk;
      logic       ok;
      col = f_gpos + 7'(p);
      bk  = u0[2:0] + 3'(p);
      ok  = f_take && (p == 0 || j.gw2) && (col < fck.ow_span) && (4'(f_c) < fck.c_valid);
      if (ok) begin
        rb_we[bk] = 1'b1;
        rb_wd[bk] = fb[p * EW +: EW];
      end
    end
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      f_act <= 1'b0;
      f_buf <= 1'b0;
    end else if (cq_valid && cq_ready) begin
      fck   <= cq;
      f_act <= (cq.n_groups != '0);
      f_oh  <= '0;
      f_e   <= cq.base_out;
      f_s   <= cq.base_out[2:0];
      f_g   <= '0;
      f_gpos <= '0;
      f_c   <= '0;
    end else if (f_take) begin
      // the next channel's shift; after channel 7 it is f_e's again (TC * out_hw
      // is a multiple of E), the next row's f_e + out_w at the row's end
      f_s <= f_s + j.out_hw[2:0] + (f_row_end ? j.out_w[2:0] : 3'd0);
      if (f_c == 3'd7) begin
        f_c <= '0;
        if (f_g + 7'd1 == fck.n_groups) begin           // the row is complete
          f_g    <= '0;
          f_gpos <= '0;
          f_buf  <= !f_buf;
          f_oh   <= f_oh + 32'd1;
          f_e    <= f_e + j.out_w;
          if (f_oh + 32'd1 == j.out_h) f_act <= 1'b0;
        end else begin
          f_g    <= f_g + 7'd1;
          f_gpos <= f_gpos + (j.gw2 ? 7'd2 : 7'd1);
        end
      end else begin
        f_c <= f_c + 3'd1;
      end
    end
  end

  row_t drq_in;
  assign drq_in = '{buf_i: f_buf, c_valid: fck.c_valid, span: fck.ow_span, e: f_e};
  pl8_fifo #(.W($bits(row_t)), .D(2), .BRAM(1'b0)) u_drq (
    .clk, .rst,
    .in_valid (f_row_end), .in_ready (drq_in_ready),
    .in_data  (drq_in),
    .out_valid(drq_valid), .out_ready(drq_ready), .out_data(drq),
    .count    (drq_count)
  );

  // Drain -----------------------------------------------------------------------------------
  // d0: the word's sequencing; d1: bank reads; d2: rotate, mask -> W FIFO.
  localparam int WD = 32;                  // W FIFO depth
  localparam int OW = $clog2(WR_OUTS) + 1;
  logic        d_act;
  row_t        dr;
  logic [3:0]  d_c, d_k, d_nw, d_bend;     // channel, word, run words, burst end word
  logic        d_h;                        // int8: the word's second half is read now
  logic        d_wd;                       // the read completes word d_k (int16: always)
  logic [31:0] d_e;                        // run start element
  logic        d_bstart;                   // word d_k starts a burst
  logic [OW-1:0] outs;                     // bursts queued on AW, B not yet received
  logic [5:0]  wf_count;
  logic        aw_in_ready, d_go, d1_v, d2_v, d_end;
  logic [WA-1:0] d_waddr;
  logic [8:0]  d_to4k;

  // an output run (<= LBC columns) is at most LBW + 1 words
  if (WR_BURST < LBW + 1) begin : g_burst_check
    $error("pl8_writer: WR_BURST must hold a run of LBW + 1 words");
  end

  // the word's address; the burst splits where it crosses 4 KiB
  assign d_waddr = j.y_w[WA-1:0] + (j.i8 ? WA'(d_e[31:4]) : WA'(d_e[31:3])) + WA'(d_k);
  assign d_to4k  = 9'd256 - {1'b0, d_waddr[7:0]};

  // a word's AW (its burst's first) goes with its first read; the word
  // advances with its last read
  logic d_aw;
  assign d_wd = !j.i8 || d_h;
  assign d_aw = d_bstart && !(j.i8 && d_h);
  assign d_go = d_act && (32'(wf_count) + 32'(d1_v) + 32'(d2_v) < WD) &&
                (!d_aw || (aw_in_ready && (outs != OW'(WR_OUTS))));
  assign d_end   = d_go && d_wd && (d_k + 4'd1 == d_nw) && (4'(d_c) + 4'd1 == dr.c_valid);
  assign drq_ready = !d_act;

  // burst queued at its first word: length = up to the run end or the 4 KiB line
  logic [3:0] b_len;
  assign b_len = (9'(4'(d_nw - d_k)) > d_to4k) ? d_to4k[3:0] : 4'(d_nw - d_k);

  // a run's words: int16 (e mod 8 + span + 7) / 8, int8 (e mod 16 + span + 15) / 16
  function automatic logic [3:0] run_words(input logic [31:0] e, input logic [6:0] span);
    logic [9:0] ns;
    if (j.i8) begin
      ns = 10'(e[3:0]) + 10'(span) + 10'd15;
      return ns[7:4];
    end
    ns = 10'(e[2:0]) + 10'(span) + 10'd7;
    return ns[6:3];
  endfunction

  always_ff @(posedge clk) begin
    if (rst) begin
      d_act <= 1'b0;
      full  <= '0;
    end else begin
      if (f_row_end) full[f_buf] <= 1'b1;
      if (drq_valid && drq_ready) begin
        dr       <= drq;
        d_act    <= 1'b1;
        d_c      <= '0;
        d_k      <= '0;
        d_h      <= 1'b0;
        d_e      <= drq.e;
        d_bstart <= 1'b1;
        d_nw     <= run_words(drq.e, drq.span);
      end else if (d_go && !d_wd) begin
        d_h <= 1'b1;                                   // int8: the word's second half next
      end else if (d_go) begin
        d_h <= 1'b0;
        if (d_bstart) d_bend <= d_k + b_len - 4'd1;
        d_bstart <= (d_bstart ? (b_len == 4'd1) : (d_k == d_bend)) && (d_k + 4'd1 != d_nw);
        if (d_k + 4'd1 == d_nw) begin
          d_k      <= '0;
          d_bstart <= 1'b1;
          d_c      <= d_c + 3'd1;
          d_e      <= d_e + j.out_hw;
          d_nw     <= run_words(d_e + j.out_hw, dr.span);
          if (d_end) d_act <= 1'b0;
        end else begin
          d_k <= d_k + 4'd1;
        end
      end
      if (d2_v && d2_end) full[d2_buf] <= 1'b0;
    end
  end

  // d1: read the banks for word d_k (bank l holds lane l of the run's word;
  // word LBW, the ninth of a run, is word 0); int8: words 2 d_k + d_h - e[3]
  logic [6:0]    rb_ra;
  logic [EW-1:0] rb_rd [E];
  logic [2:0]    rb_w;
  assign rb_w  = j.i8 ? 3'({d_k[1:0], d_h} - 3'(d_e[3])) : d_k[2:0];
  assign rb_ra = {dr.buf_i, d_c[2:0], rb_w};

  // The row-buffer write is registered (bank enables, addresses and data),
  // so the bundle FIFO's handshake ends in registers; a bundle is in its
  // bank one cycle after f_take.  The drain cannot read it earlier: a row's
  // drain starts at least two cycles after its last bundle's f_take (f_row_end
  // -> drq FIFO -> d_act -> first read).
  logic          rq_we [E];
  logic [6:0]    rq_wa [E];
  logic [EW-1:0] rq_wd [E];
  always_ff @(posedge clk)
    for (int b = 0; b < E; b++) begin
      rq_we[b] <= rb_we[b];
      rq_wa[b] <= rb_wa[b];
      rq_wd[b] <= rb_wd[b];
    end

  for (genvar b = 0; b < E; b++) begin : g_rb
    pl8_lutram #(.W(EW), .D(2 * TC * LBW)) u_rb (
      .clk, .we (rq_we[b]), .waddr (rq_wa[b]), .wdata (rq_wd[b]),
      .raddr (rb_ra), .rdata (rb_rd[b])
    );
  end

  logic [EW-1:0] d1_rv [E];
  logic [3:0]    d1_k;
  logic [3:0]    d1_sh;
  logic [6:0]    d1_span;
  logic          d1_last, d1_end, d1_buf;
  logic [63:0]   d1_lo;                    // int8: the word's first half, its bytes
  logic [BW-1:0] d2_data;
  logic [2*E-1:0] d2_strb;
  logic          d2_last, d2_end, d2_buf;

  always_ff @(posedge clk) begin
    if (rst) begin
      d1_v <= 1'b0;
      d2_v <= 1'b0;
    end else begin
      d1_v <= d_go && d_wd;
      d2_v <= d1_v;
    end
    if (d_go) begin
      d1_rv   <= rb_rd;
      d1_k    <= d_k;
      d1_sh   <= j.i8 ? d_e[3:0] : {1'b0, d_e[2:0]};
      d1_span <= dr.span;
      d1_last <= d_bstart ? (b_len == 4'd1) || (d_k + 4'd1 == d_nw) : (d_k == d_bend) || (d_k + 4'd1 == d_nw);
      d1_end  <= d_end;
      d1_buf  <= dr.buf_i;
      // int8: the first half's bytes, kept for the word's second read
      if (j.i8 && !d_h)
        for (int l = 0; l < E; l++) d1_lo[8 * l +: 8] <= rb_rd[l][7:0];
    end
    if (d1_v) begin
      if (!j.i8) begin
        for (int l = 0; l < E; l++) begin
          logic [7:0] col;
          logic       ok;
          col = {d1_k, 3'(l)} - 8'(d1_sh);
          ok  = !col[7] && (col < {1'b0, d1_span});
          d2_data[l * EW +: EW] <= ok ? d1_rv[l] : '0;
          d2_strb[l * 2 +: 2]   <= ok ? 2'b11 : 2'b00;
        end
      end else begin
        for (int b = 0; b < 2 * E; b++) begin
          logic [8:0] col;
          logic       ok;
          logic [7:0] v;
          col = {d1_k, 4'(b)} - 9'(d1_sh);
          ok  = !col[8] && (col < {2'b0, d1_span});
          v   = (b < E) ? d1_lo[8 * b +: 8] : d1_rv[b - E][7:0];
          d2_data[8 * b +: 8] <= ok ? v : '0;
          d2_strb[b]          <= ok;
        end
      end
      d2_last <= d1_last;
      d2_end  <= d1_end;
      d2_buf  <= d1_buf;
    end
  end

  // The AXI side is registered both ways: W and AW leave through register
  // slices behind their LUTRAM FIFOs (WREADY / AWREADY only enable the
  // slices), and BVALID is registered before it is counted.
  logic                    wf_in_ready, wq_v, wq_r, aq_v, aq_r, bv_q;
  logic [BW + 2 * E:0]     wq_d;
  pl8_fifo #(.W(BW + 2 * E + 1), .D(WD), .BRAM(1'b0)) u_wf (
    .clk, .rst,
    .in_valid (d2_v),   .in_ready (wf_in_ready), .in_data ({d2_last, d2_strb, d2_data}),
    .out_valid(wq_v),   .out_ready(wq_r),        .out_data(wq_d),
    .count    (wf_count)
  );
  pl8_rs #(.W(BW + 2 * E + 1)) u_ws (
    .clk, .rst,
    .in_valid  (wq_v),   .in_ready  (wq_r),   .in_data (wq_d),
    .out_valid (wvalid), .out_ready (wready), .out_data ({wlast, wstrb, wdata})
  );

  logic [3:0] aw_count;
  logic [67:0] aw_q;
  pl8_fifo #(.W(68), .D(8), .BRAM(1'b0)) u_aw (
    .clk, .rst,
    .in_valid (d_go && d_aw), .in_ready (aw_in_ready),
    .in_data  ({60'(d_waddr), 4'b0, 4'(b_len - 4'd1)}),
    .out_valid(aq_v), .out_ready(aq_r), .out_data(aw_q),
    .count    (aw_count)
  );
  logic [3:0] awlen4;
  pl8_rs #(.W(68)) u_as (
    .clk, .rst,
    .in_valid  (aq_v),    .in_ready  (aq_r),    .in_data (aw_q),
    .out_valid (awvalid), .out_ready (awready), .out_data ({awaddr, awlen4})
  );
  assign awlen  = {4'b0, awlen4};

  assign bready = 1'b1;
  always_ff @(posedge clk) begin
    if (rst) begin
      outs <= '0;
      bv_q <= 1'b0;
    end else begin
      outs <= outs + ((d_go && d_aw) ? OW'(1) : '0) - (bv_q ? OW'(1) : '0);
      bv_q <= bvalid;
    end
  end

  assign idle = !f_act && !fb_valid && !drq_valid && !d_act && !d1_v && !d2_v &&
                !wq_v && !wvalid && wq_r && !aq_v && !awvalid && aq_r && (outs == '0) &&
                (full == '0);

  logic unused;
  assign unused = wf_in_ready ^ ^aw_count ^ ^drq_count ^ ^j;

endmodule
