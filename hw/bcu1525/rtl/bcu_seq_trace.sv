// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
// ---------------------------------------------------------------------------
// bcu_seq_trace — the command sequencer's trace ring
// (doc/plans/BCU1525_SEQ_PLAN.md §3.2).
//
// Records (64-bit, one per event) are gathered in two line buffers of eight
// and written to the ring in card memory one 64-byte line at a time: a burst
// of four 16-byte beats at base + (line mod lines) * 64, where the ring holds
// words records (a power of two, at least 8).  flush closes the open line:
// its unused slots are written as 0 (padding records).  head counts the
// records whose line has its write response (padding included); the ring
// holds the last `words` of them.  An event that finds both buffers full is
// dropped and counted in lost: the trace never stalls the sequencer.
//
// base = 0 turns the trace off.  clear (a new program) restarts the count;
// the ring and the configuration are taken at clear.
//
// Timing (doc/plans/CONV8_WIDE_PLAN.md §6 E4): W's data leaves from a
// register, loaded with each beat's slots the cycle before (a line's buffer
// is full, so fixed, while it is written); the records are written without
// the reset / clear (a record is read only after a take of its slot since the
// clear).
// ---------------------------------------------------------------------------
module bcu_seq_trace (
  input  logic         clk,
  input  logic         rst,
  input  logic         clear,
  input  logic [63:0]  base,
  input  logic [31:0]  words,
  input  logic         ev_valid,
  input  logic [63:0]  ev_data,
  input  logic         flush,
  output logic         idle,
  output logic [31:0]  head,
  output logic [31:0]  lost,
  output logic         err,
  output logic         m_awvalid, input logic m_awready, output logic [63:0] m_awaddr,
  output logic         m_wvalid,  input logic m_wready,  output logic [127:0] m_wdata, output logic m_wlast,
  input  logic         m_bvalid,  output logic m_bready, input logic [1:0] m_bresp
);
  logic         en;
  logic [57:0]  lbase;          // ring base in lines
  logic [28:0]  lmask;          // lines - 1
  logic [63:0]  buf_q [2][8];
  logic [3:0]   cnt [2];        // records in a full buffer
  logic [1:0]   full;
  logic         cur, wb;        // buffer being filled / next to write
  logic [3:0]   fill;
  logic [28:0]  line;
  logic         wr_act, aw_pend;
  logic [1:0]   beat;
  logic [2:0]   b_outs;

  assign m_bready = 1'b1;
  assign m_wlast  = (beat == 2'd3);
  assign idle     = (fill == 4'd0) && (full == 2'b00) && !wr_act && (b_outs == 3'd0);

  // beat b's data of buffer wb
  function automatic logic [127:0] beat_data(input logic [1:0] b);
    logic [127:0] d;
    for (int h = 0; h < 2; h++) begin
      logic [3:0] slot;
      slot = {1'b0, b, 1'(h)};
      d[64*h +: 64] = (slot < cnt[wb]) ? buf_q[wb][slot[2:0]] : 64'd0;
    end
    return d;
  endfunction

  logic take, close, issue;
  // a line's write begins: the buffer wb is full
  assign issue = !wr_act && full[wb] && b_outs != 3'd4;
  always_ff @(posedge clk)
    if (issue)                      m_wdata <= beat_data(2'd0);
    else if (m_wvalid && m_wready)  m_wdata <= beat_data(beat + 2'd1);
  always_ff @(posedge clk)
    if (take) buf_q[cur][fill[2:0]] <= ev_data;

  assign take  = en && ev_valid && !full[cur];
  // flush closes a partly filled line (an event in the same cycle goes in first).
  assign close = en && !full[cur] && ((take && fill == 4'd7) || (flush && (fill != 4'd0 || take)));

  always_ff @(posedge clk) begin
    if (rst || clear) begin
      en     <= !rst && (base != 64'd0) && (words >= 32'd8);
      lbase  <= base[63:6];
      lmask  <= words[31:3] - 29'd1;
      full   <= 2'b00;
      cur    <= 1'b0;
      wb     <= 1'b0;
      fill   <= '0;
      line   <= '0;
      head   <= '0;
      lost   <= '0;
      err    <= 1'b0;
      if (rst) begin
        wr_act    <= 1'b0;
        aw_pend   <= 1'b0;
        m_awvalid <= 1'b0;
        m_wvalid  <= 1'b0;
        beat      <= '0;
        b_outs    <= '0;
      end
    end else begin
      // Gather
      if (en && ev_valid && full[cur]) lost <= lost + 32'd1;
      if (close) begin
        full[cur] <= 1'b1;
        cnt[cur]  <= fill + (take ? 4'd1 : 4'd0);
        cur       <= !cur;
        fill      <= '0;
      end else if (take) begin
        fill <= fill + 4'd1;
      end

      // Write one line: AW and four W beats, then the next once both are done.
      if (issue) begin
        wr_act    <= 1'b1;
        aw_pend   <= 1'b1;
        m_awvalid <= 1'b1;
        m_awaddr  <= {lbase + {29'd0, line & lmask}, 6'b0};
        m_wvalid  <= 1'b1;
        beat      <= '0;
        line      <= line + 29'd1;
      end
      if (m_awvalid && m_awready) begin
        m_awvalid <= 1'b0;
        aw_pend   <= 1'b0;
      end
      if (m_wvalid && m_wready) begin
        if (m_wlast) m_wvalid <= 1'b0;
        beat <= beat + 2'd1;
      end
      if (wr_act && !m_wvalid && !aw_pend) begin
        wr_act   <= 1'b0;
        full[wb] <= 1'b0;
        wb       <= !wb;
      end
      // A line's response is expected from its issue on (it can come in the
      // cycle its last W beat is seen done).
      b_outs <= b_outs + (issue ? 3'd1 : 3'd0)
                       - ((m_bvalid && b_outs != 3'd0) ? 3'd1 : 3'd0);
      if (m_bvalid && b_outs != 3'd0) begin
        head <= head + 32'd8;
        if (m_bresp != 2'b00) err <= 1'b1;
      end
    end
  end
endmodule
