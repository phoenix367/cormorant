// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
// ---------------------------------------------------------------------------
// bcu_seq_fetch — the command sequencer's program fetch
// (doc/plans/BCU1525_SEQ_PLAN.md §3.2).
//
// Reads the program (words 32-bit words at a 16-byte aligned card address)
// in INCR bursts of 16-byte beats, at most 16 beats and never across a
// 256-byte boundary (so never across 4 KiB), into a FIFO of 2^LOG2 beats
// (block RAM), and hands it out one word a cycle.  A burst is issued only
// when the FIFO has room for all its beats, so R is always ready.
//
// start begins a program (and drops the previous one), flush drops it: beats
// still in flight are counted and discarded.  w_end: every word has been
// handed out.  err: a read of the program came back with an error response.
// ---------------------------------------------------------------------------
module bcu_seq_fetch #(
  parameter int LOG2 = 9
) (
  input  logic         clk,
  input  logic         rst,
  input  logic         start,
  input  logic         flush,
  input  logic [63:0]  addr,
  input  logic [31:0]  words,
  output logic         w_valid,
  output logic [31:0]  w_data,
  output logic [31:0]  w_idx,
  output logic         w_end,
  input  logic         w_ready,
  output logic         err,
  output logic         m_arvalid, input logic m_arready, output logic [63:0] m_araddr, output logic [7:0] m_arlen,
  input  logic         m_rvalid,  output logic m_rready, input logic [127:0] m_rdata, input logic [1:0] m_rresp
);
  localparam int DEPTH = 1 << LOG2;
  localparam int CW    = LOG2 + 2;          // beat counters: up to DEPTH + 16

  logic         active;
  logic [59:0]  base;                       // program address in beats
  logic [31:0]  nwords;
  logic [30:0]  nbeats, next_beat;
  logic [CW-1:0] outs, disc;                // beats requested and not received / of those, to discard
  logic [LOG2:0] wp, rp;
  logic [127:0] mem [DEPTH];
  logic [127:0] q;
  logic         q_valid;
  logic [1:0]   wsel;

  // Burst issue: up to the next 256-byte boundary, at most what is left.
  logic [59:0]  ar_beat;
  logic [4:0]   room, len;
  logic [30:0]  left;
  logic [LOG2:0] used;
  logic         ar_issue, r_hs, drop;
  assign ar_beat  = base + 60'(next_beat);
  assign room     = 5'd16 - {1'b0, ar_beat[3:0]};
  assign left     = nbeats - next_beat;
  assign len      = (left < 31'(room)) ? left[4:0] : room;
  assign used     = wp - rp;
  assign ar_issue = active && !start && !flush && !m_arvalid && (next_beat != nbeats)
                    && (CW'(used) + outs - disc + CW'(len) <= CW'(DEPTH));
  assign r_hs     = m_rvalid && m_rready;
  assign drop     = (disc != '0);
  assign m_rready = 1'b1;

  always_ff @(posedge clk) begin
    if (rst) begin
      active    <= 1'b0;
      base      <= '0;
      nwords    <= '0;
      nbeats    <= '0;
      next_beat <= '0;
      outs      <= '0;
      disc      <= '0;
      m_arvalid <= 1'b0;
      err       <= 1'b0;
    end else begin
      if (m_arvalid && m_arready) m_arvalid <= 1'b0;
      if (ar_issue) begin
        m_arvalid <= 1'b1;
        m_araddr  <= {ar_beat, 4'b0};
        m_arlen   <= {3'b0, len - 5'd1};
        next_beat <= next_beat + 31'(len);
      end
      outs <= outs + (ar_issue ? CW'(len) : '0) - (r_hs ? CW'(1) : '0);
      disc <= disc - ((r_hs && drop) ? CW'(1) : '0);
      if (r_hs && !drop && m_rresp != 2'b00) err <= 1'b1;
      if (start || flush) begin
        // Everything requested is dropped (ar_issue is 0 in this cycle).
        disc   <= outs - (r_hs ? CW'(1) : '0);
        active <= start;
        if (start) begin
          base      <= addr[63:4];
          nwords    <= words;
          nbeats    <= 31'((33'(words) + 33'd3) >> 2);
          next_beat <= '0;
          err       <= 1'b0;
        end else begin
          nwords    <= '0;
          nbeats    <= '0;
          next_beat <= '0;
        end
      end
    end
  end

  // FIFO: block RAM with a registered read into q.
  logic pop, load;
  assign w_end   = (w_idx >= nwords);
  assign w_valid = q_valid && !w_end;
  assign w_data  = q[32 * wsel +: 32];
  assign pop     = w_valid && w_ready && (wsel == 2'd3 || w_idx + 32'd1 == nwords);
  assign load    = (wp != rp) && (!q_valid || pop);

  always_ff @(posedge clk) begin
    if (r_hs && !drop) mem[wp[LOG2-1:0]] <= m_rdata;
    if (load) q <= mem[rp[LOG2-1:0]];
  end

  always_ff @(posedge clk) begin
    if (rst || start || flush) begin
      wp      <= '0;
      rp      <= '0;
      q_valid <= 1'b0;
      wsel    <= '0;
      w_idx   <= '0;
    end else begin
      if (r_hs && !drop) wp <= wp + 1'b1;
      if (load)          rp <= rp + 1'b1;
      if (load)          q_valid <= 1'b1;
      else if (pop)      q_valid <= 1'b0;
      if (w_valid && w_ready) begin
        wsel  <= pop ? 2'd0 : wsel + 2'd1;
        w_idx <= w_idx + 32'd1;
      end
    end
  end
endmodule
