// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_ywriter — the output writer (gmem3, the HLS write_output_tile).
//
// Each run (channel, segment) of len bytes (int8 or int16 pixels) starts at
// byte e of y (of the δ plane: run_dl), at byte address a = 16 y_w + e: its
// words (XB bytes each, from the drain, already rotated onto the run's
// alignment — byte q of a word in lane (q + a) mod XB) become DDR words of XB
// bytes — byte lane l of output word k is lane l of input word k, or of word
// k - 1 for l < a mod XB — and are written as one burst (two where the run
// crosses 4 KiB) with byte strobes on the run's own lanes only, so a
// neighbouring channel's lanes in the first and last words stay intact.  At
// most Y_OUTS bursts await their B.
// ---------------------------------------------------------------------------
module cv8_ywriter
  import cv8_pkg::*;
#(
  parameter int XB = 16                    // bytes a word (gmem3's beat): 16, 32 or 64
)
(
  input  logic          clk,
  input  logic          rst,
  input  job_t          j,

  input  logic          run_valid,
  output logic          run_ready,
  input  logic [31:0]   run_e,             // byte offset in y
  input  logic [9:0]    run_len,           // bytes
  input  logic          run_dl,            // a δ run: at the dy plane (blocked y)
  input  logic          yw_valid,
  output logic          yw_ready,
  input  logic [8*XB-1:0] yw_data,

  output logic          awvalid,
  input  logic          awready,
  output logic [63:0]   awaddr,
  output logic [7:0]    awlen,
  output logic          wvalid,
  input  logic          wready,
  output logic [8*XB-1:0] wdata,
  output logic [XB-1:0] wstrb,
  output logic          wlast,
  input  logic          bvalid,
  output logic          bready,

  output logic          idle
);
  localparam int WD  = 32;                 // W FIFO depth
  localparam int LB  = $clog2(XB);         // byte-lane bits
  localparam int B4K = 12 - LB;            // word-address bits inside 4 KiB

  // a run (<= DSEG int16 pixels at any alignment) is one burst unless it crosses 4 KiB
  if (Y_BURST < DSEG * 2 / XB + 1) begin : g_burst_check
    $error("cv8_ywriter: Y_BURST must hold a run of DSEG * 2 / XB + 1 words");
  end
  if (XB != 16 && XB != 32 && XB != 64) begin : g_xb_check
    $error("cv8_ywriter: XB = %0d: 16, 32 or 64", XB);
  end
  localparam int OW = $clog2(Y_OUTS) + 1;

  logic        r_act;
  logic [LB-1:0] r_sh;                     // byte lanes before the run in its first word
  logic [9:0]  r_len;
  logic [5:0]  r_nin, r_nout, r_k;         // input words, output words, next output word
  logic [WA-1:0] r_waddr;                  // XB-byte word address of output word r_k
  logic [5:0]  r_brem;                     // words left in the current burst
  logic [8*XB-1:0] r_prev;

  logic [5:0]  wf_n;
  logic [3:0]  aw_n;
  logic [OW-1:0] outs;
  logic        wf_in_ready, aw_in_ready;

  // the burst starting at word r_k: up to the 4 KiB boundary (runs are <= 33 words)
  logic [8:0]  to4k;
  logic [5:0]  b_len;
  assign to4k  = 9'(1 << B4K) - 9'(r_waddr[B4K-1:0]);
  assign b_len = ((9'(r_nout) - 9'(r_k)) > to4k) ? 6'(to4k) : (r_nout - r_k);

  logic go, need_in, bstart;
  assign need_in = (r_k < r_nin);
  assign bstart  = (r_brem == 6'd0);
  // the word goes through a register (p_v / p_d) into the W FIFO: room for it too
  logic p_v;
  assign go = r_act && (!need_in || yw_valid) && (32'(wf_n) + 32'(p_v) < WD - 1) &&
              (!bstart || ((outs != OW'(Y_OUTS)) && aw_in_ready));
  assign yw_ready  = go && need_in;
  assign run_ready = !r_act;

  // past the run's last input word (need_in low) and before its first, the
  // lanes taken from yw_data / r_prev lie outside the run: masked
  logic [8*XB-1:0] out_w;
  logic [XB-1:0]   strb;
  always_comb begin
    for (int l = 0; l < XB; l++) begin
      logic [12:0] pos;
      logic        ok;
      pos = 13'(32'(r_k) * XB + l);
      ok  = (pos >= 13'(r_sh)) && (pos < 13'(r_sh) + 13'(r_len));
      strb[l] = ok;
      if (!ok)                out_w[l * 8 +: 8] = '0;
      else if (LB'(l) < r_sh) out_w[l * 8 +: 8] = r_prev[l * 8 +: 8];
      else                    out_w[l * 8 +: 8] = yw_data[l * 8 +: 8];
    end
  end

  // the run's byte address in XB-byte words and lanes: 16 base_w + e
  logic [WA-1:0]   a_base;
  logic [WA+3:0]   a_byte;
  assign a_base = run_dl ? j.dy_w : j.y_w;
  assign a_byte = {a_base, 4'b0} + (WA + 4)'(run_e);

  always_ff @(posedge clk) begin
    if (rst) begin
      r_act <= 1'b0;
    end else if (!r_act) begin
      if (run_valid) begin
        r_act   <= 1'b1;
        r_sh    <= a_byte[LB-1:0];
        r_len   <= run_len;
        r_nin   <= 6'((11'(run_len) + 11'(XB - 1)) >> LB);
        r_nout  <= 6'((11'(a_byte[LB-1:0]) + 11'(run_len) + 11'(XB - 1)) >> LB);
        r_k     <= '0;
        r_waddr <= WA'(a_byte[WA+3:LB]);
        r_brem  <= '0;
      end
    end else if (go) begin
      r_k     <= r_k + 6'd1;
      r_waddr <= r_waddr + WA'(1);
      r_prev  <= yw_data;
      r_brem  <= (bstart ? b_len : r_brem) - 6'd1;
      if (r_k + 6'd1 == r_nout) r_act <= 1'b0;
    end
  end

  // AW and W queues
  logic        wlast_in;
  logic [8*XB+XB:0] p_d;
  assign wlast_in = (bstart ? b_len : r_brem) == 6'd1;
  always_ff @(posedge clk) begin
    p_v <= go && !rst;
    p_d <= {wlast_in, strb, out_w};
  end
  // wider ports (the card): W from the FIFO's head register — the port's data
  // crosses to the interconnect from flip-flops (doc/plans/CONV8_WIDE_PLAN.md §6 E4)
  cv8_fifo #(.W(8 * XB + XB + 1), .D(WD), .BRAM(1'b0), .OREG(XB > 16)) u_wf (
    .clk, .rst, .in_valid (p_v), .in_ready (wf_in_ready), .in_data (p_d),
    .out_valid (wvalid), .out_ready (wready), .out_data ({wlast, wstrb, wdata}), .count (wf_n)
  );
  logic [WA+7:0] aw_q;
  cv8_fifo #(.W(WA + 8), .D(8), .BRAM(1'b0)) u_aw (
    .clk, .rst, .in_valid (go && bstart), .in_ready (aw_in_ready),
    .in_data ({r_waddr, 2'b0, b_len}), .out_valid (awvalid), .out_ready (awready),
    .out_data (aw_q), .count (aw_n)
  );
  assign awaddr = 64'(aw_q[WA+7:8]) << LB;
  assign awlen  = {2'b0, 6'(aw_q[5:0] - 6'd1)};

  assign bready = 1'b1;
  always_ff @(posedge clk) begin
    if (rst) outs <= '0;
    else     outs <= outs + ((go && bstart) ? OW'(1) : '0) - (bvalid ? OW'(1) : '0);
  end

  assign idle = !r_act && !run_valid && !p_v && !wvalid && !awvalid && (outs == '0);

  logic unused;
  assign unused = wf_in_ready ^ ^aw_n ^ ^j ^ aw_q[7] ^ aw_q[6];

endmodule
