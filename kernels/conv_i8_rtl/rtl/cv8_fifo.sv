// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_fifo — synchronous first-word-fall-through FIFO, valid/ready on both
// sides.
//
//   BRAM = 0: distributed RAM with an asynchronous read (small FIFOs).
//   BRAM = 1: block RAM with a registered read, followed by a three-entry skid
//             stage (a LUTRAM ring) so the output still sustains one pop per cycle.
//
// `count` is the number of accepted entries not yet popped, including the
// ones in the BRAM read pipeline (usable for credit schemes).
//
// RREG = 1: in_ready (and, in distributed RAM, out_valid) comes from a
// register set from the next count — the same values cycle for cycle, without
// the count's compares on the paths that use them.
//
// OREG = 1 (BRAM = 0, RREG = 0): the head in a register (out_data a flip-flop,
// not the RAM's read; ro8_fifo's): an entry reaches the output a cycle after
// it is written, the output still sustains one pop per cycle; count includes
// the head, and the FIFO holds D + 1 entries.
// ---------------------------------------------------------------------------
module cv8_fifo #(
  parameter int W    = 32,
  parameter int D    = 16,          // power of two
  parameter bit BRAM = 1'b0,
  parameter bit RREG = 1'b0,        // registered in_ready (BRAM = 0: and out_valid)
  parameter bit OREG = 1'b0         // BRAM = 0, RREG = 0: a registered head
) (
  input  logic         clk,
  input  logic         rst,

  input  logic         in_valid,
  output logic         in_ready,
  input  logic [W-1:0] in_data,

  output logic         out_valid,
  input  logic         out_ready,
  output logic [W-1:0] out_data,

  output logic [$clog2(D):0] count
);
  localparam int AW = $clog2(D);

  logic [AW-1:0] wptr, rptr;
  logic [AW:0]   cnt;          // entries in the RAM array
  logic          in_fire;

  assign in_fire  = in_valid && in_ready;

  if (!BRAM && OREG) begin : g_lut_oreg
    if (RREG) begin : g_cfg_check
      $error("cv8_fifo: OREG excludes RREG");
    end
    (* ram_style = "distributed" *) logic [W-1:0] mem [D];
    logic         rd_fire;     // an entry leaves the RAM for the head register
    logic [W-1:0] hd;
    logic         hd_v;

    always_ff @(posedge clk) if (in_fire) mem[wptr] <= in_data;

    // the head register: refilled from the RAM whenever it is empty or popped
    assign in_ready  = (cnt != D[AW:0]);
    assign rd_fire   = (cnt != '0) && (!hd_v || out_ready);
    assign out_valid = hd_v;
    assign out_data  = hd;
    assign count     = cnt + (AW+1)'(hd_v);
    always_ff @(posedge clk) begin
      if (rst)                       hd_v <= 1'b0;
      else if (rd_fire)              hd_v <= 1'b1;
      else if (hd_v && out_ready)    hd_v <= 1'b0;
      if (rd_fire) hd <= mem[rptr];
    end

    always_ff @(posedge clk) begin
      if (rst) begin
        wptr <= '0; rptr <= '0; cnt <= '0;
      end else begin
        if (in_fire) wptr <= wptr + 1'b1;
        if (rd_fire) rptr <= rptr + 1'b1;
        cnt <= cnt + (AW+1)'(in_fire) - (AW+1)'(rd_fire);
      end
    end
  end else if (!BRAM) begin : g_lut
    (* ram_style = "distributed" *) logic [W-1:0] mem [D];
    logic out_fire;
    logic [AW:0] cnt_n;

    always_ff @(posedge clk) if (in_fire) mem[wptr] <= in_data;

    assign out_data  = mem[rptr];
    assign out_fire  = out_valid && out_ready;
    assign count     = cnt;
    assign cnt_n     = cnt + (AW+1)'(in_fire) - (AW+1)'(out_fire);

    if (RREG) begin : g_rreg
      logic rdy_q, val_q;
      always_ff @(posedge clk) begin
        if (rst) begin
          rdy_q <= 1'b1;
          val_q <= 1'b0;
        end else begin
          rdy_q <= (cnt_n != D[AW:0]);
          val_q <= (cnt_n != '0);
        end
      end
      assign in_ready  = rdy_q;
      assign out_valid = val_q;
    end else begin : g_comb
      assign in_ready  = (cnt != D[AW:0]);
      assign out_valid = (cnt != '0);
    end

    always_ff @(posedge clk) begin
      if (rst) begin
        wptr <= '0; rptr <= '0; cnt <= '0;
      end else begin
        if (in_fire)  wptr <= wptr + 1'b1;
        if (out_fire) rptr <= rptr + 1'b1;
        cnt <= cnt_n;
      end
    end
  end else begin : g_bram
    (* ram_style = "block" *) logic [W-1:0] mem [D];
    logic [W-1:0] rdata;
    logic         rd_issue, inflight;
    // The skid stage: a ring of four entries (three used) in distributed RAM,
    // written from the RAM's output register and read asynchronously at its
    // head — 128-bit words cost ~80 LUTs here against three registers and
    // their input muxes (doc/plans/AREA_PLAN.md).
    (* ram_style = "distributed" *) logic [W-1:0] q [4];
    logic [AW:0]  cnt_n;
    assign cnt_n = cnt + (AW+1)'(in_fire) - (AW+1)'(rd_issue);
    if (RREG) begin : g_rreg
      logic rdy_q;
      always_ff @(posedge clk) rdy_q <= rst || (cnt_n != D[AW:0]);
      assign in_ready = rdy_q;
    end else begin : g_comb
      assign in_ready = (cnt != D[AW:0]);
    end
    logic [1:0]   qw, qr;      // ring write / read pointers
    logic [1:0]   qn;          // entries in the skid stage (0..3)
    logic         out_fire;

    // Issue a RAM read whenever the skid stage can absorb it without
    // looking at this cycle's pop: with three skid entries one RAM read per
    // cycle keeps up with one pop per cycle.
    assign rd_issue = (cnt != '0) && ({1'b0, qn} + {2'b0, inflight} < 3'd3);

    always_ff @(posedge clk) begin
      if (in_fire)  mem[wptr] <= in_data;
      if (rd_issue) rdata <= mem[rptr];
      if (inflight) q[qw] <= rdata;
    end

    assign out_valid = (qn != 2'd0);
    assign out_data  = q[qr];
    assign out_fire  = out_valid && out_ready;
    assign count     = cnt + {{AW{1'b0}}, inflight} + {{(AW-1){1'b0}}, qn};

    logic [1:0] qn_pop;        // entries left after this cycle's pop
    assign qn_pop = qn - {1'b0, out_fire};

    always_ff @(posedge clk) begin
      if (rst) begin
        wptr <= '0; rptr <= '0; cnt <= '0; inflight <= 1'b0; qn <= 2'd0; qw <= '0; qr <= '0;
      end else begin
        if (in_fire)  wptr <= wptr + 1'b1;
        if (rd_issue) rptr <= rptr + 1'b1;
        cnt      <= cnt_n;
        inflight <= rd_issue;
        if (inflight) qw <= qw + 2'd1;
        if (out_fire) qr <= qr + 2'd1;
        qn <= qn_pop + {1'b0, inflight};
      end
    end
  end

endmodule
