// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// ro8_xpose — the TRANSPOSE op of the RowOpsKernel8 (ROWOPS_RTL_KERNEL.md §1.4):
// tiles of R (<= 8) rows x L (<= 1024) int16 elements become L granules of R
// elements, out[d][r] = in[r][d].
//
//   LOAD  the tile's R rows (A words, rows one after the other: the A geometry
//         walks blocks / tiles / rows) into eight row banks
//   EMIT  one granule per cycle: element d of every row bank
//     contiguous (g_stride == 2R): the granules form one run of L*R elements
//         per tile, packed 8 per word for the write port's regular geometry
//         (tiles at c_s1 / c_s2, the last word's lanes past L*R zero)
//     scattered: granule d at byte address tile + d * g_stride, written with
//         byte strobes as one or two beats (when it straddles a word) through
//         the write port's external burst input (one burst per granule)
// One tile at a time (the next tile loads after the emit; the A port keeps
// prefetching its words).
//
// The tile buffer is eight 1024 x 16 block RAMs (INT8_PLAN §10.7; the RTL
// RowOpsKernel's is eight 128-bit LUTRAMs): element d of row r lives in bank
// (r + d) mod 8 at {r, d[9:3]}, so a loaded word (eight elements of one row)
// writes one element into every bank and a granule (element d of every row)
// reads one from every bank.  A bank's read address is registered from the
// next cycle's d, so the granule is in the banks' outputs when it issues.
//
// b8 (A = C = K_I8, INT8_PLAN §10.10): rows of L <= 1024 bytes, granules of R
// bytes.  The load is the int16 one (a byte row is L/2 elements of two
// bytes); granule d reads element d / 2 and takes its byte d mod 2, and the
// packer and the strobes count bytes instead of elements.
// ---------------------------------------------------------------------------
module ro8_xpose
  import ro8_pkg::*;
(
  input  logic          clk,
  input  logic          rst,
  input  logic          start,
  input  logic          en,
  input  logic [31:0]   L,                // elements per row
  input  logic [3:0]    R,                // rows per tile
  input  logic          b8,               // bytes (C kind K_I8)
  input  logic [31:0]   c1,               // tiles per block
  input  logic [31:0]   c2,               // blocks
  input  logic [63:0]   c_base,
  input  logic [31:0]   c_s1,
  input  logic [31:0]   c_s2,
  input  logic [31:0]   g_stride,         // bytes between granules (b_s2)

  input  logic          a_valid,
  output logic          a_ready,
  input  logic [BW-1:0] a_data,

  // the beats in burst order, {strobes, data}, into the core's output FIFO (shared
  // with ROPE and FOLD)
  output logic          o_valid,
  output logic [BW+15:0] o_data,
  input  logic [5:0]    o_count,          // the FIFO's entries

  output logic          ext_en,           // scattered mode: bursts from here
  output logic          ext_valid,
  input  logic          ext_ready,
  output logic [WA-1:0] ext_waddr,
  output logic [8:0]    ext_len,
  output logic          ext_done,

  output logic          idle
);
  localparam int TW = 128;                // words per row bank (L <= 1024)

  // Job constants ---------------------------------------------------------------------------
  logic [10:0] k_L;                       // L (<= 1024 when the job has work)
  logic [31:0] k_cs1, k_cs2, k_gs;
  logic [3:0]  k_R;
  logic [7:0]  k_rw;                      // words per row (ceil(L / 8), bytes ceil(L / 16))
  logic        k_contig, k_b8;
  logic [4:0]  k_gb;                      // the granule's bytes: 2R, or R
  always_ff @(posedge clk)
    if (start) begin
      k_L <= L[10:0]; k_R <= R; k_cs1 <= c_s1; k_cs2 <= c_s2; k_gs <= g_stride; k_b8 <= b8;
      k_rw <= b8 ? 8'((L + 32'd15) >> 4) : 8'((L + 32'd7) >> 3);
      k_contig <= (g_stride == (b8 ? {28'b0, R} : {27'b0, R, 1'b0}));
      k_gb <= b8 ? {1'b0, R} : {R, 1'b0};
      k_c1m1 <= c1 - 32'd1;
      k_mask <= (32'd1 << (b8 ? {1'b0, R} : {R, 1'b0})) - 32'd1;
    end
  logic [31:0] k_mask;
  // the step from a block's last tile to the next block: c_s2 - c_s1 * (c1 - 1), in
  // registered stages after start (c1 - 1 < 2^16; the first tile takes longer than that);
  // the byte addresses are 48 bits (below 2^48, as the burst generators' word addresses)
  logic [31:0] k_c1m1, sp_m0;
  logic [31:0] sp_m1, sp_m2;
  logic [47:0] k_span;
  logic [47:0] k_delta;
  always_ff @(posedge clk) begin
    sp_m0   <= k_cs1[15:0] * k_c1m1[15:0];
    sp_m1   <= k_cs1[31:16] * k_c1m1[15:0];
    sp_m2   <= k_cs1[15:0] * k_c1m1[31:16];
    k_span  <= 48'(sp_m0) + (48'(sp_m1) << 16) + (48'(sp_m2) << 16);
    k_delta <= 48'(k_cs2) - k_span;
  end
  assign ext_en = !k_contig;

  // Tile buffer: element d of row r in bank (r + d) mod 8 at {r, d[9:3]} (block RAM)
  if (R_MAX != 8 || E != 8 || TW != 128) begin : g_tb_check
    $error("ro8_xpose: the skewed tile buffer assumes 8 rows, 8 lanes, 128 words a row");
  end
  logic [EW-1:0] tb_q [R_MAX];             // bank b's element of the current granule
  (* max_fanout = 64 *) logic          tb_we;
  (* max_fanout = 64 *) logic [3:0]    lr;  // row being loaded
  (* max_fanout = 64 *) logic [7:0]    lw;  // word being loaded
  logic [10:0]   d, d_n;                    // granule being emitted, next cycle's
  logic [9:0]    e_n;                       // the element next cycle's granule reads
  assign e_n = k_b8 ? d_n[10:1] : d_n[9:0];
  for (genvar b = 0; b < R_MAX; b++) begin : g_tb
    (* ram_style = "block" *) logic [EW-1:0] mem [R_MAX * TW];
    logic [2:0]  wj, rr;                    // the loaded word's lane for bank b; the granule's row
    logic [EW-1:0] q;
    assign wj = 3'(b) - lr[2:0];
    assign rr = 3'(b) - e_n[2:0];
    always_ff @(posedge clk) begin
      if (tb_we) mem[{lr[2:0], lw[6:0]}] <= a_data[EW * wj +: EW];
      q <= mem[{rr, e_n[9:3]}];
    end
    assign tb_q[b] = q;
  end

  // Tile sequencing ------------------------------------------------------------------------
  typedef enum logic [1:0] {X_IDLE, X_LOAD, X_EMIT, X_FLUSH} xst_t;
  xst_t        xs;
  logic [31:0] t1, t2;                    // tiles of the block / blocks after the current one
  logic [47:0] tile_addr, gran_addr;      // scattered: the tile's / the granule's byte address
  logic        i1_last, i2_last;          // the tile is its block's last / the block the job's last
  logic        last_tile;
  logic        issue, room, g0_v;
  logic        e_wait;                    // a one-word row's tile: its last write is granule 0's
  assign last_tile = i1_last && i2_last;
  assign a_ready   = (xs == X_LOAD);
  assign tb_we     = (xs == X_LOAD) && a_valid;
  // scattered granules may take two beats: one granule every other cycle there
  assign issue     = (xs == X_EMIT) && !e_wait && room && (k_contig || !g0_v);
  // the granule of the next cycle (the banks' read addresses)
  assign d_n       = (rst || start) ? 11'd0
                   : (issue ? ((d + 11'd1 == k_L) ? 11'd0 : d + 11'd1) : d);

  always_ff @(posedge clk) begin
    e_wait <= 1'b0;
    if (rst) begin
      xs <= X_IDLE;
    end else if (start) begin
      xs <= (en && L != '0 && R != '0 && c1 != '0 && c2 != '0) ? X_LOAD : X_IDLE;
      t1 <= c1 - 32'd1; t2 <= c2 - 32'd1; lr <= '0; lw <= '0; d <= '0;
      i1_last <= (c1 == 32'd1);
      i2_last <= (c2 == 32'd1);
      tile_addr <= c_base[47:0];
      gran_addr <= c_base[47:0];
    end else begin
      case (xs)
        X_LOAD: if (a_valid && a_ready) begin
          if (lw + 8'd1 == k_rw) begin
            lw <= '0;
            if (lr + 4'd1 == k_R) begin
              lr <= '0;
              xs <= X_EMIT;
              d  <= '0;
              gran_addr <= tile_addr;
              // one word a row: this write is granule 0's, which the banks read
              // at the same edge (the old data) — read it again a cycle later
              e_wait <= (k_rw == 8'd1);
            end else begin
              lr <= lr + 4'd1;
            end
          end else begin
            lw <= lw + 8'd1;
          end
        end
        X_EMIT: if (issue) begin
          gran_addr <= gran_addr + 48'(k_gs);
          if (d + 11'd1 == k_L) begin
            d  <= '0;
            xs <= X_FLUSH;
          end else begin
            d <= d + 11'd1;
          end
        end
        X_FLUSH: begin                              // the next tile's address; stop after the last
          tile_addr <= tile_addr + (i1_last ? k_delta : 48'(k_cs1));
          if (i1_last) begin
            t1      <= k_c1m1;
            i1_last <= (k_c1m1 == '0);
            t2      <= t2 - 32'd1;
            i2_last <= (t2 == 32'd1);
          end else begin
            t1      <= t1 - 32'd1;
            i1_last <= (t1 == 32'd1);
          end
          xs <= last_tile ? X_IDLE : X_LOAD;
        end
        default: xs <= X_IDLE;
      endcase
    end
  end

  // Granule read (stage 0) ------------------------------------------------------------------
  logic          g0_last;                           // the tile's last granule
  logic [127:0]  g0;                                // the R elements / bytes (lanes r), the rest 0
  logic [47:0]   g0_addr;
  always_ff @(posedge clk) begin
    if (rst || start) g0_v <= 1'b0;
    else g0_v <= issue;
    g0_last <= (d + 11'd1 == k_L);
    g0_addr <= gran_addr;
    g0 <= '0;
    for (int r = 0; r < R_MAX; r++)
      if (r < int'(k_R)) begin
        if (k_b8) g0[8*r +: 8]   <= tb_q[3'(r) + d[3:1]][8*d[0] +: 8];
        else      g0[EW*r +: EW] <= tb_q[3'(r) + d[2:0]];
      end
  end

  // The beats of both modes come from one byte shifter, x = g0 << 8 shamt: the contiguous
  // packer appends the granule at lane acc_n (shamt 2 acc_n <= 14; bytes: acc_n <= 15), a
  // scattered granule lands at its byte offset (shamt <= 15).  The first beat of a granule's (or a packed
  // word's) pair is d0, the second acc: the packer's pending elements and a tile's overflow
  // (contiguous), the straddling granule's second word (scattered: granules every other
  // cycle, so it is read before the next one).
  logic [BW-1:0] d0;                                // the first beat
  logic [BW-1:0] acc;                               // contiguous: up to 7 pending elements (15 bytes) / the overflow
  logic [3:0]    acc_n;
  logic [255:0]  x;
  always_comb begin
    logic [3:0] shamt;
    shamt = !k_contig ? g0_addr[3:0] : k_b8 ? acc_n : {acc_n[2:0], 1'b0};
    x     = 256'(g0) << (8 * shamt);
  end

  // Contiguous packer: R elements per granule into words of 8 (bytes: R into 16) ------------
  // a tile whose last granule overflowed a word: the overflow (in acc) goes out one cycle
  // after that word (no granule follows within three cycles: the next tile loads first)
  logic          pk_v, fl_p, fl_v;
  always_ff @(posedge clk) begin
    if (rst || start) begin
      acc   <= '0;                                 // a job starts with an empty accumulator
      acc_n <= '0;
      pk_v  <= 1'b0;
      fl_p  <= 1'b0;
      fl_v  <= 1'b0;
    end else begin
      pk_v <= 1'b0;
      fl_p <= 1'b0;
      fl_v <= fl_p;
      if (g0_v) begin
        logic [255:0] a;
        logic [4:0]   n, wl;                       // lanes pending with the granule; a word's
        a  = (k_contig ? 256'(acc) : 256'd0) | x;
        n  = {1'b0, acc_n} + {1'b0, k_R};
        wl = k_b8 ? 5'd16 : 5'd8;
        d0 <= a[127:0];
        if (!k_contig) begin                        // scattered: the second word
          acc <= a[255:128];
        end else if (n >= wl) begin
          pk_v  <= 1'b1;
          acc   <= a[255:128];
          acc_n <= 4'(n - wl);
          if (g0_last && (n - wl) != '0) begin    // the tile's last granule: flush follows
            acc_n <= '0;
            fl_p  <= 1'b1;
          end
        end else if (g0_last) begin                // a partial word ends the tile
          pk_v  <= 1'b1;
          acc   <= '0;
          acc_n <= '0;
        end else begin
          acc   <= a[127:0];
          acc_n <= n[3:0];
        end
      end else if (fl_v) begin
        acc <= '0;                                 // the overflow has left
      end
    end
  end

  // Scattered beats: one or two per granule, then the burst descriptor --------------------
  // s1: the strobes and the address of the granule g0 (its beats: d0, acc), s2.. a small
  // queue to the port; held until the next granule (two cycles at least)
  logic          sc_v, sc_two, sc_split;             // split: the two beats straddle 4 KiB
  logic [15:0]   sc_s0, sc_s1;
  logic [WA-1:0] sc_wa;
  always_ff @(posedge clk) begin
    if (rst || start) sc_v <= 1'b0;
    else              sc_v <= g0_v && !k_contig;
    if (g0_v) begin
      logic [4:0]   o;                              // byte offset in the word
      logic [5:0]   nb;                             // bytes of the granule
      logic [31:0]  ss;
      o  = {1'b0, g0_addr[3:0]};
      nb = {1'b0, k_gb};
      ss = k_mask << o;
      sc_s0    <= ss[15:0];
      sc_s1    <= ss[31:16];
      sc_two   <= (o + nb) > 6'd16;
      sc_split <= ((o + nb) > 6'd16) && (g0_addr[11:4] == 8'hFF);
      sc_wa    <= g0_addr[47:4];
    end
  end

  // Output queues: beats (data + strobe; the core's output FIFO) and descriptors; credits
  // bound the groups in flight
  localparam int Q_D = 32;
  localparam int QW  = $clog2(Q_D);
  logic          bq_in_valid, dq_in_valid, dq_in_ready;
  logic [BW+15:0] bq_in;
  logic [WA:0]   dq_in;
  logic [QW:0]   bq_count, dq_count, inflight;

  // the beat queue takes one beat per cycle: the second beat of a straddling granule
  // goes in the next cycle (sc_pend)
  logic          sc_pend, second;
  logic [WA-1:0] sc_pwa;
  always_ff @(posedge clk) begin
    if (rst || start) sc_pend <= 1'b0;
    else if (sc_v && sc_two) begin
      sc_pend <= 1'b1; sc_pwa <= sc_wa + WA'(1);
    end else begin
      sc_pend <= 1'b0;
    end
  end
  assign second      = k_contig ? fl_v : sc_pend;
  assign bq_in_valid = k_contig ? (pk_v || fl_v) : (sc_v || sc_pend);
  assign bq_in       = second ? {k_contig ? 16'hFFFF : sc_s1, acc} : {k_contig ? 16'hFFFF : sc_s0, d0};
  // one descriptor per granule (len 1 or 2), or two of len 1 when it straddles 4 KiB
  assign dq_in_valid = sc_v || (sc_pend && sc_split);
  assign dq_in       = sc_v ? {sc_wa, sc_two && !sc_split} : {sc_pwa, 1'b0};

  // the beat queue: the core's output FIFO
  assign o_valid  = bq_in_valid;
  assign o_data   = bq_in;
  assign bq_count = o_count;
  logic [WA:0] dq_out;
  ro8_fifo #(.W(WA + 1), .D(Q_D), .BRAM(1'b0)) u_dq (
    .clk, .rst (rst || start),
    .in_valid (dq_in_valid), .in_ready (dq_in_ready), .in_data (dq_in),
    .out_valid (ext_valid), .out_ready (ext_ready), .out_data (dq_out),
    .count (dq_count)
  );
  assign ext_waddr = dq_out[WA:1];
  assign ext_len   = dq_out[0] ? 9'd2 : 9'd1;

  // credits: a granule may occupy up to two beat entries and one descriptor entry
  always_ff @(posedge clk) begin
    if (rst || start) inflight <= '0;
    else inflight <= inflight + (QW+1)'(issue) - (QW+1)'(g0_v);
  end
  assign room = ({1'b0, bq_count} + {1'b0, inflight} + {1'b0, inflight}) < (QW+2)'(Q_D - 6) &&
                ({1'b0, dq_count} + {1'b0, inflight}) < (QW+2)'(Q_D - 4);

  assign ext_done = (xs == X_IDLE) && !g0_v && !sc_v && !sc_pend && (dq_count == '0);
  assign idle     = (xs == X_IDLE) && !g0_v && !pk_v && !fl_p && !fl_v && !sc_v && !sc_pend &&
                    (bq_count == '0) && (dq_count == '0) && (acc_n == '0);

  logic unused;
  assign unused = ^{dq_in_ready, d[10], lr[3], lw[7]};

endmodule
