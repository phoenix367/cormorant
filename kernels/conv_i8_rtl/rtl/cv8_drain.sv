// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_drain — a finished chunk's accumulators to channel-major output words,
// while the engine computes the next chunk in the other accumulator buffer.
//
// Per (m-tile, 256-pixel segment): the fill reads the segment's accumulator
// words (one per pixel, TM channels of 40 bits), requantizes them eight
// channels a cycle — rne by each channel's shift, saturated to int8 or int16
// (int8_spec.requant; the bias is already in the accumulator: the engine
// seeded it) — so a tile with more than 8 valid channels takes two cycles per
// pixel, and scatters the bytes into one of two transposer buffers; the
// emitter reads the other buffer as runs of 16 consecutive bytes of one
// channel (16 int8 or 8 int16 pixels), one output word per cycle, rotated
// onto the run's byte alignment in y, and hands the writer one run per
// (channel, segment).
//
// The transposer: 16 byte banks at {buffer, channel m1, word}.  Byte b of
// channel m1's run lives in bank (m1 + b) mod 16 (int8) or
// (2 (m1 mod 8) + b) mod 16 (int16), at word b / 16 — the fill's eight
// channels of a pixel and the emitter's 16 bytes are each spread over the
// 16 banks.
//
// Blocked along pixels (j.yblk; INT8_PLAN §10.3 step 2): every 32 pixels of a
// channel share a shift d (int8_spec.requant_blocked: the largest d in [0, 7]
// at which every rne(acc / 2^(s - d)) of the block fits int8, else 0 and
// saturated).  The fill reads each segment twice: a scan pass, whose groups
// go through the requantizer with the floor shift s - 8 and come out as each
// element's largest fitting d (t = floor(acc / 2^(s - 8)) fits at d when
// -257 * 2^(7-d) <= t < 255 * 2^(7-d)), folded into a per-(channel, block)
// minimum; then the output pass, rounding at s - d.  The emitter follows a
// channel's y run with its δ run: one byte per block at dy + e / 32 (e: the
// block's first element in y).  The contract: y int8, every shift >= 8, every
// plane's start and the chunks' first pixels multiples of 32.
//
// Blocked along channels (j.ycblk, step 2b): the 32 channels of a pixel — two
// m-tiles — share d.  The fill takes the m-tiles in pairs and runs, per
// segment, the scans of both tiles (each element's largest fitting d at its
// channel's shift, the minimum per pixel in pm[bank][p]), then their output
// passes at s - pm[p]; after the pair's second output pass the emitter writes
// the segment's δ bytes, one per pixel, at dy + (ni * nb + pair) * out_hw +
// pixel (the δ plane [N][ceil(C/32)][H][W], ConvKernel8's x layout).  Two pm
// banks alternate by segment; a scan waits until its bank's δ run is out.  The
// contract: y int8 and dense (no y pattern), every shift >= 8.
//
// With int16 weights paired (j.pr, at most 8 output channels) the engine stores
// channel m's sum in lane 2m: the read register takes it into lane m.
// ---------------------------------------------------------------------------
module cv8_drain
  import cv8_pkg::*;
(
  input  logic          clk,
  input  logic          rst,
  input  job_t          j,

  input  logic          dr_valid,
  output logic          dr_ready,
  input  dreq_t         dr,

  output logic          d_ren,             // accumulator reads (latency 3)
  output logic          d_par,
  output logic [11:0]   d_addr,
  input  logic [TM*ACW-1:0] d_rdata,
  output logic          d_free,            // the chunk's buffer is read to the end
  output logic          d_free_par,

  output logic [6:0]    sh_tile,           // the channels' shifts (cv8_bias), a cycle later
  input  logic [TM*6-1:0] sh_vec,

  output logic          run_valid,         // one (channel, segment) run
  input  logic          run_ready,
  output logic [31:0]   run_e,             // byte offset in y
  output logic [9:0]    run_len,           // bytes, 1 .. 2 DSEG
  output logic          run_dl,            // a δ run (the dy plane)
  output logic          yw_valid,          // its words, ceil(len / 16) of them
  input  logic          yw_ready,
  output logic [BW-1:0] yw_data,

  output logic          idle
);
  localparam int NB = EB;                  // transposer banks (bytes)
  localparam int TW = 2 * DSEG / EB;       // words per (channel, segment) at int16: 32

  // ---- segment descriptors between the fill and the emitter ----------------------
  typedef struct packed {
    logic        buf_i;
    logic [4:0]  mv;                       // valid channels
    logic [8:0]  len;                      // pixels
    logic [31:0] e0;                       // element offset of channel 0 of the tile, segment start
    logic        dl;                       // a channel-blocked y: the segment's δ run follows
    logic        pmb;                      // its pm bank
    logic [31:0] dyo;                      // its byte offset in the dy plane
  } seg_t;

  logic jy16, jyb, jyc, jpr;               // the job's y is int16 / blocked along pixels / channels;
  always_ff @(posedge clk) begin           // its sums in the even lanes (stable while the drain runs)
    jy16 <= j.y16;
    jyb  <= j.yblk;
    jyc  <= j.ycblk;
    jpr  <= j.w16 && j.pr;
  end

  // ---- fill ---------------------------------------------------------------------------
  // A segment's phases, for a group of m-tiles (one; two for a y blocked along
  // channels): the scans of the group's tiles (a blocked y), then their
  // output passes.  The group's segment s of pixels [256 s, ...) of every tile.
  logic        f_act, f_par;
  logic [12:0] f_runlen;
  logic [6:0]  f_gt;                       // the group's first m-tile
  logic [1:0]  f_gn;                       // m-tiles in the group (1, 2)
  logic        f_k;                        // the phase's tile within the group
  logic [6:0]  f_mt;                       // = f_gt + f_k
  logic [12:0] f_seg0;                     // first pixel of the segment
  logic [8:0]  f_len, f_p;                 // segment length, pixels read
  logic [4:0]  f_mv;
  logic [11:0] f_word;                     // accumulator word of pixel f_p of tile f_mt
  logic [11:0] f_wseg;                     // accumulator word of (the segment's first pixel, tile 0)
  logic        f_two;                      // two fill cycles per pixel (mv > 8)
  logic        f_half;                     // read pacing: second cycle of a two-cycle pixel
  logic        f_buf;                      // transposer buffer being filled
  logic [1:0]  full;                       // transposer buffers holding a segment (or being scattered)
  logic [31:0] f_mbase;                    // element offset of the group's first tile's channel 0
  logic [31:0] f_gbase;                    // element offset of the y pattern group's channel 0
  logic [6:0]  f_tig;                      // m-tile within the y pattern group
  logic        f_pass;                     // 0: a scan (a blocked y), 1: an output pass
  logic [3:0]  f_wait;                     // between the scans and the output passes
  logic        f_pmb;                      // the segment's pm bank (a channel-blocked y)
  logic [1:0]  pm_busy;                    // a pm bank whose δ run is not yet out
  logic [31:0] f_dyb;                      // dy byte offset of (ni, oh_start, the group's block)
  logic        sq_in_ready;

  logic f_issue, f_seg_last_rd, f_out_last_rd, f_last_ph, f_chunk_last_rd;

  assign dr_ready = !f_act;
  assign f_mt     = f_gt + {6'b0, f_k};
  assign sh_tile  = f_mt;

  function automatic logic [4:0] mvalid(input logic [CHB-1:0] rem);
    return (rem >= CHB'(TM)) ? 5'(TM) : rem[4:0];
  endfunction
  // the channels of tile t on (out_ch <= MAXOC inside the contract; past the
  // last tile the value is not used)
  function automatic logic [CHB-1:0] trem(input logic [6:0] t);
    return CHB'(j.out_ch) - CHB'({t, 4'b0});
  endfunction

  // one accumulator read per pixel, every cycle (mv <= 8) or every other; a
  // channel-blocked y's scan only into a free pm bank
  assign f_issue = f_act && (f_p != f_len) && !full[f_buf] && !f_half && (f_wait == '0) &&
                   !(jyc && !f_pass && pm_busy[f_pmb]);
  assign d_ren   = f_issue;
  assign d_par   = f_par;
  assign d_addr  = f_word;

  assign f_seg_last_rd   = f_issue && (f_p + 9'd1 == f_len);      // any phase
  assign f_out_last_rd   = f_seg_last_rd && f_pass;               // an output pass
  assign f_last_ph       = f_pass && ({1'b0, f_k} + 2'd1 == f_gn); // the segment's last phase
  assign f_chunk_last_rd = f_seg_last_rd && f_last_ph && ({1'b0, f_gt} + {6'b0, f_gn} >= {1'b0, j.m_tiles}) &&
                           (f_seg0 + 13'(DSEG) >= f_runlen);

  // the emitter's (below), declared before their use here (xsim)
  logic        e_dc_done;
  seg_t        es;
  always_ff @(posedge clk) begin
    if (rst) begin
      f_act   <= 1'b0;
      f_buf   <= 1'b0;
      f_gt    <= '0;
      f_k     <= 1'b0;
      f_pmb   <= 1'b0;
      pm_busy <= '0;
    end else begin
      if (e_dc_done) pm_busy[es.pmb] <= 1'b0;
      if (f_out_last_rd && f_last_ph && jyc) pm_busy[f_pmb] <= 1'b1;
      if (!f_act) begin
        if (dr_valid) begin
          f_act    <= 1'b1;
          f_par    <= dr.par;
          f_runlen <= dr.run_len;
          f_gt     <= '0;
          f_gn     <= (j.ycblk && j.m_tiles > 7'd1) ? 2'd2 : 2'd1;
          f_k      <= 1'b0;
          f_seg0   <= '0;
          f_len    <= (dr.run_len >= 13'(DSEG)) ? 9'(DSEG) : dr.run_len[8:0];
          f_p      <= '0;
          f_mv     <= mvalid(trem(7'd0));
          f_two    <= (trem(7'd0) > CHB'(8));
          f_half   <= 1'b0;
          f_word   <= '0;
          f_wseg   <= '0;
          f_mbase  <= dr.y_cbase;
          f_gbase  <= dr.y_cbase;
          f_tig    <= '0;
          f_pass   <= !(j.yblk || j.ycblk);
          f_wait   <= '0;
          f_dyb    <= dr.dy_cbase;
        end
      end else begin
        if (f_wait != '0) f_wait <= f_wait - 4'd1;
        if (f_issue) begin
          f_p    <= f_p + 9'd1;
          f_word <= f_word + {5'b0, j.m_tiles};
          f_half <= f_two;
        end else if (f_half) begin
          f_half <= 1'b0;
        end
        if (f_seg_last_rd) begin
          f_p <= '0;
          if (f_pass) f_buf <= !f_buf;     // an output pass filled its transposer buffer
          if ({1'b0, f_k} + 2'd1 != f_gn) begin
            // the group's next tile, same pass
            f_k    <= 1'b1;
            f_word <= f_wseg + {5'b0, f_gt} + 12'd1;
            f_mv   <= mvalid(trem(f_gt + 7'd1));
            f_two  <= (trem(f_gt + 7'd1) > CHB'(8));
          end else if (!f_pass) begin
            // the scans are done: the output passes, once their last groups landed
            f_pass <= 1'b1;
            f_k    <= 1'b0;
            f_word <= f_wseg + {5'b0, f_gt};
            f_mv   <= mvalid(trem(f_gt));
            f_two  <= (trem(f_gt) > CHB'(8));
            f_wait <= 4'd12;
          end else begin
            // the segment is done: the next one, or the next group of tiles
            f_k    <= 1'b0;
            f_pass <= !(jyb || jyc);
            f_pmb  <= f_pmb ^ jyc;
            if (f_seg0 + 13'(DSEG) < f_runlen) begin
              f_seg0 <= f_seg0 + 13'(DSEG);
              f_len  <= (f_runlen - f_seg0 - 13'(DSEG) >= 13'(DSEG)) ? 9'(DSEG)
                                                                   : 9'(f_runlen - f_seg0 - 13'(DSEG));
              f_wseg <= f_wseg + {j.m_tiles[3:0], 8'b0};
              f_word <= f_wseg + {j.m_tiles[3:0], 8'b0} + {5'b0, f_gt};
              f_mv   <= mvalid(trem(f_gt));
              f_two  <= (trem(f_gt) > CHB'(8));
            end else begin
              logic [6:0] ng;
              ng      = f_gt + {5'b0, f_gn};
              f_seg0  <= '0;
              f_len   <= (f_runlen >= 13'(DSEG)) ? 9'(DSEG) : f_runlen[8:0];
              f_gt    <= ng;
              f_gn    <= (jyc && j.m_tiles - ng > 7'd1) ? 2'd2 : 2'd1;
              f_wseg  <= '0;
              f_word  <= {5'b0, ng};
              f_mv    <= mvalid(trem(ng));
              f_two   <= (trem(ng) > CHB'(8));
              f_dyb   <= f_dyb + j.out_hw;
              // the next tile: 16 channels on (y_cs16; 16 * out_hw when dense), or
              // the next group's first channel (y_gs on from this group's); a
              // channel-blocked y (dense) moves two tiles
              if (jyc) begin
                f_mbase <= f_mbase + {j.y_cs16[30:0], 1'b0};
              end else if (j.y_tpg != '0 && f_tig + 7'd1 == j.y_tpg) begin
                f_tig   <= '0;
                f_gbase <= f_gbase + j.y_gs;
                f_mbase <= f_gbase + j.y_gs;
              end else begin
                f_tig   <= f_tig + 7'd1;
                f_mbase <= f_mbase + j.y_cs16;
              end
              if (ng >= j.m_tiles) f_act <= 1'b0;
            end
          end
        end
      end
    end
  end

  logic [3:0] f_chunk_last_rd_d;
  logic [3:0] f_par_d;
  assign d_free     = f_chunk_last_rd_d[3];
  assign d_free_par = f_par_d[3];
  always_ff @(posedge clk) begin
    if (rst) f_chunk_last_rd_d <= '0;
    else     f_chunk_last_rd_d <= {f_chunk_last_rd_d[2:0], f_chunk_last_rd};
    f_par_d <= {f_par_d[2:0], f_par};
  end

  // The read's data returns 3 cycles after the address (fr_d[3]) and is
  // registered (d_rq, with fr_d[4]); the tile's shifts arrive a cycle after
  // sh_tile and travel with the request from stage 2 on.  Stage 5 hands the
  // requantizer one group of eight channels: channels 0-7 of the word, and
  // the cycle after (a two-cycle pixel) channels 8-15 of the held word.
  typedef struct packed {
    logic        v;
    logic        pass;
    logic        k;
    logic        pmb;
    logic        dl;                       // the segment's δ run follows this pass (channel-blocked)
    logic [31:0] dyo;
    logic        two;
    logic        buf_i;
    logic [8:0]  p;
    logic        seg_last;
    logic [4:0]  mv;
    logic [8:0]  len;
    logic [31:0] e0;
  } fr_t;
  fr_t fr0, fr_d [1:4];
  assign fr0 = '{v: f_issue, pass: f_pass, k: f_k, pmb: f_pmb, dl: jyc && f_last_ph,
                 dyo: f_dyb + {19'b0, f_seg0}, two: f_two, buf_i: f_buf, p: f_p,
                 seg_last: f_seg_last_rd, mv: f_mv, len: f_len,
                 e0: f_mbase + (f_k ? j.y_cs16 : 32'd0) + {19'b0, f_seg0}};
  (* shreg_extract = "no" *) logic [TM*6-1:0] sh_d [2:4];
  logic [1:0][TM-1:0][7:0][2:0] bkd;       // a blocked y's block shifts (below)
  always_ff @(posedge clk) begin
    if (rst) begin
      fr_d[1] <= '0; fr_d[2] <= '0; fr_d[3] <= '0; fr_d[4] <= '0;
    end else begin
      fr_d[1] <= fr0; fr_d[2] <= fr_d[1]; fr_d[3] <= fr_d[2]; fr_d[4] <= fr_d[3];
    end
    sh_d[2] <= sh_vec;                     // the shifts of the tile read at stage 0
    sh_d[3] <= sh_d[2];
    sh_d[4] <= sh_d[3];
  end

  logic [TM*ACW-1:0] d_rq, d_hold;
  logic [TM*6-1:0]   sh_hold;
  fr_t               fr_hold;
  logic              hi_pend;              // the held word's channels 8-15 are next
  // a blocked y's block shifts of the request: looked up at stage 3, so the
  // requantizer takes them from a register (bd4: channels 0-7 and 8-15)
  logic [TM-1:0][2:0] bd4, bd_hold;
  logic [2:0]         pmd3;                // a channel-blocked y: the pixel's d (pm, below)
  always_ff @(posedge clk) begin
    for (int m = 0; m < TM; m++) bd4[m] <= jyc ? pmd3 : bkd[fr_d[3].buf_i][m][fr_d[3].p[7:5]];
    if (fr_d[4].v) bd_hold <= bd4;
  end
  // d_hold's enable: fr_d[4].v, a copy per two channels (it reaches TM x ACW
  // flip-flops; INT8_PLAN §11.12)
  (* keep = "true" *) logic hv [TM / 2];
  always_ff @(posedge clk)
    for (int k = 0; k < TM / 2; k++) hv[k] <= !rst && fr_d[3].v;
  always_ff @(posedge clk) begin
    for (int m = 0; m < TM; m++) begin
      d_rq[m * ACW +: ACW] <= (jpr && m < TM / 2) ? d_rdata[2 * m * ACW +: ACW] : d_rdata[m * ACW +: ACW];
      if (hv[m / 2]) d_hold[m * ACW +: ACW] <= d_rq[m * ACW +: ACW];
    end
    if (fr_d[4].v) begin
      sh_hold <= sh_d[4];
      fr_hold <= fr_d[4];
    end
    if (rst) hi_pend <= 1'b0;
    else     hi_pend <= fr_d[4].v && fr_d[4].two;
  end

  // the group of this cycle (stage 5): channels 8h .. 8h + 7
  typedef struct packed {
    logic        v;
    logic        pass;
    logic        k;
    logic        pmb;
    logic        dl;
    logic [31:0] dyo;
    logic        h;
    logic        buf_i;
    logic [8:0]  p;
    logic        last;                     // the segment's last group
    logic [4:0]  mv;
    logic [8:0]  len;
    logic [31:0] e0;
  } grp_t;
  grp_t g5;
  logic [7:0][ACW-1:0] ga5;
  logic [7:0][5:0]     gs5;
  logic [7:0][2:0]     bd5;                // output pass of a blocked y: the block's d, per lane
  always_comb begin
    if (hi_pend) begin
      g5 = '{v: 1'b1, pass: fr_hold.pass, k: fr_hold.k, pmb: fr_hold.pmb, dl: fr_hold.dl, dyo: fr_hold.dyo,
             h: 1'b1, buf_i: fr_hold.buf_i, p: fr_hold.p, last: fr_hold.seg_last,
             mv: fr_hold.mv, len: fr_hold.len, e0: fr_hold.e0};
      for (int c = 0; c < 8; c++) begin
        ga5[c] = d_hold[(8 + c) * ACW +: ACW];
        gs5[c] = sh_hold[(8 + c) * 6 +: 6];
        bd5[c] = bd_hold[8 + c];
      end
    end else begin
      g5 = '{v: fr_d[4].v, pass: fr_d[4].pass, k: fr_d[4].k, pmb: fr_d[4].pmb, dl: fr_d[4].dl,
             dyo: fr_d[4].dyo, h: 1'b0, buf_i: fr_d[4].buf_i, p: fr_d[4].p,
             last: fr_d[4].seg_last && !fr_d[4].two, mv: fr_d[4].mv, len: fr_d[4].len,
             e0: fr_d[4].e0};
      for (int c = 0; c < 8; c++) begin
        ga5[c] = d_rq[c * ACW +: ACW];
        gs5[c] = sh_d[4][c * 6 +: 6];
        bd5[c] = bd4[c];
      end
    end
  end

  // ---- requantizer: five stages ----------------------------------------------------
  //   RP: the operands: a (sign-extended) and the effective shift s (the
  //       scan's s - 8, a blocked y's s - d, else s; clamped to 40)
  //   R0: the guard bit g = a[s-1] and t = the trailing zeros of a (both for
  //       s >= 1, the output pass; the scan floors)
  //   R1: the sticky bit: a's bits below s - 1 not all zero (t < s - 1)
  //   R2: q = a >>> s (floor), its low 16 bits; u = L(a) + s, L(a) the leading
  //       sign bits of a (1 .. QW): q's bits QW-1 .. j are all equal iff
  //       u >= QW - j
  //   R3: + r = g & (sticky | q[0]) (round half to even, int8_spec.rne_shr),
  //       saturated to int8 (q[QW-1:7] all equal) / int16 (q[QW-1:15]; the
  //       increment past the top saturates to it); the scan's fits from u and
  //       10-bit windows of q
  localparam int QW = ACW + 2;
  grp_t                gp, g6, g7, g8, g9;
  logic [7:0][QW-1:0]  ap, a6, a7;
  logic [7:0][6:0]     tz6;                // a's trailing zeros (QW: a = 0)
  logic [7:0]          gd6, gd7, gd8, st7, st8;   // the guard and sticky bits
  logic [7:0][15:0]    q8;                 // q's low 16 bits
  logic [7:0][6:0]     u8;                 // L(b) + s
  logic [7:0]          sg8;                // q's sign
  logic [7:0][5:0]     sp;
  logic [7:0][5:0]     s6, s7;
  logic [7:0][15:0]    o9;                 // int16, or int8 in the low byte
  logic [7:0][6:0]     fm9;                // scan pass: bit d - 1 = the element fits at d (1 .. 7)

  // the trailing zeros of a QW-bit value (QW for 0)
  function automatic logic [6:0] tz_count(input logic [QW-1:0] b);
    logic [6:0] n;
    n = 7'(QW);
    for (int i = QW - 1; i >= 0; i--) if (b[i]) n = 7'(i);
    return n;
  endfunction

  // the leading sign bits of a QW-bit value (1 .. QW)
  function automatic logic [6:0] lsb_count(input logic [QW-1:0] b);
    logic [QW-2:0] x;
    logic [6:0]    n;
    x = b[QW-2:0] ^ {(QW-1){b[QW-1]}};
    n = 7'(QW);
    for (int i = 0; i < QW - 1; i++) if (x[i]) n = 7'(QW - 1 - i);
    return n;
  endfunction
  always_ff @(posedge clk) begin
    if (rst) begin
      gp.v <= 1'b0; g6.v <= 1'b0; g7.v <= 1'b0; g8.v <= 1'b0; g9.v <= 1'b0;
    end else begin
      gp.v <= g5.v; g6.v <= gp.v; g7.v <= g6.v; g8.v <= g7.v; g9.v <= g8.v;
    end
    {gp.pass, gp.k, gp.pmb, gp.dl, gp.dyo, gp.h, gp.buf_i, gp.p, gp.last, gp.mv, gp.len, gp.e0} <=
      {g5.pass, g5.k, g5.pmb, g5.dl, g5.dyo, g5.h, g5.buf_i, g5.p, g5.last, g5.mv, g5.len, g5.e0};
    {g6.pass, g6.k, g6.pmb, g6.dl, g6.dyo, g6.h, g6.buf_i, g6.p, g6.last, g6.mv, g6.len, g6.e0} <=
      {gp.pass, gp.k, gp.pmb, gp.dl, gp.dyo, gp.h, gp.buf_i, gp.p, gp.last, gp.mv, gp.len, gp.e0};
    {g7.pass, g7.k, g7.pmb, g7.dl, g7.dyo, g7.h, g7.buf_i, g7.p, g7.last, g7.mv, g7.len, g7.e0} <=
      {g6.pass, g6.k, g6.pmb, g6.dl, g6.dyo, g6.h, g6.buf_i, g6.p, g6.last, g6.mv, g6.len, g6.e0};
    {g8.pass, g8.k, g8.pmb, g8.dl, g8.dyo, g8.h, g8.buf_i, g8.p, g8.last, g8.mv, g8.len, g8.e0} <=
      {g7.pass, g7.k, g7.pmb, g7.dl, g7.dyo, g7.h, g7.buf_i, g7.p, g7.last, g7.mv, g7.len, g7.e0};
    {g9.pass, g9.k, g9.pmb, g9.dl, g9.dyo, g9.h, g9.buf_i, g9.p, g9.last, g9.mv, g9.len, g9.e0} <=
      {g8.pass, g8.k, g8.pmb, g8.dl, g8.dyo, g8.h, g8.buf_i, g8.p, g8.last, g8.mv, g8.len, g8.e0};
    for (int c = 0; c < 8; c++) begin
      logic [5:0] sc;
      // RP — the scan: the floor shift s - 8; blocked output: s - d; else s
      sc      = !g5.pass ? ((gs5[c] < 6'd8) ? 6'd0 : gs5[c] - 6'd8)
              : (jyb || jyc) ? gs5[c] - {3'b0, bd5[c]} : gs5[c];
      sp[c]   <= (sc > 6'd40) ? 6'd40 : sc;
      ap[c]   <= QW'(signed'(ga5[c]));
      // R0
      a6[c]   <= ap[c];
      s6[c]   <= sp[c];
      gd6[c]  <= (sp[c] != 6'd0) && gp.pass && ap[c][sp[c] - 6'd1];
      tz6[c]  <= tz_count(ap[c]);
      // R1
      a7[c]   <= a6[c];
      s7[c]   <= s6[c];
      gd7[c]  <= gd6[c];
      st7[c]  <= (s6[c] > 6'd1) && (tz6[c] < 7'(s6[c] - 6'd1));
      // R2
      q8[c]   <= 16'(signed'(a7[c]) >>> s7[c]);
      u8[c]   <= lsb_count(a7[c]) + {1'b0, s7[c]};
      sg8[c]  <= a7[c][QW-1];
      gd8[c]  <= gd7[c];
      st8[c]  <= st7[c];
      begin
        logic signed [9:0] x;
        logic              r;
        // the round bit; q (floor) fits int16 / int8: its bits QW-1 .. 15 / 7 all
        // equal — then q + r, the top + 1 saturating to the top
        r = gd8[c] && (st8[c] || q8[c][0]);
        if (jy16) o9[c] <= (u8[c] < 7'(QW - 15)) ? (sg8[c] ? 16'h8000 : 16'h7FFF)
                         : (q8[c] == 16'h7FFF) ? 16'h7FFF : q8[c] + 16'(r);
        else      o9[c] <= {8'h00, (u8[c] < 7'(QW - 7)) ? (sg8[c] ? 8'h80 : 8'h7F)
                         : (q8[c][7:0] == 8'h7F) ? 8'h7F : q8[c][7:0] + 8'(r)};
        // the scan: t = floor(acc / 2^(s - 8)) fits at d when
        // -257 * 2^(7 - d) <= t <= 255 * 2^(7 - d) - 1 (rne at s - d into int8), i.e.
        // t >>> k in [-257, 254] (k = 7 - d): its bits above 9 all equal (t's from
        // 9 + k up) and its low 10 bits in range
        for (int d = 1; d < 8; d++) begin
          x = signed'(q8[c][(16 - d) -: 10]);
          fm9[c][d - 1] <= (u8[c] >= 7'(QW - 16 + d)) && (x >= -10'sd257) && (x <= 10'sd254);
        end
      end
    end
  end

  // ---- block shifts (blocked y): the scan's per-(channel, block) fit mask ----------
  // Channel 8h + c of a scan group ANDs its element's fit mask (bit d - 1: it
  // fits at d) into rmsk (all ones: no element yet); at the block's last pixel
  // (p mod 32 = 31, or the segment's last) the block's d is the mask's top bit,
  // or 0 when an element fits at no shift (saturated) — in
  // bkd[buffer][channel][block].  The masks are thermometers (a fit at d implies
  // one at every smaller d), so their AND is the block's.
  function automatic logic [2:0] top_d(input logic [6:0] m);
    for (int d = 7; d >= 1; d--) if (m[d - 1]) return 3'(d);
    return 3'd0;
  endfunction

  logic [TM-1:0][6:0]         rmsk;
  always_ff @(posedge clk) begin
    if (rst) begin
      for (int m = 0; m < TM; m++) rmsk[m] <= 7'h7F;
    end else if (g9.v && !g9.pass && jyb) begin
      for (int c = 0; c < 8; c++) begin
        logic [6:0] mk;
        mk = rmsk[8 * g9.h + c] & fm9[c];
        if (g9.p[4:0] == 5'd31 || g9.p + 9'd1 == g9.len) begin
          bkd[g9.buf_i][8 * g9.h + c][g9.p[7:5]] <= top_d(mk);
          rmsk[8 * g9.h + c] <= 7'h7F;
        end else begin
          rmsk[8 * g9.h + c] <= mk;
        end
      end
    end
  end

  // ---- pixel shifts (a channel-blocked y): pm[bank][p] ------------------------------
  // The fits of a pixel's channels as a mask, bit d - 1 = every channel so far fits
  // at d (a fit at d implies one at every smaller d: the masks are thermometers,
  // their AND the block's, its top bit the block's d).  Sixteen lane RAMs (pixel
  // p mod 16) of {bank, p / 16}: a scan group's mask (the AND over its valid
  // lanes, at stage 9) is ANDed into the pixel's entry at stage 10 by the lane's
  // own read-modify-write (the pixel's first group — tile 0, channels 0-7 —
  // starts it); the output passes read it at stage 3, the emitter a whole word
  // (16 pixels) per δ word.
  logic [15:0][6:0] pm_rd3, pm_rde;
  logic [15:0][2:0] pm_d;                  // the emitter's pixels' d, before the rotation
  logic [4:0]       pm_ae;                 // the emitter's address {bank, word}
  logic             pw_v, pw_first;        // stage 10: the write of a scan group
  logic [3:0]       pw_l;
  logic [4:0]       pw_a;
  logic [6:0]       pw_m;
  always_ff @(posedge clk) begin
    logic [6:0] m;
    m = 7'h7F;
    for (int c = 0; c < 8; c++)
      if (5'({g9.h, 3'(c)}) < g9.mv) m = m & fm9[c];
    pw_v     <= g9.v && !g9.pass && jyc && !rst;
    pw_first <= !g9.k && !g9.h;
    pw_l     <= g9.p[3:0];
    pw_a     <= {g9.pmb, g9.p[7:4]};
    pw_m     <= m;
  end
  for (genvar q = 0; q < 16; q++) begin : g_pm
    (* ram_style = "distributed" *) logic [6:0] mem [32];
    always_ff @(posedge clk)
      if (pw_v && pw_l == 4'(q)) mem[pw_a] <= (pw_first ? 7'h7F : mem[pw_a]) & pw_m;
    assign pm_rd3[q] = mem[{fr_d[3].pmb, fr_d[3].p[7:4]}];
    assign pm_rde[q] = mem[pm_ae];
  end
  assign pmd3 = top_d(pm_rd3[fr_d[3].p[3:0]]);
  always_comb for (int q = 0; q < 16; q++) pm_d[q] = top_d(pm_rde[q]);

  // ---- scatter (stage 9 -> the banks' write registers) -----------------------------
  logic seg_done;                          // a segment's last scatter
  assign seg_done = g9.v && g9.pass && g9.last;

  // the filled segment's descriptor
  seg_t sq_in, sq;
  logic sq_valid, sq_pop;
  logic [2:0] sq_n;
  assign sq_in = '{buf_i: g9.buf_i, mv: g9.mv, len: g9.len, e0: g9.e0, dl: g9.dl, pmb: g9.pmb,
                   dyo: g9.dyo};
  cv8_fifo #(.W($bits(seg_t)), .D(4), .BRAM(1'b0)) u_sq (
    .clk, .rst, .in_valid (seg_done), .in_ready (sq_in_ready), .in_data (sq_in),
    .out_valid (sq_valid), .out_ready (sq_pop), .out_data (sq), .count (sq_n)
  );

  // The banks are spread over several block-RAM columns: the scatter reaches
  // each bank through a register (enable, address, byte), the emitter's read
  // address too (a copy per bank), and the read has the RAM's output
  // register — the data of the address given with e_go arrives with rd_v3.
  // A segment's last write lands the cycle after its seg_done; the emitter
  // reads it three cycles later at the earliest.
  //   int8:  bank k takes channel 8h + c with c = (k - 8h - p) mod 16 < 8, at word p / 16
  //   int16: bank k takes byte i of channel 8h + c with 2c + i = (k - 2p) mod 16, at word p / 8
  logic [NB*8-1:0] t_rdata;
  logic [9:0]      t_raddr;
  for (genvar k = 0; k < NB; k++) begin : g_tb
    (* ram_style = "block" *) logic [7:0] mem [2 * TM * TW];
    logic        tw_we;
    logic [9:0]  tw_addr;
    (* keep = "true" *) logic [9:0] tr_addr;
    logic [7:0]  tw_data, rd;
    logic [3:0]  r8, r16;
    logic [2:0]  c8, c16;
    assign r8  = 4'(k) - {g9.h, 3'b0} - g9.p[3:0];
    assign c8  = r8[2:0];
    assign r16 = 4'(k) - {g9.p[2:0], 1'b0};
    assign c16 = r16[3:1];
    always_ff @(posedge clk) begin
      if (jy16) begin
        tw_we   <= g9.v && g9.pass && !rst;
        tw_addr <= {g9.buf_i, g9.h, c16, g9.p[7:3]};
        tw_data <= r16[0] ? o9[c16][15:8] : o9[c16][7:0];
      end else begin
        tw_we   <= g9.v && g9.pass && !r8[3] && !rst;
        tw_addr <= {g9.buf_i, g9.h, c8, 1'b0, g9.p[7:4]};
        tw_data <= o9[c8][7:0];
      end
    end
    always_ff @(posedge clk) begin
      tr_addr <= t_raddr;
      if (tw_we) mem[tw_addr] <= tw_data;
      rd <= mem[tr_addr];
      t_rdata[k * 8 +: 8] <= rd;
    end
  end

  // ---- emitter --------------------------------------------------------------------
  logic        e_act;
  logic [4:0]  e_m1;
  logic [5:0]  e_j, e_nw;                  // word within the channel's run
  logic [31:0] e_e;                        // element offset of (channel e_m1, segment)
  logic [31:0] e_b;                        // its byte offset
  logic        e_go, e_runpush, e_dl;     // e_dl: this step is the channel's δ word
  logic        e_dc;                       // a channel-blocked y: the segment's δ run (after its channels)
  logic        rd_v1, rd_v2, rd_v3, rd_dl1, rd_dl2, rd_dl3;
  logic [BW-1:0] dlw1, dlw2, dlw3;         // the δ word, rotated, beside the RAM read
  logic [3:0]  rd_rot1, rd_rot2, rd_rot3;
  logic        yq_in_ready, rq_in_ready;
  logic [5:0]  yq_n;
  logic [2:0]  rq_n;

  assign e_b = jy16 ? {e_e[30:0], 1'b0} : e_e;

  // output word queue (credit: words in the RAM read pipeline count)
  assign e_dl     = jyb && (e_j == e_nw);
  assign e_go     = e_act && (32'(yq_n) + 32'(rd_v1) + 32'(rd_v2) + 32'(rd_v3) < 30) &&
                    ((e_j != 0 && !e_dl) || rq_in_ready);
  assign e_runpush = e_go && (e_j == 6'd0 || e_dl);
  assign e_dc_done = e_go && e_dc && (e_j + 6'd1 == e_nw);
  assign pm_ae     = {es.pmb, e_j[3:0]};
  // int16 channels 0-7 / 8-15 use words 0..31 of their row; int8 channels the
  // even half-rows {m1[3], m1[2:0], 0}: (m1 >> 3, m1 mod 8, word bit 4 = 0)
  assign t_raddr  = jy16 ? {es.buf_i, e_m1[3], e_m1[2:0], e_j[4:0]}
                         : {es.buf_i, e_m1[3], e_m1[2:0], 1'b0, e_j[3:0]};
  assign sq_pop   = !e_act && sq_valid;

  always_ff @(posedge clk) begin
    if (rst) begin
      e_act <= 1'b0;
      e_dc  <= 1'b0;
      full  <= '0;
      rd_v1 <= 1'b0;
      rd_v2 <= 1'b0;
      rd_v3 <= 1'b0;
    end else begin
      if (sq_pop) begin
        e_act <= 1'b1;
        es    <= sq;
        e_m1  <= '0;
        e_j   <= '0;
        e_nw  <= jy16 ? 6'((sq.len + 9'd7) >> 3) : 6'((sq.len + 9'd15) >> 4);
        e_e   <= sq.e0;
        e_dc  <= 1'b0;
      end else if (e_go) begin
        if (e_dc) begin
          // the δ run's words: 16 pixels each
          if (e_j + 6'd1 == e_nw) begin
            e_act <= 1'b0;
            e_dc  <= 1'b0;
            e_j   <= '0;
          end else begin
            e_j <= e_j + 6'd1;
          end
        end else if (e_j + 6'd1 == e_nw && !jyb || e_dl) begin
          e_j <= '0;
          e_e <= e_e + j.y_cs;                // the next channel (out_hw when dense)
          if (e_m1 + 5'd1 == es.mv) begin
            full[es.buf_i] <= 1'b0;
            if (es.dl) e_dc  <= 1'b1;         // the segment's δ run follows
            else       e_act <= 1'b0;
          end else begin
            e_m1 <= e_m1 + 5'd1;
          end
        end else begin
          e_j <= e_j + 6'd1;
        end
      end
      // a buffer is taken from its segment's last read on (its scatter is
      // still under way), so the fill cannot start the segment after next in it
      if (f_out_last_rd) full[f_buf] <= 1'b1;
      rd_v1 <= e_go;
      rd_v2 <= rd_v1;
      rd_v3 <= rd_v2;
    end
    rd_dl1 <= e_dl || e_dc;
    rd_dl2 <= rd_dl1;
    rd_dl3 <= rd_dl2;
    // the δ word: block q's byte in lane (q + e / 32) mod 16 (its run's alignment);
    // a channel-blocked y's: pixel 16 j + q's in lane (q + dyo) mod 16
    for (int l = 0; l < NB; l++) begin
      logic [3:0] q, qp;
      q  = 4'(l) - e_e[8:5];
      qp = 4'(l) - es.dyo[3:0];
      if (e_dc) dlw1[l * 8 +: 8] <= {5'b0, pm_d[qp]};
      else      dlw1[l * 8 +: 8] <= (q < 4'd8) ? {5'b0, bkd[es.buf_i][e_m1[3:0]][q[2:0]]} : 8'h00;
    end
    dlw2 <= dlw1;
    dlw3 <= dlw2;
    // byte q of the word is in bank (q + off) mod 16, off = m1 (int8) or
    // 2 (m1 mod 8) (int16), and goes to lane (q + e) mod 16 — the run's own
    // byte alignment in y — so the y writer only picks each lane from this
    // word or the previous one
    rd_rot1 <= (jy16 ? {e_m1[2:0], 1'b0} : e_m1[3:0]) - e_b[3:0];
    rd_rot2 <= rd_rot1;
    rd_rot3 <= rd_rot2;
  end

  logic [BW-1:0] yw_in;
  always_comb
    for (int l = 0; l < NB; l++)
      yw_in[l * 8 +: 8] = rd_dl3 ? dlw3[l * 8 +: 8] : t_rdata[4'(rd_rot3 + 4'(l)) * 8 +: 8];

  cv8_fifo #(.W(BW), .D(32), .BRAM(1'b0)) u_yq (
    .clk, .rst, .in_valid (rd_v3), .in_ready (yq_in_ready), .in_data (yw_in),
    .out_valid (yw_valid), .out_ready (yw_ready), .out_data (yw_data), .count (yq_n)
  );
  // a y run: the channel's bytes of the segment; a δ run: one byte per block at
  // e / 32 of the dy plane
  logic [9:0]  e_lenb;
  logic [31:0] e_rb;
  assign e_lenb = e_dc ? {1'b0, es.len} : e_dl ? 10'((es.len + 9'd31) >> 5)
                : jy16 ? {es.len, 1'b0} : {1'b0, es.len};
  assign e_rb   = e_dc ? es.dyo : e_dl ? {5'b0, e_e[31:5]} : e_b;
  cv8_fifo #(.W(43), .D(4), .BRAM(1'b0)) u_rq (
    .clk, .rst, .in_valid (e_runpush), .in_ready (rq_in_ready), .in_data ({e_dl || e_dc, e_rb, e_lenb}),
    .out_valid (run_valid), .out_ready (run_ready), .out_data ({run_dl, run_e, run_len}), .count (rq_n)
  );

  assign idle = !f_act && !fr_d[1].v && !fr_d[2].v && !fr_d[3].v && !fr_d[4].v && !hi_pend &&
                !gp.v && !g6.v && !g7.v && !g8.v && !g9.v && !sq_valid &&
                !e_act && !rd_v1 && !rd_v2 && !rd_v3 && (full == '0);

  logic unused;
  assign unused = sq_in_ready ^ yq_in_ready ^ ^sq_n ^ ^rq_n ^ ^j ^ ^fr_hold;

endmodule
