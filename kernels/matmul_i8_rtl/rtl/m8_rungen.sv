// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// m8_rungen — expands step descriptors into the run descriptors of one read
// port / MAC lane (P = 0 or 1).  Runs count bytes.
//
// Per step:
//   * port 0, when the step loads its column parameters (step.p_load): one P
//     run, the chunk's mcc records of 8 bytes, to the drain's parameter bank;
//   * first chunk of a panel: with a blocked A, one δ run — the δ rows of
//     panel rows [P*RH, P*RH + RH), k / 32 bytes each — then one A run of the
//     same rows (k or 2k bytes each); or an A marker when this port has no
//     rows, the A panel is reused, or k == 0;
//   * the B runs of lane P for the chunk's columns, over the lane's K blocks
//     (blocks of 16 planes, block b belongs to lane b % 2):
//       packed B        one run per (tile of 64 columns, block): 16 rows x 64
//       image, 1 chunk  one run per block: 16 planes x (m << lk) bytes
//       image, chunked  one run per plane: 1 row of (mcc << lk) bytes
//     or one B marker when the lane has no K blocks.  A split last block
//     (cfg.split: an odd number of blocks, the last with more than 8 planes)
//     gives planes [0, 8) to lane 0 and [8, rlast) to lane 1, which takes it
//     after its own last block; its runs start 8 planes into the block.
//
// Every run goes to the gearbox queue; data runs also to the read engine,
// B runs and markers also to the x prefetcher.
// ---------------------------------------------------------------------------
module m8_rungen
  import m8_pkg::*;
#(
  parameter int P = 0
) (
  input  logic     clk,
  input  logic     rst,
  input  logic     start,
  input  cfg_t     cfg,

  input  logic     step_valid,
  output logic     step_ready,
  input  step_t    step,

  output logic     gb_valid,
  input  logic     gb_ready,
  output gb_run_t  gb_run,

  output logic     rd_valid,
  input  logic     rd_ready,
  output rd_run_t  rd_run,

  output logic     x_valid,
  input  logic     x_ready,
  output x_run_t   x_run,

  output logic     idle
);

  typedef enum logic [2:0] {S_IDLE, S_P, S_D, S_A, S_BINIT, S_BINIT2, S_B, S_BM} st_t;
  st_t   state;
  step_t st;

  logic [8:0]  blk;          // current K block
  logic [4:0]  j;            // plane within the block (chunked image mode)
  logic [4:0]  t, tiles_n;   // tile within the chunk (packed mode)
  logic [AB-1:0] addr_run, addr_tile, addr_blk;
  logic [AB-1:0] planes24;   // bytes of 24 planes: from a block to plane 8 of the next
  assign planes24 = AB'(cfg.p24);

  // Planes of the current block; this lane's share of it is [r_lo, r_hi).
  logic [12:0] blk_left;
  logic [4:0]  blk_rows, r_lo, r_hi, l_rows;
  logic [8:0]  blk_first;
  logic        last_blk, in_split, to_half, half_start;
  assign blk_left = cfg.planes - {blk, 4'b0};
  assign blk_rows = (blk_left >= 13'd16) ? 5'd16 : blk_left[4:0];
  assign in_split = cfg.split && (blk == cfg.blk_l);
  assign r_lo     = (P == 1 && in_split) ? 5'd8 : 5'd0;
  assign r_hi     = (P == 0 && in_split) ? 5'd8 : blk_rows;
  assign l_rows   = r_hi - r_lo;
  // Lane 1 ends with the split block's upper half (taken after its block
  // nblk - 2, or alone when nblk == 1); lane 0 ends with block nblk - 1.
  assign last_blk = (P == 1 && cfg.split) ? (blk == cfg.blk_l)
                                          : ({1'b0, blk} + 10'd2 >= {1'b0, cfg.nblk});
  assign to_half    = (P == 1) && cfg.split && (blk == cfg.blk_l2);
  assign half_start = (P == 1) && cfg.split && (cfg.nblk == 9'd1);
  assign blk_first  = half_start ? 9'd0 : 9'(P);

  // A / δ run geometry of this port.
  localparam logic [2:0] R0 = 3'(P * RH);
  logic [2:0]  a_rows;
  logic        a_marker, need_d;
  logic [AB-1:0] a_addr, d_addr;
  always_comb begin
    if (st.n_valid <= R0)               a_rows = 3'd0;
    else if (st.n_valid - R0 >= 3'(RH)) a_rows = 3'(RH);
    else                                a_rows = st.n_valid - R0;
    a_marker = !st.a_load || (a_rows == 3'd0) || (cfg.k == '0);
    need_d   = (cfg.afmt == AF_I8B) && !a_marker;
    // rows P*RH.. start P * RH rows into the panel
    a_addr   = st.a_addr + (P == 1 ? (AB'(cfg.kb) << 1) : '0);
    d_addr   = st.d_addr + (P == 1 ? (AB'(cfg.kd) << 1) : '0);
  end

  // Candidate run -------------------------------------------------------------------
  logic        cand;
  logic [1:0]  c_dest;
  logic        c_marker, c_init, c_last, c_plast;
  logic [AB-1:0] c_addr;
  logic [13:0] c_len;
  logic [4:0]  c_rows;
  logic [5:0]  c_wb;
  logic [10:0] c_cl0;
  logic        c_bdone;       // this is the step's last B run

  always_comb begin
    cand     = 1'b0;
    c_dest   = DST_B;
    c_marker = 1'b0;
    c_addr   = addr_run;
    c_len    = 14'd64;
    c_rows   = l_rows;
    c_wb     = 6'd0;
    c_cl0    = {blk[7:1], 4'b0} + {6'b0, r_lo};
    c_init   = (blk == blk_first);
    c_bdone  = last_blk;
    case (state)
      S_P: begin
        cand     = 1'b1;
        c_dest   = DST_P;
        c_addr   = st.p_addr;
        c_len    = {st.mcc, 3'b0};
        c_rows   = 5'd1;
        c_init   = st.p_bank;      // a P run's init field carries its bank
        c_bdone  = 1'b0;
      end
      S_D: begin
        cand     = 1'b1;
        c_dest   = DST_D;
        c_addr   = d_addr;
        c_len    = {6'b0, cfg.kd};
        c_rows   = {2'b0, a_rows};
        c_bdone  = 1'b0;
      end
      S_A: begin
        cand     = 1'b1;
        c_dest   = DST_A;
        c_marker = a_marker;
        c_addr   = a_addr;
        c_len    = cfg.kb;
        c_rows   = {2'b0, a_rows};
        c_bdone  = 1'b0;
      end
      S_BM: begin
        cand     = 1'b1;
        c_marker = 1'b1;
        c_rows   = 5'd0;
        c_bdone  = 1'b1;
      end
      S_B: begin
        cand = 1'b1;
        if (cfg.pk) begin
          c_len   = 14'd64;
          c_wb    = {t[3:0], 2'b00};                 // a 64-column tile row is 4 beats
          c_bdone = last_blk && (t + 5'd1 == tiles_n);
        end else if (cfg.contig) begin
          c_len   = cfg.lfull[13:0];
        end else begin
          c_len   = 14'({st.mcc, 3'b0} >> (2'd3 - cfg.lk));   // mcc << lk
          c_rows  = 5'd1;
          c_cl0   = {blk[7:1], 4'b0} + {6'b0, j};
          c_init  = (blk == blk_first) && (j == r_lo);
          c_bdone = last_blk && (j + 5'd1 == r_hi);
        end
      end
      default: ;
    endcase
    c_last  = c_bdone;
    c_plast = c_bdone && st.panel_last;
  end

  // Bytes of the run, without a general multiplier: A / δ runs have <= 2
  // rows, B runs 16 rows except in the last block (elems_last: this lane's
  // rows of it, set in S_BINIT).
  logic [17:0] elems_last;
  logic [17:0] c_elems;
  always_comb begin
    case (state)
      S_P:  c_elems = {4'b0, st.mcc, 3'b0};
      S_D:  c_elems = ({9'b0, cfg.kd, 1'b0} & {18{a_rows[1]}}) +
                      ({10'b0, cfg.kd}      & {18{a_rows[0]}});
      S_A:  c_elems = ({3'b0, cfg.kb, 1'b0} & {18{a_rows[1]}}) +
                      ({4'b0, cfg.kb}       & {18{a_rows[0]}});
      S_B:  if (cfg.pk)          c_elems = {7'b0, l_rows, 6'b0};
            else if (cfg.contig) c_elems = (blk == cfg.blk_l) ? elems_last
                                                          : {cfg.lfull[13:0], 4'b0};
            else                 c_elems = {4'b0, c_len};
      default: c_elems = '0;
    endcase
  end

  // Two register stages: s1 = candidate, o = derived queue descriptors.
  logic        s1_v, s1_marker, s1_init, s1_last, s1_plast;
  logic [1:0]  s1_dest;
  logic [AB-1:0] s1_addr;
  logic [13:0] s1_len;
  logic [4:0]  s1_rows;
  logic [5:0]  s1_wb;
  logic [10:0] s1_cl0;
  logic [17:0] s1_elems;

  logic [11:0] s1_nw;
  assign s1_nw = 12'((s1_elems + 18'(s1_addr[3:0]) + 18'd15) >> 4);

  logic    o_valid, o_rd, o_x;
  gb_run_t o_gb;
  rd_run_t o_rdr;
  x_run_t  o_xr;
  logic    push, adv, adv1;

  assign push = o_valid && gb_ready && (!o_rd || rd_ready) && (!o_x || x_ready);
  assign adv  = !o_valid || push;
  assign adv1 = !s1_v || adv;

  assign gb_valid = o_valid && (!o_rd || rd_ready) && (!o_x || x_ready);
  assign rd_valid = o_valid && o_rd && gb_ready && (!o_x || x_ready);
  assign x_valid  = o_valid && o_x && gb_ready && (!o_rd || rd_ready);
  assign gb_run   = o_gb;
  assign rd_run   = o_rdr;
  assign x_run    = o_xr;

  logic emit;
  assign emit       = cand && adv1;
  assign step_ready = (state == S_IDLE);

  // the state after a step's parameter run
  st_t after_p;
  assign after_p = !st.panel_first ? S_BINIT : need_d ? S_D : S_A;

  always_ff @(posedge clk) begin
    if (rst || start) begin
      state   <= S_IDLE;
      s1_v    <= 1'b0;
      o_valid <= 1'b0;
    end else begin
      if (adv) begin
        o_valid <= s1_v;
        if (s1_v) begin
          o_gb.dest       <= s1_dest;
          o_gb.marker     <= s1_marker;
          o_gb.s          <= s1_addr[3:0];
          o_gb.len        <= s1_len;
          o_gb.rows       <= s1_marker ? 5'd0 : s1_rows;
          o_gb.nw         <= s1_marker ? 12'd0 : s1_nw;
          o_gb.wb         <= s1_wb;
          o_gb.init       <= s1_init;
          o_gb.step_last  <= s1_last;
          o_gb.panel_last <= s1_plast;
          o_rd            <= !s1_marker;
          o_rdr.waddr     <= s1_addr[AB-1:4];
          o_rdr.nw        <= s1_nw;
          o_x             <= (s1_dest == DST_B);
          o_xr.marker     <= s1_marker;
          o_xr.rows       <= s1_marker ? 5'd0 : s1_rows;
          o_xr.cl0        <= s1_cl0;
          o_xr.panel_last <= s1_plast;
        end
      end
      if (adv1) begin
        s1_v <= cand;
        if (cand) begin
          s1_dest   <= c_dest;
          s1_marker <= c_marker;
          s1_addr   <= c_addr;
          s1_len    <= c_len;
          s1_rows   <= c_rows;
          s1_wb     <= c_wb;
          s1_cl0    <= c_cl0;
          s1_init   <= c_init;
          s1_last   <= c_last;
          s1_plast  <= c_plast;
          s1_elems  <= c_elems;
        end
      end

      case (state)
        S_IDLE: if (step_valid) begin
          st    <= step;
          if (P == 0 && step.p_load) state <= S_P;
          else if (!step.panel_first) state <= S_BINIT;
          else if ((cfg.afmt == AF_I8B) && step.a_load && (cfg.k != '0) && (step.n_valid > R0))
            state <= S_D;
          else state <= S_A;
        end
        S_P: if (emit) state <= after_p;
        S_D: if (emit) state <= S_A;
        S_A: if (emit) state <= S_BINIT;
        S_BINIT: begin
          logic [4:0] rows_l;   // this lane's planes of the last block
          rows_l = !cfg.split ? cfg.rlast : (P == 0) ? 5'd8 : cfg.rlast - 5'd8;
          blk     <= blk_first;
          j       <= half_start ? 5'd8 : 5'd0;
          t       <= '0;
          tiles_n <= 5'((12'(st.mcc) + 12'd63) >> 6);
          elems_last <= 18'(rows_l) * 18'(cfg.lfull[10:0]);
          state <= S_BINIT2;
        end
        S_BINIT2: begin
          // The chunk's base in B (the walker's) plus this lane's first K
          // block: block P (16 rows of 64 bytes or 16 planes), or for lane 1
          // alone in a split block 0 its plane 8
          logic [AB-1:0] first;
          if (P == 0)          first = st.b_addr;
          else if (half_start) first = st.b_addr + (cfg.pk ? AB'(512) : AB'({cfg.lfull, 3'b0}));
          else                 first = st.b_addr + (cfg.pk ? AB'(1024) : AB'({cfg.lfull, 4'b0}));
          addr_tile <= first;
          addr_blk  <= first;
          addr_run  <= first;
          state     <= (cfg.nblk <= 9'(P) && !half_start) ? S_BM : S_B;
        end
        S_BM: if (emit) state <= S_IDLE;
        S_B: if (emit) begin
          if (c_bdone) state <= S_IDLE;
          if (cfg.pk) begin
            if (!last_blk) begin
              blk      <= to_half ? cfg.blk_l : blk + 9'd2;
              // two blocks of 16 x 64 bytes, or one and a half into the split block
              addr_run <= addr_run + (to_half ? AB'(1536) : AB'(2048));
            end else begin
              blk       <= blk_first;
              t         <= t + 5'd1;
              addr_tile <= addr_tile + (AB'(cfg.k) << 6);   // next tile: 64 x k bytes
              addr_run  <= addr_tile + (AB'(cfg.k) << 6);
            end
          end else if (cfg.contig) begin
            blk      <= to_half ? cfg.blk_l : blk + 9'd2;
            addr_run <= addr_run + (to_half ? planes24 : AB'({cfg.lfull, 5'b0}));   // 24 / 32 planes
          end else begin
            if (j + 5'd1 != r_hi) begin
              j        <= j + 5'd1;
              addr_run <= addr_run + AB'(cfg.lfull);
            end else if (to_half) begin
              j        <= 5'd8;
              blk      <= cfg.blk_l;
              addr_blk <= addr_blk + planes24;
              addr_run <= addr_blk + planes24;
            end else begin
              j        <= '0;
              blk      <= blk + 9'd2;
              addr_blk <= addr_blk + AB'({cfg.lfull, 5'b0});
              addr_run <= addr_blk + AB'({cfg.lfull, 5'b0});
            end
          end
        end
        default: state <= S_IDLE;
      endcase
    end
  end

  assign idle = (state == S_IDLE) && !s1_v && !o_valid;

endmodule
