// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// m8_pkg — shared parameters and descriptor types of the 8-bit MatmulKernel
// (MatmulKernel8, doc/plans/INT8_PLAN.md §10.1).
//
// The read side works in bytes: a 128-bit beat is 16 byte lanes, B elements are
// int8 (one per lane), A rows int8 or int16, the δ plane and the column
// parameters bytes.  The A panel holds 16-bit words (x · 2^(7 - δ), or the int16
// A unchanged), 8 to a 128-bit word, as MatmulKernel's Q8.8 panel.
// ---------------------------------------------------------------------------
package m8_pkg;

  // Data path geometry -------------------------------------------------------
  localparam int E       = 16;         // byte lanes per 128-bit AXI beat = B elements per beat
  localparam int EW      = 8;          // byte
  localparam int BW      = E * EW;     // beat width (128)
  localparam int EA      = 8;          // A-panel elements (16-bit) per 128-bit word
  localparam int AW_EL   = 16;         // A-panel element width
  localparam int AB      = 48;         // byte-address bits of the address arithmetic: addresses below
                                       // 2^48 (the PS ports' 40-bit physical space, SMMU IOVAs)
  localparam int R       = 4;          // A rows per panel = DSP rows per lane
  localparam int RH      = R / 2;      // panel rows loaded by each read port
  localparam int NLANE   = 2;          // lanes = read ports (gmem0, gmem1)
  localparam int ACCW    = 40;         // accumulator width (int8_spec.ACC_BITS; wraps)

  // Accumulators: every DSP keeps ACC_D 40-bit partial sums in LUTRAM, so one
  // plane chunk (a B row segment) is at most ACC_D beats = W_EL elements.
  localparam int ACC_D   = 64;
  localparam int ACC_AW  = 6;
  localparam int W_EL    = ACC_D * E;  // 1024
  localparam int W_EL_LG = 10;

  // A buffer: per lane and panel row, K_MAX / 2 elements as 128-bit words.
  localparam int K_MAX   = 4096;
  localparam int A_D     = K_MAX / 2 / EA;  // 256 words
  localparam int A_AW    = 8;
  // δ table of an A writer: per panel row of its port, K_MAX / 32 blocks.
  localparam int DB      = 32;              // block length (int8_spec.BLOCK)
  localparam int D_D     = K_MAX / DB;      // 128
  localparam int D_AW    = 7;

  // K is split between the two lanes in interleaved blocks of 2^BLK_LG
  // planes (block b goes to lane b % 2).  With an odd number of blocks the
  // last one is split when it has more than 8 planes: planes 0..7 stay with
  // lane 0, planes 8.. go to lane 1 (cfg_t.split), so neither port streams a
  // whole block more than the other.
  localparam int BLK_LG  = 4;

  // Minimum distance (cycles) between two MACs into the same accumulator:
  // LUTRAM read -> CREG -> PREG -> LUTRAM write.
  localparam int DMIN    = 3;
  // Flush of a lane after its step's last issue (cycle t): cmp_cnt counts the
  // step at the end of t + FLUSH + 1.  The last accumulator write lands at
  // the end of t + 5 (m8_lane's pipeline) and the drain reads 3 cycles after
  // its first request at t + FLUSH + 3 at the earliest.
  localparam int FLUSH   = 6;

  // The step / panel handshake counters (awr_cnt, xpf_cnt, cmp_cnt, drn_cnt,
  // prm_cnt, the walker's n_steps) count modulo 2^HS: every pair compared
  // differs by at most 5 (a step queue's 4 entries and the step the drain
  // holds; the barriers keep awr - xpf and cmp - drn in {0, 1}), so the
  // compares decide as the full counts would.
  localparam int HS      = 4;

  // Tap FIFO between the x prefetcher and the MAC array (row sets).
  localparam int TAP_D   = 16;
  localparam int TAP_AW  = 4;

  // Column parameters: 8 bytes per output column, {int32 bias, uint8 shift, 0, 0, 0}.
  localparam int PRM_D   = W_EL;            // records per bank (one chunk's columns)
  localparam int PRM_AW  = 10;

  // AXI engines.  The burst lengths and outstanding counts are declared on the
  // IP's m_axi interfaces (syn/package_ip.tcl); the block design sizes each
  // crossbar slot's acceptance from them, so change both together.
  localparam int RD_FIFO_D  = 512;   // beats buffered per read port
  localparam int RD_BURST   = 64;    // max beats per AR burst (1 KiB)
  localparam int RD_OUTS    = 16;    // AR bursts awaiting their data, per port
  localparam int WR_FIFO_D  = 512;   // beats buffered before AW issue
  localparam int WR_BURST   = 64;    // max beats per AW burst
  localparam int WR_OUTS    = 16;    // AW bursts awaiting their B

  // A formats (register fmt[1:0]) and the gearbox runs' destinations.
  localparam logic [1:0] AF_I8 = 2'd0, AF_I8B = 2'd1, AF_I16 = 2'd2;
  localparam logic [1:0] DST_A = 2'd0, DST_D = 2'd1, DST_B = 2'd2, DST_P = 2'd3;

  // Run descriptor for a gearbox: a contiguous byte range of `rows` rows of
  // `len` bytes starting at byte lane `s` of the first word.  rows == 0 is a
  // marker (no data, one flagged output beat).
  typedef struct packed {
    logic [1:0]  dest;        // DST_A: A rows, DST_D: δ rows -> A writer; DST_B -> MAC lane;
                              // DST_P: column parameters -> drain
    logic        marker;
    logic [3:0]  s;           // first byte's lane in the first word
    logic [13:0] len;         // bytes per row (1..8192)
    logic [4:0]  rows;        // 0..16
    logic [11:0] nw;          // 128-bit words the run spans
    logic [5:0]  wb;          // B: accumulator word of the row's first beat
    logic        init;        // B: the run's first row starts the accumulators
    logic        step_last;   // B: last run of this lane's step
    logic        panel_last;  // B: last run of this lane's panel
  } gb_run_t;

  // Read engine descriptor: nw words from word address waddr.
  typedef struct packed {
    logic [AB-5:0] waddr;
    logic [11:0] nw;
  } rd_run_t;

  // x prefetcher descriptor (B runs only).
  typedef struct packed {
    logic        marker;
    logic [4:0]  rows;
    logic [10:0] cl0;         // lane-local plane of the first row
    logic        panel_last;
  } x_run_t;

  // Step = one (batch slice, panel, column chunk) of the job.
  typedef struct packed {
    logic [AB-1:0] a_addr;    // byte address of A row n_off
    logic [AB-1:0] d_addr;    // byte address of δ row n_off (blocked A)
    logic [AB-1:0] b_addr;    // byte address of the chunk in this batch slice of B (packed: tile c0 / 32; image: column c0 of plane 0)
    logic [AB-1:0] c_addr;    // byte address of C[n_off][c0]
    logic [AB-1:0] p_addr;    // byte address of the chunk's first column parameters
    logic [10:0] mcc;         // columns in the chunk (1..1024)
    logic [2:0]  n_valid;     // panel rows (1..R)
    logic        a_load;      // this step (re)loads the A panel
    logic        p_load;      // this step loads its column parameters (port 0)
    logic        p_bank;      // the parameter bank the step's drain reads
    logic        panel_first;
    logic        panel_last;
    logic        last;        // last step of the job
  } step_t;

  // Job constants, latched at ap_start and derived once.
  typedef struct packed {
    logic [31:0] n, m, batch;
    logic [12:0] k;           // clamped to K_MAX
    logic [1:0]  afmt;        // AF_I8 / AF_I8B / AF_I16
    logic        a16;         // afmt == AF_I16: A rows are 2 bytes an element
    logic        c16;         // C is int16 (else int8)
    logic [13:0] kb;          // bytes of an A row (k or 2k)
    logic [7:0]  kd;          // bytes of a δ row (k / 32)
    logic        pk;          // packed (tile-major) B
    logic [1:0]  lk;          // log2 of the GEMV kernel width (0 = row-major)
    logic [12:0] planes;      // k >> lk
    logic [8:0]  nblk;        // ceil(planes / 16)
    logic [8:0]  blk_l;       // nblk - 1: the last block
    logic [8:0]  blk_l2;      // nblk - 2
    logic [4:0]  rlast;       // planes of the last block (1..16)
    logic        split;       // nblk odd and rlast > 8: the last block is split
    logic [9:0]  bsplit;      // A-panel word (within a row) where the split block starts
    logic        contig;      // image mode, one chunk: planes are contiguous
    logic [35:0] lfull;       // bytes (= elements) per plane (m << lk)
    logic [41:0] p24;         // bytes of 24 planes (24 * lfull): block to plane 8 of the next
    logic [10:0] mc_max;      // columns per chunk
    logic        p_once;      // the column parameters are loaded once for the whole job
  } cfg_t;

  function automatic logic [31:0] umin32(input logic [31:0] a, input logic [31:0] b);
    return (a < b) ? a : b;
  endfunction

endpackage
