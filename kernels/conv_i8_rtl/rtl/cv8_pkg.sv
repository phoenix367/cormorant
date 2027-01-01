// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_pkg — constants and types of ConvKernel8, the 8-bit ConvKernel
// (doc/plans/INT8_PLAN.md §10.3, §10.6, §11.10): 32 input lanes (two chains of
// 16 a pixel and channel pair) over the layout's 16-channel tiles; int8 weights, two output channels
// per DSP48E2; int8 (static or blocked) activations, each 16-term block sum
// shifted by its block's 7 - δ, or int16 activations as two sweeps of byte
// halves; or int16 weights (§11.5, P4) as two int8 planes per tap, the high
// one at 15 - δ (with at most 8 output channels both planes in one instant, on
// a DSP's two fields); or int8 weights blocked like an activation (fmt b6, P4's
// int8 A, §11.11: a shift per 32 bytes of an output channel's weight row, added to
// x's in the accumulating DSPs); 40-bit accumulators, per-channel {bias, shift}
// records, int8 or int16 outputs.  GEMV-shaped jobs stream x through both read ports
// (xs, doc/kernels/CONV_I8_RTL_KERNEL.md).
//
// The tile constants are the platform's kernels.conv bounds (platforms/kv260.json;
// CMakeLists.txt checks them at configure time).  The AXI limits are the HLS
// export's m_axi bus parameters, which syn/package_ip.tcl declares on the IP.
// ---------------------------------------------------------------------------
package cv8_pkg;

  localparam int E    = 8;             // 16-bit lanes per 128-bit word (int16 x and y)
  localparam int EW   = 16;
  localparam int BW   = E * EW;
  localparam int EB   = 16;            // bytes per 128-bit word (int8 x, weights, y)
  localparam int WLW  = 8;             // weight lane width
  localparam int ACW  = 40;            // accumulator lane width (int8_spec.ACC_BITS; wraps)
  localparam int WA   = 44;            // word-address bits of the address arithmetic: byte addresses
                                      // below 2^48 (the PS ports' 40-bit physical space, SMMU IOVAs)

  localparam int TM    = 16;           // tile_m: output channels per tile
  localparam int TMP   = TM / 2;       // grid columns: two output channels per DSP (the packed pair)
  localparam int TIC   = 16;           // tile_ic: input channels per tile (the weight layout's, the line
                                      // buffer's banks, a depthwise sweep's lanes)
  localparam int LH    = 16;           // lanes per MAC chain: the packed pair's 19-bit fields hold 16-term sums
  localparam int LN    = 2 * LH;       // input lanes per instant (grid rows): a lane tile of two tiles,
                                      // two chains a pixel and channel pair (INT8_PLAN §11.10 step 2)
  localparam int MAXK  = 7;            // max_kh = max_kw
  localparam int LBR   = 16;           // max_line_buf_rows (power of two)
  localparam int LBC   = 64;           // max_line_buf_cols (power of two)
  localparam int ACCN  = 65536;        // max_acc_persist_entries
  localparam int MPG   = 4;            // max_m_per_group
  localparam int MAXIC = 1024;         // max_in_ch
  localparam int MAXOC = 1280;         // max_out_ch
  localparam int AWORDS = ACCN / TM;   // accumulator words (TM lanes of ACW bits)
  localparam int MAXMT  = MAXOC / TM;  // m-tiles (80)
  localparam int CHB    = $clog2(MAXOC + 1);   // bits of a channel count inside the contract (11)

  // AXI masters: burst beats and outstanding bursts (the HLS bus parameters)
  localparam int X_BURST = 16,  X_OUTS = 16;
  localparam int W_BURST = 128, W_OUTS = 8;   // the weight loader's own
  localparam int G1_OUTS = 16;         // gmem1's (declared): the weight loader's and the x stream's bursts
  localparam int B_BURST = 256, B_OUTS = 2;
  localparam int Y_BURST = 64,  Y_OUTS = 8;

  // weight cache: per column, 2 banks x MPG tiles x WC_POS positions
  localparam int WC_ROW   = 8;         // >= MAXK
  localparam int WC_POS   = 64;        // >= MAXK * WC_ROW, and >= 2 * W16_MAXPOS
  localparam int WC_WORDS = 2 * MPG * WC_POS;

  // int16 conv weights (fmt b5, INT8_PLAN §11.5): a tap's two planes are two
  // cache positions and two instants of the window, so kh * kw <= W16_MAXPOS
  localparam int W16_MAXPOS = 32;
  localparam int MAXWIN     = 2 * W16_MAXPOS;   // the longest window (>= MAXK * MAXK)

  // blocked int8 weights (fmt b6, INT8_PLAN §11.11, int8_spec.matmul_wblk): a channel's
  // weight row in blocks of two words (32 bytes), a δ byte each at wd + n * wnb + block.  A
  // run of 2 n_pos words takes n_pos δ bytes, which lie in two 16-byte words when
  // n_pos <= WB_MAXPOS; each weight vector carries its block's code 7 - δ (WCW bits) to the
  // cache, the accumulating DSPs add it to x's.  The weight loader keeps up to WB_OUTS
  // bursts in flight (gmem1's declared count: a run is a δ burst and a weight burst).
  localparam int WB_MAXPOS = 16;
  localparam int WB_OUTS   = G1_OUTS;
  localparam int WCW       = 3;                // a weight vector's block code

  // int16 weights rounded on load (fmt b5 + b6, INT8_PLAN §11.11 step 3, int8_spec.w16blk_round): a block
  // of two layout words (32 int16, four beats) becomes two int8 entries at the largest d in [0, 7] whose
  // rne(w / 2^(8 - d)) all lie in [-127, 127] — |w| <= 255 * 2^(7 - d) - 1 (WBR_THRESH(d)) for the
  // block's largest |w|; none fits: d = 0, saturated.  Inside fmt b6's contract (kh * kw <= WB_MAXPOS).
  function automatic logic [16:0] WBR_THRESH(input int d);
    return 17'(255 * (1 << (7 - d)) - 1);
  endfunction

  localparam int DSEG = 256;           // drain segment (pixels per channel run)

  // The x stream (xs, the GEMV geometry: 1 x kw at stride kw, kw in {1, 2, 4}, no
  // padding, rows of whole words): the x loader reads its rows through both read
  // ports into a ring of XS_RING words a channel and hands the engine a pixel
  // group's beat, past the line buffer, in pieces of XS_PIECE words a
  // channel.  An ow-tile's row is at most XS_ROW bytes.
  localparam int XS_RING  = 32;        // the ring: the row buffer's 32 words a bank
  localparam int XS_PIECE = 8;         // words a channel per piece (one burst): four pieces in the ring
  localparam int XS_ROW   = 256;       // bytes of an ow-tile's row (16 words)

  // Job constants (stable from the first sweep on).
  typedef struct packed {
    logic [WA-1:0] x_w, w_w, b_w, y_w, d_w; // 16-byte word addresses (b: the parameter records, d: the δ plane)
    logic [1:0]  xfmt;                 // 0 int8 static, 1 int8 blocked, 2 int16
    logic        x16, y16;             // x / y are int16
    logic        w16;                  // conv weights int16 (fmt b5 alone): two planes per tap, one window
    logic        wblk;                 // conv weights int8 blocked (fmt b6): their δ plane at wd_w, or (wbr) rounded on load
    logic        wbr;                  // fmt b5 + b6: int16 in memory (b5's layout), rounded into int8 blocks
                                      // by the weight loader (no δ plane); the engine sees blocked int8
    logic [WA-1:0] wd_w;               // its 16-byte word address
    logic [11:0] wnb;                  // its bytes per output channel: ceil(ic_tiles * n_pos / 2)
    logic        pr;                   // int16 weights paired (out_ch <= 8): a tap's two planes on one
                                      // DSP's two fields (columns 2m, 2m + 1), one instant a tap
    logic        xs;                   // x streamed past the line buffer (the GEMV geometry)
    logic [1:0]  kwl;                  // log2(kw) (xs: kw in {1, 2, 4})
    logic        yblk;                 // y int8 in blocks of 32 pixels (step 2a), its δ plane at dy_w
    logic        ycblk;                // y int8 in blocks of 32 channels (step 2b), its δ plane at dy_w
    logic [31:0] dy_img;               // the latter's δ bytes of one image: ceil(out_ch / 32) * out_hw
    logic [WA-1:0] dy_w;
    logic [15:0] xpad;                 // a tap outside the input (as an int16 x, or an int8 x * 2^7)
    logic [31:0] d_img;                // δ-plane bytes of one image: ceil(in_ch / 32) * in_hw
    logic [31:0] batch, in_ch, in_h, in_w, out_ch, out_h, out_w;
    logic [31:0] sh, sw, dh, dw, pt, pl;
    logic [2:0]  kh, kw;               // 1..MAXK
    logic        has_bias, dwm;        // depthwise
    logic [31:0] in_hw, out_hw;        // in_h * in_w, out_h * out_w
    logic [31:0] ch_out;               // out_ch * out_hw (one image of y)
    logic [6:0]  m_tiles;              // ceil(out_ch / TM)
    logic [6:0]  ic_tiles;             // ceil(in_ch / TIC): the weight layout's tiles
    logic [5:0]  lt_tiles;             // ceil(in_ch / LN): the sweeps' lane tiles
    logic [5:0]  n_pos;                // kh * kw
    logic [6:0]  n_win;                // instants per window: max(n_pos, 2), 2 * n_pos with int16 weights
    logic [6:0]  wpos;                 // weight words per (output channel, tile) in memory: n_pos, 2 * n_pos (w16, wbr)
    logic [3:0]  reach_h;              // (kh - 1) * dh  (< LBR)
    logic [12:0] row_words;            // out_w * m_tiles accumulator words per output row
    logic [12:0] per_m_words;          // weight words per output channel (standard): wpos * ic_tiles
    logic [3:0]  dw_words;             // ceil(kh * kw / 16) words per channel (depthwise)
    // the y channel pattern (RPU_PLAN §13.2): channel c of the output starts at
    // (c mod y_cn) * y_cs + (c div y_cn) * y_gs elements; dense when the
    // registers are 0 (y_cs = out_hw, no groups)
    logic [31:0] y_cs;                 // elements from a channel to the next in a group
    logic [31:0] y_cs16;               // 16 * y_cs: from an m-tile to the next in a group
    logic [6:0]  y_tpg;                // m-tiles per group (y_cn / 16); 0 = one group
    logic [31:0] y_gs;                 // elements from a group's first channel to the next's
  } job_t;

  // One sweep: (ni, chunk, channel tile, ow-tile, m-group) — the work unit every
  // part of the kernel walks in the same order.
  typedef struct packed {
    logic        load;                 // first m-group of (chunk, tile, ow-tile): input rows are loaded
    logic        seed_bias;            // first input tile: seeds come from the bias
    logic        chunk_first;          // first sweep of (ni, chunk)
    logic        chunk_last;           // last sweep of (ni, chunk)
    logic        par;                  // accumulator buffer of the chunk
    logic        lo;                   // int16 x: the sweep of the low bytes (its pair's first
                                      // sweep takes the high bytes)
    logic [31:0] x_cbase;              // element offset of channel tile ct of image ni in x
    logic [31:0] d_cbase;              // byte offset of its δ block in the δ plane: (ni * nb + ct / 2) * in_hw
    logic [5:0]  ch_valid;             // channels of the lane tile (1..32; depthwise 1..16)
    logic [12:0] coh;                  // output rows of the chunk
    logic [31:0] ih0;                  // oh_start * stride_h - pad_top (signed)
    logic [12:0] ow_start, ow_end;
    logic [31:0] iw_lo;                // first input column the tile loads (clipped)
    logic [6:0]  iw_cnt;               // input columns the tile loads (0..LBC)
    logic [12:0] grp_base;             // first column of the tile's pixel groups (a multiple of NPIX)
    logic [12:0] n_grps;               // pixel groups of the tile
    logic [31:0] iwb0;                 // grp_base * stride_w - pad_left (signed)
    logic [6:0]  mt_base;              // first m-tile of the group
    logic [2:0]  g_n;                  // m-tiles in the group (1..MPG)
    logic [12:0] wrow0;                // accumulator word of (row 0, grp_base, mt_base)
    logic [31:0] w_off;                // weight word offset of the slab's first run
    logic [31:0] wd_off;               // blocked weights: byte offset of its δ run (mt_base * 16 * wnb
                                      // + the lane tile's n_pos bytes per tile pair)
    logic [31:0] y_cbase;              // element offset of (ni, oh_start) in y (+ m * out_hw)
    logic [31:0] dy_cbase;             // byte offset of (ni, oh_start) in a channel-blocked y's δ plane
    logic [12:0] run_len;              // pixels per channel in the chunk (coh * out_w)
  } sweep_t;

  // A finished chunk for the drain: its accumulator buffer and where it goes in y.
  typedef struct packed {
    logic        par;
    logic [31:0] y_cbase;              // element offset of (ni, oh_start) in y
    logic [31:0] dy_cbase;             // byte offset of (ni, oh_start) in a channel-blocked y's δ plane
    logic [12:0] run_len;              // pixels per channel
  } dreq_t;

  // The packed pair (int8_spec.pack_pair / unpack): a DSP multiplies
  // w1 * 2^FIELD + w0 (the weights of channels 2j + 1 and 2j) by a patch lane;
  // the chain's 16 products per field fit FIELD bits (|w| <= 127, |x| <= 128).
  localparam int FIELD = 19;
  localparam int XW    = 9;            // a patch lane: an int8 x, or a byte half of an int16 x
                                      // (the high half rounded: x[15:8] + x[7], in [-128, 128])
  localparam int SCW   = 4;            // a pixel's shift code: its block sum enters at 2^code (0..15:
                                      // an int8 x 7 - δ, its high weight plane 15 - δ; an int16 x 8 / 0)
  localparam int SHW   = 16;           // the code as a one-hot multiplier (the 18-bit B port takes 2^15)
  localparam int COLW  = LN * XW + 3;  // an input column from the x loader: LN lanes, its δ
  localparam int PXW   = LN * XW + SCW;    // a pixel's patch column: LN lanes, its shift code
  // A patch beat is the columns of the build's NPIX output pixels (cv8_core's
  // parameter, doc/plans/CONV8_WIDE_PLAN.md §3): pixel x at [x * PXW +: PXW].

endpackage
