# ConvKernel8: the 8-bit ConvKernel (RTL)

The ConvKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.3),
`kernels/conv_i8_rtl/`.  It is a fork of the int16 RTL ConvKernel
([CONV_RTL_KERNEL](CONV_RTL_KERNEL.md)) with modules `cv8_*`, top `ConvKernel8`, VLNV
`xilinx.com:hls:ConvKernel8:1.0` and driver `xconvkernel8`.

The grid is 1024 MAC/cycle (INT8_PLAN §11.10 step 2; the maintainer's 512 of §8
decision 2 before it): 2 pixels × 16 output × 32 input channels.  Since INT8_PLAN §10.6
it takes two MACs per DSP48E2.  Each pixel and pair of output channels has two chains of
16 DSPs (a packed pair's fields hold 16-term sums only), each with two accumulating DSPs,
whose sums the cascade adds: 576 DSPs.  A sweep takes a lane tile of 32 input channels,
two of the layout's 16-channel tiles ([32 input lanes](#32-input-lanes)).
- **Weights:** int8 in [−127, 127], two channels' weights per DSP: `w1 · 2^19 + w0`
  from the pre-adder (`int8_spec.pack_pair`).  Or int16 (fmt b5, INT8_PLAN §11.5: P4, an
  LLM linear's activation as the conv weight in swapped roles): read as
  `int8_spec.w16_operand`, split into two int8 planes (`w16_planes`, both in
  [−127, 127]), each tap two instants of the window, at half the MAC rate.  Or int8
  blocked like an activation (fmt b6, INT8_PLAN §11.11: P4 with a linear's int8 input
  blocked along K): a δ per 32 bytes of an output channel's weight row, read beside the
  weights, its `7 − δ` added to x's in the accumulating DSPs, at the int8 rate
  ([Blocked int8 weights](#blocked-int8-weights-fmt-b6)).  Or int16 rounded into such
  blocks as they are loaded (fmt b5 + b6, INT8_PLAN §11.11 step 3: P4 with the producer's
  int16 activation, no δ plane) at the int8 rate
  ([int16 weights rounded on load](#int16-weights-rounded-on-load-fmt-b5--b6)).
- **Activations:** int8 (static, or in blocks of 32 channels with a δ plane) as they
  are, the 9-bit patch lanes on the B port.  Each pixel's 16-term sums are shifted by
  its block's `7 − δ` in the accumulating DSPs (`int8_spec`: the block sum enters the
  accumulator shifted).  An int16 x (W8A16) runs as two sweeps per channel tile, its
  high bytes (shift 8) and its low bytes (shift 0), at half the MAC rate.
- **Accumulation:** 40-bit, from a per-channel int32 bias seed; the output is rounded
  half to even by a per-channel shift and saturated to int8 or int16.
- **GEMVs** (P4's roles with a few output channels: the decode linears, the LM head, P·V
  in decode; INT8_PLAN §11.9) stream x through both read ports past the line buffer, and
  int16 weights with at most 8 output channels take a tap's two planes in one instant, on
  a DSP's two fields ([The x stream and the paired planes](#the-x-stream-and-the-paired-planes)):
  about 30 MAC/cycle, 2.2–2.5× before.  Chosen from the geometry; the registers are
  unchanged.
- **Reference:** bit-exact with `inference-scheduler/src/int8_spec.py`.

**Status (2026-12-20):** steps 1, 2a and 2b of §10.3, the area pass of §10.5, the
packed datapath of §10.6, P4's kernel mode (§11.5 sub-step 2: int16 conv weights), the
GEMV path of §11.10 (the x stream, the paired planes) and its step 2 (32 input lanes),
§11.12's timing fixes, the blocked int8 weights of §11.11 step 2 (fmt b6; bitstream
`90bf8db25adc`) and its step 3, int16 weights rounded into blocks on load (fmt b5 + b6;
bitstream `88c703d97c53`).
- **Supported:** inputs int8 (static or blocked) and int16; int8 weights, or int16 ones
  with an int8 x, or int8 ones blocked (fmt b6) — or int16 ones rounded into such blocks on
  load (fmt b5 + b6) — with an int8 x; the per-channel records; static int8 / int16 outputs with the y channel
  pattern; the padding value; int8 outputs blocked along pixels (the attention's P·V, so
  the o_proj input is blocked) and along channels (a CNN conv that only convs read).
- **Verified:** the testbench, the fixtures of the specification, the DSP48E2 check and
  the random gate pass.  Out of context it closes 300 MHz (WNS +0.021 ns) in 29.8 k
  LUT, 49.5 k FF, 71.5 BRAM tiles, 50 URAM and 582 DSP; with 16 input lanes 20.9 k LUT,
  32.9 k FF, 52.5 BRAM tiles and 294 DSP ([Resources and timing](#resources-and-timing)).
  On the board in the 8-bit bitstreams (INT8_PLAN §11.10–§11.12, §11.11 steps 2–3).
- **Not yet:** netlist equivalence (`tools/neteq`).

## Building and testing

```bash
make TestConvI8Rtl            # Verilator testbench (build/kernels/conv_i8_rtl/vl/Vtb)
make TestConvI8RtlWide        # the same of the wide configuration C8_RTL_WIDE (vlw/Vtb,
                              # default -GXB=64 -GNPIX=4 -GPBANK=1 -GCBAL=1: the BCU-1525's,
                              # see Configurations)
ctest -R ConvI8               # TestConvI8Rtl: 86 fixtures + 200 random jobs (~30 s);
                              # TestConvI8RtlWide: the same jobs, the wide configuration;
                              # ConvI8RtlFixtures: the fixtures are int8_spec's;
                              # ConvI8RtlDsp: cv8_mac_chain against Vivado's DSP48E2 model;
                              # ConvI8RtlDriver: the driver's register table vs the RTL
make lint_conv_i8_rtl perf_conv_i8_rtl driver_conv_i8_rtl
make package_conv_i8_rtl synth_conv_i8_rtl xsim_conv_i8_rtl
python3 kernels/conv_i8_rtl/scripts/gen_fixtures.py [--check]   # the fixtures, from int8_spec
```

The testbench takes the int16 kernel's options, plus `CV8_DUMP=1` to print each job and
every output element.  A `--case` geometry's 16th number is `fmt` (in place of
`has_bias`).  Its summary line counts the jobs that took the x stream and the paired
planes (the bench mirrors the kernel's rule) and those with blocked weights.

Every job checks the following:
- every byte of the y region against the C++ oracle `tb/verilator/cv8_ref.h` on the same
  DDR image, so the poisoned bytes outside the planes must stay untouched;
- on a fixture, the oracle against the specification's y;
- the AXI protocol on every port;
- that a job outside the contract (or of zero size) writes nothing.

## Interface contract

**Unchanged from ConvKernel:** the ports (except s_axi_ctrl's address: 9 bits since
fmt b6's `wd` at 0x100), the register map up to 0xD8, the y channel pattern, the geometry
contract, the sweep order and the m_axi bus parameters, except gmem1's: 16 outstanding reads (`G1_OUTS`, `syn/package_ip.tcl`), for the weights and,
since the x stream, half of a GEMV's x; the weight loader alone keeps 8.  The block
design sizes gmem1's crossbar slot from it, so a bitstream with this IP takes the new
count on its upgrade.

**New registers:**

| offset | register |
|---|---|
| 0xE0 | fmt: b1:0 x (0 int8 static, 1 int8 blocked, 2 int16), b2 y int16, b3 / b4 y int8 blocked along pixels / channels (b2 over b3 over b4), b5 conv weights int16, b6 conv weights int8 blocked (with b5: int16 rounded into blocks on load) |
| 0xE8 | xpad: a tap outside the input, as the accumulator sees it.  An int8 x: its byte · 2^7, 0 or −128 · 2^7 = −16384 for an offset (unsigned, `u − 128`) static x (the byte is bits 14:7; bits 15 and 6:0 are ignored); an int16 x: any value |
| 0xF0 / 0xF4 | d: the δ plane of a blocked x |
| 0xF8 / 0xFC | dy: the δ plane of a blocked y |
| 0x100 / 0x104 | wd: the δ plane of blocked weights (fmt b6 alone; not read with b5), 16-byte aligned |

The map passes 0xFF with `wd`, so the AXI-Lite address is 9 bits; an IP of the 8-bit map
(bitstreams before this one) decodes 0x100 as ap_ctrl, so a driver writes `wd` only for a
fmt b6 job, and only where the bitstream has the mode.

`bias` (0x28) now addresses the per-channel parameter records, which are always read;
`has_bias` (0xB8) is ignored.

**Layouts:**
- **x:** NCHW, int8 or int16.
- **δ plane:** one byte (low 3 bits) per (pixel, 32 channels), `[N][ceil(C/32)][H][W]`.
- **Weights:** int8.
  - Standard: `[out_ch][ic_tiles][kh][kw][16]`, so a kernel position is one 16-byte beat,
    with the lanes past in_ch 0.
  - Depthwise: `[out_ch][roundup(kh·kw, 16)]`.
  - int16 (fmt b5): the standard layout of 2-byte little-endian elements, so a position is
    two beats (lanes 0–7, then 8–15) and an output channel `2 · kh · kw · ic_tiles` beats.
  - Blocked int8 (fmt b6): the standard layout; an output channel's row of
    `ic_tiles · kh · kw` words in blocks of two words (32 bytes), the last one a word when
    the count is odd.  The δ plane at `wd` is `[out_ch][wnb]` bytes (low 3 bits),
    `wnb = ceil(ic_tiles · kh · kw / 2)` (`int8_spec.wblk_blocks`); weight (c, khi, kwi)
    is in block `((c / 16) · kh · kw + khi · kw + kwi) / 2` (`wblk_block_index`).  P4's A
    row-major `[N][K]` (K a multiple of 16 kw) is that layout, so a block is 32
    consecutive k and the plane is `[N][ceil(K / 32)]`, a blocked activation's.  The plane
    is read in 16-byte words (a row's last word may be read past the plane).
- **Parameters:** 8 bytes per output channel, `{int32 bias, uint8 shift, 0, 0, 0}`.  The
  bias is the accumulator's seed: it includes the offset of an unsigned x
  (`int8_spec.offset_bias`).
- **y:** NCHW, or with the y channel pattern, int8 or int16.  Only y's bytes are written.
- **A blocked y** (fmt b3, int8): every 32 consecutive pixels of a channel's plane share a
  shift d.  Its byte is at `dy + e / 32`, e being the block's first element in y, so the
  δ plane follows y's layout at 1/32 resolution.
  - For the attention's P·V merged into `[T][H·HD]` by the y pattern, that is
    `[T][H·HD/32]`: MatmulKernel8's A layout for the o_proj.
  - The contract: every shift ≥ 8; every plane's start (`y_base`), and every chunk's
    first pixel (out_w), a multiple of 32.  A plane's last block may be short.
- **A y blocked along channels** (fmt b4, int8): the 32 channels of a pixel share d.
  - Its δ plane is `[N][ceil(out_ch / 32)][H][W]` bytes at dy, the layout a blocked x
    takes, so the next conv reads it as is.
  - A last block of fewer channels takes d from those channels.
  - The contract: every shift ≥ 8; y dense (the y channel pattern is outside the
    contract: the job writes nothing).

**Arithmetic:**

    x'  = x · 2^(7 − δ)  (blocked int8)  |  x · 2^7  (static int8)  |  x  (int16)
          xpad for a tap outside the input
    w   = the int8 weight  |  w16_operand(w) (int16, fmt b5): saturated to
          [−32 639, 32 639], a low byte 0x80 read one higher  |  max(w, −127) ·
          2^(7 − δw) (blocked int8, fmt b6: wblk_operand, δw its block's)
    acc = bias + Σ_taps x' · w             (40 bits, wrapping)
          computed as Σ_instants 2^code · Σ_16 lanes x · w: code = 7 − δ (int8), or
          8 and 0 for an int16 x's bytes hi = x[15:8] + x[7], lo = sext(x[7:0]);
          int16 weights: per tap the plane hi = w[15:8] + w[7] at code 15 − δ, then
          lo = sext(w[7:0]) at 7 − δ (int8_spec.w16_planes; a padded tap 15, then 7);
          blocked weights: code = (7 − δ) + (7 − δw), 0..14, each 16-term chain sum at
          its own (int8_spec.matmul_wblk)
    y   = sat(rne(acc / 2^s))              (per output channel; s ≤ 39, a larger one acts as 40)
    blocked y: per block (32 pixels of a channel, or 32 channels of a pixel, each
               at its own s), d = the largest d in [0, 7] at which every
               rne(acc / 2^(s − d)) fits int8 (none: 0, saturated);
               y = sat(rne(acc / 2^(s − d))) — int8_spec.requant_blocked

A depthwise conv sums each channel's own taps.  Its x is best static: a per-channel
exponent folds into the channel's shift (`dwc`, INT8_PLAN §9.7).

**int16 weights (fmt b5)** need an int8 x (static or blocked), a standard conv and
`kh · kw ≤ 32` (W16_MAXPOS: the window's 2 · kh · kw instants and cache positions within
64); a job outside that writes nothing.  The other fmt bits keep their meaning.  An
offset (unsigned) x's 128 · Σ w · 2^7 would in general not fit the int32 bias at 16-bit
weights; P4's x, the LLM weight image, is signed.

### int16 weights rounded on load (fmt b5 + b6)

INT8_PLAN §11.11 step 3 (the maintainer's choice of design: the consumer rounds, not the
producers): P4's A is the producer's int16 activation, as for fmt b5, and the weight loader
rounds it into fmt b6's int8 blocks as it reads it — no δ plane in memory, no producer
change.
- **The contract:** fmt b5 and b6 set; fmt b6's otherwise (an int8 x, a standard conv,
  `kh · kw ≤ 16`); the weights in the int16 layout (fmt b5's); `wd` is not read.  Outside
  it the job writes nothing.
- **The arithmetic** (`int8_spec.w16blk_round`, `matmul_w16blk`): per output channel and
  block of two layout words (32 int16 of the row; a run's lone last word a block of its
  own: the specification's short last block), d is the largest in [0, 7] with every
  |w| ≤ 255 · 2^(7 − d) − 1 (the thresholds 32639, 16319, ..., 254: rne(w / 2^(8 − d)) then
  lies in [−127, 127]), or 0 where none is (|w| > 32639: saturated); each weight becomes
  `q = sat127(rne(w / 2^(8 − d)))` with the code `7 − d`, as fmt b6's weight and δ byte
  would be.  The value `q · 2^(7 − d)` is A at the base e − 8 times 2^7, so in P4's roles
  the records' shift is S − 1 (S = max_j e + f_w[j] − f_out[j]) and x's δ_j are fmt b5's.
- **The loader** (`cv8_wload`, 8 stages, an entry every second beat): r1 the beat, r2 its
  8 lanes' |w| (17 bits), r3 the block's maxima per lane and its first three beats held; at
  the block's last beat (beat 3, or the run's last) k1–k3 the maximum over the lanes, k4 d
  from the thresholds; then the word's 16 lanes rounded (a shift by 7 − d keeping the half
  bit, the sticky bits below it, ties to even) and pushed with `~d`, the block's second word
  the next cycle.  A run reserves half its beats of FIFO credit; no δ bursts.
- **The rate:** the engine's int8 one (one instant a tap); the A read is fmt b5's (two
  bytes an element).  A P4 call re-reads A once per chunk of output rows (65 536
  accumulators: 4096 / (out_w · m_tiles) rows), so at many rows the int16 A's bytes
  bound it, not the MACs: base's q (K = M = 416) at kw 2 takes 32 591 / 53 015 / 114 772 /
  378 430 cycles at 128 / 256 / 512 / 1024 rows (Verilator, ideal memory), fmt b6's int8 A
  248 282 at 1024.  The scheduler splits such calls into row pieces
  (`matmul_conv8.row_pieces`).

### Blocked int8 weights (fmt b6)

INT8_PLAN §11.11: the transformer models' linears take int8 activations blocked along K.
In P4's roles (`matmul_conv8`: C[N][M] = A[N][K] · B[K][M], A the conv weights, B's int8
image x) a blocked A is a weight blocked like an activation.
- **The contract:** int8 weights (b5 clear), an int8 x (static or blocked), a standard
  conv, `kh · kw ≤ 16` (WB_MAXPOS: a run's δ bytes within two words); outside it the job
  writes nothing.  The y modes, the records, the padding and the x stream are unchanged.
  An offset (unsigned) x would need 128 · Σ w' · 2^7 in the int32 bias; P4's x is signed.
- **The arithmetic** (`int8_spec.matmul_wblk`): `w' = max(w, −127) · 2^(7 − δw)`, an
  element −128 read as −127 (`wblk_operand`: the packed pair's weights are [−127, 127]; a
  producer that writes [−127, 127] is read as written).  Every 16-term chain sum lies in
  one block of either operand (a lane tile's chain A is a layout tile, a tap; its block
  is a word pair), so it enters the accumulator at `(7 − δx) + (7 − δw)`, 0..14: the
  accumulator is at `f_x + f_w + 14`.
- **The combined shift** needs no cap: 14 is within the one-hot's 16 codes (2^14 on the
  18-bit B port, |S · 2^14| < 2^33).
- **Headroom:** |x'| ≤ 128 · 2^7 and |w'| ≤ 127 · 2^7, so K · 2^28 bounds the sums.  The
  40-bit accumulator cannot wrap for K ≤ 2064 (`int8_spec.WBLK_K_SAFE` = 2048).  Above
  it the actual weights decide: `int8_spec.ablk_acc_bound(B, δ)` per output column
  (every A element at ±127 with d = 0) plus |bias| below 2^39, which the scheduler checks
  per call (a column of Gaussian-like int8 weights, mean |q| about 25, gives 2^37.6 at
  K = 4096; a column of ±127 would not pass).  The kernel wraps exactly as the
  specification does either way.
- **P4's mapping** (K a multiple of 16 kw, so A row-major is the layout and a block is 32
  consecutive k; any kw — at kw ≥ 2 a lane tile's two chains, and at kw = 4 its taps,
  take different blocks, each at its own code; kw = 1 too, at half rate as ever: a 1 × 1
  window takes two instants): the call is today's P4 call with
  - the conv weights A's int8 bytes `[N][K]` (one per element, not two), fmt b5 clear and
    b6 set: fmt = 1 | 4 | 64 = 69 for int16 C (65 for int8 C);
  - `wd` = A's δ plane `[N][ceil(K / 32)]` (the producer's, as MatmulKernel8's A plane);
  - x, its δ plane and the features' δ_j = 7 − (S − sh_j) unchanged;
  - the records' shift S + 7 (S = max_j sh_j, sh_j = e_A + f_w[j] − f_out[j], e_A A's
    base exponent): the spread within 7 as before, and 0 ≤ S + 7 ≤ 39, so S may be as
    low as −7;
  - its value: `int8_spec.matmul_ablk(A, e_A, d_A, B, f_w)` then `requant` at each
    column's g − f_out — the kernel's accumulator is that one's times 2^(7 − δ_j).

## Configurations

Four parameters of `ConvKernel8` (and `cv8_core`), [CONV8_WIDE_PLAN](../plans/CONV8_WIDE_PLAN.md):

| Parameter | Meaning | KV260 (default) | BCU-1525 |
|---|---|---|---|
| `XB` | bytes a beat on gmem0, gmem1 and gmem3 (16, 32 or 64; gmem2 stays 16) | 16 | 64 |
| `NPIX` | output pixels a grid instant (a power of two, 2 to `XB / 4`) | 2 | 4 |
| `PBANK` | an accumulator bank per pixel (1) or one shared bank (0) | 0 | 1 |
| `CBAL` | chunks of equal height (1) or the largest first (0) | 0 | 1 |

`NV = XB / 16` follows from `XB`: the weight loaders and the engine's fill streams.

- **`NPIX`.**  The grid is `NPIX` pixels × 16 output channels × 32 lanes (`NPIX · 512`
  MAC a cycle; `NPIX · 288` DSPs).  A sweep's pixels go in groups of `NPIX` (its
  `grp_base` / `n_grps`; an ow-tile of at least `NPIX` pixels is a multiple of it); the
  line buffer has a copy per pixel; the x stream's beat is `NPIX` columns of one
  16-byte part of a word (`NPIX · kw ≤ 16`).
- **`PBANK`.**  With one bank (0) the engine seeds pixel x at window position x and
  stores it x cycles after pixel 0, so a window is at least `NPIX` instants: 1 × 1 convs
  and kw 1 GEMVs take `NPIX` instants a tap.  With a bank per pixel (1) each pixel has
  its own pair of accumulator buffers (`NPIX` × the UltraRAMs): every pixel seeds at the
  window's first instant and all store in the same cycle, so a window is `n_pos`
  instants (twice that for unpaired int16 weights).  The words keep their addresses
  (column c's in bank c mod `NPIX`: a sweep's pixel groups start at multiples of
  `NPIX`); the drain follows the column of each pixel it reads (`d_bank`).  A window of
  one instant reads the replay file the cycle its beat is written: the engine takes it
  from the write.
- **`XB`.**  The registers, the DDR layouts and the 16-byte alignment contract do not
  change.
  - **x (gmem0):** the x loader reads `XB`-byte beats.  The x stream reads `XB`-byte
    words where x, its rows (`in_w`) and a blocked x's δ plane are on `XB`-byte
    boundaries, and at `XB` > 16 takes up to one m-group (4 m-tiles, where `XB` 16 takes
    one, or two with int8 weights and kw > 1); otherwise the line buffer reads the job.
    A line buffer run is the beats that cover it, its first column at the run's byte
    offset in the first beat (`h_shift`, `LXB` bits); the emitter's position is {beat,
    16-byte part, byte}.
  - **Weights (gmem1):** `NV` weight loaders, each with a fill stream in the engine.
    Output channel m1 is loader (m1 / 2) mod `NV`'s (paired int16 weights: m1 mod `NV`),
    so weight-cache column c is written by fill stream (c / 2) mod `NV` alone; a slab is
    filled when every stream is done.  `cv8_rdn` puts the loaders' 16-byte-word bursts
    (the covering beats) and the x stream's odd-channel beats on one AR channel, round
    robin, and hands each loader its words from a FIFO of 32 beats, one a cycle: the
    loaders together take a beat a cycle.
  - **y (gmem3):** the drain reads `min(NPIX, XB / 16)` pixels a cycle (with `PBANK`;
    one without), its transposer has `XB` byte banks and its emitter hands the y writer
    `XB`-byte words, which it writes with byte strobes on the run's lanes.
- **`CBAL`.**  A job whose output rows take several chunks and whose output channels take
  more than one m-group splits them into chunks of equal height, `ceil(out_h /
  ceil(out_h / per))` rows (`per` the largest chunk the accumulators hold; two divisions,
  state `T_BAL`).  Otherwise the last chunk is the remainder; the other m-groups then
  re-read x for a short chunk at the full chunk's cost.

## Architecture

The int16 kernel's structure ([CONV_RTL_KERNEL](CONV_RTL_KERNEL.md) §2), with these
differences:
- **Sequencer (`cv8_core`).**  A sweep also carries `d_cbase = (ni · ceil(in_ch/32) +
  ct/2) · in_hw`, the δ block of its channel tile.  The weight words per output channel
  are `wpos · ic_tiles` (`wpos` = n_pos, one beat a position, no half tiles; int16
  weights 2 · n_pos); depthwise packs 16 positions to a beat.  An int16 x takes two sweeps
  per channel tile, the second (`lo`) seeded from the first's sums and reading the same
  rows and weights again.  int16 weights change no sweep: the window is 2 · n_pos
  instants (`n_win`).  Blocked weights add `wd_off`, the byte offset of the slab's first
  δ run: `mt_base · 16 · wnb` by increments of `mtpg · wnb · 16` per m-group (no
  multiplier: mtpg ≤ 4), plus the lane tile's `n_pos` bytes per lane tile.
- **x loader (`cv8_xload`).**
  - Runs count bytes.
  - A blocked x's row adds one run of in_w δ bytes, the lane tile's block, into a 33rd
    row buffer.
  - The emitter takes each column's raw values (32 int16 lanes, or 32 bytes and the
    column's δ) into a register, then 9-bit lanes and the δ into the output register:
    an int8 x as it is, an int16 x as the sweep's byte half (`lo = sext(x[7:0])`,
    `hi = x[15:8] + x[7]` in [−128, 128]).  The two stages stall together.
- **Patch producer (`cv8_patch`).**  The line buffer holds the 9-bit lanes, bank 0 also
  the column's δ.  A beat carries per pixel its 32 lanes and a 4-bit shift code: `7 − δ`,
  or 8 / 0 for an int16 x's sweeps.  A tap outside the input takes `xpad` (an int8 x's
  byte, or the int16 xpad's half of the sweep), applied by a mux after the RAMs' output
  registers, with code 7; its flag travels one stage behind the zero mask, so both meet
  the word.
- **Weight loader (`cv8_wload`):** every beat is one 16-lane entry of the vector FIFO.
  int16 weights: a position's first beat (lanes 0–7) is held as its two planes; at its
  second beat the high plane's 16 lanes are pushed, the low plane's the cycle after.  The
  operand rule is per lane on the bytes (`h = w[15:8]`, `l = w[7:0]`): h = 0x7F with
  l ≥ 0x80 gives (127, 127), h = 0x80 with l ≤ 0x80 gives (−127, −127), else
  (h + l[7], l = 0x80 ? 0x81 : l) — equal to `w16_planes` on all 65 536 values.
  Blocked weights (fmt b6): each run (channel, lane tile) is a δ burst, then its weight
  burst.  The run's words `w .. w + len − 1` of the row (`w = 2 · n_pos` per lane tile)
  take the δ bytes `w / 2 ..`: n_pos of them (a lone tile ceil(n_pos / 2)), in one or two
  16-byte words — two one-word bursts where they straddle 4 KiB.  The run queue carries
  the δ words' count and the bytes' offset; the δ words' low 3 bits a byte are held, and
  weight beat b of the run goes into the vector FIFO with its block's code `7 − δ`
  (byte b / 2 of the run) beside its 16 lanes (131 bits: the FIFO's two RAMB36 had the
  room), −128 read as −127.  The loader keeps up to 16 bursts in flight (gmem1's
  declared count; a run is two), 8 otherwise.  Other jobs push code 0.
- **Parameters (`cv8_bias`).**  The records are read in bursts of at most 256 beats that
  never cross 4 KiB, at most 2 in flight.  Two RAMs of one word per m-tile, each eight
  lane pairs:
  - the 32-bit biases (the engine's seeds): eight 64 × 128 block RAMs (INT8_PLAN §10.7),
    read through their address registers with the LUTRAMs' latency;
  - the 6-bit shifts (the drain's): LUTRAMs.
- **Engine (`cv8_engine`).**
  - Weight-cache lanes are 8 bits: four 64-bit RAMs per channel, each a chain A group
    (lanes 4k..4k + 3) beside the same chain B group (16 + 4k..); channels 2j and 2j + 1
    feed grid column j.  Group k of a channel is read 4k cycles late and lane 4k + r of
    either chain passes r registers (every weight lane at E + (l mod 16) − 1).
  - **int16 weights:** a tap p is two instants of the window, its high plane at 2p and
    its low plane at 2p + 1, and two cache positions, the same linear index (address
    `{bank, tile, 2p + plane}` instead of `{bank, tile, khi, kwi}`; the fill writes in
    that order).  Tile 0 takes the tap's patch beat at 2p and pops it at 2p + 1; the
    replay file is written at both, so tiles 1..G−1 read it as before.  The high instant
    ORs 8 into the pixels' codes (an int8 x's code is ≤ 7) at I + 3.  Pixel 1 still seeds
    at position 1 (`PBANK`: every pixel at 0), and the window's sums are stored once: no
    accumulator round trip.
  - **Blocked weights:** the fill writes a cache word's codes beside its lanes, chain A's
    from the first tile's vector (kept in the holding buffer), chain B's from the
    second's (a lone tile: 0); they are 6 bits in the last group's RAM of the column
    (64 of 72 bits used before), read at I + 17 and delayed to I + 21.  Every
    accumulating DSP (pixel x, column c, chain h, field k) takes its own one-hot: x's
    code (NG copies at I + 21, field 1's plus 8 when paired) plus channel 2c + k's chain-h
    code at I + 22, `2^code` at I + 23 = SHT, 64 of them.  Other jobs have codes 0, so
    each one-hot is the pixel's `2^code` at the same cycle as before.
  - The patch lanes (9 bits) reach the 8 grid columns through the int16 kernel's trees.
  - Each pixel's shift code rides the patch beat to a delay line, becomes the one-hot
    `2^code` (16 bits: codes 0–15; blocked weights add theirs per DSP) and reaches chain
    B's accumulating DSPs at E + 17, chain A's at E + 18.
  - Seeds are the sign-extended bias or the stored sums, read 19 cycles after the issue
    from the control delay line so that they reach chain B's accumulating DSPs' C ports
    at E + 19.  The accumulator buffers are 640 bits (16 × 40) a word; with `PBANK` a
    pair per pixel, read at once (each pixel's word on its own C ports) and written in
    the same cycle.
- **MAC chain (`cv8_mac_chain`): the packed pair,** two chains of it per pixel and
  output pair since §11.10 step 2 ([32 input lanes](#32-input-lanes)).
  - 16 DSPs a chain: the patch lane on B, `w0` on A and `w1 · 2^19` on D, the pre-adder's
    sum times the lane, summed down the cascade: `P = S1 · 2^19 + S0`.  With weights in
    [−127, 127] and lanes in [−128, 128] both 16-term sums fit 19 bits.
  - Two accumulating DSPs take the fields apart in their pre-adders (`S0 =
    sext(P[18:0])`; `S1 = P[37:19] + P[18]`, the low field's borrow), multiply by the
    one-hot `2^code` on B (up to 2^15 on the 18-bit signed port: |S · 2^code| < 2^34),
    each of the four its own (`sha`, `shha`, `shb`, `shhb`: chain A's and B's fields;
    chain A's registered here a cycle later).
    Chain B's add the seed on C (its register's reset zeroes it unless the pixel seeds
    now) and pass the sum on PCOUT; chain A's add it (PCIN) and sum a window's instants
    (W = P).
  - Splitting, shifting and accumulating cost no fabric logic.  `ConvI8RtlDsp` checks the
    DSP48E2 primitives against the behavioural model and a scalar model every cycle.
- **Drain (`cv8_drain`).**
  - The fill reads a pixel's 16 channels and hands the requantizer eight at a time (the
    second half from a held word).  A tile with more than 8 valid channels still takes
    two cycles a pixel.
  - The shifts travel with the request.
  - The requantizer rounds the floor:
    1. the guard bit `acc[s−1]` and acc's trailing zeros;
    2. the sticky bit (`acc[s−2:0] ≠ 0`: the trailing zeros below s − 1);
    3. the arithmetic shift, its low 16 bits only, and `u = L(acc) + s`, L the leading
       sign bits: the floor's bits from j up are all equal iff `u ≥ 42 − j`;
    4. `+ r`, `r = guard & (sticky | floor[0])` (half to even), and saturation: int8
       when `u ≥ 35`, int16 when `u ≥ 27`, the top plus one saturating to the top (no
       wide compares, no rounding mask).
  - The scan's fit at d, `t >>> (7 − d) ∈ [−257, 254]`, is `u ≥ 26 + d` and a 10-bit
    window of the shifted value in range.
  - A byte transposer of 16 banks at `{buffer, channel, word}`.  Byte b of channel
    m1's run is in bank `(m1 + b) mod 16` (int8) or `(2 (m1 mod 8) + b) mod 16` (int16).
  - The emitter rotates each word onto the run's byte alignment in y.
  - **A blocked y** reads each segment twice:
    - **Scan pass:** its groups take the floor shift s − 8 through the requantizer, which
      then marks each element's largest fitting d.  From `t = floor(acc / 2^(s − 8))`,
      d fits when `−257 · 2^(7−d) ≤ t ≤ 255 · 2^(7−d) − 1`.
    - Each element's fits are a mask, bit d − 1 for a fit at d.  The per-(channel,
      block) AND of the masks gives `bkd[buffer][channel][block]` (2 × 16 × 8 × 3 bits),
      the mask's top bit.  An element that fits at no shift makes the block's d 0.
    - **Output pass:** it starts 12 cycles after the scan's last read, once the scan's
      last groups have landed, and rounds at s − d.
    - The emitter follows each channel's y run with its δ run, the segment's block bytes
      at `dy + e / 32`; the y writer takes the base from the run's `dl` flag.
  - **A y blocked along channels** takes the m-tiles in pairs (a block is two tiles).
    Per segment the fill runs the scans of both tiles, then their output passes.
    - **The scans** turn each element's fits into a mask, bit d − 1 for a fit at d.
      A fit at d implies one at every smaller d, so the AND of the masks is the
      block's, and its top bit is the block's d.
    - **The pixel masks:** a scan group's AND over its valid lanes is ANDed into
      `pm[bank][pixel]`: sixteen 32-entry lane RAMs, each doing its own read-modify-write
      at stage 10.  The pixel's first group starts the entry.
    - **The output passes** read the pixel's d at stage 3 and round at `s − d`.
    - **The δ run:** after the pair's second output pass the emitter writes the segment's
      bytes, one per pixel, from the lane RAMs, 16 pixels a word.
    - **Two banks** alternate by segment; a scan waits until its bank's δ run is out.
- **y writer (`cv8_ywriter`):** runs and lanes in bytes, a strobe per byte.

### 32 input lanes

INT8_PLAN §11.10 step 2 doubles the grid along the reduction dimension; the registers,
the DDR layouts, the m_axi parameters and the platform's `kernels.conv` bounds
(`tile_ic` 16: the weight layout's tile) are unchanged.
- **Lane tiles (`cv8_core`):** a standard sweep takes a lane tile of LN = 32 input
  channels, two of the layout's tiles: x offsets in steps of 32 channels, one δ block a
  lane tile, the weight offset in steps of two tiles' words, `ch_valid` up to 32 (the
  last lane tile may hold one tile or part of one).  A depthwise sweep keeps its
  16-channel m-tile on lanes 0–15.  An int16 x still takes two sweeps per lane tile.
- **The weight loader** reads a channel's two tiles as one run (they are adjacent in the
  layout): 2 · wpos beats, at most 128 = W_BURST.
- **The fill (`cv8_engine`)** writes a channel's first tile's vectors into a 64-entry
  holding buffer (LUTRAM) and each of the second's with its position's first-tile vector:
  one 32-lane cache word.  A lone tile fills lanes 0–15.  The fill's rate is unchanged
  (one vector a cycle), so a weight-bound job is as fast as before.
- **The weight cache:** each column's four groups are 64 bits, a chain A group beside the
  same chain B group (both chains take their weight lanes at the same times): a RAMB36
  each in the block-RAM half (+16 tiles), one UltraRAM each in the other, as before (no
  new UltraRAM: a 512 × 64 group fits one).
- **The chains (`cv8_mac_chain`):** chain A (lanes 0–15) keeps the 16-lane chain's
  timing; chain B (lanes 16–31) runs a cycle ahead.  Its DSPs have no AD register, so its
  weight lanes arrive with chain A's and its patch lanes a cycle earlier.  Chain B's
  accumulating DSPs add the seed (C) and pass their products (PCOUT) to chain A's, which
  take them on PCIN and sum the window: the sums leave at E + LH + 6, as before.  The
  shifts reach chain B a cycle earlier (and chain A's a register later), the seeds too
  (the seed read a cycle earlier).
- **The patch trees:** a chain B lane's tree taps the root a stage earlier.
- **The line buffer (`cv8_patch`):** sixteen banks of two lanes (c and c + 16, 18 bits:
  still a RAMB18 each; bank 0 also the δ).  The zero mask is per pixel: the loader writes
  the lanes past the lane tile's channels as zeros.  The padding value stays per lane.
- **The x loader (`cv8_xload`):** 33 row-buffer banks (32 channels and the δ), a 32-lane
  column a cycle, the column FIFO 291 bits wide.  The x stream reads 33 runs a piece
  (the even channels on gmem0, the odd ones on gmem1, the δ run on each by turns): its beats are 64 bytes, one
  every second cycle at 32 bytes a cycle, so a GEMV keeps its rate.  A whole piece of 33
  runs must land before its beats go, so a sweep of more than 16 channels that one
  8-word piece would hold (at most 8 words a channel) is read in two 4-word pieces: the
  emitter starts on the first while the second lands.  Other sweeps keep 8-word pieces:
  with 4-word ones, 16 outstanding bursts of 4 beats keep too few beats in flight, and
  the GEMVs came out 2–5 % slower at the bench's random timing (4-word pieces for every
  sweep that fits the ring, the first rule tried, left five small stream fixtures 2–5 %
  slower than step 1 there, averaged over 8 seeds).

### The x stream and the paired planes

A GEMV in P4's roles (an LLM linear's one activation row as the int16 conv weights, the
weight image as x: [K/kw][H][W], every column used once) ran at 12.4 MAC/cycle with ideal
memory.  Measured, the x path bound it, not the issue: int8 conv weights (one instant a
tap) took the same 73 k cycles as int16 ones for 576 → 1536.  The x loader keeps one row
in flight against the read latency (two row-buffer halves, a row of 64 columns), about
12 bytes a cycle; the line buffer takes a column a cycle.  The two instants of an int16
weight's tap would have capped it at 16 next.  Two changes, both chosen by `cv8_core`
from the job's registers:

**The x stream (`cv8_xload`, `j.xs`).**
- **When:** a standard conv, 1 × kw with kw ∈ {1, 2, 4} at stride (1, kw), dilation 1, no
  padding, stride_h 1, `in_w` a multiple of 16 (x and d are word addresses, so every row
  run starts on a word), `out_w · kw ≤ in_w`, `out_h ≤ in_h`, an int8 x, and the engine
  taking a beat at least every second instant: one m-tile, or two with int8 weights and
  kw > 1.  Where a beat serves more instants (more m-tiles, unpaired int16 weights) the
  line buffer keeps up, and the weight slabs would share gmem1 with x for nothing
  (measured: up to 0.7 % slower).  Any other job runs as before, cycle for cycle.
  With ports of `XB` > 16 (Configurations) it takes up to one m-group: the line buffer's
  column a cycle is below a wider grid's `NPIX` pixels.
- **The ow-tile** is the output row, or 256 bytes of the input row (64 / 128 / 256 pixels
  at kw 4 / 2 / 1); `owpt` is 9 bits.
- **The ring:** the row buffer's 17 banks of 32 words, one ring.  A sweep's rows are one
  span a channel when the tile is the whole input row, else a span a row.  A span is read
  in pieces of up to 8 words: a burst per channel and the δ run, each split at 4 KiB.
  - The even channels go to gmem0, the odd ones to gmem1 through the core's arbiter.
  - The δ run alternates between the ports by piece, so each port carries 8.5 runs a
    piece of 17.  gmem1's δ beats wait in a 16-deep FIFO for the δ bank's write port,
    which gmem0's take first.
  - A piece is requested when 8 ring words are free: four pieces in the ring.  With
    16-word pieces (two) the next one was requested only as the emitter entered the
    last, and the emitter waited for it (79 % busy).
  - It is readable once both ports have written all its beats: per-port running beat
    counts against the targets the issuer queued with the piece.
- **The emitter** walks (row, pixel pair p, tap t): the beat's columns are 2p·kw + t and
  that + kw.  They lie in one word, since 2·kw divides 16: one read a bank, two bytes out
  (the int16 lane's high-byte mux takes pixel 1's), a beat a cycle.  The words before the
  beat's are free again.  The beats go into the patch FIFO; `cv8_patch` passes the
  sweeps through.  Lanes past the tile's channels are zero; an odd tile's last pixel 1
  reads the rest of its word (the engine never stores it).
- **gmem1 (`cv8_core`):** without the stream the weight loader drives it as before.  With
  it one AR register takes the weight loader's request first, then the x loader's, at
  most `G1_OUTS` = 16 bursts in flight, and a FIFO of the bursts' owners routes the R
  beats (one ID: they return in AR order).
- **Rate:** two words a cycle, 32 bytes: a beat (2 pixels × 16 channels) a cycle.  A
  blocked x reads one δ word per 16 x words, so the ports' bound is 16/17 of that.

**The paired planes (`cv8_engine`, `j.pr`):** int16 weights with at most 8 output
channels take a tap in one instant.
- Channel m's low plane is cache column 2m and its high plane column 2m + 1: the two
  fields of grid column m's packed pair.
- The chains' high-field accumulating DSPs take their own one-hot, `shh = 2^(code + 8)`,
  a tree of its own (416 FF).  Unpaired it is `sh`.
- The bias seeds the low field: `cv8_bias` writes record m in lane 2m and 0 in lane 2m + 1.
- The write-back's middle register adds lane 2m + 1 into lane 2m (40 bits, wrapping) and
  zeroes lane 2m + 1, so stored sums seed as they are; the drain's read register takes
  channel m from lane 2m.
- A window is max(n_pos, 2) instants, the weight stream unchanged (two entries a tap); kw
  = 1 still takes two instants a tap (pixel 1 seeds at the second).
- The arithmetic is `w16_planes`' exactly: hi · x · 2^(15−δ) + lo · x · 2^(7−δ) per tap,
  the same sums of a wrapping 40-bit accumulator in another order.

**With 32 input lanes (§11.10 step 2)** a GEMV stays at the x stream's 32 bytes a
cycle: a beat is 64 bytes, one every second cycle, so the GEMVs keep ~30 MAC/cycle
(their weight bytes bound them, not the grid; the δ words cost 1/33 instead of 1/17,
2–3 % faster).  The paired planes use each chain's two fields and accumulating DSPs, in
both chains.

## Performance

**Blocked int8 weights (fmt b6, INT8_PLAN §11.11, 2026-11-26):** P4's linears with an
int8 A blocked along K against the same jobs with unblocked int8 weights (fmt 5), y int16,
x blocked by feature (the scheduler's geometry: out_w 32); `fast` is ideal memory, `rand`
the mean over seeds 1–3 of the bench's random timing, one job a process.  W8A16 (int16 A,
fmt 37) for scale: 576 → 576 over 256 tokens 169 395 cycles at kw 2, 204 030 at kw 4.

| job (K → M, tokens, kw) | fast int8 | fast blocked | | MAC/cycle | rand int8 | rand blocked | |
|---|---:|---:|---:|---:|---:|---:|---:|
| 576 → 576, 16, kw 2 | 13 187 | 13 334 | +1.1 % | 398 | 27 116 | 27 831 | +2.6 % |
| 576 → 576, 64, kw 2 | 28 106 | 28 107 | 0.0 % | 755 | 57 125 | 57 094 | −0.1 % |
| 576 → 576, 256, kw 2 | 86 198 | 87 572 | +1.6 % | 970 | 106 610 | 110 782 | +3.9 % |
| 576 → 576, 256, kw 4 | 103 422 | 105 559 | +2.1 % | 805 | 142 131 | 153 938 | +8.3 % |
| 512 → 512, 256, kw 2 | 74 966 | 75 027 | +0.1 % | 894 | 80 786 | 81 778 | +1.2 % |
| 576 → 1536, 256, kw 2 | 230 766 | 230 831 | 0.0 % | 981 | 236 803 | 239 832 | +1.3 % |
| 1536 → 576, 16, kw 4 | 31 976 | 32 164 | +0.6 % | 440 | 67 626 | 68 458 | +1.2 % |
| 1536 → 576, 64, kw 4 | 63 743 | 63 744 | 0.0 % | 888 | 138 036 | 137 883 | −0.1 % |
| 1536 → 576, 64, kw 2 | 63 745 | 63 748 | 0.0 % | 888 | 137 794 | 137 574 | −0.2 % |
| 1536 → 576, 256, kw 4 | 248 998 | 254 410 | +2.2 % | 890 | 351 882 | 382 440 | +8.7 % |
| 1536 → 576, 256, kw 2 | 225 127 | 229 769 | +2.1 % | 986 | 278 594 | 289 977 | +4.1 % |

- **The rate:** the int8 weights' with ideal memory: 890–986 MAC/cycle over 256 tokens
  (1.93× W8A16: one instant a tap instead of two), 0–2.2 % behind unblocked int8 weights.
- **The cost** is the δ words on gmem1: a run of 4 (kw 2) or 8 (kw 4) weight words takes
  a δ word (two where the run straddles one), a separate burst.  Where gmem1 bounds the
  job (the 256-token jobs at the bench's random timing: 16 m-tiles, re-read each chunk) that
  is up to +4.1 % at kw 2 and +8.7 % at kw 4, where each slab is read twice (two ow-tiles
  of 16 pixels: the line buffer's 64 columns).
- **kw 2 is the blocked weights' width:** at K = 1536 it is 10 % faster than kw 4 with
  ideal memory and 24 % at random timing (one ow-tile; 768 channels, whole lane tiles),
  so `matmul_conv8.kw_for` should prefer kw 2 for a blocked A wherever K / 2 is whole
  lane tiles (K a multiple of 64).
- **Every other job is unchanged,** cycle for cycle: the 68 earlier fixtures (fast and
  random timing, seeds 1–3), the `--perf` set and 21 representative jobs (CNN layers, P4
  with int8 and int16 weights, GEMVs; fast and random timing).

**32 input lanes (§11.10 step 2, 2026-11-26)** against the 16-lane grid with the GEMV path
(step 1).  `fast` is ideal memory, one job a process; `rand` the mean over seeds 1–3 of
the bench's random timing (every port's R at its own p_rvalid in [0.25, 1], latencies
2–180; the LM head over seeds 1–2), board-like.  The CNN layers have blocked int8 x and
int8 y (fmt 1; 17 with the y blocked along channels), the P4 jobs the scheduler's
geometry (`matmul_conv8`: kw 4, out_w 32, fmt 37):

| job | fast before | fast after | | rand before | rand after | |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-18 3×3, 64 → 64, 56² | 227 578 | 119 287 | 1.91× | 228 448 | 120 857 | 1.89× |
| ResNet-18 3×3, 128 → 128, 28² | 232 996 | 120 660 | 1.93× | 234 506 | 122 730 | 1.91× |
| ResNet-18 3×3, 256 → 256, 14² | 233 079 | 120 725 | 1.93× | 234 039 | 122 348 | 1.91× |
| ResNet-18 3×3, 512 → 512, 7² | 262 246 | 152 083 | 1.72× | 345 619 | 325 485 | 1.06× |
| the same 28², y blocked along channels | 239 348 | 127 012 | 1.88× | 240 199 | 128 408 | 1.87× |
| ResNet-18 3×3 s2, 64 → 128, 56² → 28² | 117 011 | 61 123 | 1.91× | 117 918 | 62 694 | 1.88× |
| MobileNet v2 1×1, 16 → 96, 112² | 155 120 | 155 120 | 1.00× | 159 029 | 159 029 | 1.00× |
| MobileNet v2 1×1, 96 → 24, 56² | 41 456 | 26 038 | 1.59× | 58 358 | 54 368 | 1.07× |
| MobileNet v2 1×1, 144 → 32, 28² | 18 002 | 14 763 | 1.22× | 34 909 | 33 714 | 1.04× |
| MobileNet v2 1×1, 384 → 64, 14² | 20 974 | 12 590 | 1.67× | 37 863 | 36 501 | 1.04× |
| MobileNet v2 1×1, 960 → 160, 7² | 35 187 | 19 308 | 1.82× | 101 961 | 53 995 | 1.89× |
| MobileNet v2 depthwise 3×3, 32 ch, 112² | 123 559 | 123 559 | 1.00× | 123 947 | 123 947 | 1.00× |
| MobileNet v2 depthwise 3×3, 144 ch, 56² | 146 356 | 146 356 | 1.00× | 146 756 | 146 756 | 1.00× |
| YOLOv5n 3×3 s2, 16 → 32, 160² → 80² | 64 425 | 64 425 | 1.00× | 84 752 | 84 752 | 1.00× |
| YOLOv5n 3×3, 32 → 32, 80² | 118 458 | 64 614 | 1.83× | 119 122 | 66 061 | 1.80× |
| YOLOv5n 3×3, 64 → 64, 40² | 121 236 | 64 209 | 1.89× | 122 470 | 66 086 | 1.85× |
| P4 prefill 576 → 576, 16 tokens | 22 807 | 14 947 | 1.53× | 30 616 | 28 613 | 1.07× |
| the same, 64 tokens | 89 989 | 53 634 | 1.68× | 92 844 | 63 738 | 1.46× |
| the same, 256 tokens | 335 694 | 204 034 | 1.65× | 382 211 | 271 922 | 1.41× |
| GEMV 576 → 1536, out_w 128, static x | 29 578 | 29 574 | 1.00× | 62 349 | 62 213 | 1.00× |
| GEMV 1536 → 576, static x | 28 644 | 28 636 | 1.00× | 61 496 | 61 409 | 1.00× |
| GEMV 576 → 576 | 11 885 | 11 596 | 1.02× | 25 002 | 24 405 | 1.02× |
| GEMV 576 → 1536 | 31 232 | 30 459 | 1.03× | 66 081 | 64 513 | 1.02× |
| GEMV 1536 → 576 | 30 365 | 29 505 | 1.03× | 65 298 | 63 400 | 1.03× |
| LM head 576 → 49 152 | 945 237 | 920 662 | 1.03× | 2 442 399 | 2 376 676 | 1.03× |
| SmolLM2-360M 960 → 2560 | 84 526 | 82 286 | 1.03× | 181 236 | 176 466 | 1.03× |
| SmolLM2-360M 2560 → 960 | 83 117 | 80 718 | 1.03× | 180 053 | 174 967 | 1.03× |
| P·V in decode (64 keys, 3 rows, kw 1) | 639 | 485 | 1.32× | 784 | 700 | 1.12× |

- **The MAC-bound 3×3 convs** (ResNet-18 from 64 channels on, YOLO from 32) run at
  1.83–1.93×: ResNet-18's at 958–969 MAC/cycle and YOLO's at 913–919, where the 16-lane
  grid ran 496–508 of 512.  With 2–4 m-tiles a patch beat serves several instants, so
  the x path keeps up.
- **The 7² layer is weight-bound:** 2.4 MB of weights through gmem1.  It gains 1.72× with
  ideal memory, 1.06× at random timing.
- **The 1×1 convs** gain 1.22–1.82× with ideal memory; their windows are two instants for
  one tap (a pixel pair's two seeds and stores).  At random timing those with few output
  channels a byte of x are memory-bound (1.04–1.07×).
- **Unchanged:** the jobs of at most 16 input channels (a stem, the depthwise convs, the
  16-channel YOLO layer) take the same instants and run cycle for cycle as before.
- **The GEMVs** are bound by the weight bytes on the two ports, as before: 1.00–1.03×
  (the δ words now 1/33 of the stream).
- **The prefill GEMMs** (int16 weights, unpaired) take two instants a tap, the planes: at
  most 512 MAC/cycle.
  - K = 512, 640 and 1536 reach 452–458 (1.79–1.80×).
  - K = 576 is 144 channels at kw 4, four and a half lane tiles, so it reaches 416 (1.65×).
  - At kw 2 (288 channels, nine full lane tiles) the 256-token job takes 169 396 cycles
    instead of 204 034 (−17 %), the 64-token one 48 509 instead of 53 634, and the GEMVs
    on the same image are as fast as at kw 4 (576 → 576: 11 556; LM head: 917 591).  The
    scheduler's `kw_for` prefers kw 4; preferring the kw whose in_ch is a multiple of 32
    would take this (a scheduler change, not made here).
  - At random timing they are bound by gmem1 instead: each sweep re-reads its m-group's
    int16 A rows, once per chunk and ow-tile, about 1.8 MB for the 256-token job (1.41×).
- **No job got slower:** every fixture, the `--perf` set and these jobs at fast timing,
  one job a process.  At random timing the small fixtures move by a few per cent from
  seed to seed (a different request sequence shifts every later draw of the memory
  model); averaged over 8 seeds every flagged one is at or below step 1.

The tables below are the 16-lane grid's, before step 2.

Verilator with ideal memory (`make perf_conv_i8_rtl`, blocked int8 x and int8 y), against
the int16 kernel's cycles ([CONV_RTL_KERNEL](CONV_RTL_KERNEL.md) §3):

| job | ConvKernel8 | ConvKernel |
|---|---:|---:|
| 3×3, 1 → 32 ch, 28² | 11 125 | 11 703 |
| the same, batch 16 | 116 982 | 117 557 |
| 3×3, 64 → 64 ch, 56² | 227 570 | 228 818 |
| the same, stride 2 | 64 410 | 66 113 |
| 3×3, 64 → 64 ch, 28² | 64 409 | 66 115 |
| 1×1, 64 → 128 ch, 56² | 107 179 | 107 934 |
| 1×1, 128 → 256 ch, 28² | 106 433 | 107 443 |
| 5×5, 16 → 16 ch, 28² | 12 184 | 13 552 |
| depthwise 3×3, 32 ch, 28² | 11 082 | 13 152 |
| depthwise 3×3, 64 ch, 56² | 65 832 | 78 003 |

**A blocked y** reads every segment twice, a scan for the block shifts and then the
output pass, so it adds up to a second drain (same jobs, `--timing fast`, x blocked):

| job | y int8 | y blocked |
|---|---:|---:|
| 3×3, 256 → 256 ch, 7², along channels | 66 946 | 68 602 (+2.5 %) |
| 3×3, 64 → 64 ch, 28², along channels | 64 421 | 70 210 (+9 %) |
| depthwise 3×3, 64 ch, 56², along channels | 65 834 | 74 887 (+14 %) |
| 1×1, 128 → 128 ch, 14², along channels | 16 260 | 19 456 (+20 %) |
| 1×1, 32 → 32 ch, 56², along channels | 21 159 | 33 695 (+59 %) |
| P·V 1 × 4 over 64 keys, 64 rows, along pixels | 140 064 | 148 464 (+6 %) |
| P·V 1 × 4 over 16 keys, 64 rows, along pixels | 41 677 | 75 145 (+80 %) |

The drain-bound jobs pay most.  A scan of 16 channels a cycle (it needs no rounding,
only a floor shift and the comparisons) would halve it for the two-cycle pixels.

**An int16 x (W8A16)** takes two sweeps per channel tile on the packed grid (same jobs,
`--timing fast`, against the unpacked kernel before §10.6, which ran it at the int8
rate):

| job | int8 x (blocked) | int16 x, unpacked | int16 x, packed |
|---|---:|---:|---:|
| 3×3 s2 stem, 3 → 32 ch, 112² | | 33 490 | 61 813 (1.85×) |
| 3×3, 64 → 64 ch, 28² | 64 423 | 64 419 | 120 876 (1.88×) |
| 1 × 7 (Piper-like), 64 → 64 ch, 512 | 33 674 | 33 669 | 62 379 (1.85×) |
| 1×1, 128 → 128 ch, 14² | | 16 260 | 28 823 (1.77×) |
| depthwise 3×3, 64 ch, 28² | | 21 964 | 36 432 (1.66×) |

The int8 jobs take the cycles of the unpacked kernel plus the four cycles of the
accumulating DSPs.

**int16 conv weights (P4)** take two instants a tap (same jobs, `--timing fast`, blocked
int8 x and int16 y, `fmt` 5 against 37; the linears in swapped roles, SmolLM2-135M's
shapes over 256 tokens: x the weight image, kw = 4 unless noted):

| job | int8 weights | int16 weights |
|---|---:|---:|
| 576 → 576 (q / o_proj; `1 144 18 128 256 18 32 1 4 1 4 …`) | 169 553 | 335 694 (1.98×, 253 MAC/cycle) |
| the same, kw = 1 (`1 576 18 32 256 18 32 1 1 1 1 …`) | 334 984 | 335 002 (1.00×) |
| 576 → 1536 (gate / up_proj) | 452 166 | 894 788 (1.98×) |
| 1536 → 576 (down_proj) | 447 411 | 890 037 (1.99×) |
| 576 → 576 over 64 tokens | 48 262 | 89 989 (1.86×) |
| 3×3, 64 → 64 ch, 28² | 65 559 | 122 585 (1.87×) |

A kw = 1 window takes two instants either way (pixel 1 seeds at the second), so there the
int16 weights cost nothing: the high and low planes fill the window's two instants.

**One window, not two sweeps.**  INT8_PLAN §11.5 planned the int16-x mode's mirror: a
sweep of the high planes, then one of the low planes seeded from its sums.  The kernel
interleaves the planes within the window instead (the same sums, in another order, of a
40-bit accumulator that wraps):
- the two-sweep order would need the low sweep beside its high sweep for the weight
  slab they share (the int16 x runs all of a tile's high sweeps first), a line-buffer
  replay for it, the chunk height capped for that, and a slab protocol of two sweeps;
- each window's sums are stored once (no second seed read, no store-to-seed hazard);
- a kw = 1 window, half idle with int8 weights, is full: P4's kw = 1 runs at the int8
  rate.

At the same grid the MAC-bound jobs are as fast as before.  The weight-load-bound
(depthwise, small m) jobs gain from one beat per position.  On the board the halved x
and weight bytes matter more: ConvKernel's x path is what the CCI throttles
(DEPTHWISE_PLAN §8.5).

**GEMVs: the x stream and the paired planes (§11.10, 2026-11-26).**  P4's roles, K → M
(in_ch = K / kw), the scheduler's geometry (`matmul_conv8`: out_w 32, `kw_for(K)`, x
blocked, fmt 37) unless noted; `fast` is ideal memory, `rand` the mean over seeds 1–5 of
the bench's random timing (every port's R at its own p_rvalid in [0.25, 1], latencies
2–180; the LM head over seeds 1–3), board-like:

| job | out_ch | fast before | fast after | | rand before | rand after | |
|---|---:|---:|---:|---:|---:|---:|---:|
| 576 → 1536, out_w 128, static x (fmt 36) | 1 | 71 382 | 29 578 | 2.41× | 135 064 | 63 340 | 2.13× |
| the same | 4 | 71 482 | 30 108 | 2.37× | | | |
| the same | 16 | 73 490 | 59 341 | 1.24× | | | |
| 1536 → 576, static x (fmt 36) | 1 | 70 394 | 28 644 | 2.46× | 134 215 | 62 297 | 2.15× |
| 576 → 576 (M 576) | 1 | 27 578 | 11 885 | 2.32× | 53 056 | 25 335 | 2.09× |
| the same | 2 | 27 586 | 11 967 | 2.31× | 53 029 | 25 599 | 2.07× |
| the same | 4 | 27 670 | 12 199 | 2.27× | 53 115 | 25 926 | 2.05× |
| the same | 8 | 27 847 | 12 658 | 2.20× | | | |
| 576 → 1536 (M 1536) | 1 | 73 111 | 31 232 | 2.34× | 140 823 | 66 994 | 2.10× |
| the same | 2 | 73 142 | 31 337 | 2.33× | 140 927 | 67 030 | 2.10× |
| the same | 4 | 73 211 | 31 547 | 2.32× | 140 983 | 67 565 | 2.09× |
| the same | 8 | 73 380 | 32 005 | 2.29× | | | |
| 1536 → 576 | 1 | 72 123 | 30 365 | 2.38× | 139 882 | 66 210 | 2.11× |
| the same | 4 | 72 222 | 31 035 | 2.33× | | | |
| LM head 576 → 49 152 | 1 | 2 285 353 | 945 237 | 2.42× | 4 529 521 | 2 059 444 | 2.20× |
| the same | 2 | 2 285 384 | 946 135 | 2.42× | | | |
| the same | 4 | 2 285 446 | 947 931 | 2.41× | | | |
| SmolLM2-360M 960 → 2560 | 1 | 200 856 | 84 526 | 2.38× | 389 200 | 183 738 | 2.12× |
| the same | 4 | 200 956 | 84 982 | 2.36× | | | |
| SmolLM2-360M 2560 → 960 | 1 | 199 243 | 83 117 | 2.40× | 387 838 | 182 668 | 2.12× |
| the same | 4 | 199 323 | 84 151 | 2.37× | | | |
| 576 → 576 at kw 2 | 1 | 27 578 | 11 885 | 2.32× | | | |
| 576 → 576 at kw 1 | 1 | 32 855 | 21 580 | 1.52× | | | |
| 576 → 1536, int8 weights (fmt 5) | 1 | 73 075 | 31 195 | 2.34× | | | |
| P4 prefill 576 → 576 over 256 tokens | 256 | 335 694 | 335 694 | 1.00× | 381 427 | 381 427 | 1.00× |
| the same over 64 tokens | 64 | 89 989 | 89 989 | 1.00× | | | |
| the same over 16 tokens (unpaired) | 16 | 28 705 | 22 807 | 1.26× | | | |
| the same over 8 tokens | 8 | 27 847 | 12 658 | 2.20× | | | |

- **The LM head** runs at 576 · 49 152 / 945 237 = 30.0 MAC/cycle: the ports' bound with a
  blocked x's δ words (16/17 of 32).  A static x reaches 29.9 at M 1536 with the drain.
- **The shorter jobs** pay the start (the first piece's latency) and a drain that no
  later chunk hides: 576 → 576 at 27.9 MAC/cycle.
- **At random timing** every seed runs at 95–97 % of the memory model's bound (two ports
  at p_rvalid, the δ words): both ports saturate.  16 outstanding bursts on gmem1
  instead of 8 gave 2.5 % there; on the board 8 bursts of 8 beats cover only about
  256 ns of latency at 250 MHz.
- **kw = 1** keeps two instants a tap: half the rate, from the x stream's longer runs.
- **The other jobs are unchanged:** the `--perf` set, every fixture outside the stream
  and the paired planes, and the 2–4 m-tile prefill jobs, cycle for cycle.
- **On the board** gmem1 is `S_AXI_HP3_FPD` (DDRC port 5) since bitstream `5fe32857de1e`:
  through the CCI (`S_AXI_HPC1_FPD`) the GEMVs ran at 1.9–3.6 GB/s wherever the channel
  planes' stride was not a multiple of 4 KB; on HP3 every stride runs at 6.6–7.4 GB/s
  (INT8_PLAN §11.10).

## Resources and timing

xck26-sfvc784-2LV-c, out of context (`make synth_conv_i8_rtl`; Vivado 2025.2, place and
route at 3.333 ns, 2026-11-24; the int16 weights 2026-11-25; the GEMV path and the 32
input lanes 2026-11-26; §11.12's timing fixes, the blocked weights and the int16 weights
rounded on load 2026-12-20):

| | ConvKernel8 (int16 rounded on load, §11.11 step 3) | blocked int8 weights, §11.11 step 2 | §11.12's timing fixes | 32 input lanes, §11.10 step 2 | the GEMV path, §11.10 | int16 weights, §11.5 | biases in BRAM, §10.7 | packed, §10.6 | after the area pass | steps 1 + 2 | steps 1 + 2a | step 1 | ConvKernel (AREA_PLAN §6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LUT (of which LUTRAM) | 29.8 k (7.9 k) | 28.1 k (7.6 k) | 27.0 k (7.5 k) | 27.1 k (7.5 k) | 20.9 k (4.7 k) | 18.6 k (4.6 k) | 18.2 k (4.6 k) | 19.5 k (5.8 k) | 20.0 k | 23.8 k (5.8 k) | 22.1 k (5.1 k) | 18.8 k (5.1 k) | 13.7 k (3.9 k) |
| FF | 49.5 k | 47.2 k | 46.0 k | 45.1 k | 32.9 k | 30.7 k | 30.4 k | 29.8 k | 38.0 k | 38.4 k | 37.9 k | 36.4 k | 36.2 k |
| BRAM tiles | 71.5 (48 RAMB36 + 47 RAMB18) | 71.5 | 71.5 | 71.5 (48 RAMB36 + 47 RAMB18) | 52.5 (12 RAMB36 + 81 RAMB18) | 52.5 | 52.5 | 44.5 (4 RAMB36 + 81 RAMB18) | 46 (6 RAMB36 + 80 RAMB18) | 46 | 46 | 46 | 60 |
| URAM | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 48 |
| DSP48E2 | 582 | 582 | 582 | 582 | 294 | 294 | 294 | 294 | 518 | 518 | 518 | 518 | 518 |
| WNS at 300 MHz | +0.021 ns | +0.045 ns | +0.019 ns | +0.014 ns | +0.038 ns | +0.015 ns | +0.023 ns | +0.020 ns | +0.018 ns | +0.037 ns | +0.050 ns | +0.031 ns | +0.001 ns |

**int16 weights rounded on load (§11.11 step 3)** against the blocked weights' kernel (same
flow): +1.7 k LUT (+0.35 k of them shift registers), +2.3 k FF, no block RAM, UltraRAM or DSP
(WNS +0.021 ns, WHS +0.027 ns, no `Synth 8-4767`), nearly all in the weight loader (now
2 551 LUT, 3 157 FF): each beat's eight |w| and the block's running maxima per lane, the
block's first three beats held, the maximum tree and the threshold compares, the rounding of
a word's 16 lanes.

**Blocked int8 weights (§11.11 step 2)** against the kernel with §11.12's timing fixes (both
routed the same day, same flow): +1 093 LUT (+105 as memory), +1 180 FF, no block RAM,
UltraRAM or DSP (WNS +0.045 ns, WHS +0.031 ns, no `Synth 8-4767`):
- the engine +616 LUT, +732 FF: the weights' block codes through the cache (in the RAMs'
  spare bits) and their delay lines, and per accumulating DSP the sum with x's code;
- the weight loader +120 LUT, +196 FF: a δ burst before each weight run, the held δ
  bytes, the code beside each vector's lanes;
- the core +180 LUT, +170 FF and the register file +21 LUT, +64 FF (`wd`, the 9-bit map).

In the 8-bit block design at 285.714 MHz the project's flow missed by −0.060 ns, every
failing endpoint outside the δ logic; with ConvKernel8 in clock regions X1–X2 and the
Explore placer it closes at +0.008 ns (INT8_PLAN §11.11 step 2).

**32 input lanes (§11.10 step 2)** against the GEMV path's kernel (routed, same flow):
+6 147 LUT (+2 792 as memory), +12 189 FF, +19 BRAM tiles, no UltraRAM, +288 DSP (WNS
+0.014 ns, WHS +0.030 ns, no `Synth 8-4767`):
- the engine +1 566 LUT, +9 610 FF, +288 DSP, the weight cache's block-RAM half from
  RAMB18 to RAMB36 (+16 tiles): chain B's 256 MAC DSPs and 32 accumulating DSPs, its
  operand pipelines and trees, the 64-bit cache groups, the fill's holding buffer;
- the x loader +3 841 LUT (+1 176 LUTRAM), +2 343 FF: 33 row-buffer banks and the
  emitter's 32 lanes, the stream's 33 runs a piece;
- the patch +905 LUT, +227 FF, 30 RAMB18 + 2 RAMB36 for 32 RAMB18 (+1 tile): the
  32-lane bank pairs, the beats' lanes;
- the column FIFO 291 bits wide (+2 RAMB36), the weight loader +83 LUT.

The first routed run missed by −0.139 ns, on new logic of the x loader:
- the stream's piece entry (its per-port beats: the piece's words times its runs on
  the port, +1 for the δ run on alternate pieces, into the FIFO's LUTRAM, 10 levels):
  now the piece's words (`xi_sp`) and runs (`xi_m0`, `xi_m1`) are registers set when
  the span or the δ run's port changes, and the entry is written a cycle after the
  allocation, from the registers the allocation updates;
- the patch FIFO's count → the emitter's advance → the 33 banks' read positions
  (−0.061 ns): the FIFO's in_ready from a register (`cv8_fifo` `RREG`: set from the
  next count, the same value cycle for cycle).

The second missed by −0.042 ns, on the emitter's read: the read position drives a
bank's 128-bit word (fanout 128, 1.37 ns of route), and the advance (from the column
FIFO's count) went through the position's adder.  Now the position registers are
replicated (`max_fanout` 32), the next position is computed with and without the
advance and selected by it, the column FIFO's in_ready comes from a register and the
issuer's word counts are flip-flops, not LUTRAM.  Each change leaves every fixture's
and representative job's cycles unchanged.  The worst paths are now the core's
register to a DSP's B input (+0.014 ns) and the piece FIFO's read pointer to its
in_ready and to the emitter's ring bound (+0.014 / +0.021 ns).  Placement reports
level 5 congestion (long wires south over the DSP columns).

**The GEMV path (§11.10)** met 300 MHz on its first routed run (+0.034 ns).  Its worst
new path was the issuer's room check (the span's words left → the piece's size → the
ring's free words → the burst address's enables, 9 levels, +0.038 ns); with the piece
size and the free count registered the final run gives WNS +0.038 ns, WHS +0.031 ns, no
`Synth 8-4767`.  Against the unchanged RTL routed in the same flow (18 575 LUT, 30 693
FF, WNS +0.015 ns, as above): +2 367 LUT (+134 LUTRAM), +2 226 FF, no BRAM, URAM or DSP:
- the x loader +1 455 LUT, +1 668 FF: the issuer's address arithmetic and its run,
  piece, emit and δ FIFOs, the stream's walk, pixel 1's byte mux (the int16 lane's
  high-byte mux at 16 positions), the odd banks' write-data copies, pixel 1's output
  register;
- the engine +624 LUT, +445 FF: the write-back's combine (eight 40-bit adders), the
  high fields' one-hot tree (416 FF), the fill's column and position muxes;
- the core +173 LUT (the gmem1 arbiter and its owner FIFO), the patch +103 (its FIFO's
  input mux), the bias and drain lane remaps +41.

The worst paths are the earlier ones, placement moving them between runs: the drain's
hold-register enable (+0.038 ns), the x loader's run issue (+0.054 ns), the engine's
replay-file write; in the first run the old emitter's e_half → e_pos, now through the
stream's mux (+0.034 ns).  Of the new logic only the paired write-back's select (`jq_pr`
→ `wqm`, +0.114 ns) and the issuer's piece-end update (+0.127 ns) come within 0.15 ns.

**The int16 weights (§11.5)** met 300 MHz on the first run (WHS +0.029 ns, no
`Synth 8-4767`), for 0.4 k LUT and 0.3 k FF: the weight loader's per-lane operand rule
and plane registers, the one-hot codes at 16 bits (the shift trees to the 16 chains), the
cache-address and fill-order muxes.  The worst paths are still the x loader's run issue
(+0.015 ns); the new ones have room (the weight split +0.144 ns, the patch mux
+0.165 ns).

**The packed datapath (§10.6)** met 300 MHz on its first run.  It saves 224 DSPs (256
chain DSPs and 32 accumulating ones where the unpacked grid took 512), 8.2 k FF (the
patch trees carry 9-bit lanes to 8 grid columns instead of 16-bit ones to 16) and 0.5 k
LUT (the patch FIFO and replay file at 296 bits a beat instead of 512, no widening).

**The first run missed by −0.204 ns.**  Three paths were too long:
- the x loader's column select, from the column counter through an adder into the row
  buffers' LUTRAM address and the byte mux, plus the fan-out of the job's format flags;
- the weight loader's start-of-sweep address add, straight from its FIFO's read;
- the drain's rounding stage.

The fixes:
- the column's byte position is a register computed for the next column, and the format
  flags are registered in the unit;
- the sweep descriptor goes through a register first;
- the requantizer has a fourth stage for its operands (the rounding mask and `acc[s]`).

The worst paths are now once-per-job or once-per-run arithmetic: the job FSM's ow-tile
width, the x loader's run issue.

**The blocked output (step 2a)** first missed by −1.19 ns: the group select, the block
shift's lookup, the subtract and the rounding mask's decoder in one cycle.  The fixes:
- the block shifts are looked up at stage 3, from the request (`bd4`, held with a
  two-cycle pixel's word);
- the requantizer has a fifth stage, RP, for the effective shift.

**Its 3.3 k LUTs** are the scan's eight fits-comparisons per lane, the 768-bit block-shift
file with its read muxes, and the δ word.

**The blocks along channels (step 2b)** first missed by −1.76 ns: the pixel's entry read,
the 16-to-1 lane mux and a serial minimum over eight lanes in one cycle (18 levels).
The fixes:
- the fits as masks (the minimum is an AND);
- each lane RAM's own read-modify-write, a stage later (no mux).

That left −0.056 ns on the job FSM's ow-tile width (a 32-bit add and two compares);
its operands are now registered a stage early.

**The area pass (INT8_PLAN §10.5)** took the drain from 9.1 k to 5.3 k LUT.  Before it,
a synthesis listing gave the scan's fit comparisons 3.4 k: sixteen 42-bit compares a
lane, for the codes of the blocks along pixels and the masks along channels.  The
saturation's 42-bit compares took 1.1 k, the 42-bit shifter 1.1 k.  Now the leading
sign bits of the biased value plus the shift give every "fits in n bits" test as a
7-bit compare.  The shifter keeps 16 bits, and both blocked modes AND the same masks.
Step 3 rounds the floor with a guard and a sticky bit instead of a 42-bit rounding mask
and three-input add, and takes the pixel masks' top bit before the δ word's rotation
(−0.6 k).

**Where the extra LUTs are:**
- the drain: the requantizer (eight lanes), the transposer and emitter, the block
  shifts and the pixel masks (5.3 k against the int16 drain's 1.6 k);
- the 17 row buffers;
- the `xpad` mux (288 bits);
- the per-channel shifts' LUTRAMs (the 32-bit biases are in block RAM since §10.7: −1.25 k
  LUT for 8 BRAM tiles, which the 8-bit design has to spare).

The int8 weight cache leaves 32 RAMB18 where the int16 one took 32 RAMB36; the 40-bit
accumulators take 2 more URAM.

## Verification

- **`TestConvI8Rtl`:**
  - the 86 fixtures of `scripts/gen_fixtures.py`:
    - layers built as the studies build them (`encode_weights`, `block_round_float`
      along channels, the output exponent from the result);
    - three raw ones: every shift 0–39, saturation, full-range biases;
    - shapes: standard and depthwise, the int16 stems, an unsigned x with `xpad`,
      dilation, a MatMul-on-ConvKernel shape, a batch, ow-tiles, m-groups, a 7 × 7
      depthwise (n_pos 49), the y pattern;
    - four outputs blocked along pixels through `requant_blocked`: two P·V shapes (one
      merged by the y pattern), a 3 × 3 conv, two segments of a channel;
    - five blocked along channels: pairs of m-tiles, a lone last tile with a short last
      block, depthwise, two segments, a batch with stride 2;
    - ten with int16 weights (fmt b5), every one with the operand rule's corners planted
      (the int16 limits, ±32 641 … ±32 638 around the saturation bound, and values with
      a low byte 0x80, 0x7F80 and 0x8080 among them): P4's linears in
      swapped roles (1 × 4 with K = 576 and int16 y, 1 × 2 static x, 1 × 1, m-groups, a y
      blocked along pixels), a 3 × 3 conv with padding, the longest window (5 × 6, 60
      instants), and three raw ones (full-range int16 weights, every shift 0–39, a padding
      value);
    - fifteen GEMVs in P4's roles (§11.10), every one on the x stream, eleven with
      paired int16 weights: one to eight output channels, kw 4 / 2 / 1, M not a multiple
      of 32, static and blocked x (δ varied by the blocks), a short last channel tile
      (40 channels), a short last ow-tile (out_w 100 at kw 4: 64 + 36 pixels), an odd
      output row narrower than the input row (11 of 12 pixels), a batch, P·V's y channel
      pattern, y blocked along pixels and along channels, a raw one (full-range int16
      weights, the corners), int8 weights (one and two m-tiles) and unpaired int16 ones
      (12 channels);
    - fifteen for the 32 input lanes (§11.10 step 2): in_ch 33, 36, 40, 48, 56, 72, 80,
      96 and 100 (not multiples of 32, 16-channel and shorter last lane tiles, five
      layout tiles), an unsigned x with padding, stride 2, a batch, the y pattern, an
      int16 x (two sweeps a lane tile), a y blocked along channels, m-groups, int16
      weights (3 × 3 unpaired, 5 × 5 paired), raw shifts, and three GEMVs on the x stream
      (paired with 80 channels, a y blocked along pixels with 64, int8 weights over
      ow-tiles with 100).
  - 200 random jobs: a third GEMV-shaped (1 × kw at stride kw, kw 1 / 2 / 4 / 3, mostly
    at most 8 output channels, rows mostly of whole words, at times several ow-tiles,
    a wider input or fewer rows), so that about a fifth take the x stream and a tenth
    the paired planes (the summary line counts them); about a quarter set b5, int16
    weights (half the GEMVs; a few outside the contract, which must write nothing).
  - On 2026-11-24, 2 400 random jobs passed by hand, with every format and `xpad`
    choice: seeds 1–4 with random timing (2–4 with random reset state), 11 slow,
    12 fast.
  - After the timing fixes, 1 600 more passed: seeds 31 and 41 with random timing
    (41 with random reset state), 42 slow.
  - With the blocked output (a quarter of the jobs aim at it, about a tenth qualify),
    2 600 more passed: seeds 51, 52 and 61 with random timing (61 with random reset
    state), 62 slow, 63 fast; after its timing fixes, 2 300 more (seeds 71, 81, 91
    with random reset state, 92 slow).
  - With the blocks along channels (about a tenth of the jobs; a few more with the y
    pattern, outside the contract), 6 900 more passed across the three versions of
    step 2b: seeds 101, 111, 121, 131 and 141 with random timing (111 and 131 with
    random reset state), 112 and 132 slow, 113 and 133 fast.
  - After the area pass's requantizer, 2 600 more: seeds 151 and 161 with random timing
    (161 with random reset state), 162 slow, 163 fast; after its rounding, 2 000 more
    (seeds 171, 181 with random reset state, 182 fast).
  - With the packed datapath (§10.6), 2 800 more: seed 101 with random timing, 102
    slow, 103 fast, 191 with random timing and random reset state; the weights now in
    [−127, 127] and the int8 `xpad` meant to be a byte · 2^7.
  - That draw went through the bench's unsigned helper, so `U(−128, 127)` gave bytes far
    outside [−128, 127] (−255 · 2^7 on seed 201's job 588).  Its padded taps overflowed the
    19-bit field: 1 of 800 jobs failed, out of the contract.  The bench now draws
    `U(0, 255) − 128`, and the kernel takes an int8 x's byte from `xpad[14:7]`, so no
    register value can break the field.  On the fixed bench (and the biases in block RAM),
    3 600 more passed: seed 201 with random timing, 211 random, 212 slow, 213 fast, 214
    random with random reset state.
- **`ConvI8RtlDsp`:** the packed chain and its accumulating DSPs, behavioural against
  the DSP48E2 primitives and a scalar model: 199 899 cycles, 0 mismatches (lanes in
  [−128, 128], weights in [−127, 127], a quarter of the instants at the extremes; since
  P4 the codes 0–15, a quarter of the instants at 15; since the paired planes each
  field at its own code: the same, the low one plus 8, or any).
- **int16 weights (P4, 2026-11-25):**
  - the existing fixtures and the `--perf` set at the same cycles as before (fast
    timing), so every existing mode is bit-identical and no slower;
  - the 38 fixtures with random, slow and fast timing; 5 400 random jobs (seeds 1–8, 600
    each: random, slow and fast timing, 5, 6 and 8 with random reset state; seed 1 again
    at fast timing), of which about 12 % ran int16 weights and 3 % were outside their
    contract;
  - a mutation (32 640 let past the upper clamp) fails all ten int16-weight fixtures.
- **The GEMV path (§11.10, 2026-11-26):**
  - every fixture outside the new paths, the `--perf` set and the 2–4 m-tile prefill
    jobs at the same cycles as before (fast timing, one job a process);
  - the 53 fixtures with random, slow and fast timing;
  - 6 600 random jobs on the first version (seeds 301–306 with random timing, 302 and
    304 with random reset state, 311–313 slow, 321–322 fast; about 18 % on the stream, 10 %
    paired), then 4 800 on the final one (after the issuer's registered room check:
    seeds 401–405 with random timing, 402 and 405 with random reset state, 411–412 slow,
    421 fast);
  - five mutations, each failing the fixtures it should: the high field at 2^(code + 7)
    (all eleven paired), no write-back combine (the eleven), the bias in both lanes of a
    pair (the eleven), pixel 1's byte one off at kw 4 (all twelve kw-4 stream fixtures),
    gmem1's δ beats dropped (every blocked-x stream fixture);
  - at random timing every seed within 95–97 % of the memory model's bandwidth bound.
- **32 input lanes (§11.10 step 2, 2026-11-26):**
  - every fixture and the `--perf` set at or below step 1's cycles (fast timing, one job
    a process), the jobs of at most 16 input channels cycle for cycle;
  - the 68 fixtures with random, slow and fast timing (the 53 earlier files
    byte-identical);
  - 4 800 random jobs on the first version (seeds 501–504 with random timing, 502 with
    random reset state, 511–512 slow, 521–522 fast), 2 400 after the piece rule's change
    (seeds 601–603, 602 with random reset state, 611–612 slow, 621 fast) and 4 800 on
    the final one, after the timing fixes (seeds 701–704, 702 and 704 with random reset
    state, 711–712 slow, 721–722 fast); the timing fixes leave every fixture's and
    representative job's cycles unchanged, at fast and random timing;
  - `ConvI8RtlDsp` on the two-chain pair: 199 899 cycles, 0 mismatches;
  - five mutations, each failing the fixtures it should: chain B's sums left out of
    chain A's accumulators (every fixture: they carry the seed), the holding buffer's
    halves swapped (the 48 fixtures with a two-tile lane tile), x stepped 16 channels a
    lane tile (31), a lane tile's weight run one tile long (a hang the bench reports),
    the stream's per-port run counts not following the δ run's port (a hang).
- **Blocked int8 weights (fmt b6, §11.11 step 2, 2026-11-26; checked again 2026-12-20 on
  the RTL merged with §11.12's timing fixes):**
  - the 68 earlier fixtures and the `--perf` set at the same cycles as before, at fast
    timing and at random timing with seeds 1–3: every earlier mode bit-identical and no
    slower;
  - the 80 fixtures with random and fast timing; the 12 new ones are P4 at kw 1, 2 and 4
    (a short last block, m-groups, tails), convs 3 × 3, 3 × 3 s2 and 4 × 4 (n_pos 16), a
    batch of two, and three of raw shifts and extremes;
  - 400 random jobs on the first version (seed 1001), then 4 800 on the merged RTL
    (seeds 1101–1104 with random timing, 1102 and 1104 with random reset state,
    1111–1112 slow, 1121–1122 fast), 722 of them with blocked weights;
  - eight mutations, each failing blocked-weight jobs only: every code read as 0 (the
    twelve new fixtures), the −128 clamp left out (ten), the δ byte index stepped every
    beat (twelve), the two chains' codes swapped (eleven), the lane tile's δ offset left
    out (eleven), the codes a cycle early (nine), no step of the δ offset per m-group
    (the m-group fixture), a δ run's 4 KiB split left out (a burst across 4 KiB, which
    the bench's memory model stops on).
- **Found on the way:**
  - (§11.11) the x loader's two FIFO assertions fired before the first reset under a
    random initial state (`+verilator+rand+reset+2` with Verilator's default seed): `rst`
    is a register, not yet up at the first edge.  They now hold from the first reset on
    (simulation only, `` `ifdef VERILATOR ``).
  - (§11.10 step 2) the x stream's pieces of a 32-channel lane tile are 33 runs: a
    sweep that one piece holds left its beats waiting for all of it (fx50, 625 → 641
    cycles); it is now two half pieces;
  - the `xpad` flag a cycle early: the last pair's pixel 0 took the next beat's flag;
  - `ceil(n_pos / 16)` overflowing 6 bits at n_pos = 49, which made a 256-beat weight
    burst cross 4 KiB;
  - the scan's "fits at no shift" encoded as 8, which the block minimum ignored (the spec:
    such a block takes d = 0);
  - (§11.10) the stream's issuer taking sweeps of jobs off the stream (every job hung: the
    first fixture);
  - (§11.10) pieces of 16 words — two in the ring — kept the emitter 79 % busy: the next
    piece was requested only as the emitter entered the last;
  - (§11.10) gmem0 carrying every δ run (9 runs a piece to gmem1's 8): the δ run now
    alternates;
  - (§11.10) with 2–4 m-tiles and int16 weights the stream gained nothing and the weight
    slabs, behind x on gmem1, cost up to 0.7 %: the engagement rule.
- **Not yet:** netlist equivalence (`tools/neteq`).  The block design and the board are
  INT8_PLAN's (§11.10–§11.12).

## Source files

`kernels/conv_i8_rtl/`:
- `rtl/`: `cv8_pkg`, `cv8_core`, `cv8_ctrl_s_axi`, `cv8_xload`, `cv8_patch`, `cv8_wload`,
  `cv8_bias`, `cv8_engine`, `cv8_mac_chain`, `cv8_drain`, `cv8_ywriter`, `cv8_rdn`
  (gmem1's router, `XB` > 16), `cv8_fifo`, `cv8_lutram`, `cv8_div`, and
  `ConvKernel8.v`, generated by
  `scripts/gen_top_wrapper.py`.
- `tb/verilator/`: `tb_main.cpp`, `cv8_ref.h`, `axi_models.h`, `dsp_check.{sv,cpp}`.
- `scripts/`: `gen_fixtures.py`, `gen_driver.py`, `gen_top_wrapper.py`, `vl_unisim.py`,
  `lint_waivers.vlt`.
- `syn/`: `rtl_files.tcl`, `package_ip.tcl`, `synth_ooc.tcl`.
- `CMakeLists.txt`.
- Fixtures: `hw/test_data/conv_i8_test_data/`.

**Invariants** are the int16 kernel's (CONV_RTL_KERNEL §6), plus these:
- **The patch's two masks:** a lane's zero mask (the RAM output register's reset) and
  its `xpad` flag (the mux after it) are registered so both reach the third stage with
  the word.
- **The drain:** the request's shifts are registered from `sh_vec` a cycle after the
  read (`cv8_bias` registers `sh_tile`) and travel with it.  A two-cycle pixel's second
  group comes from the held word the cycle after the first.
- **The transposer:** the fill's and the emitter's bank formulas must change together,
  with the emitter's rotation `off − e` (off = m1 for int8, 2 (m1 mod 8) for int16).
- **The x loader:** a δ run is the row's last run (`i_c = TIC`), counted with the row's
  words.  A run's beats, the emitter's positions and the 4 KiB split are in `XB`-byte
  beats (`h_shift` holds the first column's byte in the first beat).
- **The fill streams (`NV` > 1):** the loader's channel order (`cv8_wload`'s `own0` and
  steps: from 2K, steps of 1 and 2NV − 1 alternately; paired from K, steps of NV) and the engine's
  column ownership (`g_wc`: column m's stream (m / 2) mod `NV`; stream k's channel walk)
  change together.  A stream with no channel in the slab's last m-tile finishes at its
  start.
- **int16 weights:** the fill's cache position and the issue's are both the window
  index `2p + plane` (the high plane even); a tap's patch beat is popped at its odd
  instant only, and the replay file is written at both instants; the high flag joins the
  code at I + 3, with `pd[2]`'s instant; a window is at most MAXWIN = 64 instants, which
  HAZ, the replay file, the cache tile and the weight burst all assume.
- **The paired planes:** the fill writes tap p's high plane to column 2 m1 + 1 and its
  low plane to column 2 m1, at position p; the high field's one-hot is `sh` shifted by 8
  (an int8 x's code is at most 7); `cv8_bias`'s bias lane 2m, the write-back's combine
  into lane 2m and the drain's read of lane 2m change together.
- **The x stream:** the pixel group's columns lie in one 16-byte part of a word (`NPIX`·kw
  divides 16 and every run starts on a word: `in_w` a multiple of `XB`, x and d on
  `XB`-byte boundaries — `cv8_core`'s rule and the testbench's `xs_path` change together).  The emitter
  reads word f only once f is below the readable count (every beat of its piece written
  on both ports: the per-port counts take a beat the cycle after its write); a word is
  free once a later word's beat is taken into stage A, or the sweep's last.  A piece is
  requested only into free ring words (the free count a cycle late, never early).
  gmem1's δ beats wait in their FIFO only while gmem0 writes a δ beat: a run of at most 8
  at a time, gmem0's other runs between its δ runs, so 16 entries suffice (the bench
  stops on an overflow).
- **gmem1 with the stream:** at most `G1_OUTS` bursts in flight, the weight loader's
  first; one ID, so the owners' FIFO, in AR order, routes the R beats.
- **The lane tiles:** a lane tile is two of the layout's tiles (ch_valid up to 32,
  depthwise 16); the fill's holding buffer holds a channel's first tile, written at
  `f_pos`, read at the same `f_pos` by the second tile's vectors, so both tiles' runs
  list the positions in the same order; the weight loader's run is 2 · wpos beats when
  ch_valid > 16, and the fill expects it.
- **The chain pair:** chain B's patch lanes a cycle ahead of chain A's (its tree taps
  the root a stage earlier), both chains' weight lanes at the same times (chain B
  without the AD register), chain B's shifts and seeds a cycle ahead of chain A's
  (`SHT`, `SDL`), chain A's wfb at `SWF`; chain B's accumulating DSPs never accumulate
  (W = 0), so chain A's PCIN is the instant's chain B sum plus the seed.
- **The line buffer:** the zero mask is per pixel, so the x loader must write the lanes
  past `ch_valid` as zeros (it does: `e_raw`).
- **Blocked weights:** weight word b of a run takes δ byte b / 2 of the run's δ bytes, so
  a run must start on a block (an even word of the row: 2 · n_pos per lane tile) and list
  the row's words in order, as the fill expects them (the first tile's positions, then
  the second's).  The δ beats of a run come back before its weight beats (one ID, the δ
  burst issued first), so the held δ bytes are the run's when its weights arrive.  The
  codes ride the vector FIFO and the cache with their lanes: every fill writes them (0 in
  other modes), so a stale code only meets a column past out_ch.  The codes leave the
  cache's last group at I + 5 + WSK and are delayed CWD cycles to meet x's codes at
  I + SHT − 2; a change of D_E, WSK or SHT must keep CWD ≥ 1 (the check in
  `cv8_engine`).
