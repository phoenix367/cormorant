# ConvKernel8: the 8-bit ConvKernel (RTL)

The ConvKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.3),
`kernels/conv_i8_rtl/`.  It is a fork of the int16 RTL ConvKernel
([CONV_RTL_KERNEL](CONV_RTL_KERNEL.md)) with modules `cv8_*`, top `ConvKernel8`, VLNV
`xilinx.com:hls:ConvKernel8:1.0` and driver `xconvkernel8`.

The grid is the maintainer's 512 MAC/cycle (INT8_PLAN §8 decision 2): 2 pixels × 16
output × 16 input channels.  Since INT8_PLAN §10.6 it takes two MACs per DSP48E2: 16
chains of 16 DSPs, each for a pixel and a pair of output channels, and two accumulating
DSPs behind each chain (288 DSPs where the unpacked grid took 512).
- **Weights:** int8 in [−127, 127], two channels' weights per DSP: `w1 · 2^19 + w0`
  from the pre-adder (`int8_spec.pack_pair`).  Or int16 (fmt b5, INT8_PLAN §11.5: P4, an
  LLM linear's activation as the conv weight in swapped roles): read as
  `int8_spec.w16_operand`, split into two int8 planes (`w16_planes`, both in
  [−127, 127]), each tap two instants of the window, at half the MAC rate.
- **Activations:** int8 (static, or in blocks of 32 channels with a δ plane) as they
  are, the 9-bit patch lanes on the B port.  Each pixel's 16-term sums are shifted by
  its block's `7 − δ` in the accumulating DSPs (`int8_spec`: the block sum enters the
  accumulator shifted).  An int16 x (W8A16) runs as two sweeps per channel tile, its
  high bytes (shift 8) and its low bytes (shift 0), at half the MAC rate.
- **Accumulation:** 40-bit, from a per-channel int32 bias seed; the output is rounded
  half to even by a per-channel shift and saturated to int8 or int16.
- **Reference:** bit-exact with `inference-scheduler/src/int8_spec.py`.

**Status (2026-11-25):** steps 1, 2a and 2b of §10.3, the area pass of §10.5, the
packed datapath of §10.6 and P4's kernel mode (§11.5 sub-step 2: int16 conv weights).
- **Supported:** inputs int8 (static or blocked) and int16; int8 weights, or int16 ones
  with an int8 x; the per-channel records; static int8 / int16 outputs with the y channel
  pattern; the padding value; int8 outputs blocked along pixels (the attention's P·V, so
  the o_proj input is blocked) and along channels (a CNN conv that only convs read).
- **Verified:** the testbench, the fixtures of the specification, the DSP48E2 check and
  the random gate pass.  Out of context it closes 300 MHz (WNS +0.015 ns) in 18.6 k
  LUT, 30.7 k FF, 52.5 BRAM tiles, 50 URAM and 294 DSP
  ([Resources and timing](#resources-and-timing)).  Step 1 alone took 18.8 k LUT.
- **Not yet:** a block design.

## Building and testing

```bash
make TestConvI8Rtl            # Verilator testbench (build/kernels/conv_i8_rtl/vl/Vtb)
ctest -R ConvI8               # TestConvI8Rtl: 38 fixtures + 200 random jobs (~35 s);
                              # ConvI8RtlFixtures: the fixtures are int8_spec's;
                              # ConvI8RtlDsp: cv8_mac_chain against Vivado's DSP48E2 model;
                              # ConvI8RtlDriver: the driver's register table vs the RTL
make lint_conv_i8_rtl perf_conv_i8_rtl driver_conv_i8_rtl
make package_conv_i8_rtl synth_conv_i8_rtl xsim_conv_i8_rtl
python3 kernels/conv_i8_rtl/scripts/gen_fixtures.py [--check]   # the fixtures, from int8_spec
```

The testbench takes the int16 kernel's options, plus `CV8_DUMP=1` to print each job and
every output element.  A `--case` geometry's 16th number is `fmt` (in place of
`has_bias`).

Every job checks the following:
- every byte of the y region against the C++ oracle `tb/verilator/cv8_ref.h` on the same
  DDR image, so the poisoned bytes outside the planes must stay untouched;
- on a fixture, the oracle against the specification's y;
- the AXI protocol on every port;
- that a job outside the contract (or of zero size) writes nothing.

## Interface contract

**Unchanged from ConvKernel:** the ports, the register map up to 0xD8, the y channel
pattern, the geometry contract, the sweep order and the m_axi bus parameters.

**New registers:**

| offset | register |
|---|---|
| 0xE0 | fmt: b1:0 x (0 int8 static, 1 int8 blocked, 2 int16), b2 y int16, b3 / b4 y int8 blocked along pixels / channels (b2 over b3 over b4), b5 conv weights int16 |
| 0xE8 | xpad: a tap outside the input, as the accumulator sees it.  An int8 x: its byte · 2^7, 0 or −128 · 2^7 = −16384 for an offset (unsigned, `u − 128`) static x (the byte is bits 14:7; bits 15 and 6:0 are ignored); an int16 x: any value |
| 0xF0 / 0xF4 | d: the δ plane of a blocked x |
| 0xF8 / 0xFC | dy: the δ plane of a blocked y |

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
          [−32 639, 32 639], a low byte 0x80 read one higher
    acc = bias + Σ_taps x' · w             (40 bits, wrapping)
          computed as Σ_instants 2^code · Σ_16 lanes x · w: code = 7 − δ (int8), or
          8 and 0 for an int16 x's bytes hi = x[15:8] + x[7], lo = sext(x[7:0]);
          int16 weights: per tap the plane hi = w[15:8] + w[7] at code 15 − δ, then
          lo = sext(w[7:0]) at 7 − δ (int8_spec.w16_planes; a padded tap 15, then 7)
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

## Architecture

The int16 kernel's structure ([CONV_RTL_KERNEL](CONV_RTL_KERNEL.md) §2), with these
differences:
- **Sequencer (`cv8_core`).**  A sweep also carries `d_cbase = (ni · ceil(in_ch/32) +
  ct/2) · in_hw`, the δ block of its channel tile.  The weight words per output channel
  are `wpos · ic_tiles` (`wpos` = n_pos, one beat a position, no half tiles; int16
  weights 2 · n_pos); depthwise packs 16 positions to a beat.  An int16 x takes two sweeps
  per channel tile, the second (`lo`) seeded from the first's sums and reading the same
  rows and weights again.  int16 weights change no sweep: the window is 2 · n_pos
  instants (`n_win`).
- **x loader (`cv8_xload`).**
  - Runs count bytes.
  - A blocked x's row adds one run of in_w δ bytes, the tile's block, into a 17th row
    buffer.
  - The emitter takes each column's raw values (16 int16 lanes, or 16 bytes and the
    column's δ) into a register, then 9-bit lanes and the δ into the output register:
    an int8 x as it is, an int16 x as the sweep's byte half (`lo = sext(x[7:0])`,
    `hi = x[15:8] + x[7]` in [−128, 128]).  The two stages stall together.
- **Patch producer (`cv8_patch`).**  The line buffer holds the 9-bit lanes, bank 0 also
  the column's δ.  A beat carries per pixel its 16 lanes and a 4-bit shift code: `7 − δ`,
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
- **Parameters (`cv8_bias`).**  The records are read in bursts of at most 256 beats that
  never cross 4 KiB, at most 2 in flight.  Two RAMs of one word per m-tile, each eight
  lane pairs:
  - the 32-bit biases (the engine's seeds): eight 64 × 128 block RAMs (INT8_PLAN §10.7),
    read through their address registers with the LUTRAMs' latency;
  - the 6-bit shifts (the drain's): LUTRAMs.
- **Engine (`cv8_engine`).**
  - Weight-cache lanes are 8 bits: four 32-bit RAMs per channel; channels 2j and 2j + 1
    feed grid column j.  Group k of a channel is read 4k cycles late and lane 4k + r
    passes r registers (every weight lane at E + l − 1).
  - **int16 weights:** a tap p is two instants of the window, its high plane at 2p and
    its low plane at 2p + 1, and two cache positions, the same linear index (address
    `{bank, tile, 2p + plane}` instead of `{bank, tile, khi, kwi}`; the fill writes in
    that order).  Tile 0 takes the tap's patch beat at 2p and pops it at 2p + 1; the
    replay file is written at both, so tiles 1..G−1 read it as before.  The high instant
    ORs 8 into the pixels' codes (an int8 x's code is ≤ 7) at I + 3.  Pixel 1 still seeds
    at position 1, and the window's sums are stored once: no accumulator round trip.
  - The patch lanes (9 bits) reach the 8 grid columns through the int16 kernel's trees.
  - Each pixel's shift code rides the patch beat to a delay line, becomes the one-hot
    `2^code` (16 bits: codes 0–15) and reaches the chains' accumulating DSPs at E + 18.
  - Seeds are the sign-extended bias or the stored sums, read 20 cycles after the issue
    from the control delay line so that they reach the accumulating DSPs' C ports at
    E + 20.  The accumulator buffers are 640 bits (16 × 40) a word.
- **MAC chain (`cv8_mac_chain`): the packed pair.**
  - 16 DSPs: the patch lane on B, `w0` on A and `w1 · 2^19` on D, the pre-adder's
    sum times the lane, summed down the cascade: `P = S1 · 2^19 + S0`.  With weights in
    [−127, 127] and lanes in [−128, 128] both 16-term sums fit 19 bits.
  - Two accumulating DSPs take the fields apart in their pre-adders (`S0 =
    sext(P[18:0])`; `S1 = P[37:19] + P[18]`, the low field's borrow), multiply by the
    one-hot `2^code` on B (up to 2^15 on the 18-bit signed port: |S · 2^code| < 2^34), add
    the seed on C (its register's reset zeroes it unless the pixel seeds now) and sum a
    window's instants (W = P).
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

## Performance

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

## Resources and timing

xck26-sfvc784-2LV-c, out of context (`make synth_conv_i8_rtl`; Vivado 2025.2, place and
route at 3.333 ns, 2026-11-24; the int16 weights 2026-11-25):

| | ConvKernel8 (int16 weights, §11.5) | biases in BRAM, §10.7 | packed, §10.6 | after the area pass | steps 1 + 2 | steps 1 + 2a | step 1 | ConvKernel (AREA_PLAN §6) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LUT (of which LUTRAM) | 18.6 k (4.6 k) | 18.2 k (4.6 k) | 19.5 k (5.8 k) | 20.0 k | 23.8 k (5.8 k) | 22.1 k (5.1 k) | 18.8 k (5.1 k) | 13.7 k (3.9 k) |
| FF | 30.7 k | 30.4 k | 29.8 k | 38.0 k | 38.4 k | 37.9 k | 36.4 k | 36.2 k |
| BRAM tiles | 52.5 (12 RAMB36 + 81 RAMB18) | 52.5 | 44.5 (4 RAMB36 + 81 RAMB18) | 46 (6 RAMB36 + 80 RAMB18) | 46 | 46 | 46 | 60 |
| URAM | 50 | 50 | 50 | 50 | 50 | 50 | 50 | 48 |
| DSP48E2 | 294 | 294 | 294 | 518 | 518 | 518 | 518 | 518 |
| WNS at 300 MHz | +0.015 ns | +0.023 ns | +0.020 ns | +0.018 ns | +0.037 ns | +0.050 ns | +0.031 ns | +0.001 ns |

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
  - the 38 fixtures of `scripts/gen_fixtures.py`:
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
      value).
  - 200 random jobs; about 15 % of them set b5, int16 weights (12 % inside its contract;
    the others must write nothing).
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
  P4 the codes 0–15, a quarter of the instants at 15).
- **int16 weights (P4, 2026-11-25):**
  - the existing fixtures and the `--perf` set at the same cycles as before (fast
    timing), so every existing mode is bit-identical and no slower;
  - the 38 fixtures with random, slow and fast timing; 5 400 random jobs (seeds 1–8, 600
    each: random, slow and fast timing, 5, 6 and 8 with random reset state; seed 1 again
    at fast timing), of which about 12 % ran int16 weights and 3 % were outside their
    contract;
  - a mutation (32 640 let past the upper clamp) fails all ten int16-weight fixtures.
- **Found on the way:**
  - the `xpad` flag a cycle early: the last pair's pixel 0 took the next beat's flag;
  - `ceil(n_pos / 16)` overflowing 6 bits at n_pos = 49, which made a 256-beat weight
    burst cross 4 KiB;
  - the scan's "fits at no shift" encoded as 8, which the block minimum ignored (the spec:
    such a block takes d = 0).
- **Not yet:** netlist equivalence (`tools/neteq`), a block design, the board.

## Source files

`kernels/conv_i8_rtl/`:
- `rtl/`: `cv8_pkg`, `cv8_core`, `cv8_ctrl_s_axi`, `cv8_xload`, `cv8_patch`, `cv8_wload`,
  `cv8_bias`, `cv8_engine`, `cv8_mac_chain`, `cv8_drain`, `cv8_ywriter`, `cv8_fifo`,
  `cv8_lutram`, `cv8_div`, and `ConvKernel8.v`, generated by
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
  words.
- **int16 weights:** the fill's cache position and the issue's are both the window
  index `2p + plane` (the high plane even); a tap's patch beat is popped at its odd
  instant only, and the replay file is written at both instants; the high flag joins the
  code at I + 3, with `pd[2]`'s instant; a window is at most MAXWIN = 64 instants, which
  HAZ, the replay file, the cache tile and the weight burst all assume.
