# ConvKernel8: the 8-bit ConvKernel (RTL)

The ConvKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.3),
`kernels/conv_i8_rtl/`.  It is a fork of the int16 RTL ConvKernel
([CONV_RTL_KERNEL](CONV_RTL_KERNEL.md)) with modules `cv8_*`, top `ConvKernel8`, VLNV
`xilinx.com:hls:ConvKernel8:1.0` and driver `xconvkernel8`.

The grid is the maintainer's 512 MAC/cycle (INT8_PLAN §8 decision 2): today's 2 pixels ×
16 output × 16 input channels, 32 chains of 16 DSP48E2.
- **Weights:** int8, on each DSP's A port.
- **Activations:** int8 (static, or in blocks of 32 channels with a δ plane) or int16
  (W8A16).  They are widened as they load to `x · 2^(7 − δ)` (or the int16 x), the
  16-bit patch lanes on the B port.
- **Accumulation:** 40-bit, from a per-channel int32 bias seed; the output is rounded
  half to even by a per-channel shift and saturated to int8 or int16.
- **Reference:** bit-exact with `inference-scheduler/src/int8_spec.py`.

**Status (2026-11-24):** step 1 of §10.3.
- **Supported:** inputs int8 (static or blocked) and int16; int8 weights; the
  per-channel records; static int8 / int16 outputs with the y channel pattern; the
  padding value.
- **Verified:** the testbench, the fixtures of the specification, the DSP48E2 check and
  the random gate pass.  Out of context it closes 300 MHz (WNS +0.031 ns) in 18.8 k
  LUT, 36.4 k FF, 46 BRAM tiles, 50 URAM and 518 DSP
  ([Resources and timing](#resources-and-timing)).
- **Not yet:** blocked outputs (step 2); a block design.

## Building and testing

```bash
make TestConvI8Rtl            # Verilator testbench (build/kernels/conv_i8_rtl/vl/Vtb)
ctest -R ConvI8               # TestConvI8Rtl: 19 fixtures + 200 random jobs (~20 s);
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
| 0xE0 | fmt: b1:0 x (0 int8 static, 1 int8 blocked, 2 int16), b2 y int16 |
| 0xE8 | xpad: a tap outside the input, in the widened domain.  0, or −128 · 2^7 = −16384 for an offset (unsigned, `u − 128`) static x |
| 0xF0 / 0xF4 | d: the δ plane of a blocked x |

`bias` (0x28) now addresses the per-channel parameter records, which are always read;
`has_bias` (0xB8) is ignored.

**Layouts:**
- **x:** NCHW, int8 or int16.
- **δ plane:** one byte (low 3 bits) per (pixel, 32 channels), `[N][ceil(C/32)][H][W]`.
- **Weights:** int8.
  - Standard: `[out_ch][ic_tiles][kh][kw][16]`, so a kernel position is one 16-byte beat,
    with the lanes past in_ch 0.
  - Depthwise: `[out_ch][roundup(kh·kw, 16)]`.
- **Parameters:** 8 bytes per output channel, `{int32 bias, uint8 shift, 0, 0, 0}`.  The
  bias is the accumulator's seed: it includes the offset of an unsigned x
  (`int8_spec.offset_bias`).
- **y:** NCHW, or with the y channel pattern, int8 or int16.  Only y's bytes are written.

**Arithmetic:**

    x'  = x · 2^(7 − δ)  (blocked int8)  |  x · 2^7  (static int8)  |  x  (int16)
          xpad for a tap outside the input
    acc = bias + Σ_taps x' · w             (40 bits, wrapping)
    y   = sat(rne(acc / 2^s))              (per output channel; s ≤ 39, a larger one acts as 40)

A depthwise conv sums each channel's own taps.  Its x is best static: a per-channel
exponent folds into the channel's shift (`dwc`, INT8_PLAN §9.7).

## Architecture

The int16 kernel's structure ([CONV_RTL_KERNEL](CONV_RTL_KERNEL.md) §2), with these
differences:
- **Sequencer (`cv8_core`).**  A sweep also carries `d_cbase = (ni · ceil(in_ch/32) +
  ct/2) · in_hw`, the δ block of its channel tile.  The weight words per output channel
  are `n_pos · ic_tiles` (one beat a position, no half tiles); depthwise packs 16
  positions to a beat.
- **x loader (`cv8_xload`).**
  - Runs count bytes.
  - A blocked x's row adds one run of in_w δ bytes, the tile's block, into a 17th row
    buffer.
  - The emitter takes each column's raw values (16 int16 lanes, or 16 bytes and the
    column's δ) into a register, then widens them into the output register.  The two
    stages stall together.
- **Patch producer (`cv8_patch`).**  The line buffer and window reads are unchanged
  (16-bit `x'`).  A tap outside the input takes `xpad`, applied by a mux after the RAMs'
  output registers.  Its flag travels one stage behind the zero mask, so both meet the
  word.
- **Weight loader (`cv8_wload`):** every beat is one 16-lane entry of the vector FIFO.
- **Parameters (`cv8_bias`).**  The records are read in bursts of at most 256 beats that
  never cross 4 KiB, at most 2 in flight.  Two RAMs of one word per m-tile, each eight
  lane-pair LUTRAMs:
  - the 32-bit biases (the engine's seeds);
  - the 6-bit shifts (the drain's).
- **Engine (`cv8_engine`).**
  - Weight-cache lanes are 8 bits: four 32-bit RAMs per column, the same skew.
  - Seeds are the sign-extended bias.
  - The accumulator buffers are 640 bits (16 × 40) a word.
- **MAC chain (`cv8_mac_chain`).**  The int8 weight on the A port, the patch on B, the
  40-bit seed on C; the sum is the low 40 bits of P.  `ConvI8RtlDsp` checks the DSP48E2
  primitive against the behavioural model every cycle.
- **Drain (`cv8_drain`).**
  - The fill reads a pixel's 16 channels and hands the requantizer eight at a time (the
    second half from a held word).  A tile with more than 8 valid channels still takes
    two cycles a pixel.
  - The shifts travel with the request.
  - The requantizer has three stages:
    1. `+ 2^(s−1) − 1 + acc[s]`;
    2. the arithmetic shift;
    3. saturation.
  - A byte transposer of 16 banks at `{buffer, channel, word}`.  Byte b of channel
    m1's run is in bank `(m1 + b) mod 16` (int8) or `(2 (m1 mod 8) + b) mod 16` (int16).
  - The emitter rotates each word onto the run's byte alignment in y.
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

At the same grid the MAC-bound jobs are as fast as before.  The weight-load-bound
(depthwise, small m) jobs gain from one beat per position.  On the board the halved x
and weight bytes matter more: ConvKernel's x path is what the CCI throttles
(DEPTHWISE_PLAN §8.5).

## Resources and timing

xck26-sfvc784-2LV-c, out of context (`make synth_conv_i8_rtl`; Vivado 2025.2, place and
route at 3.333 ns, 2026-11-24):

| | ConvKernel8 | ConvKernel (AREA_PLAN §6) |
|---|---:|---:|
| LUT (of which LUTRAM) | 18.8 k (5.1 k) | 13.7 k (3.9 k) |
| FF | 36.4 k | 36.2 k |
| BRAM tiles | 46 (6 RAMB36 + 80 RAMB18) | 60 |
| URAM | 50 | 48 |
| DSP48E2 | 518 | 518 |
| WNS at 300 MHz | +0.031 ns | +0.001 ns |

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

**Where the extra LUTs are:**
- the drain's requantizer (eight 42-bit lanes);
- the 17 row buffers and the widening;
- the `xpad` mux (512 bits);
- the per-channel parameters (32-bit biases and the shifts, twice the int16 bias RAM).

The int8 weight cache leaves 32 RAMB18 where the int16 one took 32 RAMB36; the 40-bit
accumulators take 2 more URAM.

## Verification

- **`TestConvI8Rtl`:**
  - the 19 fixtures of `scripts/gen_fixtures.py`:
    - layers built as the studies build them (`encode_weights`, `block_round_float`
      along channels, the output exponent from the result);
    - three raw ones: every shift 0–39, saturation, full-range biases;
    - shapes: standard and depthwise, the int16 stems, an unsigned x with `xpad`,
      dilation, a MatMul-on-ConvKernel shape, a batch, ow-tiles, m-groups, a 7 × 7
      depthwise (n_pos 49), the y pattern;
  - 200 random jobs.
  - On 2026-11-24, 2 400 random jobs passed by hand, with every format and `xpad`
    choice: seeds 1–4 with random timing (2–4 with random reset state), 11 slow,
    12 fast.
  - After the timing fixes, 1 600 more passed: seeds 31 and 41 with random timing
    (41 with random reset state), 42 slow.
- **`ConvI8RtlDsp`:** 199 899 cycles, 0 mismatches.
- **Found on the way:**
  - the `xpad` flag a cycle early: the last pair's pixel 0 took the next beat's flag;
  - `ceil(n_pos / 16)` overflowing 6 bits at n_pos = 49, which made a 256-beat weight
    burst cross 4 KiB.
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
