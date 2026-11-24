# PoolingKernel8: the 8-bit PoolingKernel (RTL)

The PoolingKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.8),
`kernels/pool_i8_rtl/`.  It is a copy of the RTL PoolingKernel
([POOL_RTL_KERNEL](POOL_RTL_KERNEL.md)) with modules `pl8_*`, top `PoolingKernel8`, VLNV
`xilinx.com:hls:PoolingKernel8:1.0` and driver `xpoolingkernel8`.  The 8-bit bitstream
replaces the int16 kernels (INT8_PLAN §8 decision 1), so the copy keeps MAX and AVG on
Q8.8, bit-exact with the C++ model in `kernels/pool_rtl/model`, and adds an int8 mode.
Lp is left out: no shipped library pools with it (INT8_PLAN §10.5), and its squares and
square root took 18 of the kernel's 29 DSPs.

**Status (2026-11-25):** the CNN int8 path of §10.4.
- **Supported:** MaxPool and AveragePool (and their global forms within the 7 × 7
  window) on static or offset (unsigned) int8 tensors, int8 or offset outputs; the
  RTL PoolingKernel's geometry (padding, stride, dilation, count_include_pad, the
  W-tiles); MAX and AVG on Q8.8 as before.
- **Verified:** the RTL PoolingKernel's fixtures (but Lp's), 35 int8 fixtures from the
  specification and 3 100 random jobs (half int8) bit-exact; out of context at
  300 MHz ([Resources and timing](#resources-and-timing)).
- **Not yet:** channel-blocked inputs (§10.4: `i8bv` / `i8ba`); a block design.

## Building and testing

```bash
cd build && cmake ..
make TestPoolI8Rtl              # Verilator testbench (build/kernels/pool_i8_rtl/vl/Vtb)
ctest -R PoolI8                 # the Q8.8 fixtures (but Lp's), the 35 int8 fixtures and 200
                                #   random jobs; the driver; the int8 fixtures checked current
make perf_pool_i8_rtl           # cycle counts, ideal memory (each shape also in int8)
make synth_pool_i8_rtl          # Vivado OOC synthesis + P&R at 3.333 ns
python3 kernels/pool_i8_rtl/scripts/gen_fixtures.py   # regenerate the int8 fixtures
```

`Vtb --fixtures8 DIR` runs the int8 fixtures; `--random N` draws half its jobs in the
int8 mode; `--case "... cip fmt shift"` takes the int8 fields last.

## Interface contract

**Unchanged from PoolingKernel:** the ports, the register map up to 0xA8, the geometry
contract and the m_axi bus parameters.  `lp_order` (0xA0) is ignored.

**New registers:**

| offset | register |
|---|---|
| 0xB0 | fmt: b0 the int8 mode, b1 x offset (unsigned, stored `u − 128`), b2 y offset |
| 0xB8 | shift: the int8 AVG's `sh`, the output's exponent minus the input's (signed, \|sh\| ≤ 8) |

**The contract** adds `pool_type` ∈ {0 MAX, 1 AVG} (Lp is outside it: the job reads and
writes nothing), and for an int8 AVG \|shift\| ≤ 8.

**Layouts:** x and y NCHW, int16 (Q8.8) or bytes (the int8 mode), as the RTL
PoolingKernel's; an int8 output run's first and last words carry byte strobes for the
run's own bytes.

**Arithmetic of the int8 mode** (`int8_spec.pool8`, the CNN study's `onnx_i8` pooling):

    v    = a tap's value: the byte q, or u = q + 128 for an offset x
    MAX  r = the largest in-bounds v (none: the output's low end)
    AVG  r = rne(S · 2^sh / d): S the in-bounds taps' sum, d = pool_h · pool_w with
         count_include_pad, else the in-bounds taps (d = 0: r = 0)
    y    = r saturated to [−128, 127], or to [0, 255] and stored as u − 128

MaxPool keeps the input's exponent (any `fmt` pairs work: an offset x into a signed y
saturates at 127).

## Architecture

The RTL PoolingKernel's structure (POOL_RTL_KERNEL §2), with these differences:
- **Loader (`pl8_loader`).**  An int8 run's DDR words are `(off mod 16 + len + 15) / 16`
  from `x + off / 16`.  An expander between the word FIFO and the emitter makes each
  DDR word two words of 16-bit lanes (bytes 0–7, then 8–15; q sign-extended, or u
  zero-extended).  It skips the first half where the run starts at byte 8 or later and
  stops at the run's line-buffer word count, so the emitter sees an int16 run of the same
  elements; its descriptors are the int16 ones.  The expander works from the head of a
  run FIFO pushed with each descriptor and popped with its run's last half, so runs
  follow back to back.  That FIFO holds one run more than the descriptor FIFO, so its
  room also gates the issue (missing it lost a run's entry once eight channels of runs
  queued; random jobs of one or two channels passed).
- **Emitter (`pl8_emit`):** unchanged.  The lanes hold q or u, padded taps MAX's −32768
  or AVG's 0.
- **Reducer (`pl8_reduce`).**  No Lp: the 16 lanes' x · x DSPs, \|x\| and LP-2's square
  root are gone.  The finaliser (10 stages, one channel of two positions a cycle) has the
  int8 paths beside the Q8.8 ones:
  - S = a / 2^8, exact (the lanes are integers);
  - AVG: `q0 = (S · R(d)) >> (25 − sh)` with `R(d) = ceil(2^25 / d)` from a 64-entry
    table (one DSP); `r = S·2^max(sh,0) − q0·d·2^max(−sh,0)` (one DSP) brought into
    [0, den) by one step; rne from 2r against den, ties to even.
    `int8_spec.pool8_div_hw` is this computation, and `test_int8_spec.py` checks it
    equals the exact rne for every window sum, d = 1…49 and sh = −8…8;
  - the byte, saturated, in the lane's low half.
- **Writer (`pl8_writer`).**  The fill is unchanged (a column's byte in its 16-bit entry,
  at the int16 layout).  An int8 DDR word k holds the run's bytes `16k + b − (e mod 16)`,
  which are the row buffer's words `2k − e[3]` (b < 8) and `2k + 1 − e[3]` (b ≥ 8).  The
  drain reads them on two cycles (an output word every second cycle: the int16 element
  rate) and writes the word with a strobe per byte.

## Performance

Verilator with ideal memory (`make perf_pool_i8_rtl`; Q8.8 cycles against the RTL
PoolingKernel's):

| job | PoolingKernel | PoolingKernel8, Q8.8 | PoolingKernel8, int8 |
|---|---:|---:|---:|
| max 3×3 s2, 64 ch, 112² (the ResNet-18 stem pool) | 123 571 | 123 571 | 123 570 |
| max 2×2 s2, 64 ch, 56² | 27 259 | 27 255 | 27 258 |
| max 3×3 s1, 32 ch, 28² | 15 085 | 15 088 | 15 083 |
| global average 7×7, 512 ch | 10 284 | 10 285 | 10 291 |
| global average 7×7, 1 024 ch | 20 462 | 20 461 | 20 468 |
| avg 2×2 s2, 16 ch, 28² (LeNet) | 2 170 | 2 169 | 2 180 |

The int8 mode runs at the Q8.8 element rate on half the bytes; on the board the
halved reads and writes matter more than these ideal-memory cycles.

## Resources and timing

xck26-sfvc784-2LV-c, out of context (`make synth_pool_i8_rtl`; Vivado 2025.2, place and
route at 3.333 ns, 2026-11-25):

| | PoolingKernel8 | PoolingKernel (AREA_PLAN §6) |
|---|---:|---:|
| LUT (of which LUTRAM) | 10.8 k (3.4 k) | 10.7 k (3.4 k) |
| FF | 10.8 k | 10.5 k |
| BRAM tiles | 3 (2 RAMB36 + 4 RAMB18) | 3 |
| DSP48E2 | 11 | 29 |
| WNS at 300 MHz | +0.059 ns | +0.184 ns |

The int8 mode (the expander, the finaliser's division, the writer's byte packing) costs
about the LUTs that Lp's removal saves: the reducer is 2.0 k LUT where the RTL
PoolingKernel's was 2.8 k before AREA_PLAN's pass.

## Verification (2026-11-25)

- **`TestPoolI8Rtl`:** the RTL PoolingKernel's 36 fixtures without Lp against the C++
  model; the 35 int8 fixtures of `scripts/gen_fixtures.py` (layers as the CNN study
  builds them, each asserted equal to its float computation, and raw ones: every shift
  from −8 to 8, saturation, padding in and out of the count, dilation, W-tiles, batches,
  channels past a tile) against the oracle `tb/verilator/pl8_ref.h` and their y.hex.
- **Random jobs:** 3 100 bit-exact, half int8 (about a quarter int8 averages), and Lp
  and out-of-range shifts as contract violations: seed 1 random (600), 2 slow, 3 fast,
  4 and 5 the board timings, 6 random with random reset state (500 each).
- **`PoolI8RtlFixtures`** regenerates the int8 fixtures and compares;
  **`PoolI8RtlDriver`** checks the driver's register table.

## Source files

`kernels/pool_i8_rtl/`:
- `rtl/`: `pl8_pkg`, `pl8_core`, `pl8_ctrl_s_axi`, `pl8_loader`, `pl8_emit`, `pl8_reduce`,
  `pl8_writer`, `pl8_fifo`, `pl8_rs`, `pl8_lutram`, and `PoolingKernel8.v`, generated by
  `scripts/gen_top_wrapper.py`.
- `tb/verilator/`: `tb_main.cpp`, `pl8_ref.h`, `axi_models.h`.
- `scripts/`: `gen_fixtures.py`, `gen_driver.py`, `gen_top_wrapper.py`, `lint_waivers.vlt`.
- `syn/`: `rtl_files.tcl`, `package_ip.tcl`, `synth_ooc.tcl`.
