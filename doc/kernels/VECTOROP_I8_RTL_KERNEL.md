# VectorOPKernel8: the 8-bit VectorOPKernel (RTL)

The VectorOPKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.4),
`kernels/vectorop_i8_rtl/`.  It is a copy of the RTL VectorOPKernel
([VECTOROP_RTL_KERNEL](VECTOROP_RTL_KERNEL.md)) with modules `vo8_*`, top
`VectorOPKernel8`, VLNV `xilinx.com:hls:VectorOPKernel8:1.0` and driver
`xvectoropkernel8`.  The 8-bit bitstream replaces the int16 kernels (INT8_PLAN §8
decision 1), so the copy keeps the Q8.8 modes the libraries use — the ALU, the
activation unit and the softmax unit, bit-exact with the C++ model in
`kernels/vectorop_rtl/model` — and adds an int8 mode beside them (the maintainer's
choice of separate copies, 2026-11-24).  DIV is left out: no shipped library divides
(INT8_PLAN §10.5); op 3 reads b and passes a.

**Status (2026-11-24):** step 1 of §10.4, the CNN int8 path.
- **Supported:** the int8 mode's element-wise ops on static or offset (unsigned) int8
  operands: ADD, SUB, MUL, and a alone (Relu, Relu6, Clip through the clamp), each
  operand pre-shifted onto a common grid; int8 or offset outputs.
- **Verified:** the int8 fixtures of the specification, the Q8.8 fixtures (but DIV's) and
  the random gate (a third of the jobs int8); out of context at 300 MHz (see
  [Resources and timing](#resources-and-timing)).
- **Not yet:** blocked operands and outputs (channel blocks, two passes), the int8
  activation and softmax inputs, P written as blocks; a block design.

## Building and testing

```bash
cd build && cmake ..
make TestVectorOpI8Rtl          # Verilator testbench (build/kernels/vectorop_i8_rtl/vl/Vtb)
ctest -R VectorOpI8             # the Q8.8 fixtures, the 21 int8 fixtures, 300 random jobs and the
                                #   exhaustive Q8.8 activation / softmax cases; the driver, the
                                #   copied ROMs and the int8 fixtures checked current
make perf_vectorop_i8_rtl       # cycle counts, ideal memory (perf8_* the int8 jobs)
make synth_vectorop_i8_rtl      # Vivado OOC synthesis + P&R at 3.333 ns
python3 kernels/vectorop_i8_rtl/scripts/gen_fixtures.py   # regenerate the int8 fixtures
```

`Vtb --fixtures8 DIR` runs the int8 fixtures; `--random N` draws a third of its jobs in
the int8 mode.

## Interface contract

The RTL VectorOPKernel's registers, and four more (the control slave has 8 address bits):

| offset | register |
|---|---|
| 0x84 | fmt: b0 the int8 mode; b1 / b2 / b3 a / b / c offset (unsigned u stored as u − 128) |
| 0x8C | shift: b3:0 sa, b11:8 sb (the operands' pre-shifts, 0–15); b20:16 so (the output's right shift, 0–31) |
| 0x94 / 0x9C | clip_lo / clip_hi: the clamp's bounds (int32; reset to the full range) |

In the int8 mode (fmt b0):
- **Elements:** bytes, 16 per 128-bit word.  A run of `size` elements is
  `ceil(size / 16)` words; `a_inc` / `b_inc` are 0 or multiples of 16 elements; every run
  start is 16-byte aligned.  The output stride is `a_inc + b_inc`, as in Q8.8.
- **Ops:** `op` 0 ADD, 1 SUB, 2 MUL read a and b; any other code is a alone (unary, no
  b words).  `act`, `alpha` and the softmax registers are ignored.
- **Tails:** the last word of every output run is written whole, the bytes past `size`
  zero.

**Arithmetic** (`int8_spec.vop8`):

    A = q, or u = q + 128 (an offset operand)
    v = (A << sa) + (B << sb)   ADD
        (A << sa) − (B << sb)   SUB
        A · B                   MUL
        A << sa                 any other op
    v = min(max(v, lo'), hi')    lo', hi': clip_lo, clip_hi saturated to v's 25 bits
    r = rne(v / 2^so)
    stored: r saturated to [−128, 127], or to [0, 255] as u − 128 (an offset output)

With `int8_spec.vop8_shifts(op, fa, fb, fo)` this is the exact result rounded once into
the output's format, what the CNN study's VectorOP computes (`onnx_i8`).  ADD / SUB and
a unary op work on the grid `max(fa, fb, fo)`: an output finer than the operands comes
from the pre-shifts, so the output shift only ever shifts right.  MUL works at
`fa + fb`, and its output must be no finer.  A pre-shift past 15 bits is outside the
kernel (`vop8_shifts` raises).  A clamp bound is an integer at that grid (`vop8_grid`):
Relu is `[0, 2^31 − 1]`, Relu6 `[0, 6 · 2^grid]`.  v is at most 25 bits (`(255 << 15) · 2
< 2^24`), so bounds beyond that act as its edges.

## Architecture

The RTL VectorOPKernel's, with three changes:
- **`vo8_core`:** the int8 mode's geometry — 16 elements a word, strides `inc / 16`
  words, a contiguous range when `inc == size` and `size` is a multiple of 16; no input
  tail mask; b read for ops 0–2 only; the softmax geometry off.
- **`vo8_compute`:** an 8-lane int8 pipeline beside the 8-lane Q8.8 one, sharing its
  input registers, credits and output FIFO.  A word's two halves (bytes 0–7, 8–15) go in
  on two cycles, the input registers holding the word; the output word leaves with its
  second half.  10 stages:
  1. the input registers;
  2. the loaded integers (the byte, or the byte ^ 0x80 for an offset operand);
  3. the pre-shifts; the product A · B (a DSP48E2 per lane, M register);
  4. the sum and the difference; the product's P register;
  5. the op's v;
  6. v against the clamp's bounds (saturated to 25 bits and `lo' = min(lo, hi)`, job
     constants: `min(max(v, lo), hi)` as one select);
  7. the clamp;
  8. the rounding term `2^(so−1) − 1 + v[so]` (a job constant and one bit);
  9. the shift right by `min(so, 25)` (from 25 on, every v rounds to 0);
  10. saturation and the store into the word's half; a run's last word (every `nw`-th
      word taken) has its tail bytes zeroed.
- **`vo8_ctrl_s_axi`:** 8 address bits and the four registers.

## Performance

Verilator with ideal memory (`make perf_vectorop_i8_rtl`):

| job | int8 | Q8.8 |
|---|---:|---:|
| ADD, 65 536 elements | 8 406 | 8 514 |
| MUL, 65 536 elements | 8 482 | 8 514 |
| Relu, 65 536 elements | 8 457 | 8 514 |
| a bias over 64 rows of 1 024 (b replayed) | 8 422 | 8 518 |
| a residual add, 64 planes of 56 × 56 | 25 273 | — |

The int8 mode streams half a word a cycle (8 lanes; 16 lanes did one word, INT8_PLAN
§10.5): the Q8.8 mode's element rate at half the bytes.  On the board the ports'
bandwidth bounds a binary op, and the halved bytes are the gain.

## Resources and timing

xck26-sfvc784-2LV-c, out of context (`make synth_vectorop_i8_rtl`; Vivado 2025.2, place
and route at 3.333 ns, 2026-11-24):

| | VectorOPKernel8 | VectorOPKernel (AREA_PLAN §6) |
|---|---:|---:|
| LUT (of which LUTRAM) | 11.9 k | 9.6 k (0.5 k) |
| FF | 12.2 k | 10.7 k |
| BRAM36 | 30 | 30 |
| DSP48E2 | 43 (8 for the int8 products; the divider's gone) | 35 |
| WNS at 300 MHz | +0.155 ns | — |

The int8 lanes cost about 3 k LUT, about 345 per lane: two pre-shifters, the add and
the subtract, the clamp's two 25-bit compares and select, the 26-bit rounding add and
shifter, and the saturation.

**The area pass (INT8_PLAN §10.5)**, 19.4 → 11.9 k:
- 34-bit lanes with a left shift for finer outputs and 32-bit clamps, the products in
  LUTs, became 25-bit lanes: the left shift went into the pre-shifts (`vop8_shifts`
  takes the grid `max(fa, fb, fo)`), the clamp's bounds saturate to v's 25 bits, the
  products are in DSPs (−4.1 k);
- 8 int8 lanes instead of 16, and no divider (−3.4 k).

## Verification

- **`TestVectorOpI8Rtl`:**
  - the RTL VectorOPKernel's Q8.8 fixtures (197 of its 212: those with DIV are skipped)
    and its exhaustive activation / softmax cases against the C++ model;
  - the 21 int8 fixtures of `scripts/gen_fixtures.py` against the oracle
    `tb/verilator/vo8_ref.h`, and the oracle against them:
    - layers as the CNN study builds them, each result asserted equal to the exact value
      rounded half to even: residual adds of grids a few bits apart (one with a fused
      Relu into an unsigned tensor, one with Relu6), SUB, Relu / Relu6 to a coarser and a
      finer grid, a channel scale (MUL, b broadcast), a bias add (a broadcast), the
      replay bound;
    - raw registers: ties, so 0 / 1 / 13 / 24 / 31, the largest pre-shifts, a clamp with
      lo > hi or past v's 25 bits, offset operands and output, tails of 1 and 15 bytes;
  - 300 random jobs, a third of them int8 (shifts and clamps of real layers, at times any
    register value; strides outside the contract).
  - On 2026-11-24, 3 100 random jobs passed by hand: seeds 1 and 2 with random timing
    (2 with random reset state), 3 slow, 4 fast; after the 25-bit lanes 2 700 more (seeds
    11, 12 with random reset state, 13 slow); after the 8 lanes 3 300 more (seeds 21, 22
    with random reset state, 23 slow, 24 fast).
- **Found on the way:** the oracle's offset load (u is the byte ^ 0x80, not the byte as
  unsigned; the RTL and the specification had it right); the 8 lanes' tail index (the
  half weighs 8 bytes, not 16).
- **Not yet:** netlist equivalence, a block design, the board.

## Source files

`kernels/vectorop_i8_rtl/`:

| file | content |
|---|---|
| `rtl/vo8_*.sv`, `rtl/VectorOPKernel8.v` | the RTL VectorOPKernel's modules, renamed; the int8 mode in `vo8_core`, `vo8_compute`, `vo8_ctrl_s_axi` |
| `rtl/vo8_act_rom.sv`, `rtl/vo8_smx_rom.sv` | the RTL VectorOPKernel's tables (`scripts/gen_act_rom.py`, `gen_smx_rom.py`: its generators' text, renamed) |
| `tb/verilator/tb_main.cpp`, `vo8_ref.h`, `axi_models.h` | the testbench, the int8 oracle, the AXI models |
| `scripts/gen_fixtures.py` | the int8 fixtures from `int8_spec` → `hw/test_data/vecop_i8_test_data/` |
| `scripts/gen_driver.py` | the C driver (MatmulKernel's generator with this register table) |
| `scripts/gen_top_wrapper.py` | `VectorOPKernel8.v` from `vo8_core`'s header |
| `syn/` | the Vivado packaging, the OOC synthesis, the source list |
