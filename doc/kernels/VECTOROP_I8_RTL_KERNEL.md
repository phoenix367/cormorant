# VectorOPKernel8: the 8-bit VectorOPKernel (RTL)

The VectorOPKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.4),
`kernels/vectorop_i8_rtl/`.  It is a copy of the RTL VectorOPKernel
([VECTOROP_RTL_KERNEL](VECTOROP_RTL_KERNEL.md)) with modules `vo8_*`, top
`VectorOPKernel8`, VLNV `xilinx.com:hls:VectorOPKernel8:1.0` and driver
`xvectoropkernel8`.  The 8-bit bitstream replaces the int16 kernels (INT8_PLAN §8
decision 1), so the copy keeps every Q8.8 mode — the ALU, DIV, the activation unit and
the softmax unit, bit-exact with the C++ model in `kernels/vectorop_rtl/model` — and adds
an int8 mode beside them (the maintainer's choice of separate copies, 2026-11-24).

**Status (2026-11-24):** step 1 of §10.4, the CNN int8 path.
- **Supported:** the int8 mode's element-wise ops on static or offset (unsigned) int8
  operands: ADD, SUB, MUL, and a alone (Relu, Relu6, Clip through the clamp), each
  operand pre-shifted onto a common grid; int8 or offset outputs.
- **Verified:** the int8 fixtures of the specification, the Q8.8 fixtures and the random
  gate (a third of the jobs int8); out of context at 300 MHz (see
  [Resources and timing](#resources-and-timing)).
- **Not yet:** blocked operands and outputs (channel blocks, two passes), the int8
  activation and softmax inputs, P written as blocks; a block design.

## Building and testing

```bash
cd build && cmake ..
make TestVectorOpI8Rtl          # Verilator testbench (build/kernels/vectorop_i8_rtl/vl/Vtb)
ctest -R VectorOpI8             # the Q8.8 fixtures, the 20 int8 fixtures, 300 random jobs and the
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
| 0x8C | shift: b3:0 sa, b11:8 sb (the operands' pre-shifts, 0–15); b21:16 so (the output's shift, signed, −32…31) |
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
    v = min(max(v, clip_lo), clip_hi)
    r = rne(v / 2^so)  (so ≥ 0),   v · 2^−so  (so < 0)
    stored: r saturated to [−128, 127], or to [0, 255] as u − 128 (an offset output)

With `int8_spec.vop8_shifts(op, fa, fb, fo)` — the finer operand's grid for ADD / SUB,
`fa + fb` for MUL — this is the exact result rounded once into the output's format, what
the CNN study's VectorOP computes (`onnx_i8`).  Two operands more than 15 bits apart are
outside the kernel (`vop8_shifts` raises).  A clamp bound is an integer at that grid
(`vop8_grid`): Relu is `[0, 2^31 − 1]`, Relu6 `[0, 6 · 2^grid]`.

## Architecture

The RTL VectorOPKernel's, with three changes:
- **`vo8_core`:** the int8 mode's geometry — 16 elements a word, strides `inc / 16`
  words, a contiguous range when `inc == size` and `size` is a multiple of 16; no input
  tail mask; b read for ops 0–2 only; the softmax geometry off.
- **`vo8_compute`:** a 16-lane int8 pipeline beside the 8-lane Q8.8 one, sharing its
  input registers, credits and output FIFO (10 stages):
  1. the input registers;
  2. the loaded integers (the byte, or the byte ^ 0x80 for an offset operand);
  3. the pre-shifts; the product A · B (multiplier M register);
  4. the sum and the difference; the product's P register;
  5. the op's v;
  6. v against the clamp's bounds (`lo' = min(lo, hi)`, a job constant: `min(max(v, lo),
     hi)` as one select);
  7. the clamp;
  8. the rounding term `2^(so−1) − 1 + v[so]` (a job constant and one bit);
  9. the shift right by so, or left by `min(−so, 10)` (from 10 on every nonzero v
     saturates);
  10. saturation and the store; a run's last word (every `nw`-th word taken) has its
      tail bytes zeroed.
- **`vo8_ctrl_s_axi`:** 8 address bits and the four registers.

## Performance

Verilator with ideal memory (`make perf_vectorop_i8_rtl`):

| job | int8 | Q8.8 |
|---|---:|---:|
| ADD, 65 536 elements | 4 419 | 8 514 |
| MUL, 65 536 elements | 4 416 | 8 514 |
| Relu, 65 536 elements | 4 417 | 8 514 |
| a bias over 64 rows of 1 024 (b replayed) | 4 421 | 8 518 |
| a residual add, 64 planes of 56 × 56 | 12 808 | — |

Both modes stream about one word a cycle, so the int8 mode moves twice the elements.  On
the board the ports' bandwidth bounds a binary op, and the halved bytes are the gain.

## Resources and timing

xck26-sfvc784-2LV-c, out of context (`make synth_vectorop_i8_rtl`; Vivado 2025.2, place
and route at 3.333 ns, 2026-11-24):

| | VectorOPKernel8 | VectorOPKernel (AREA_PLAN §6) |
|---|---:|---:|
| LUT (of which LUTRAM) | 19.4 k (0.7 k) | 9.6 k (0.5 k) |
| FF | 16.7 k | 10.7 k |
| BRAM36 | 30 | 30 |
| DSP48E2 | 35 | 35 |
| WNS at 300 MHz | +0.104 ns | — |

The int8 lanes cost 9.8 k LUT, about 600 per lane: two pre-shifters, the add and the
subtract, a 9 × 9 multiplier in LUTs, the clamp's two 32-bit compares and select, the
34-bit rounding add and shifter, and the saturation.  The worst paths run from the clamp
bounds into the lanes' compares.

**The 8-bit build's area.**  The three 8-bit kernels so far add about 28.5 k LUT over the
int16 ones (MatmulKernel8 +8.6 k, ConvKernel8 +10.1 k, VectorOPKernel8 +9.8 k).  The
production design is 87.0 k of 117.1 k LUT, and a build placed at 97.7 k did not route,
so the 8-bit bitstream needs cuts (INT8_PLAN §10.4).  Here the candidates are:
- narrower lanes: v is 27 bits, so the clamp's bounds can be cut to 27 bits per job and
  the rounding and the shift kept at 28;
- 8 int8 lanes, half the area at half the element rate, which the ports' bandwidth may
  hide on the board.

## Verification

- **`TestVectorOpI8Rtl`:**
  - the RTL VectorOPKernel's 212 Q8.8 fixtures and its exhaustive activation / softmax
    cases against the C++ model;
  - the 20 int8 fixtures of `scripts/gen_fixtures.py` against the oracle
    `tb/verilator/vo8_ref.h`, and the oracle against them:
    - layers as the CNN study builds them, each result asserted equal to the exact value
      rounded half to even: residual adds of grids a few bits apart (one with a fused
      Relu into an unsigned tensor, one with Relu6), SUB, Relu / Relu6 to a coarser and a
      finer grid, a channel scale (MUL, b broadcast), a bias add (a broadcast), the
      replay bound;
    - raw registers: ties, so −32 / −5 / 1 / 13 / 31, the largest pre-shifts, a clamp
      with lo > hi, offset operands and output, tails of 1 and 15 bytes;
  - 300 random jobs, a third of them int8 (shifts and clamps of real layers, at times any
    register value; strides outside the contract).
  - On 2026-11-24, 3 100 random jobs passed by hand: seeds 1 and 2 with random timing
    (2 with random reset state), 3 slow, 4 fast.
- **Found on the way:** the oracle's offset load (u is the byte ^ 0x80, not the byte as
  unsigned; the RTL and the specification had it right).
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
