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

**Status (2026-11-25):** step 1 of §10.4, the CNN int8 path, and the table activation
mode (INT8_PLAN §11.8).
- **Supported:**
  - the int8 mode's element-wise ops on static or offset (unsigned) int8 operands: ADD,
    SUB, MUL, and a alone (Relu, Relu6, Clip through the clamp), each operand
    pre-shifted onto a common grid; int8 or offset outputs;
  - the table activation mode (fmt 0x11): an int16 tensor in, an int8 tensor out,
    through any activation monotone on two branches (SiLU, GELU, sigmoid) as
    `int8_spec.act8` specifies — how YOLOv5n's SiLU goes from a conv's int16 output into
    the next conv's static int8 operand.
- **Verified:** the int8 and table-mode fixtures of the specification, the Q8.8 fixtures
  (but DIV's) and the random gate (a third of the jobs int8, a quarter of those in the
  table mode); out of context at 300 MHz (see [Resources and timing](#resources-and-timing)).
- **Not yet:** blocked operands and outputs (channel blocks, two passes), the int8
  softmax input, P written as blocks; a block design.

**2027-01-02:** the softmax's narrow column mode, in the builds of a platform with
`kernels.vectorop.smx_narrow` (the BCU-1525 card's, parameter `SMX_NARROW = 1`): a decode
step's softmax of one KV group in one call ([The narrow softmax mode](#the-narrow-softmax-mode-smx_narrow-builds),
[CONV8_WIDE_PLAN](../plans/CONV8_WIDE_PLAN.md) §9).  The KV260's build is unchanged.

## Building and testing

```bash
cd build && cmake ..
make TestVectorOpI8Rtl          # Verilator testbench (build/kernels/vectorop_i8_rtl/vl/Vtb)
make TestVectorOpI8RtlNarrow    # the same, the kernel built with SMX_NARROW = 1 (vln/Vtb)
ctest -R VectorOpI8             # the Q8.8 fixtures, the 30 int8 fixtures (21 element-wise, 9 in
                                #   the table mode), 300 random jobs and the exhaustive Q8.8
                                #   activation / softmax cases; the driver, the copied ROMs and
                                #   the int8 fixtures checked current
make perf_vectorop_i8_rtl       # cycle counts, ideal memory (perf8_* the int8 and table jobs)
make synth_vectorop_i8_rtl      # Vivado OOC synthesis + P&R at 3.333 ns
python3 kernels/vectorop_i8_rtl/scripts/gen_fixtures.py   # regenerate the int8 fixtures
```

`Vtb --fixtures8 DIR` runs the int8 fixtures; `--random N` draws a third of its jobs in
the int8 mode, a quarter of those in the table mode.

## Interface contract

The RTL VectorOPKernel's registers, and seven more (the control slave has 8 address bits;
every register resets to 0 but the clamp's):

| offset | register |
|---|---|
| 0x84 | fmt: b0 the int8 mode; b1 / b2 / b3 a / b / c offset (unsigned u stored as u − 128); b4 with b0 the table activation mode (fmt 0x11; b4 alone is ignored) |
| 0x8C | shift: b3:0 sa, b11:8 sb (the operands' pre-shifts, 0–15); b20:16 so (the output's right shift, 0–31) |
| 0x94 / 0x9C | clip_lo / clip_hi: the clamp's bounds (int32; reset to the full range) |
| 0xA4 / 0xA8 | tab: the table mode's image, a 64-bit DDR address (low / high word, as a, b, c) |
| 0xB0 | split: the table mode's branch point (int32) |
| 0xB8 | smx_ncol: b31 the softmax's narrow column mode, b3q+2..3q column q's shift offset (q 0..7); read by `SMX_NARROW` builds only |

The driver (`xvectoropkernel8.h`) has `XVectoropkernel8_Set_<reg>` / `_Get_<reg>` for
each, `_Set_tab` taking a `u64`.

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

### The table activation mode (fmt 0x11)

**Arithmetic** (`int8_spec.act8_search`, INT8_PLAN §11.8).  With T[2][256] the job's
table, per int16 element x:

    b   = x < split                      (signed, int32)
    x'  = b ? −x : x                     (17 bits: x = −32768 gives 32768)
    pos = 0;  for s = 7 .. 0:  pos += 2^s  where  T[b][pos + 2^s − 1] <= x'
    stored: pos − 128

- **Exactly the search**, for any table: the hardware compares with every int32 entry
  (it saturates them to 17 bits at the load, which keeps each comparison, since every x'
  is in [−32768, 32768]).  For sorted tables (non-decreasing over 0 .. 254) pos is the
  count of T[b][0..254] ≤ x', `int8_spec.act8`.  T[b][255] (the pad, `ACT8_INF`) is never
  read: the search's last index is 254.
- **The specification's tables:** `act8_table(fn, fi, fo, unsigned)` derives split and T
  from the study's function rounded once into the output's format, on all 65 536 inputs
  (T[0] the upper branch's thresholds of x, T[1] the lower's of −x).  A signed output's
  index is the code + 128, an unsigned one's the code u, stored as u − 128 either way: the
  hardware does not tell them apart, and the fmt offset bits are ignored.
- **Ignored:** op, act, alpha, shift, clip_lo / clip_hi, the softmax registers, the
  offset bits b1 – b3, fmt's bits from b5, and b's address (gmem1 reads the table).

**The table:** `tab` is the 16-byte aligned address of the 2 KiB image, 512 little-endian
int32, T[0][0..255] then T[1][0..255] (`int8_spec.act8_image`).  Every job reads it from
DDR first, 128 words on gmem1 (two bursts of 64 beats), so a job may rewrite it for the
next.

**Geometry:**
- **a:** int16 elements, 8 a word (Q8.8's layout).  Run o (o < outer) is `size` elements
  from byte a + 16 · o · ⌊a_inc / 8⌋: ⌈size / 8⌉ words, the last one's lanes past `size`
  read and ignored.  a_inc = 0 is one run read for every o (replayed from the read port's
  RAM up to 2 048 elements, read again beyond); a_inc == size with size a multiple of 8
  reads one contiguous range.
- **c:** int8 bytes, 16 a word.  Run o is ⌈size / 16⌉ words from byte
  c + 16 · o · ⌊(a_inc + b_inc) / 16⌋, written whole and in run order: two a words make an
  output word, a run's last word alone when ⌈size / 8⌉ is odd; the bytes past `size` are
  0.  b_inc only adds to the output stride.
- **The contract:** a, c and tab 16-byte aligned; a_inc 0 or a multiple of 16 elements, b_inc
  0 or a multiple of 16, so the c stride a_inc + b_inc (bytes) is a multiple of 16 and
  every run starts 16-byte aligned; the c runs do not overlap (a_inc + b_inc ≥ size or
  outer = 1), nor does c overlap a or the table.  Outside it the walk above still holds,
  word for word: other increments are floored to whole words, overlapping runs leave the
  last run's bytes (the testbench checks both).
- **Limits:** outer · ⌈size / 8⌉ < 2^32 (a contiguous c's word count is half of that
  32-bit product; a would be 64 GiB first).  size = 0 or outer = 0: nothing is read (not
  even the table) or written.

**Throughput:** one a word (8 elements) a cycle once the table is in (about 128 cycles
plus the read latency, overlapping a's first reads) — the Q8.8 element rate, an output
word every second cycle.

### The narrow softmax mode (`SMX_NARROW` builds)

The column mode (op 11, OP_SOFTMAX_T) works on blocks of 16 query columns, two words a
key.  A decode step has one query a head: a KV group is G = 3 columns (SmolLM2), with
their own score exponents.  The narrow mode takes them in one call.

- **On:** op 11, the Q8.8 mode, `smx_ncol` b31, a kernel built with `SMX_NARROW = 1`.
  Without the parameter the bit is ignored (the column mode as before).
- **Input:** `size` keys (at most 2 048), one word each: key k's word at
  a + 16 · k · ⌊a_inc / 8⌋ (a_inc = 8: one contiguous run), its lane q query column q's
  score.  ConvKernel8's q·Kᵀ writes that layout through its y channel pattern
  (y_cs = 8, y_cn = 16, y_gs = 128).
- **Columns:** min(outer, 8).  Column q is `smx_vector` over the keys at the right shift
  Cs + off_q (Cs = `smx_cfg`'s, off_q = `smx_ncol` bits 3q+2..3q, the sum saturated at
  63); Cm, f_p and the valid length (`smx_mask`) are shared.  A head of score exponent
  f + δ has the registers of the head at f with Cs + δ (`vectorop_smx.narrow_regs`), so
  one call gives each head its exact softmax of the unit.
- **Output:** column q's P as row q of `size` elements at c + 2 · q · b_inc bytes (c's
  stride b_inc, as the column mode's).
- **Buffer:** element (key k, query i) in bank (k + i) mod 8 at address k; an output
  word (keys 8g .. 8g + 7 of column i) in bank b at 8g + ((b − i) mod 8).
- **Cost:** 1 024 keys × 3 columns take 2 733 cycles (`--perf`): the keys read once, one
  EXP pass and one OUT pass per column.

The specification is `vectorop_smx.softmax_narrow`; the scheduler's node is
`smx_nodes.LlmAttnSoftmaxNarrowNode` (the frontends' `dsmx`).

## Architecture

The RTL VectorOPKernel's, with four changes:
- **`vo8_core`:** the int8 mode's geometry — 16 elements a word, strides `inc / 16`
  words, a contiguous range when `inc == size` and `size` is a multiple of 16; no input
  tail mask; b read for ops 0–2 only; the softmax geometry off.  The table mode's: a as
  Q8.8's (`nw` = ⌈size / 8⌉ words a run, strides `inc / 8`), c as the int8 mode's
  (⌈size / 16⌉ words a run, strides `c_inc / 16`; a contiguous c is `pm / 2` words,
  `pm` = outer · nw the configuration's product), b the table (one run of 128 words from
  `tab`, no tail mask).  `mk_geom` takes the words a run, the product and the element
  width per operand.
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
- **`vo8_compute`, the table mode:** the a word in the input registers goes to `vo8_tab`
  (below), one a cycle; `w_in_run` counts the run's a words (`nw` = ⌈size / 8⌉), its
  low bit the word's half of its output word.  An output word reserves its FIFO entry
  with its first a word (the second takes no credit).  b's words go to the table load
  while it lasts, and the a words wait for `loaded`.
- **`vo8_tab`**, the table unit (8 lanes, 15 stages after the input register):
  - **The search:** step s reads only the entries whose index + 1 has s trailing zeros,
    2^(7−s) a branch, so each step owns a table addressed by {b, pos[7:s+1]}:

    | step | entries (both branches) | storage | stage |
    |---|---:|---|---|
    | 7 .. 2 | 2, 4, 8, 16, 32, 64 | distributed RAM: one table, 8 read ports (lane 7 reads at the write port's address, so a RAM32M16 / RAM64M8 serves all eight) | read and compare in one cycle (P4 .. P9) |
    | 1 | 128 | block RAM: a RAMB18 per lane pair, a lane on each port | address, output register, compare (P10 – P12) |
    | 0 | 256 | the same | P13 – P15 |

  - **The front:** P2 b = x < split (split saturated to [−32768, 32768] once a job),
    P3 x' (17 bits); x' and b ride beside pos to the last compare.
  - **The output:** P16 writes pos − 128 into its output word's half; in a run's last
    word the bytes from `tb8` on are 0, and a run's last word that is a first half zeroes
    the second half.  The word goes to the FIFO with its second half or a run's last word.
  - **The load:** 128 words, one a cycle; word k holds T[k[6]][4q .. 4q + 3] (q = k[5:0]).
    Entries 4q and 4q + 2 go to step 0 ({k[6], q, 0} and {k[6], q, 1}: both ports of its
    RAMs), 4q + 1 to step 1 ({k[6], q}), 4q + 3 to step 2 + tz(q + 1) at
    {k[6], q >> (1 + tz(q + 1))} (q = 63's is the pad).  Each entry is saturated to 17
    bits on the way (L2); `loaded` rises with the last word's writes.
- **`vo8_ctrl_s_axi`:** 8 address bits and the int8 mode's four registers, the table
  mode's two.

## Performance

Verilator with ideal memory (`make perf_vectorop_i8_rtl`):

| job | int8 | Q8.8 |
|---|---:|---:|
| ADD, 65 536 elements | 8 388 | 8 518 |
| MUL, 65 536 elements | 8 464 | 8 519 |
| Relu, 65 536 elements | 8 416 | 8 514 |
| a bias over 64 rows of 1 024 (b replayed) | 8 482 | 8 520 |
| a residual add, 64 planes of 56 × 56 | 25 273 | — |
| the table mode, 65 536 elements | 8 648 | — |
| the table mode, 64 rows of 1 024 | 8 541 | — |
| the table mode, 16 planes of 80 × 80 (a YOLOv5n SiLU) | 13 244 | — |

(2026-11-25; each run places its buffers a little differently, which moves a count by a
few dozen cycles.)  The int8 mode streams half a word a cycle (8 lanes; 16 lanes did one
word, INT8_PLAN §10.5): the Q8.8 mode's element rate at half the bytes.  On the board the
ports' bandwidth bounds a binary op, and the halved bytes are the gain.  The table mode
takes one int16 a word a cycle, the same element rate: 65 536 elements cost the int8
ADD's cycles and 260 more, the table's 128 words and the search's 15 stages.

## Resources and timing

xck26-sfvc784-2LV-c, out of context (`make synth_vectorop_i8_rtl`; Vivado 2025.2, place
and route at 3.333 ns):

| | VectorOPKernel8 (2026-11-25, the table mode) | before it (2026-11-24) | VectorOPKernel (AREA_PLAN §6) |
|---|---:|---:|---:|
| LUT (of which LUTRAM) | 13.7 k (1.0 k) | 11.9 k (0.5 k) | 9.6 k (0.5 k) |
| FF | 15.0 k | 12.2 k | 10.7 k |
| BRAM tiles | 34 (30 RAMB36, 8 RAMB18) | 30 | 30 |
| DSP48E2 | 43 (8 for the int8 products; the divider's gone) | 43 | 35 |
| WNS at 300 MHz | +0.116 ns | +0.155 ns | — |

`Synth 8-4767` (a RAM written from several generate scopes, FMAX_250_PLAN) does not occur
in the synthesis log.

**The table mode** costs 1 724 LUT (13 667 against 11 943), 2 802 FF and 4 BRAM tiles:
- `vo8_tab` 1 624 LUT, 2 630 FF, 8 RAMB18:
  - distributed RAM 496 LUT: steps 7 .. 3 a RAM32M16 per two bits (9 × 8 = 72 LUT each),
    step 2 a RAM64M8 per bit (17 × 8 = 136) — one LUT per lane and bit pair, because
    lane 7 reads at the write port's address;
  - logic 1 125 LUT: the 64 17-bit comparisons of the search, the 8 split comparisons and
    negations, the load's saturations, the block RAMs' and lane 7's address selects, the
    output bytes;
  - the FFs are mostly x' (17 bits) and b beside pos down the 12 stages of every lane;
  - block RAM: steps 1 and 0, a RAMB18 per lane pair and step.
- The control slave's two registers about 90 LUT, the geometry about 80.
- The worst path is still the start strobe into a's burst generator (+0.116 ns); no path
  of the table unit is among the 20 worst (all above +0.306 ns).
- **Room to trade:** step 2 in block RAM would save its 136 LUT of distributed RAM for 2
  more BRAM tiles (and two more stages); step 3 would save 72 more for 2 more tiles.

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
  - the 9 table-mode fixtures (fmt 0x11; the tables of `act8_table`, `t.hex` the image,
    the split the manifest line's last column), each result asserted equal to the
    study's function rounded once (`act8_reference`) and to `act8_search`: SiLU (11, 4)
    over all 65 536 int16 inputs; SiLU (14, 7) on 5 rows (a_inc 1 024, b_inc 16); GELU
    unsigned (10, 3) on 3 rows; sigmoid (12, 5), split −32 768 (the lower table unused),
    two contiguous rows; tails of 1 and 15 elements; 24 elements (an odd a-word count) on
    3 rows; a broadcast a (a_inc 0); the ignored registers set (op 2, shift, a clamp,
    the offset bits);
  - 300 random jobs, a third of them int8 (shifts and clamps of real layers, at times any
    register value; strides outside the contract), a quarter of those in the table mode:
    random tables (sorted thresholds with "never" entries, as an activation's; sorted over
    any int32; unsorted; constant; a random pad), splits (in the int16 range, −32 768,
    the int16 edges, any int32), inputs at the thresholds and the split ± 2, the ignored
    registers random; Q8.8 jobs with fmt b4 but not b0 (the int8 registers ignored).
  - On 2026-11-24, 3 100 random jobs passed by hand: seeds 1 and 2 with random timing
    (2 with random reset state), 3 slow, 4 fast; after the 25-bit lanes 2 700 more (seeds
    11, 12 with random reset state, 13 slow); after the 8 lanes 3 300 more (seeds 21, 22
    with random reset state, 23 slow, 24 fast).  On 2026-11-25, with the table mode,
    15 000 more (seeds 31 with random timing, 32 and 35 with random reset state, 33
    slow, 34 fast; about 280 table-mode jobs in each 3 000).
  - A mutation check: a strict `<` in step 7's compare fails the exhaustive SiLU fixture
    (2 bytes, the two branches' T[b][127]).
- **Found on the way:** the oracle's offset load (u is the byte ^ 0x80, not the byte as
  unsigned; the RTL and the specification had it right); the 8 lanes' tail index (the
  half weighs 8 bytes, not 16).  With the table mode: the random int8 jobs set fmt's
  "ignored" bits from b4, which now selects the table mode (they start at b5); the perf
  list's DIV job (`perf_div_8k`) had failed since DIV left the kernel, and is gone;
  `xsim_vectorop_i8_rtl` stopped at `vo8_compute`'s `i8q`, used before its declaration
  (xvlog VRFC 10-2938, since step 1), now declared first.
- **`TestVectorOpI8RtlNarrow`** (the kernel with `SMX_NARROW = 1`): the random jobs; a
  third of the column-mode softmax jobs have the narrow registers (1–2 048 keys, 1–8
  columns and at times 9–20, random offsets, a_inc 8 and at times 0, 16 or 24,
  at times ignored bits in `smx_ncol`), checked per column against the oracle.
  `TestVectorOpI8Rtl` runs the same register sets on the kernel without the parameter,
  where they are the ordinary column mode.  On 2027-01-02, 3 000 jobs passed by hand
  (seed 7), and the lint.
- **Not yet:** netlist equivalence, a block design, the board.

## Source files

`kernels/vectorop_i8_rtl/`:

| file | content |
|---|---|
| `rtl/vo8_*.sv`, `rtl/VectorOPKernel8.v` | the RTL VectorOPKernel's modules, renamed; the int8 mode in `vo8_core`, `vo8_compute`, `vo8_ctrl_s_axi` |
| `rtl/vo8_tab.sv` | the table activation mode: the table load, the 8-lane search, the output words |
| `rtl/vo8_act_rom.sv`, `rtl/vo8_smx_rom.sv` | the RTL VectorOPKernel's tables (`scripts/gen_act_rom.py`, `gen_smx_rom.py`: its generators' text, renamed) |
| `tb/verilator/tb_main.cpp`, `vo8_ref.h`, `axi_models.h` | the testbench, the int8 and table-mode oracle, the AXI models |
| `scripts/gen_fixtures.py` | the int8 and table-mode fixtures from `int8_spec` → `hw/test_data/vecop_i8_test_data/` |
| `scripts/gen_driver.py` | the C driver (MatmulKernel's generator with this register table) |
| `scripts/gen_top_wrapper.py` | `VectorOPKernel8.v` from `vo8_core`'s header |
| `syn/` | the Vivado packaging, the OOC synthesis, the source list |
