# RowOpsKernel8: the 8-bit row-ops unit (RTL)

The row-ops unit of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10.7),
`kernels/rowops_i8_rtl/`.  It is a copy of the RTL RowOpsKernel
([ROWOPS_RTL_KERNEL](ROWOPS_RTL_KERNEL.md)) with modules `ro8_*`, top `RowOpsKernel8`,
VLNV `xilinx.com:hls:RowOpsKernel8:1.0` and driver `xrowopskernel8`.  The 8-bit
bitstream replaces the int16 kernels (INT8_PLAN §8 decision 1), so the copy keeps every
op; its own changes fit the 8-bit design, which has block RAM to spare where the
production design has none (INT8_PLAN §10.7).

**Status (2026-11-25):** the copy with three changes, bit-exact with
`inference-scheduler/src/rowops_spec.py`:
- **TRANSPOSE's tile buffer in block RAM.**  The RTL RowOpsKernel holds a tile in eight
  128-bit LUTRAMs (2.4 k LUT), one per row, read asynchronously.  Here it is eight
  1024 × 16 block RAMs (8 RAMB18, 4 tiles) in a skewed layout: element d of row r lives
  in bank `(r + d) mod 8` at `{r, d[9:3]}`.
  - A loaded word (eight elements of one row) writes one element into every bank,
    rotated by the row.
  - A granule (element d of every row) reads one element from every bank, rotated back
    by `d mod 8`; that rotation replaces the LUTRAM version's element select.
  - A bank's read address is registered from the next cycle's d, so the granule is in
    the banks' outputs when it issues: every tile emits at the same cycles, except one
    with one-word rows (L ≤ 8).  There granule 0 is the last word written, which the
    banks read at the same edge, so its emit waits one cycle.
- **NORM's `P1 · G` in three register stages instead of two.**  The 33 × 32 product
  spans cascaded DSPs.  With two stages Vivado summed the partial products in one
  cycle (3.5 ns, −0.21 ns at 300 MHz once the tile buffer moved the placement), and
  with three it pipelines them.  A NORM job takes one more cycle.
- **The int8 C kind `K_I8`** (INT8_PLAN §10.10), what the 8-bit LLM dataflow needs from
  the unit (§10.9): ROPE's q and k and COPY's V into the int8 caches, and TRANSPOSE of
  the int8 K rows into q·Kᵀ's image ([The int8 outputs](#the-int8-outputs-k_i8)).
  The linears read int16 (W8A16), so NORM and MULACT keep their int16 outputs, and no
  block writer is needed.

## The int8 outputs (`K_I8`)

The op register's C kind (bits 9:8) takes a fourth value, `K_I8` = 3 (`rowops_spec.K_I8`):

| op | with C = `K_I8` |
|---|---|
| COPY, ADDX, MULACT, GATE | the result saturated to [−127, 127], 16 bytes a word |
| ROPE | likewise |
| TRANSPOSE (A = C = `K_I8`) | bytes: rows of L ≤ 1024 bytes, granules of R bytes at `b_s2` (contiguous when `b_s2 = R`) |
| DEQUANT, NORM, FOLD, TLOAD | outside the contract |

**The arithmetic is the int16 path's.**  The op rounds exactly as before, at the
exponent its shifts give (an int8 output's exponent, from the job's parameters), and
`rowops_spec.sat8` saturates the int16 or int32 result again to [−127, 127].
Saturations nest and ReLU commutes with them, so this is the value saturated once.
The range is symmetric so the bytes serve as either ConvKernel8 operand: its weights are
in [−127, 127] (q of q·Kᵀ, V of P·V).

**Layouts:** an int8 row of n elements is `ceil(n / 16)` words, the last word's bytes past
n zero (the int16 rows' rule).  Run starts stay 16-byte aligned; scattered TRANSPOSE
granules may start at any byte.

**The hardware:**
- **`ro8_stream`:** s20 saturates with `sat8`.  The packer shifts four groups (four bytes
  each) into a word, oldest in bytes 0–3.  A row's last group flushes a part word, its
  groups shifted down and the rest zero.  The output credits still count groups (one FIFO
  entry each), so four groups a word over-reserve as two did.
- **`ro8_rope`:** the same saturation, four groups a word by a free-running quarter
  counter.  A segment is HD / 4 groups and HD is a multiple of 16, so words never
  straddle a segment.
- **`ro8_xpose`:**
  - **The load is the int16 one:** a byte row is L / 2 elements of two bytes, so the
    skewed tile buffer is unchanged.
  - **Granule d** reads element d / 2 of every row and takes its byte d mod 2.
  - **Bytes instead of elements:** the contiguous packer appends R bytes at byte
    `acc_n` (a word at 16), and the scattered strobes cover R bytes.
- **`ro8_core`:** rows of `ceil(n / 16)` words for `K_I8`; TRANSPOSE's contiguous test is
  `b_s2 = R` and its C run `ceil(L · R / 16)` words.

## Building and testing

```bash
cd build && cmake ..
make TestRowOpsI8Rtl            # Verilator testbench (build/kernels/rowops_i8_rtl/vl/Vtb)
ctest -R RowOpsI8               # the RTL RowOpsKernel's fixtures (hw/test_data/rowops_test_data,
                                #   the chain fixtures among them), the 19 int8 fixtures
                                #   (hw/test_data/rowops_i8_test_data), 300 random cases, 300 random
                                #   descriptor chains; the int8 fixtures current; the driver
make perf_rowops_i8_rtl         # cycle counts of the shipped models' job shapes, ideal memory
make synth_rowops_i8_rtl        # Vivado OOC synthesis + P&R at 3.333 ns
make package_rowops_i8_rtl      # the IP, xilinx.com:hls:RowOpsKernel8:1.0
```

The testbench, its oracle (`tb/verilator/rowops_ref.h`) and its options are the RTL
RowOpsKernel's, with the int8 kind added.  `--fixtures DIR` repeats (ctest passes both
sets).  The random cases draw int8 C for the stream ops (a third of COPY / ADDX, MULACT and
GATE), ROPE (half) and TRANSPOSE (a third).

`scripts/gen_fixtures.py` writes the int8 fixtures from `rowops_spec` (with `--check`,
ctest's `RowOpsI8RtlFixtures`).  It reuses the RTL RowOpsKernel's generator for the cases
and files:
- the V cache's COPY (ties, saturation), tails, int32 → int8, ADDX with a window, rows of
  1 and 16;
- MULACT and GATE;
- ROPE at HD 16 / 64 / 128 (SmolLM2-135M's q among them);
- TRANSPOSE on bytes: the K image, scattered and straddling granules, a contiguous tail,
  one-word rows, L = 1 and L = 1 024.

## Verification (2026-11-24, the int8 kind 2026-11-25)

- **The int8 kind:**
  - the 19 int8 fixtures;
  - 3 100 random jobs, a third to half of each op's int8, and 500 random chains (seed
    41 random 1 500 + 100 chains, 42 slow 500 + 100, 43 fast 500 + 100, 31 random 600,
    33 200 chains);
  - ctest's run;
  - **the int16 jobs' cycles are unchanged:** the committed testbench on the new RTL gives
    the `--perf` shapes the RTL RowOpsKernel's cycles, NORM's +1 to +4 aside.  The new
    testbench's int8 draws change later cases' random data, so its own `--perf` cycles
    move by a few.
- **Fixtures and random jobs:** on the final RTL, 4 135 jobs passed: the 43 fixtures
  and 2 chain fixtures, random cases and random descriptor chains at random, slow and
  fast timing (seeds 1 and 21 random, 22 slow, 24 fast, 23 random with random reset
  state).  Before NORM's third stage, 3 090 more (seeds 1–4).
- **Cycles against the RTL RowOpsKernel:**
  - the 42 `--perf` shapes of the shipped models: the same, but NORM's three shapes
    (+1 to +4 of 38 k–199 k cycles);
  - the fixtures and random cases (seed 7, ideal memory): equal up to the first
    TRANSPOSE with one-word rows (+1 a tile).  The testbench's AXI models draw from one
    generator every cycle, so the cases after it differ.

## Resources and timing

xck26-sfvc784-2LV-c, out of context (`make synth_rowops_i8_rtl`; Vivado 2025.2, place
and route at 3.333 ns; the int8 kind 2026-11-25):

| | RowOpsKernel8 | before the int8 kind | RowOpsKernel (AREA_PLAN §6) |
|---|---:|---:|---:|
| LUT (of which LUTRAM) | 25.6 k (2.4 k) | 24.4 k (1.7 k) | 27.2 k (4.0 k) |
| of which `ro8_xpose` | 1.9 k | 1.6 k | 4.7 k |
| FF | 22.3 k | 22.1 k | 22.3 k |
| BRAM tiles | 10 (6 RAMB36 + 8 RAMB18) | 10 | 6 |
| URAM | 9 | 9 | 9 |
| DSP48E2 | 125 | 125 | 125 |
| WNS at 300 MHz | +0.008 ns | −0.003 ns | +0.002 ns |

**The int8 kind costs 1.2 k LUT:**
- 0.3 k in TRANSPOSE: the byte select of eight lanes, the byte packer;
- the rest in the stream and ROPE packers (a 32-bit lane shifter each) and the core's
  geometry.

The 8-bit design's estimate (INT8_PLAN §10.10) goes to about 91.4 k LUT.

The worst path is the RTL RowOpsKernel's own: a sigmoid table's URAM read into a fabric
register.  Synthesis gives the URAM its output register (a synthesis of `ro8_sig_ram`
alone keeps OREG on both ports), and in the full kernel it is moved into the fabric
during optimisation.  That leaves 2.7 ns of URAM clock-to-out and no logic, which
placement puts a few picoseconds either side of 3.333 ns.  In the block design (4 ns) it
has about 0.7 ns to spare.

## Source files

`kernels/rowops_i8_rtl/`:
- `rtl/`: `ro8_pkg`, `ro8_core`, `ro8_ctrl_s_axi`, `ro8_burstgen`, `ro8_rd_port`,
  `ro8_wr_port`, `ro8_rd_arb`, `ro8_rs`, `ro8_fifo`, `ro8_prm_ram`, `ro8_param`,
  `ro8_sig_ram`, `ro8_stream`, `ro8_rsqrt_ram`, `ro8_mul32`, `ro8_norm`, `ro8_rope`,
  `ro8_xpose`, `ro8_fold`, and `RowOpsKernel8.v`, generated by `scripts/gen_top_wrapper.py`.
- `tb/verilator/`: `tb_main.cpp`, `rowops_ref.h`, `axi_models.h`.
- `scripts/`: `gen_fixtures.py` (the int8 fixtures), `gen_driver.py`, `gen_top_wrapper.py`,
  `lint_waivers.vlt`.
- `syn/`: `rtl_files.tcl`, `package_ip.tcl`, `synth_ooc.tcl`.
