# MatmulKernel8: the 8-bit MatmulKernel (RTL)

The MatmulKernel of the 8-bit configuration ([INT8_PLAN](../plans/INT8_PLAN.md) §10),
`kernels/matmul_i8_rtl/`.  It is a fork of the int16 RTL MatmulKernel
([MATMUL_RTL_KERNEL](MATMUL_RTL_KERNEL.md)) with modules `m8_*`, top `MatmulKernel8`,
VLNV `xilinx.com:hls:MatmulKernel8:1.0` and driver `xmatmulkernel8`.
- **Operands:** int8 weights (B), activations (A) int8 (static, or in blocks of 32 with
  a δ plane) or int16 (W8A16), a per-column bias and shift, C int8 or int16.
- **Reference:** bit-exact with the integer specification
  `inference-scheduler/src/int8_spec.py`.
- **Rates:** GEMV 32 MAC/cycle (port-bound, twice the int16 kernel's) and GEMM 128
  MAC/cycle, on the same 128 MAC DSPs.

**Status (2026-11-24):** phase 2's first kernel.  The RTL, its Verilator testbench and
the fixtures from the specification all pass.  Out of context it closes 300 MHz (WNS
+0.062 ns) in 20.5 k LUT, 17.9 k FF, 22 BRAM36 and 146 DSP
([Resources and timing](#resources-and-timing)).  It is in no block design yet:
the 8-bit bitstream is INT8_PLAN phase 4, and the scheduler's int8 support phase 3.

Contents: [Building and testing](#building-and-testing) ·
[Interface contract](#interface-contract) · [Architecture](#architecture) ·
[Performance](#performance) · [Resources and timing](#resources-and-timing) ·
[Verification](#verification) · [Source files](#source-files)

## Building and testing

Part of the top-level CMake project ([BUILD_TARGETS](../build-and-test/BUILD_TARGETS.md));
each target exists only when its tool is found.

```bash
make TestMatmulI8Rtl          # Verilator testbench (build/kernels/matmul_i8_rtl/vl/Vtb)
ctest -R MatmulI8             # TestMatmulI8Rtl: 24 fixtures + 200 random cases (~90 s);
                              # MatmulI8RtlFixtures: the checked-in fixtures are int8_spec's;
                              # MatmulI8RtlDriver: the driver's register table vs the RTL
make lint_matmul_i8_rtl       # verilator --lint-only -Wall
make perf_matmul_i8_rtl       # cycle counts of typical shapes (ideal memory)
make driver_matmul_i8_rtl     # the C driver (scripts/gen_driver.py) -> build/.../driver/
make package_matmul_i8_rtl    # Vivado IP -> build/rtl_ip/MatmulKernel8_ip (+ .zip)
make synth_matmul_i8_rtl      # Vivado OOC synthesis + P&R -> build/kernels/matmul_i8_rtl/synth/
make xsim_matmul_i8_rtl       # xvlog / xelab parse and elaboration
python3 kernels/matmul_i8_rtl/scripts/gen_fixtures.py [--check]   # the fixtures, from int8_spec
```

**Testbench** (`tb/verilator/tb_main.cpp`, the int16 kernel's AXI models):

```bash
Vtb --fixtures DIR [--timing rand|fast|slow]      # manifest.txt + test_NN_{a,d,b,p,c}.hex
Vtb --random N --seed S [--timing ...]            # constrained-random cases
Vtb --case "n k m batch packed kw fmt [data_mode]"
Vtb --perf                                        # the shapes of the performance table
```

Every case checks the following:
- every C element bit-exactly against the C++ oracle `tb/verilator/m8_ref.h`, which
  reads the DDR image through the layouts;
- on a fixture, the oracle against the specification's C;
- that nothing outside C was written;
- the AXI protocol on every port.

## Interface contract

The ports, clock and reset, AXI-Lite behaviour and m_axi bus parameters are
MatmulKernel's (gmem0 / gmem1 read A, δ, B and the column parameters; gmem2 writes C;
all 128-bit).

**Registers** (`rtl/m8_ctrl_s_axi.sv`; the table of `scripts/gen_driver.py`, checked by
`ctest -R MatmulI8RtlDriver`):

| offset | register |
|---|---|
| 0x00–0x0C | ctrl (ap_ctrl_hs), GIE, IER, ISR — as MatmulKernel |
| 0x10 / 0x1C / 0x28 | a / b / c (64-bit byte addresses) |
| 0x34 / 0x3C / 0x44 / 0x4C | n / k / m / batch |
| 0x54 / 0x5C / 0x64 | a / b / c batch strides: A elements, B bytes, C elements (0 broadcasts) |
| 0x6C / 0x74 | b_packed, gemv_kw (1, 2, 4, 8; else row-major or packed) |
| 0x7C | d: the δ plane (64-bit) |
| 0x88 | d_batch_stride (bytes) |
| 0x90 | p: the column parameters (64-bit) |
| 0x9C | p_batch_stride (8-byte records; 0 broadcasts) |
| 0xA4 | fmt: b1:0 A (0 int8 static, 1 int8 blocked, 2 int16), b2 C int16 |

**Layouts:**
- **A:** row-major n × k, int8 or int16.
- **δ plane** (fmt.a = 1): one byte per 32 elements (its low 3 bits), row-major
  n × k/32.
- **B:** int8 (the specification's weights are in [−127, 127]; the unpacked datapath
  takes −128 too).  Three layouts:
  - row-major k × m;
  - packed, tile-major by **64** columns: `B[(mt·k + kk)·64 + m1] = B[kk][mt·64 + m1]`,
    m padded to a multiple of 64 with zeros;
  - the ConvKernel image of kernel width kw:
    `img[(c·m + p)·kw + j] = B[(c/16)·16·kw + j·16 + c%16][p]`.
- **Column parameters:** per output column 8 bytes, `{int32 bias (little-endian),
  uint8 shift, 0, 0, 0}`.
- **C:** row-major n × m.  Only C's bytes are written; the first and last beat of a run
  carry partial strobes.

**Arithmetic:**

    x'  = x · 2^(7 − δ)  (blocked int8)  |  x · 2^7  (static int8)  |  min(x, 32 639)  (int16)
    acc = bias + Σ_k x'[k] · w[k][n]      (40 bits, wrapping: int8_spec.ACC_BITS)
    C   = sat(rne(acc / 2^s))             (round half to even; int8 or int16)

The shift must be at most 39.  A larger one acts as 40, which rounds every 40-bit
value to 0.

**Limits:**
- k ≤ 4096 (above that k is clamped, and C is undefined);
- a blocked A needs k % 32 == 0;
- the image with kw > 1 needs k % (16 · kw) == 0;
- n = 0, m = 0 or batch = 0 finish at once;
- k = 0 writes `sat(rne(bias / 2^s))`;
- byte addresses below 2^48.  Any base alignment works; the contract asks for 16-byte
  aligned A, δ, B and P.

## Architecture

The int16 kernel's structure ([MATMUL_RTL_KERNEL](MATMUL_RTL_KERNEL.md)
§Architecture), with these differences:

- **Read side in bytes.**  The gearbox's lanes are 16 bytes (`m8_gearbox`), and run
  descriptors count bytes.  Four run types share a port's gearbox, told apart by
  `gb_run_t.dest`:
  - A rows and δ rows go to the A writer;
  - B goes to the MAC lane;
  - P (the column parameters) goes to the drain, on port 0 only.
- **Order of a port's runs per step.**  Port 0 sends a step's P run first (`step.p_load`),
  then, at a panel's first chunk, each port sends its δ run (a blocked A) and its A
  run, and then its B runs.
- **A writer (`m8_awr`).**
  - A δ beat writes 16 block shifts into the row's table (2 rows × 128 blocks per port).
  - An int8 A beat becomes two 16-bit panel words, x · 2^(7 − δ), in two cycles.
  - An int16 beat becomes one word, each element saturated at 32 639 (`int8_spec.W16_HI`:
    the W8A16 operand's rule, which ConvKernel8's int16 conv weights need, INT8_PLAN §11.5).
  - So the A panel holds 16-bit words, as the int16 kernel's does, and the x
    prefetcher's K-index formulas are unchanged.
  - A run's last beat holds the writer until its panel is announced (`lastpend`):
    the barrier is evaluated against the panel count.
- **Panel of 4 rows** (2 per port) × 16 beat lanes per MAC lane: 64 DSP48E2 per lane, as
  before.
  - Each DSP takes the int8 B element on its 18-bit B port and the 16-bit tap on A.
  - It accumulates in its post-adder into a 40-bit LUTRAM accumulator (ACC_D 64 words).
  - A chunk is therefore ≤ 1024 columns: 64 beats of 16.
- **Packed tiles of 64 columns.**  A tile row stays 4 beats, at or above the
  accumulator loop's DMIN = 3.  32-column tiles (2 beats) held packed GEMM at 82
  MAC/cycle; 64-column tiles give 124.
- **Drain (`m8_drain`), PIPE 12.**
  1. lane sum (a DSP per beat lane, 40-bit);
  2. kw-tap reduction;
  3. column select, four columns a request (a word of up to 16 columns is read in
     quarters; eight a request until the area pass, INT8_PLAN §10.5);
  4. + bias;
  5. the guard bit `acc[s−1]` and the sticky bit (acc's trailing zeros below s − 1);
  6. arithmetic shift, its low 16 bits, and `u = L(acc) + s` (L the leading sign bits:
     the floor fits int8 when `u ≥ 35`, int16 when `u ≥ 27`);
  7. `+ r` (`guard & (sticky | floor[0])`, half to even) and saturation to bytes (4
     int8, or 4 int16 = 8 bytes);
  8. byte packer.

  The column parameters live in eight lane-pair LUTRAMs of two banks × 64 words.  Column
  c of a chunk sits at word `c >> (4 − lk)` and lane `c & ((16 >> lk) − 1)`, so each
  request reads one address.
  - A job with one column chunk and one set of parameters loads them once
    (`cfg.p_once`).
  - Otherwise each step loads its chunk's parameters into the bank the step names.
    Port 0's stream order frees that bank: its lane started the previous step only after
    the step before that was drained.
  - `prm_cnt` / `drp_cnt` make the drain wait for its parameters.
- **Packer (`m8_packer`):** byte lanes, groups of ≤ 16 bytes, a strobe per byte.

## Performance

Verilator with ideal memory (`make perf_matmul_i8_rtl`):

| shape | MAC/cycle | int16 kernel | bound |
|---|---:|---:|---|
| GEMV 1×576×1536, kw 1, blocked A | 30.8 | 15.9 | 2 ports × 16 weights a cycle = 32 |
| GEMV 1×960×2560, kw 4 (SmolLM2-360M's gate / up) | 31.4 | — | 32 |
| GEMV 1×512×1536, kw 8 / 1×1536×576, kw 4 | 30.6 / 31.3 | 15.4 / 15.8 | 32 |
| GEMV 1×576×1536, kw 4 (9 K blocks: the last split) | 30.9 | 15.7 | 32 |
| GEMV 1×960×4096, int16 A (W8A16 LM head) | 31.4 | — | 32 |
| GEMV 4×576×1536 (4 A rows share a B pass) | 118 (121 at 8 columns a drain request) | 62.6 | 128 |
| FC 1×4096×512, row-major | 31.5 | 15.9 | 32 |
| GEMM 64×576×576, packed / row-major | 121 / 121 (124) | 123 | 128 |
| GEMM 128×256×2048, packed | 114 (120) | 120 | 128 |
| GEMM 256×64×64 (A reload per 4 rows) | 80.5 (95.6) | 98 | 128 |
| GEMM 64×144×576, packed (9 K blocks) | 104 (114) | 114 | 128 |

The drain at four columns a request (INT8_PLAN §10.5) costs the GEMV nothing and the
GEMMs whose drain shows 3–16 %: the short-K ones most (K 64: −16 %).  The scheduler's
cost model prices it; decode's GEMVs are unchanged.

## Resources and timing

xck26-sfvc784-2LV-c, out of context (`make synth_matmul_i8_rtl`; Vivado 2025.2, place
and route at 3.333 ns, 2026-11-24):

| | MatmulKernel8 | MatmulKernel (int16, AREA_PLAN §6) |
|---|---:|---:|
| LUT (of which LUTRAM) | 20.5 k (9.4 k) | 14.0 k (6.6 k) |
| FF | 17.9 k | 11.9 k |
| BRAM36 | 22 (16 A panel, 6 FIFOs) | 38 (32 A panel, 6 FIFOs) |
| URAM | 0 | 0 |
| DSP48E2 | 146 (128 MACs, 16 drain lane sums, 2 run generators) | 138 |
| WNS at 300 MHz | +0.062 ns | +0.006 ns |

The worst path is a once-per-job one: the job registers → `cfg.p_once` (the chunk width
from `gemv_kw`, compared with m).

**Where the LUTs went:**
- **The drain: 4.1 k (1.5 k of it LUTRAM for the column parameters), 2.3 k FF.**  It
  was 6.2 k before the area pass (INT8_PLAN §10.5): the saturation's 42-bit compares
  became the leading-sign count and the shifter 16 bits (−0.6 k), then four columns a
  request instead of eight (−1.3 k), then the rounding a guard and a sticky bit
  (−0.15 k).
  The 40-bit lane sums, the tap tree, the bias add and the rounding shifter of eight
  columns a cycle.
- **The lanes:** 2 × 3.6 k, the 40-bit accumulators (2.9 k LUTRAM each, against 32 bits
  before).
- **The rest:** the two A writers (0.5 k each) and the walker (1.2 k).

Further levers if the 8-bit block design needs the room (INT8_PLAN §10.5; four columns
a request is done):
- bound the shift to 0–31;
- move the tap tree into the DSPs the drain's lane sums leave free.

## Verification

- **Testbench (`TestMatmulI8Rtl`):**
  - the 24 fixtures of `scripts/gen_fixtures.py`:
    - realistic layers (float weights through `encode_weights`, activations through
      `block_round_float`, the output exponent from the result);
    - raw corners: every shift 0–39, rounding ties, saturation, full-range biases;
    - every format, the three layouts, kw 1 / 2 / 4 / 8, the split last block,
      multi-chunk B, batches with per-slice and broadcast operands;
  - 200 random cases.
  - On 2026-11-24, after the change to 64-column tiles, a further 2 400 random cases
    passed by hand: seed 21 with random timing, 4711 with random timing and random reset
    state, 2026 with slow timing.  Before the change 2 060 more had passed (seeds 1–3
    random timing, 7 slow, 11 fast with random reset state).
  - So did the edge cases k = 0 and n, m, batch = 0.
- **Not yet:**
  - netlist equivalence (`tools/neteq`; its job set is the int16 kernel's);
  - a block design and the board (INT8_PLAN phase 4).

## Source files

`kernels/matmul_i8_rtl/`:
- `rtl/`: `m8_pkg`, `m8_core` (FSM, configuration, wiring), `m8_walker`, `m8_rungen`,
  `m8_gearbox`, `m8_axi_rd`, `m8_awr`, `m8_abuf`, `m8_xpf`, `m8_lane`, `m8_mac`,
  `m8_drain`, `m8_packer`, `m8_axi_wr`, `m8_ctrl_s_axi`, `m8_fifo`, `m8_rs`, and
  `MatmulKernel8.v`, generated by `scripts/gen_top_wrapper.py`.
- `tb/verilator/`: `tb_main.cpp`, `m8_ref.h`, `axi_models.h`.
- `scripts/`: `gen_fixtures.py`, `gen_driver.py` (MatmulKernel's generator with this
  register table), `gen_top_wrapper.py`, `lint_waivers.vlt`, `vcdq.py`.
- `syn/`: `rtl_files.tcl`, `package_ip.tcl`, `synth_ooc.tcl`.
- `CMakeLists.txt`.
- Fixtures: `hw/test_data/matmul_i8_test_data/`.

**Invariants** are the int16 kernel's (lane assignment, handshake counters, DMIN, the
pipeline alignment of `m8_lane` / `m8_drain`, the tap FIFO), plus three of its own:
- **The δ table.**  It is written by the δ run before the same port's A run of a panel.
  Both pass the panel barrier, and only an A run (or marker) counts a panel.
- **Parameter banks.**  A P run's `init` field carries its bank.  The drain reads the
  bank in `step.p_bank`, at word `w` and lanes 8h.. (kw = 1) or 0.. (kw > 1).
- **Byte packing.**  An int8 output group is 8 bytes and an int16 one 16, so a 16-column
  word of int16 needs both halves.
