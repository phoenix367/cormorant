# A wider ConvKernel8 for the BCU-1525 (plan)

Started 2027-01-01.  Goal: run large 8-bit models on the BCU-1525 card
([BCU1525_PLAN](BCU1525_PLAN.md)), which has far more memory bandwidth and
fabric than the 8-bit design uses.  ConvKernel8 ([CONV_I8_RTL_KERNEL](../kernels/CONV_I8_RTL_KERNEL.md))
gets wider memory ports and a larger MAC grid, both as build parameters of the
same sources: the KV260's 8-bit build keeps its values and stays cycle for
cycle what it is.  Later, copies of the kernel (one per SLR and memory channel)
with the scheduler splitting each call between them.

## 1. Where the card stands

| | Card today (8-bit, `5cc74fb89de1`) | Available |
|---|---|---|
| Kernel clock | 214.286 MHz (VCCINT 0.72 V design) | — |
| ConvKernel8 data ports | 4 × 128 bits: 3.4 GB/s each | DDR4: 4 channels, about 13 GB/s each in practice (15 peak at 1866) |
| GEMV (LLM decode) weight stream | 32 B/cycle through gmem0 + gmem1: 6.9 GB/s | one 512-bit port: 13.7 GB/s |
| MAC grid | 1024 MAC/cycle (2 pixels × 16 output × 32 input channels): 219 GMAC/s | — |
| DSPs | 773 of 6 840 (11 %); ConvKernel8 582 | 2 280 per SLR |
| LUTs / BRAM / UltraRAM | 21 % / 13 % / 6 % | — |

LLM decode reads every weight once per token, so it is bound by the weight
stream: about 87 ms a token for Qwen3-0.6B (int8), 250 ms for Qwen3-1.7B,
1.2 s for an 8B model, against 22 / 63 / 300 ms at 128 B/cycle.  Prefill, the
CNNs and BERT are bound by the grid.

## 2. What limits a wider kernel (from the RTL)

- **The memory word is 16 bytes everywhere:** word addresses (`job_t.*_w`), the
  run arithmetic and 4 KiB splitting of every reader, the x loader's row
  buffer and x-stream ring, the weight loader's beat (one 16-lane vector),
  the bias records, the drain's 16-bank byte transposer and the y writer's
  strobes.
- **The pixel pair:** a sweep walks pixel pairs (`sweep_t.pair_base`,
  `n_pairs`); the line buffer keeps a copy per pixel (two); a patch beat is two
  columns; the engine's operand trees, shifts and write-back loop over
  `PIX2`; the x stream emits a pair's columns a cycle.
- **One accumulator access an instant:** pixel p takes its seed at window
  position p and the write-back stores pixel 0 then pixel 1, through one read
  and one write port per buffer.  So a window lasts at least as many instants
  as there are pixels (`n_win = max(n_pos, 2)`): with 4 pixels a 1 × 1 conv
  or a kw 1 / kw 2 GEMV would gain nothing.  One accumulator bank per pixel
  removes the floor.
- **The drain** requantizes 8 channels a cycle; enough for deep reductions,
  not for 1 × 1 convs over few channels at 4 pixels.

## 3. The configuration

Four parameters of the IP's top level `ConvKernel8` (and `cv8_core`, which hands
them to the units), set by the build — the IP packaging, the Verilator
`-G` overrides (`C8_RTL_WIDE`) and later the platform JSON (`kernels.conv`):

| Parameter | Meaning | KV260 | Card |
|---|---|---|---|
| `XB` | bytes per data word on gmem0, gmem1, gmem3 (the bias port stays 16) | 16 | 64 |
| `NPIX` | output pixels per grid instant | 2 | 4 |
| `PBANK` | an accumulator bank per pixel (E1) | 0 | 1 |
| `CBAL` | chunks of equal height where a job has several m-groups (E2) | 0 | 1 |

`XB / 16` weight loaders and fill streams follow from `XB` (E2).

The registers, the DDR layouts (weight tiles, δ planes, blocked y) and the
alignment contract (16-byte run starts) do not change: a 64-byte word may hold
a run that starts at any 16-byte offset in it.

## 4. Phases

Every refactor step keeps the default configuration cycle-identical: the
86 fixtures at ideal memory and at random timing (seeds 1–3), the 200 random
jobs of the ctest and the perf set give the same results in the same cycle
counts as the baseline (`5cc74fb89de1`'s sources, recorded 2027-01-01), lint
stays clean, and an out-of-context synthesis stays within noise of today's
resources.

| Step | Content | Done when |
|---|---|---|
| **R1 Configuration** | `XB`, `NPIX` as parameters of `ConvKernel8` / `cv8_core` (in the packaged IP's parameters, Verilator `-G`); the top's data widths from `XB` | Default build identical; a value not yet implemented is refused at elaboration |
| **R2 Pixel groups** | Pairs become groups of `NPIX` pixels: the sweep fields, the patch producer's copies and beat, the engine's loops and seed / store schedule, the x stream's beat; a ctest of the wide configuration (`TestConvI8RtlWide`) | Default identical; `NPIX` 4 passes the fixtures and random jobs |
| **R3 Memory words** | The ports `XB` bytes wide.  The x stream reads and keeps `XB`-byte words (its ring, pieces, walk; rows of whole `XB`-byte words); the other readers and the y writer keep 16-byte words behind adapters at their ports (a wide burst covering the run, its words handed on one a cycle; the y words packed into wide beats with strobes), so DDR4 sees full beats; the adapters are wires at `XB` 16 | Default identical; `XB` 32 and 64 pass the fixtures and random jobs |
| **R4 Testbench** | The AXI models and the runner for any `XB`; ctest builds the default and the card configuration | Both in ctest |
| **E1 Accumulator banks** | One bank per pixel: every pixel seeds at the window's first instant and stores at its end, `n_win = n_pos` (parameter `PBANK`; the KV260 keeps one bank until it is measured there) | 1 × 1 convs and kw 1 GEMVs at full rate in the card configuration (done: kw 1 GEMVs 2.75×; 1 × 1 convs now bound by the drain's 8 channels a cycle, E2) |
| **E2 Rates** | The x stream at `NPIX` columns a cycle, the drain's width, the weight fill; out-of-context synthesis for the VU9P at 0.72 V and 214 MHz | The perf set and the LLM jobs at the projected rates; timing closed out of context (done: 3 × 3 convs at 98 % of the grid, prefills 94–98 %, decode GEMVs 79–87 % of the 128-byte stream; WNS +0.009 ns) |
| **E3 Scheduler** | Platform keys, the ConvKernel8 cost and geometry rules (`out_w` in whole pixel groups, kw choice), the card's performance model | The scheduler suite; projects generate for `bcu1525_i8` (done: the KV260's 8-bit projects byte-identical; GEMVs and calls of up to one m-group on the x stream; row pieces where Verilator says they are 14–27 % faster) |
| **E4 Card** | The card's 8-bit bitstream with the wide kernel; weights placed by channel | 8-bit BERT and an LLM bit-exact on the card; latencies and tokens/s against today's |
| **C Copies** | ConvKernel8 instances per SLR and channel, calls split by output rows, more sequencer lanes | Per model |

## 5. Risks

- Timing at 0.72 V: about 1 150 DSPs for the grid in SLR1 (2 280 there, 642
  used today) and 512-bit paths to the SmartConnect.
- One DDR4 channel gives about 13 GB/s: two 512-bit read ports on one channel
  share it.  Beyond 64 B/cycle the weight stream needs its two ports on two
  channels (a weight image split by channel) or the copies.
- Verilator run times grow with the grid; the random set may need trimming in
  ctest.

## 6. Log

- **2027-01-01:** plan; baseline recorded on the current sources (86 fixtures
  pass at ideal memory and at random timing seeds 1–3, the 200-job ctest set
  passes, the perf set's 10 jobs).
- **2027-01-01, R1:** `XB` and `NPIX` are parameters of `ConvKernel8` /
  `cv8_core` (the generated top passes them; gmem0, gmem1 and gmem3 are
  `8 * XB` bits, gmem2 128); the packaged IP lists them.  The default build is
  cycle-identical to the baseline in all six runs; lint clean.
- **2027-01-01, R2:** pixel groups.  The sweep carries `grp_base` / `n_grps`
  (the tile's first group starts at its first column rounded down to `NPIX`;
  ow-tiles are multiples of `NPIX`); the line buffer has a copy per pixel; the
  engine seeds pixel x at window position x (a window is at least `NPIX`
  instants) and stores pixel x x cycles after pixel 0 (a load-or-shift chain;
  the store hazard bound does not depend on `NPIX`: pixel x's store and its
  next seed read are both x cycles late); the x stream's beat takes `NPIX`
  columns of one 16-byte word (`NPIX kw <= 16`).  `NPIX` is a power of two from
  2 to `XB / 4`.  Default: cycle-identical in all six runs, lint clean.
  `NPIX` 4: the 86 fixtures pass at ideal memory and random timing (seeds 1–3),
  6 × 400 random jobs pass (seeds 1–6), the perf set passes; at ideal memory the
  3 × 3, 5 × 5 and depthwise perf jobs take 35–47 % fewer cycles (e.g. 3 × 3, 64
  channels, 56 × 56: 119 282 → 64 856), the 1 × 1 ones the same (their windows
  are padded to 4 instants: E1).  ctest `TestConvI8RtlWide` (`C8_RTL_WIDE`,
  `-GNPIX=4` until R3) builds and runs the wide configuration.  Out of context
  (Vivado 2025.2) the default synthesizes as before (logic LUTs 22 293 → 22 271,
  the rest equal); `NPIX` 4 on the VU9P: 1 158 DSPs, 27.7 k logic LUTs, 10.2 k
  LUTRAM, 63.3 k FFs, 88.5 BRAM.
- **2027-01-01, R3:** ports of `XB` 16, 32 or 64 bytes (AxSIZE from `XB`).  The
  x stream's words are the ports' beats: its ring (33 banks of `XB`-byte LUTRAM
  words), pieces, walk and 4 KiB split in `XB`-byte words; the core sends a GEMV
  down it only where x, its rows and a blocked x's δ plane are on `XB`-byte
  boundaries (else the line buffer reads it).  The line buffer's runs, the
  weight loader and the y writer keep 16-byte words behind `cv8_rdw` (gmem0,
  gmem1: the covering beats, the words one a cycle; the x stream's bursts pass)
  and `cv8_wrw` (gmem3: the words packed with strobes); at `XB` 16 they are
  wires.  The testbench's AXI models take beats of the port's width (16 / 32 /
  64 bytes) and, at `XB` > 16, put half the jobs' x on `XB`-byte boundaries and
  half the random GEMVs' rows in whole words.  Default: cycle-identical in all
  six runs, lint clean.  `XB` 64 and 32 with `NPIX` 4: the 86 fixtures pass at
  ideal memory and random timing (seeds 1–3; 5–13 of them on the wide x
  stream); 6 × 400 random jobs pass at each width (seeds 1–6, random timing;
  31–65 a run on the wide x stream); the perf set passes, its cycles those of
  `NPIX` 4 at `XB` 16 (the grid bounds it).  `TestConvI8RtlWide` is now
  `-GXB=64 -GNPIX=4`.  Out of context: the default as before (22 262 logic
  LUTs, 3 more FFs); `XB` 64 / `NPIX` 4 on the VU9P 38.9 k logic LUTs, 17.5 k
  LUTRAM (the ring's 64-byte words), 74.4 k FFs, 1 158 DSPs; the three adapters
  about 1 300 LUTs.  At ideal memory (cycles, default → `XB` 64 / `NPIX` 4; x
  blocked, the scheduler's GEMV geometry, out_w 32, kw 4): 576 → 1536 30 636 →
  9 975 (3.07×), 960 → 2560 82 463 → 24 213 (3.41×), 2560 → 960 80 895 → 21 515
  (3.76×; 114 MAC a cycle, 89 % of the 128-byte stream); kw 1 (576 → 576,
  out_w 64) 11 800 → 11 444 (E1); a 256-token prefill 576 → 576 204 209 →
  122 507 (1.67×).
- **2027-01-01, E1:** `PBANK` (a parameter of `ConvKernel8` / `cv8_core`,
  default 0): an accumulator bank per pixel, each a pair of buffers of the whole
  address space (column c's words in bank c mod `NPIX`, at the same addresses;
  a sweep's groups start at multiples of `NPIX`).  Every pixel seeds at the
  window's first instant from its own bank, all store in the same cycle, and a
  window is `n_pos` instants (2 `n_pos` for unpaired int16 weights); the drain
  follows the column of each pixel it reads (`d_bank`, the bank's data three
  cycles later); a window of one instant reads the replay file the cycle its
  beat is written, so the engine takes that beat from the write.  The store
  hazard bound is pixel 0's as before.  Default: cycle-identical in all six
  runs, lint clean (also `PBANK` 1 at `NPIX` 2 and 4, `XB` 64; `NPIX` 8 does not
  lint in Verilator 5.020 with or without banks: its loop limit in the shift
  codes, not a target).  `XB` 64 / `NPIX` 4 / `PBANK` 1 (now
  `TestConvI8RtlWide`) and the KV260 with banks (`PBANK` 1 alone): the 86
  fixtures at ideal memory and random timing (seeds 1–3), 6 × 400 random jobs
  each (seeds 1–6) and the perf set pass.  Perf set, cycles at ideal memory
  (default / KV260 with banks / card R3 / card E1): 3 × 3, 5 × 5 and depthwise
  jobs unchanged; 1 × 1 64 → 128 at 56 × 56 58 873 / 54 889 / 58 864 / 53 506;
  1 × 1 128 → 256 at 28 × 28 58 026 / 33 964 / 58 028 / 30 108 — both now bound
  by the drain (one accumulator word a pixel, two cycles for 16 channels: 8
  output channels a cycle, 50 176 and 25 088 cycles; E2).  GEMVs: kw 1 (576 →
  576, out_w 64) 11 444 → 4 163 (2.75×; 80 bytes of x a cycle, kw 4's 89);
  kw 4 and the prefill unchanged.  Out of context (Vivado 2025.2, no errors or
  critical warnings, no `Synth 8-4767`): the default 21 983 logic LUTs (22 262),
  49 578 FFs, the rest equal; the card configuration on the VU9P 42.8 k logic
  LUTs (+3.9 k: the seed and drain bank multiplexers), 84.3 k FFs (+9.8 k: the
  per-bank seed and store registers), 104 URAM (+54: three more pairs of 9),
  1 158 DSPs.
- **2027-01-01, E2:** the rates, in four steps; after each the default is
  cycle-identical in all six runs and lint clean (also `XB` 32 / `NPIX` 2 and 4,
  `XB` 64 without banks).
  - **The drain and the y writer `XB` wide:** the drain reads
    `min(NPIX, XB / 16)` pixels a cycle (with `PBANK`: their words are in
    distinct banks), requantizes eight channels of each a cycle into a
    transposer of `XB` byte banks, and hands the y writer `XB`-byte words, which
    it writes straight onto gmem3 (`cv8_wrw` is gone).
  - **Balanced chunks (`CBAL`, card 1):** where a job's rows take several chunks
    and its channels more than one m-group, chunks of equal height
    (`ceil(out_h / ceil(out_h / per))` rows; two divisions, state `T_BAL`): the
    later m-groups no longer pay a whole chunk's x loads for a short last one
    (256-token prefills −10…−13 %).  With one m-group the short chunk costs
    nothing and equal ones cost up to 2.5 %, so they stay off there.
  - **The weight fill `XB` wide:** `XB / 16` weight loaders, each with a fill
    stream into the weight cache: output channel m1 is loader (m1 / 2) mod 4's
    (paired int16 weights: m1 mod 4), so a cache column has one writer.
    `cv8_rdn` puts their 16-byte-word bursts (as covering beats) and the x
    stream's odd channels on gmem1 and hands each loader its words from a FIFO
    of 32 beats (replacing `cv8_rdw` there).
  - **The x loads `XB` wide:** the line buffer's runs are read as the `XB`-byte
    beats that cover them (gmem0 no longer needs `cv8_rdw`; the file is gone),
    and at `XB` > 16 the x stream takes up to one m-group (was one m-tile, or
    two with int8 weights and kw > 1).

  The card configuration (`XB` 64, `NPIX` 4, `PBANK` 1, `CBAL` 1; now
  `TestConvI8RtlWide`'s) and `XB` 32 / `NPIX` 4, `XB` 64 / `NPIX` 4 without
  banks, `XB` 32 / `NPIX` 2 with banks: the 86 fixtures at ideal memory and
  random timing (seeds 1–3), 6 × 486 random jobs each (seeds 1–6, random
  timing) and the perf set pass.  Perf set, cycles at ideal memory (default /
  card E1 / card E2):

  | Job | Default | Card E1 | Card E2 | E2 of the grid |
  |---|---:|---:|---:|---:|
  | 3 × 3, 1 → 32, 28² | 11 136 | 7 611 | 4 766 | |
  | the same, batch 16 | 116 990 | 61 673 | 57 703 | |
  | 3 × 3, 64, 56² | 119 282 | 64 856 | 57 345 | 98 % |
  | 3 × 3, 64, 56² stride 2 | 36 772 | 22 664 | 16 520 | 85 % |
  | 3 × 3, 64, 28² | 36 774 | 22 664 | 16 510 | 85 % |
  | 1 × 1, 64 → 128, 56² | 58 873 | 53 506 | 14 989 | 84 % |
  | 1 × 1, 128 → 256, 28² | 58 026 | 30 108 | 14 738 | 85 % |
  | 5 × 5, 16, 28² | 12 190 | 7 294 | 5 750 | |
  | depthwise 3 × 3, 32, 28² | 11 092 | 7 566 | 4 873 | |
  | depthwise 3 × 3, 64, 56² | 65 837 | 38 624 | 31 767 | |
  | all ten | 528 614 | 318 208 | 226 603 | |

  The model jobs (`--case`, ideal memory, x on 64-byte boundaries, card E2; the
  grid's share where it bounds, the 128-byte x stream's where that does):
  - decode GEMVs (kw 4, the x stream over both ports): 576 → 1536 8 750 (79 %),
    960 → 2560 22 188 (87 %); kw 1 576 → 576 3 722 (70 %);
  - prefills over 256 tokens: 576 → 576 kw 2 44 312 (94 %), 1024 → 1024
    134 604 (97 %), W8A16 kw 4 95 165 (97 %); BERT 768 → 3072 over 128 tokens
    150 968 (98 %); Qwen3 1024 → 3072 over 64 tokens 102 610 (96 %; 205 922
    before the x stream took four m-tiles);
  - ResNet-18's 3 × 3 layers 95–98 % (512 channels at 7² with x off the
    boundaries: 149 978 before the wide fill, 66 986 after).

  With x off 64-byte boundaries the GEMVs go through the line buffer, a column
  a cycle: 576 → 1536 36 819 (4.2× the stream; 59 469 before the wide loads).
  E3 places a GEMV's x on 64-byte boundaries.  Where E2 stops (none of it on an
  LLM's path): the drain in expansions from few channels (MobileNet 24 → 144 at
  56²: the grid waits 5 037 of 15 508 cycles; eight channels of a pixel a
  cycle); the weight
  runs of 1 × 1 convs over few pixels (320 → 1280 at 7²: 11 542 of 27 104
  cycles on slab fills of 32-byte runs, bound by gmem1's 16 bursts in flight,
  not its width); the line buffer's column a cycle in 1 × 1 convs of one or two
  m-tiles (96 → 24 at 56²: 8 187 of 13 998) and depthwise convs.

  Out of context on the VU9P (`-2LV`, 0.72 V, 4.667 ns, SLR1; Vivado 2025.2;
  no critical warnings, no `Synth 8-4767`): WNS +0.009 ns, WHS +0.025 ns
  (214.7 MHz).  83.6 k LUTs (61.5 k logic, 22.0 k LUTRAM), 105.8 k FFs, 118.5
  BRAM, 104 URAM, 1 158 DSPs; against E1's placed run (WNS +0.064 ns) +19.6 k
  logic LUTs (the drain's `XB`-byte transposer and emitter, four loaders and
  fill streams, `cv8_rdn`), +5.0 k LUTRAM, +22.3 k FFs, +30 BRAM.  The worst paths are routes without
  logic: the engine's patch-gate copies (`pgate` → `pd[2]`, unchanged in E2)
  and, one step earlier (+0.030 / +0.074 ns), the accumulator bank address and
  a weight loader's enable.  The block design (E4) adds the card's
  interconnect around it: more `pgate` copies are the first lever if it fails
  there.
- 2027-01-01, E3 (the scheduler, `inference-scheduler/src/matmul_conv8.py`,
  `src/platform_config.py`):
  - **Platform keys:** `kernels.conv` `xb`, `npix`, `pbank`, `cbal`
    (`platform_config.conv8_build`; absent: the KV260's 16, 2, false, false;
    values outside {16, 32, 64} / {2, 4} refused).  `bcu1525_i8.json` has 64, 4,
    true, true; `kv260_i8.json` states the defaults.  The card's platform test
    compares its `kernels` block with the KV260's without these four.
  - **Geometry (`_out_w`):** on a wide kernel P4's out_w is the largest divisor
    of M up to max(32, XB / kw) that is whole pixel groups (`% NPIX`) and gives x
    rows of whole XB-byte words (`out_w · kw % XB`): 64 pixels at kw 1, 32 at
    kw 2 and 4; an M without one keeps the KV260's rule (the largest divisor up
    to 32).  The pool's slots are 64-byte aligned, the column chunks' x offsets
    multiples of 512, so every GEMV and every call of up to one m-group
    (≤ 64 rows) takes the x stream (`x_stream`: cv8_core's `q_xs` in Python).
    The kw choice stays: on the card's Verilator runs the existing `kw_for`
    (576 → 2, 960 → 2, 1536 → 4, 1024 → 4) is the fastest or within 1 % of it.
    Decode's P·V widths (the attention planner's) already give 64-byte rows at
    head dims 64 and 128.
  - **Model (`_p4_wide`, for `row_pieces`):** max(MAC at `NPIX · 512` a cycle —
    half with int16 weights in two planes — over the lane-padded input channels,
    A at XB bytes a cycle once per chunk and tile softened by 0.4 · min³ / max²,
    B on the x stream at 2 · XB or the line buffer's 24 bytes a cycle) + 1 900.
    Fitted to 29 Verilator calls with int16 weights rounded on load (K 576 /
    1536, M 576 / 1536), it is within −12…+12 % on all 55 (K 576 / 1024 / 1536
    / 3072, M 576 / 1024 / 1536 / 3072, kw 2 / 4, 16–512 rows) and −2…+11 % on
    37 with two planes (not fitted).  Its decisions at 512 rows: every kw 2 call
    stays one (at most 4 % behind the best measured split), every kw 4 call
    splits, 11–25 % faster than one call: the 128-row pieces at most 2.6 % behind
    the best measured split (K 1024, M 3072: 986 826 → 4 × 128 rows 800 780,
    two of 256 794 760), the 224-row ones 3–7 % (K 576, M 576: one call 122 338
    cycles, 224 + 224 + 64 rows 105 102, two of 256 98 152).  The KV260's
    formula is unchanged.
  - GEMVs on the card (ideal memory, x stream, Verilator): 1.05 × K · M / 128 +
    676 cycles within 17 % (the small shapes' fixed cost), the line buffer
    4.8–5.3× slower; out_w changes them by under 0.5 %.
  - **Checks:** `test/test_conv8_wide.py` (the keys, the widths at every M, the
    x-stream rule, the model against Verilator and its pieces, and in an
    `AXI_PLATFORM=bcu1525_i8` process the tiny Llama's session bit for bit with
    the study and every P4 call of ≤ 4 m-tiles on the x stream at its pool
    addresses, a kw 1 MatMul's W8A16 simulation and C on the software kernels).
    The tiny Llama's 8-bit library and five P4 projects generated for
    `kv260_i8` are byte-identical with the code before E3.
- **2027-01-02, E4 (timing):** the card's first build with the wide kernel
  (214.286 MHz, 0.72 V) missed: 1 462 failing kernel-clock endpoints, WNS
  −0.260 ns; ConvKernel8 in SLR0 beside DDR4 c0, the placer "highly
  congested", most failing paths long routes (4–4.7 ns) or decode fan-outs
  (the x loader 539, the drain 414, the engine 174, the sequencer ~110).
  Register stages on those paths, each gated on the wide configuration
  (`XB > 16`; `XB` 16 elaborates as before):
  - `cv8_xload`: each bank's word address a register (was `e_pos` through the
    mode mux), the emitter's lane enables from eight copies of `o_v`, a run's
    words added to `h_words` a cycle after its issue (`h_full` waits for
    them), the banks' write address from four copies;
  - `cv8_drain`: the pm read address and lane index a stage early (from
    `fr_d[2]`), the block end compared beside `g9`, the δ word rotated a stage
    later (words and rotations registered first), the holds' enables from
    copies;
  - `cv8_engine`: the replay file's write port per pixel, the patch register's
    selects as 16 registers (`s_g == 0`; the `PBANK` bypass, which is the
    window's last position at `s_pos` 0), the seed selects per pixel and group;
  - `cv8_core`: the sweep sequencer's own reset, the job FSM's idle through a
    register, gmem0's AR through a two-entry skid, the engine's queue with a
    registered head (`cv8_fifo` `OREG`, new; also the y writer's W);
    `cv8_rdn`: each reader's requests through a two-entry FIFO; `cv8_wload`:
    `own0 · wnb`, `s_dc · wnb` as job registers; `cv8_bias`: the word count per
    RAM; `cv8_patch`: the padding lanes from copies per eight lanes;
  - the sequencer (card only): the fetch's words through an output register
    (the block RAM off the decoder), the next burst's address and beats left as
    registers, the room check on the previous cycle's fill; the watchdog's start
    time a register (`wl_sc`, exact), `n_rej` from a registered `rej`; the
    trace's W data registered, its records written outside reset.

  The default configuration is cycle-identical (perf set 528 614, the 286-job
  ctest run 2 518 430 cycles); the card's perf set 226 603 → 226 662 (+2…+18 a
  job: the AR and queue stages; `WIDE_FILL` unchanged).  The sequencer's call
  cost is unchanged (3 cycles a register word, 18 a call).  `TestConvI8Rtl`,
  `TestConvI8RtlWide`, `ConvI8RtlFixtures`, `ConvI8RtlDsp`, `TestBcuSeqRtl`
  (both lane sets), both lints, 7 × 150 more random jobs (wide: seeds 2–3 at
  random, slow and ideal timing; default: seed 2 slow) and the card's scheduler
  tests pass.  The build with these alone (no pblock) closes: WNS 0.000 ns, TNS
  0, WHS +0.003 ns, pulse widths met, no `Synth 8-4767` in the kernels;
  bitstream `5ae12b9564de` (not yet on the card).  305.1 k LUTs (254.7 k logic,
  50.4 k memory), 361.5 k FFs, 332.5 BRAM, 113 URAM, 1 349 DSPs.  The placer
  now put every kernel in SLR2 beside c3 (CLB 82 %; SLR0 10 %, SLR1 38 %), still
  "highly congested"; the worst paths are the drain's pm read into `bd4`
  (7 levels, 0.000), DSP operand routes and `urst_e`'s fan-out (+0.004).  No
  margin: a pblock split of the kernels over the SLRs is the next lever if a
  change breaks it.
- **2027-01-02, E4 (on the card):** `5ae12b9564de` loaded (`bcu_card.py load`,
  29 s over JTAG).
  - **The card:** the link at Gen2 x16, ID `0xBC152F08` (layout 2, 8-bit, C0–C3),
    all four channels calibrated with ECC on and 0 corrected errors, the four
    kernels idle, the sequencer idle.  SYSMON over the session: die
    32.3–36.4 °C, VCCINT 0.788–0.791 V, VCCAUX 1.824–1.825 V, VCCBRAM
    0.853–0.856 V.  `selftest` is bit-exact on C0–C3, directly and as a
    sequencer program.
  - **8-bit BERT-SQuAD,** regenerated for `bcu1525_i8` and built for
    `LINUX_PCIE`.  Its kernel registers are the `kv260_i8` project's; only the
    predicted call times differ (E3's wide rules leave BERT's calls as they
    were).
    - `test_inference` passes with the sequencer and with `INFERENCE_SEQ=0`.
    - The 50 examples' logits hash to SHA-256 `5e5c054d8072a86c…` both ways,
      the same as the KV260 and the narrow kernel; EM / F1 88.0 / 90.27.
    - Mean latency over 50: 171.4 ms with the sequencer and 171.3 ms with the
      host issuing.  The narrow kernel (`5cc74fb89de1`) took 231.6 / 231.8 ms,
      so the wide one takes 26 % less time (1.35×).  The KV260 takes 144.6 ms at
      285.714 MHz: 41.3 M kernel cycles against the card's 36.7 M at
      214.286 MHz.
    - Host CPU over the 51 runs (one host-op thread): 0.23 s with the
      sequencer, 8.81 s with the host issuing, at the same wall time (8.9 s).
    - Per inference: 2 programs (6 628 words each) and 605 kernel calls, as
      before.  The interrupt ended every program's wait.
  - **ECC:**
    - `selftest`'s DMA writes come from Python buffers that aren't
      page-aligned.  After the reload they left 1–2 corrected errors a channel,
      and status 3 (the corrected and uncorrectable flags, sticky): the
      stale-line read-modify-writes of BCU1525_PLAN §6.
    - The first BERT run with the sequencer added 2 on C0.  The likely cause
      is the sequencer's program ring: `inference_seq.c` allocates it without
      zeroing it, and its last line is written partially.  This is not
      verified.
    - None in the 106 inferences after.
- **2027-01-02, E4 (an LLM on the card):** SmolLM2-135M's 8-bit library (the
  fine-tuned checkpoint and formats of the `kv260_i8` library, buckets 16 / 64 /
  256, context 1024) regenerated for `bcu1525_i8` and built for `LINUX_PCIE` on
  `5ae12b9564de`.
  - **The project** is the `kv260_i8` one register for register and weight file
    for weight file; only the predicted call times differ.  Pool 177.1 MiB; on
    the card 177.25 MiB (+1 MiB for the sequencer's ring), all of it freed by
    `llm_close`.  `generate_llm_project.py` added `llm_bench` and the library
    only for `LINUX`; it now adds them for every `LINUX*` target (`MATCHES
    "^LINUX"`), `LINUX_PCIE` included.
  - **Bit-exact:** `test_inference` passes, every entry and the re-open, with the
    sequencer and with `INFERENCE_SEQ=0`.  `llm_bench`'s 4 × 33 logits vectors
    (the gate prompts, 32 greedy steps each) hash to SHA-256 `22d90590838a8a43…`
    in every issue mode.  These are the same bytes as the KV260's and the host
    emulation's, which match the simulation (33 / 33 on each prompt).  Decode
    at positions 32, 256 and 1000 gives the same checksums in every mode.
    `llm_lib_check.py`: chunked prefill, threads and re-open identical.
  - **Speed** (decode: the mean over the 128 steps; prefill: the best of 3):

    | | decode (ms/token) | prefill 16 / 64 / 256 (ms) | host CPU over the bench |
    |---|---:|---:|---:|
    | sequencer, the wait then (spin, then the interrupt) | 29.6 | 24.0 / 70.3 / 326.2 | 2.3 s |
    | sequencer, `INFERENCE_SEQ_SPIN_US=1000` | 21.9 | 23.0 / 68.2 / 325.4 | 2.5 s |
    | sequencer, `INFERENCE_SEQ_WAIT=poll` | **20.9** | **22.8 / 67.4 / 322.6** | 4.4 s |
    | host issuing (`INFERENCE_SEQ=0`) | 21.3 | 26.1 / 70.5 / 325.7 | 4.9 s |
    | KV260, `88c703d97c53` (A53) | 24.7 | 30 / 80 / 332 | |

    - Polled, a token takes 15 % less time than on the KV260, at a 25 % lower
      kernel clock (47.8 against 40.4 tokens/s).
    - The wait of the time loses 8.7 ms a token.  It spins for 100 µs, then
      sleeps on the interrupt, and the decode programs are short.  The likely cost is
      the wake: the host's cores sleep down to C8, which takes 200 µs to leave,
      under the `powersave` governor.  The bench ran 11 662 programs with
      85 298 kernel calls; its waits slept 4 125 times.
    - Host CPU is user + system time over a bench of about 5–6 s; the first and
      last rows' benches also include the re-open.
    - By position (32 / 256 / 1000): that wait 32.1 / 40.3 / 37.4 ms,
      polled 19.7 / 23.1 / 33.5 ms, the host issuing 20.9 / 23.8 / 32.9 ms.
  - **ECC:** 0 corrected errors on every channel before and after every run.
  - **The timed wait (2027-01-02).**  The sequencer backend now times its wait
    for a program from the generated code's predictions, as the KV260's A53
    does for a kernel (RPU_PLAN §12.1).
    - `INFERENCE_KERNEL_EXPECT` also reaches `inference_rpu_expect()` (a weak
      no-op outside `inference_seq.c`).  The backend records each lane's
      prediction where it changes in the program.  At the flush it replays the
      program's STARTs and WAITs with them to get its length.
    - The replay's length is scaled by what earlier programs of the same shape
      measured against it (the sequence of their STARTs' and WAITs' lanes; a
      running mean of the ratio).  BERT's 102 programs were predicted at
      8.71 s and measured at 8.57 s.
    - The host sleeps with the interrupt armed until `INFERENCE_SEQ_EARLY_US`
      (1000) before that end, then spins on STATE until
      `INFERENCE_SEQ_SPIN_US` (100) past it, then sleeps on the interrupt.  A
      program shorter than the margin is spun through, as are most decode
      programs.  An over-long prediction costs one wake on the interrupt.  A
      program that ends during the sleep without its interrupt counts as a
      missed interrupt, as in the old wait: after four, with none ever seen,
      the host spins.
    - Results on the card (decode: the mean over 128 steps; host CPU: user +
      system over the bench, without the re-open; BERT: the mean of 50):

      | wait | LLM decode (ms/token) | LLM host CPU | BERT (ms) | BERT host CPU |
      |---|---:|---:|---:|---:|
      | timed, margin 1000 µs (default) | 21.9–22.1 | 2.3 s | 171.1 | 0.26–0.28 s |
      | timed, margin 300 µs | 23.0 | 1.8 s | | |
      | timed, margin 5000 µs | | | 170.7 | 0.46 s |
      | the old wait (`INFERENCE_SEQ_EARLY_US=off`) | 29.0–29.6 | 1.9 s | 171.2 | 0.23 s |
      | polling (`INFERENCE_SEQ_WAIT=poll`) | 21.3–21.8 | 3.2 s | 168.8–169.0 | 8.7 s |
      | host issuing (`INFERENCE_SEQ=0`) | 21.9 | 3.4 s | 171.8 | |

    - The logits are the same bytes in every mode (LLM `22d90590838a8a43…`,
      BERT `5e5c054d8072a86c…`), `test_inference` passes, ECC stays at 0.
    - A 300 µs margin wakes most programs on time, but each sleep that ends
      late costs about 200 µs (the C8 exit).  It saves 0.5 s of CPU for 1 ms a
      token.
    - BERT runs 1.2 % slower than polled with every wait that sleeps, the old
      one and a 5000 µs margin included, so the wake is not the cost.  The
      likely cause is the host's work between its two programs, which runs on
      a core that was idle.  It saves 97 % of the host's CPU.

## 7. Card memory interleave

Started 2027-01-02.  A trace of SmolLM2-135M's decode on `5ae12b9564de`
(the sequencer's trace ring, §8) puts 12.6 of a token's 21.9 ms in GEMVs.
They run 2.1–2.7 times slower than E2's ideal-memory rate
(1.05 · K · M / 128 + 676 cycles):

| GEMV (ConvKernel8 roles) | weights | cycles | stream rate | ideal cycles |
|---|---:|---:|---:|---:|
| the linears' shape `288 48 64 → 1 48 32`, kw 2 | 0.88 MB | 16 825 | 11.3 GB/s | ~7 900 |
| the LM head `288 768 64 → 1 768 32` | 14.2 MB | 320 641 | 9.5 GB/s | ~117 000 |

Every buffer of a library sits in one DDR4 channel (the runtime's region,
channel 0 from 4 GiB), so the stream gets one channel's ~13 GB/s, not the
27.4 GB/s of the kernel's two 512-bit read ports.

**The design (layout 3).**
- An interleaved window at `1 << 38`: its 4 KiB pages go round robin over
  channels 0 .. 2^k − 1 (k = 2 with all four built, 1 with C0–C1).  Window
  offset `a` is channel `a[12 +: k]` at in-channel offset
  `{a[37 : 12 + k], a[11:0]}`.
  - This is a permutation of address bits.  Every window page is one page of
    one channel, and the window holds 2^k times the smallest module (128 GiB on
    the card).
  - An AXI burst never crosses 4 KiB, so each burst stays in one channel, and
    a stream's bursts spread over all of them.  Addresses below bit 38 are
    unchanged.
- `hw/bcu1525/rtl/bcu_mem_alias.v` sits between every memory master and
  `ic_mem`: the XDMA, the four kernels' ports and the sequencer, 12 in all.
  - It remaps the AW and AR addresses into a two-entry register slice each
    (full rate; it cuts the masters' address paths from the crossbar's decode).
    W, B and R pass through.
  - `bd.tcl` (`bcu::alias`) writes one copy per set of master declarations
    (read / write mode, outstanding counts, burst length, threads): a module
    reference's interface parameters are read-only, so each copy carries its
    master's in its HDL (7 variants).
  - Each master sees `SEG_mem_aliasNN_reg0`, 512 GiB at 0.  Each alias sees the
    four channels at `c << 36`, as the masters did.
- Design ID layout 3 (`0xBC153F08` for the 8-bit set on C0–C3).  Other channel
  sets stay at layout 2, without the window.
- **Runtime** (`inference_pcie.c`): on layout 3 without `INFERENCE_PCIE_MEM`,
  the region is the window from 4 GiB into each channel: `0x4400000000`, 8 GiB.
  A region in the window needs layout 3 and every interleaved channel
  calibrated.  The fake-card test covers both (`test_runtime_seq.py`).
- **`bcu_card.py selftest`** on layout 3 runs the ADD once more in the window.
  Its a, b and c start on pages of different channels.

**Checks so far.**
- Verilator lint is clean.  Random-address tests of the map (2 M addresses
  for each k) give no mismatches, and 64 K consecutive pages map to distinct
  pages.
- The slice under random valid / ready traffic loses, duplicates and reorders
  nothing, holds at most two entries, and passes one beat a cycle with ready
  high.
- `build.tcl -bd-only`: no critical warnings, and every crossbar slot declares
  its master's values.  Two things differ from before: `HAS_BURST` is now 1
  (every kernel drives INCR), and the sequencer's ID width is 1 instead of 0.

**Expected:** GEMVs near the two ports' rate, about 12.6 → 6 ms a token for
SmolLM2-135M.  Every model's buffers gain, BERT's included.  The build is
running, with §9's two changes (restarted 2027-01-02 17:20: the first one
stopped at `opt_design` on a black box, the sequencer edited while it ran).

## 8. The decode's host gaps

The same trace: a decode token ran 91 sequencer programs, 16.2 ms inside them
and 7.6 ms between them.  Each program ends at a host op, and a program runs
to its end before the host op starts.

- **90 of the 91 ends are the host softmaxes:** 30 layers × 3 KV groups.
  - Each softmax reads its scores (6 KB, one c2h transfer) and writes P (6 KB,
    one h2c transfer).
  - The decode softmax stays on the host: 3 query columns a group are below
    the softmax unit's 16-column block, and the heads' exponents differ
    (SOFTMAX_PLAN).
- XDMA transfers of at most 64 KiB took 14.6 µs on average, interrupt-driven
  (`poll_mode=0`).  That is 27 432 h2c and 23 305 c2h transfers over the bench.

**The grouped order and one softmax call a layer.**
- Platform key `host` (`"pcie"` in `bcu1525.json` and `bcu1525_i8.json`).
  With it, the Llama frontend issues a layer's decode attention in the order
  `"grouped"` (`graph_builder.group_order`): every q·Kᵀ, then the softmaxes,
  then every P·V.  One program ends per layer, not one per group.
  - The softmaxes are one host call: `LlmAttnSoftmax` with `groups` = KV.  It
    reads the groups' scores as one tensor [KV·C][G·T], written in place by the
    q·Kᵀ calls (an in-place Concat, `CodeGenerator._merge_in_place`).  It writes
    P as one tensor [KV·G·T][C], which the P·V calls read through Slice views.
  - So a layer reads and writes card memory once each (18 KB), not three times
    each.  The generated C loops `llm_attn_softmax` over the groups; the numbers
    are unchanged.
  - A softmax on the unit keeps `"ahead1"`, where it overlaps ConvKernel.  So
    does a layer whose group pieces would not be 64-byte aligned.
- On `5ae12b9564de`, SmolLM2-135M's bench (4 prompts × 32 steps), two
  alternating runs each:

  | decode | programs (bench) | decode (ms/token) | host CPU |
  |---|---:|---:|---:|
  | `ahead1` (before) | 11 653 | 21.99 / 21.86 | 2.3 s |
  | `grouped`, a call per group | 7 813 | 21.27 / 21.23 | 2.3 s |
  | `grouped`, one call a layer (now) | 3 973 | **19.79 / 20.27** | 2.2 s |

  - At positions 32 / 256 / 1000 (the mean of 8 steps): 22.9 / 27.1 / 36.8 ms
    before, 18.7 / 22.3 / 31.4 ms now.
  - The logits hash to `22d90590838a8a43…` in every run, the per-position
    checksums are equal, and ECC stays at 0.
  - The host emulation of the generated C matches the simulation
    (`test_llama.py` `TestHostEmulation`, fixture `tiny_grouped`).
- The grouped order alone saves 0.7 ms a token.  A program boundary is cheap
  (about 10 µs).  The four transfers a layer that the one call removes save
  another 1.3 ms, about 11 µs each.

**XDMA `poll_mode=1`** (2027-01-02, the driver reloaded with `insmod
xdma.ko poll_mode=N`; `modprobe xdma` finds the kernel's own `xdma`, a
different driver without the device files, so the driver is now built as
`cormorant_xdma`, `board/bcu1525/cormorant_xdma/`).  Same bitstream and bench,
alternating runs:

| | decode (ms/token) | decode at 256 / 1 000 (mean of 8) | prefill 16 / 256 (ms) | BERT (ms, mean of 50) |
|---|---:|---:|---:|---:|
| `poll_mode=0` (interrupts) | 20.11 / 20.13 | 21.6 – 21.9 / 33.1 | 63.9 / 304.4 | 171.1 / 170.5 |
| `poll_mode=1` | **18.97 / 18.86** | 20.5 – 22.1 / 35.0 – 35.1 | 63.5 / 304.2 | 170.9 / 170.8 |

- The bench's decode is 1.2 ms a token faster (6 %), about 13 µs on each of
  a token's ~90 transfers.  Prefill and BERT don't change.
- The steps at position 1 000 vary more and are slower on average (best 30.5
  against 32.5 ms).
- The logits hash the same in every run and ECC stays at 0.  The process's
  CPU time is the same (2.2 s a bench), but the driver's polling threads
  aren't counted in it.
- §9 leaves a token about 3 transfers, so the setting stays at 0 (the
  default) until the next bitstream is measured.

**Still open:**
- The decode softmax on the unit: §9.
- The sequencer's YIELD (BCU1525_SEQ_PLAN §5, mode 2): replaced by §9's
  programs kept on the card.

## 9. The decode on the card alone

Started 2027-01-02.  After §8, a decode token on `5ae12b9564de` is still 31
programs.  Each layer's softmax is a host op, so the layer's program ends
there, and the host records every program again and sends it: about 12 500
words (49 KiB) a token.  Each layer's softmax also reads its scores and
writes P over PCIe (18 KB).  Two changes for the next card bitstream take
the host out of the token: the softmax runs on the card, and the programs
stay on the card.

**The decode softmax on the card: the narrow column mode.**
- VectorOPKernel8 built with `SMX_NARROW = 1` (platform key
  `kernels.vectorop.smx_narrow`, in `bcu1525_i8.json` only).
  - Op 11 with `smx_ncol` bit 31 takes one KV group's 1–8 query columns, one
    word a key, each column at its own right shift Cs + off_q
    (VECTOROP_I8_RTL_KERNEL.md, "The narrow softmax mode").
  - The column mode needs 16 columns and one exponent; a decode group has
    G = 3 heads, each with its own score exponent.
  - 1 024 keys × 3 columns take 2 733 cycles, 12.8 µs at 214 MHz.
  - Tests: `TestVectorOpI8RtlNarrow`, 3 000 random jobs and the lint.
- **The scheduler:** the Llama frontend's `dsmx` (the policy's `+dsmx`;
  `llm_project.py` turns it on where the platform has the mode).
  - Each group's q·Kᵀ writes its scores keys-major, 8 lanes a key, through
    ConvKernel8's y pattern.
  - `LlmAttnSoftmaxNarrowNode` runs the group's softmax in one call; P·V
    reads P as before.
  - The specification is `vectorop_smx.softmax_narrow`.  The host emulation
    of a tiny model matches the simulation (`test_attn8.py`
    `TestLlama8NarrowSoftmax`).
- **Numerics:** the decode gets the unit's integer softmax (within 1 LSB of
  the exact one) instead of the host's double softmax, as the prefill has had
  since `vsmx`.  SmolLM2-135M (`llm_study.py`, 12 prompts, 3 held-out windows
  of 1 024 tokens; P8 = `pow2+sink+p12+vsmx+rowops+drope+i8a16+i8r1+i8p16`):

  | policy | top-1 tf / resp / held | KL tf / held | ppl (float 15.598) | greedy answers = float |
  |---|---|---|---:|---:|
  | P8 | 0.9518 / 0.9586 / 0.9521 | 0.0141 / 0.0085 | 15.727 | 4 / 12 |
  | P8 + dsmx | 0.9518 / 0.9586 / 0.9521 | 0.0141 / 0.0085 | 15.727 | 3 / 12 |

  - The teacher-forced columns run every position as a prefill, where the
    unit's softmax already runs (`vsmx`), so they are equal by construction.
    With `dsmx` the decode computes what they measure; the host's softmax
    in the decode was the exception.
  - Only the greedy answers go through decode steps.  Tokens equal to
    float's before the first difference, per prompt: P8 `8 6 0 18 18 12 128
    79 7 10 19 44`, + dsmx `8 17 0 18 25 12 22 79 7 10 19 44`.  Two answers
    follow float longer and one shorter.
  - Verdict: GO, the prefill's numerics in the decode.  The study took 42
    min and 5.7 GB (`llm_study.py study --policies` P8, P8+dsmx).

**Row-ops jobs one by one on the card.**  On a `pcie` host,
`CodeGenerator._compute_ro_chains` makes no descriptor chains.  A chain's
descriptors are written into card memory on every run, and a decode chain
carries the position.  The sequencer issues a job's registers at 3 cycles a
word.

**Programs kept on the card: the sequencer's ISA 2** (BCU1525_SEQ_PLAN §2,
§3.3, §5).
- `CALC` writes a lane's register computed from a variable register:
  `min(roundup(VAR + A, 2^q), C) · M + B`.  `VAR0` is the position.
- The generated code names each register that follows the position:
  `INFERENCE_SEQ_CALC` → `inference_rpu_calc()`, emitted by
  `kernels.seq_calc` on `pcie` platforms only (the KV260's projects are
  unchanged).

  | call | register | value |
  |---|---|---|
  | RowOpsKernel8, RoPE of q and k | b (64-bit) | the table + pos · 512 |
  | RowOpsKernel8, the K and V cache rows | c (64-bit) | the cache + pos · 64 |
  | ConvKernel8 q·Kᵀ | out_ch | keys = min(roundup(pos + 1, 16), 1 024) |
  | ConvKernel8 P·V (kw = 1) | in_ch | keys |
  | VectorOPKernel8 narrow softmax | size, b_inc | keys |
  | | smx_mask | (pos + 1) \| 1 << 16 |

  SmolLM2-135M's decode has 570 of them.  They cover every register that
  depends on the position, but the row-ops jobs' row count, which is 1 below
  the context.
- **The runtime** (`inference_seq.c`):
  - an entry's B is the value the call wrote minus its term at this position,
    so the entry gives exactly what the call wrote.  A wrong annotation only
    makes the program differ between positions;
  - programs go to a 16 MiB range of card memory (`INFERENCE_SEQ_CACHE_KB`,
    0 = off), found by a hash of their words and compared word for word with
    the host copy.  A program found starts where it is, without a DMA; a full
    range starts over;
  - on an ISA 1 bitstream the annotations are ignored.
- **Result:** SmolLM2-135M's decode step is one program, the same at every
  position, sent once.  Left on the host each token: the embedding row in
  (2.3 KB), `VAR0`, START, the wait and the logits out (196 KB).
- **Checks so far:**
  - the fake card (`test_inference_seq.c`): random annotations on ISA 1 and
    ISA 2, each job's registers equal to the host's; decode steps at 7
    positions reuse one set of programs;
  - the sequencer's testbench: `CALC` entries against the formula;
  - the 135M library builds for `LINUX_PCIE`.

**Expected:** the host's part of a token goes from 31 program ends and
18 KB of softmax traffic a layer to one program end, against 19.8 ms a token
now.  The card measurements come with the next bitstream.
