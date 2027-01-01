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
| **E3 Scheduler** | Platform keys, the ConvKernel8 cost and geometry rules (`out_w` in whole pixel groups, kw choice), the card's performance model | The scheduler suite; projects generate for `bcu1525_i8` |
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
