# Cormorant on the BCU-1525 PCIe card (plan)

**Status (2026-12-30): phase 0 done; phase 1 in progress.**
- Phase 0: the plan; the two card platforms `platforms/bcu1525.json` (int16) and
  `platforms/bcu1525_i8.json` (8-bit); every kernel IP packaged for Virtex UltraScale+ as
  well (`supported_families`); all nine kernels close 300 MHz out of context on the VU9P,
  with 2–15× the KV260's margin (§6).
- Phase 1 so far: `hw/bcu1525/` (block design, pins, build, the card tool `bcu_card.py`)
  and the CMake targets `build_hw_bcu1525` / `build_hw_bcu1525_i8`; both block designs
  validate.

Next: the two bitstreams, then the checks on the card.

The goal (the user, 2026-12-29): run Cormorant's kernels and generated libraries on the
BCU-1525 card, both kernel sets (the int16 five and the 8-bit configuration), with the
hardware project kept in this repository as scripts.

## 1. The card and its host (measured 2026-12-29)

The BCU-1525 is the Xilinx VCU1525 board.  UG1268 v1.0 (2017) is the guide whose pin
tables match it; later revisions dropped the A17 pins and the power pages.

- **FPGA:** `xcvu9p-fsgd2104-2L-e`, three dies.  The designs are built for its 0.72 V variant
  `xcvu9p-fsgd2104-2LV-e` (the same silicon): VCCINT measures 0.79 V, below the 0.85 V mode
  (risk 6).  Next to the KV260's xck26:

  | | KV260 (xck26) | BCU-1525 (VU9P) |
  |---|---|---|
  | LUTs | 117 k | 1 182 k |
  | DSP48E2 | 1 248 | 6 840 |
  | URAM | 64 | 960 |
  | Block RAM (36 Kb) | 144 | 2 160 |

- **Memory:** four DDR4 DIMM slots, one 72-bit channel each:

  | Slot | Channel | FPGA die (bank) | Module now | Used |
  |---|---|---|---|---|
  | J14 | C0 | SLR0 (42) | 32 GB Samsung M393A4K40CB2-CTD RDIMM (2Rx4, 8 Gb, DDR4-2666) | yes, at 1866 (not at 2133) |
  | J12 | C1 | SLR1 (65) | 64 GB Samsung M393A8G40AB2 RDIMM (2Rx4, 16 Gb) | yes |
  | J5 | C2 | SLR1 (47) | 64 GB Micron MTA72ASS8G72LZ-3G2 LRDIMM (4Rx4, 8 Gb) | yes |
  | J2 | C3 | SLR2 (70) | 32 GB Samsung M393A4K40CB2-CTD RDIMM | yes |

  The 0.72 V bitstreams drive all four: 192 GB, the RDIMMs at DDR4-1866 and the LRDIMM at
  2133, the fastest the IP allows at 0.72 V.

  - The 64 GB Samsung validates in Vivado only at DDR4-2133 on this speed grade (a custom
    part, `hw/bcu1525/mem/`); the Micron LRDIMM (Vivado's `MTA72ASS8G72LZ-2G3`) at 2400.
    Vivado doesn't list the 32 GB Samsung: Micron's `MTA36ASF4G72PZ-2G3` has its geometry
    and stands in for it, at 2133 too (the IP takes a dual-rank RDIMM on this speed grade
    only at 938–1600 ps).
  - The 18th address line (A17) the 64 GB Samsung needs comes from UG1268 v1.0: C0 AN35,
    C1 AM24, C3 G16 (`constraints/ddr4_c<c>_a17.xdc`, applied only where the module uses
    it).  The 32 GB modules and the LRDIMM have 17 row address bits.
  - `DDR4_RESET_GATE` (AU21) must be driven low.
  - C1, C2 and C3 calibrate and pass address tests over their whole modules with ECC on and
    no corrected errors.
  - The 32 GB modules calibrate only in J2: in J12 and J14 both fail write latency
    calibration ("data too early"), whichever of the two sits there, under their own
    settings too.  The 64 GB Samsung works in J14 and J12 (§6).
  - Two earlier 64 GB Samsungs failed write leveling on module byte 2 ("could not find
    stable 0") wherever they sat (the swap test, §6) and were replaced by the 32 GB modules.
- **PCIe and host:** Gen3 x16 (8 GT/s, trained x16) in an x86 host: an i3-7100 (2 cores,
  4 threads), 8 GB of RAM, Ubuntu 24.04 (kernel 6.14) from a live USB stick with 1.6 GB of
  persistent space.  The Xilinx XDMA driver (out of tree, `dma_ip_drivers`; since 2027-01-02
  built as `cormorant_xdma` from `board/bcu1525/cormorant_xdma/`) exposes:
  - `/dev/xdma0_user`: BAR0, a 1 MB AXI-Lite window;
  - `/dev/xdma0_h2c_N`, `/dev/xdma0_c2h_N`: the DMA channels, used with `pread` / `pwrite`
    at card addresses;
  - `/dev/xdma0_events_N`: the user interrupts.
- **DMA throughput** (scratch design, one 64 GB channel; large transfers, huge-page buffers,
  two threads per engine; the driver patched to merge contiguous pages into large
  segments):

  | Direction | Rate |
  |---|---|
  | Host→card | 11.4–11.8 GB/s |
  | Card→host | 10.4 GB/s; 12.4 with the IOMMU in identity mode and polling |
  | Both at once, one module | 13.2 GB/s |
  | Both at once, two modules | 14.9 GB/s |

  Each call costs about 0.1–0.2 ms of fixed overhead.  The unpatched driver tops out at
  about 7 GB/s: it gives the engine one 4 KB descriptor per page.
- **Loading:** over the card's own USB JTAG (FT4232, channel A) with `openFPGALoader -c
  ft4232` (about 25 s), then a PCIe remove / rescan and the driver.  It is volatile: a
  power cycle brings back the card's flash image (`1e24:1525`).  Vivado's `hw_server` runs
  on the host for the memory controllers' calibration detail (debug cores, over an SSH
  tunnel).  The board controller (MSP432) stays silent on every link tried, and the host's
  SMBus does not reach the card's sensors.  Board telemetry instead comes from an AXI IIC
  master in the design on the FPGA's shared bus `iic_main` (SCL BF20, SDA BF17, the PCA9546
  mux at 0x74 reset over BF19), read over PCIe at BAR0 `0xD_0000`: the DIMMs' TSOD
  temperature sensors and the regulators' telemetry, read-only.  The FPGA's own SYSMON
  gives the die temperature and the supply voltages (§3.1).
- **USB serial ports** (FT4232, all four channels on the host): `ttyUSB0` is channel A,
  the JTAG; `ttyUSB1` the MSP432's UART; `ttyUSB2` the FPGA's UART (the FPGA transmits on
  BB20 and receives on BF18, bank 64; the board file and UG1268's FTDI pins agree);
  `ttyUSB3` is not connected.

## 2. What changes and what stays

The kernels' RTL is portable: DSP48E2, UltraRAM and block RAM exist on the VU9P, and the
64-bit m_axi addresses cover the card's address space.  The scheduler, its numerics and
its specifications stay unchanged, so the card must reproduce the KV260 results bit for
bit.  The coupling to the KV260 lies in four layers:

| Layer | KV260 today | On the card |
|---|---|---|
| IP packaging | `supported_families zynquplus` | + `virtexuplus` (phase 0, done) |
| Block design | a stored project in the submodule `hw/cormorant_hw_128` (PS ports HPC0/HPC1/HP0/HP2, PL0 clock, PL-to-PS interrupts); no script recreates it | Tcl scripts in `hw/bcu1525/` that recreate the whole design: XDMA, MIGs, kernels, interconnects, MMCM, interrupts to XDMA |
| Generated runtime | XRT/zocl buffers from CMA (`xclAllocBO` cacheable, `phys` from the BO), cache clean / invalidate (`inference_buf_sync_to/from_device`), registers through UIO, waits on UIO interrupts, optional Cortex-R5 driver | a host shadow buffer + a card address per buffer; the two syncs become DMA copies; registers through the BAR; waits on XDMA events or polling; no R5 |
| Board tools | ARM board over SSH, build on the board, fpga_manager + device-tree overlay + xclbin, CMA | x86 host, JTAG loader + PCIe rescan, card memory instead of CMA |

What makes the runtime port small: the generated code already reaches kernel memory only
through `inference_buf_sync_to_device` (before a kernel reads what the CPU wrote) and
`inference_buf_sync_from_device` (before the CPU reads what a kernel wrote).  Only `phys`
ever reaches a register.  The host emulation's incoherent mode (`test/host_emu.py`,
`EMU_INCOHERENT`: a separate "DDR" copy, synced only by those two calls) is the card's
memory model, and 13 test modules already run in it.

## 3. Design

### 3.1 Block design (`hw/bcu1525/`)

- **Parameters:** the kernel set (int16 or 8-bit) and the channel list.
- **PCIe:** XDMA Gen2 x16 on GTY quad 227, AXI-MM, 256 bits at 250 MHz (at 0.72 V the IP
  refuses Gen3 x16; on the 0.85 V part Gen3 x16, 512 bits), two H2C and two C2H channels.  Reference clock AM11 / AM10; PERST# BD21.
- **BAR0 (1 MB, AXI-Lite):**

  | Offset | Block |
  |---|---|
  | `0x0_0000` | ID: the design ID (layout version, channels, kernel set; layout 3 adds the interleaved window at `1 << 38`, [CONV8_WIDE_PLAN](CONV8_WIDE_PLAN.md) §7); a scratch / LED register |
  | `0x0_1000` | Status: calibration and kernel-clock bits; the bitstream's `USR_ACCESS` (its build time) |
  | `0x1_0000` | VectorOPKernel control |
  | `0x2_0000` | MatmulKernel control (int16 set only) |
  | `0x3_0000` | ConvKernel control |
  | `0x4_0000` | PoolingKernel control |
  | `0x5_0000` | RowOpsKernel control |
  | `0x6_0000` | SYSMON: die temperature (each die), VCCINT, VCCAUX, VCCBRAM |
  | `0x7_0000` | UART (115200 8N1) on `ttyUSB2`: a debug console |
  | `0x8_0000` + 64 KiB × c | channel c's ECC registers |
  | `0xC_0000` | the command sequencer ([BCU1525_SEQ_PLAN](BCU1525_SEQ_PLAN.md) §3.3; layout 2) |
  | `0xD_0000` | AXI IIC on `iic_main`: the board sensors behind the PCA9546 mux (DIMM temperatures, regulator telemetry) |

  The kernel order follows the KV260's `0xA000_0000`–`0xA004_0000`.  SYSMON, the UART, the IIC and the
  sequencer exist only in the card's designs.  Since layout 2 the host reaches each kernel's
  control block through the sequencer, which passes it through while it doesn't own the
  kernel (BCU1525_SEQ_PLAN §3.2).
- **Card memory:** channel c at `c << 36`, a 64 GB window per channel (a 32 GB module fills its lower half).  The XDMA's AXI master and every
  kernel master reach every channel built through one SmartConnect (phase 5 revisits it
  for bandwidth).
- **Kernel clock:** an MMCM at 200 MHz (int16) or 214.286 MHz (8-bit) at 0.72 V (on the
  0.85 V part 250 / 285.714 MHz, the KV260 builds' clocks), fed by the XDMA's 250 MHz
  `axi_aclk`.  Its second output, 100 MHz, clocks SYSMON's register port.  The board's four 300 MHz clocks each feed
  a DDR4 controller.  The kernels' reset follows the MMCM's lock and the XDMA's reset.
- **Interrupts:** the kernels' level interrupts go to XDMA `usr_irq_req[4:0]`, bit =
  BAR0 slot − 1 (VectorOP 0, Matmul 1, Conv 2, Pool 3, RowOps 4; the 8-bit set leaves 1
  unused), synchronised to the XDMA's clock.  Since layout 2 they pass through the
  sequencer, which holds back the lines of the kernels it owns, and bit 5 is its own.
- **Placement:** the kernels in SLR1 with PCIe and the C1 / C2 controllers.  C0 and C3
  need SLR-crossing register slices; the scratch design's slices close timing.
- **Pins:** generated from AMD's VCU1525 board file plus UG1268 v1.0 (A17, the reset
  gate).  418 pins cross-checked between the two sources in the scratch design.
- **Build:** a strategy with post-route physical optimisation.  The scratch four-channel
  design closed at WNS +0.037 ns with four MIGs, the XDMA and no kernels.
- **Synthesis memory:** the MIG syntheses run two at a time; four at once ran the 46 GB
  development PC out of memory.

### 3.2 Runtime (a generated-code backend, `INFERENCE_TARGET=LINUX_PCIE`)

Built in phase 2 (§6, 2026-12-31): `runtime/inference_pcie.[ch]`, the sequencer backend
`runtime/inference_seq.c` ([BCU1525_SEQ_PLAN](BCU1525_SEQ_PLAN.md) §5) and the generated
code's `LINUX_PCIE` section and target.

- **The card:** `INFERENCE_PCIE_DEV` (default `/dev/xdma0`) names the XDMA driver's
  files.  `inference_pcie_open()` maps BAR0 and refuses a design whose ID lacks the magic
  or has the other kernel set, whose kernel clock hasn't locked, or whose memory region
  reaches a channel that isn't built or didn't calibrate (an uncalibrated controller
  stalls the bus).  The device files are root's (run as root, or a udev rule).
- **Buffers:**
  - `virt` is a page-aligned host copy and `phys` the card address.
  - `inference_buf_sync_to_device` writes the range to the card (`pwrite` on the H2C
    channel); `sync_from_device` reads it back (`pread` on C2H).  A failed DMA aborts.
  - A new buffer is written whole once, as zeros, so every ECC line of it starts valid
    (§6, the stale lines after a reload); so is the command sequencer's program ring, when
    it is set up, and a program goes to the card in whole 64-byte lines.
  - Weights load into the host copy and go to the card once, at init.
- **Card memory shared between libraries:** one allocator for every library of every
  process on the host — a table in `/dev/shm` (`cormorant-xdma0-mem`) changed under
  `flock`, each range tagged with its process; a range whose process is gone is reused.
  The region is `INFERENCE_PCIE_MEM` = `base:bytes`.  The default is C0 from 4 GiB, 8 GiB.
  From design layout 3 the default is the interleaved window from 4 GiB into each channel
  (`0x4400000000` with four): its 4 KiB pages go round robin over the channels, so every
  buffer streams at the channels' sum ([CONV8_WIDE_PLAN](CONV8_WIDE_PLAN.md) §7).
- **Registers:** BAR0 mapped once; each kernel driver's `Initialize` (generated into
  `inference_buf.c`; the drivers' `_linux.c` aren't built) sets `Ctrl_BaseAddress` to the
  kernel's BAR0 slot, its Cortex-R5 lane + 1.  The drivers' register code stays.
- **Issue and waits:** the command sequencer drives the kernels (the R5 recorder's API),
  the host's wait for each program timed from the generated code's predictions
  (BCU1525_SEQ_PLAN §5); `INFERENCE_SEQ=0` makes the host issue, and then the lanes poll `IsDone` (each read a
  PCIe round trip).  The per-kernel interrupts aren't used.
- **Build:** no XRT; the R5 path stays out; `-ffp-contract=off` stays, since x86 has FMA.
  The NEON paths already have scalar fallbacks.  The demos' generators (chat, BERT, ASR, TTS,
  VLA, V-JEPA 2 and the CNN demos) add their hosts and libraries for every `LINUX*` target
  (`MATCHES "^LINUX"`), so the card builds them as the KV260 does.

### 3.3 Board tools

- A remote config for the x86 host.
- Generated projects build on the development PC (also Ubuntu 24.04, x86-64) or on the
  host.
- The JTAG loader plus PCIe rescan replaces `upload_bitstream.py`'s fpga_manager steps.
- The bitstream ID keeps its definition (the first 12 hex digits of the SHA-256 of the
  flat `.bin`), so `perf_models/<platform>/<id>` and the baselines work unchanged.
- The XDMA driver's source is kept in `board/bcu1525/cormorant_xdma/` (2027-01-02): the module
  renamed `cormorant_xdma`, since `xdma` is also the kernel's own, different driver.  The
  page-merging patch of the throughput table (§2, the 6.14 host) is not in it: the host has
  run the unpatched driver since its move to Ubuntu 24.04's kernel 6.8.

## 4. Phases

| Phase | Content | Done when |
|---|---|---|
| **0 Groundwork** | This plan; `platforms/bcu1525.json`, `platforms/bcu1525_i8.json`; `virtexuplus` in the ten `package_ip.tcl` | All ten IPs package for the VU9P (`cmake -DAXI_PLATFORM=bcu1525[_i8]`, `make synthesize_bcu1525[_i8]`) |
| **1 Hardware** | `hw/bcu1525/`: block design, pins, build, loader; both bitstreams | Timing closed at 250 / 285.714 MHz; on the card: ID and calibration read, every kernel's control block answers, one kernel call by hand bit-exact |
| **2 Runtime** (done 2026-12-31, §6) | The `LINUX_PCIE` backend: buffers, registers, waits, CMake | Host suites unchanged; the backend's allocator and sync logic tested on the development PC against a fake device |
| **3 Gates** | Remote config, loader integration, board lock | int16: `run_remote_tests.py` (148 cases) bit-exact; 8-bit: the `kv260_i8` kernel gates bit-exact |
| **4 Models** | CNN demos, BERT, the chat libraries; perf models `perf_models/bcu1525*/` | Bit-exact against the host emulation; latencies next to the KV260's |
| **5 The card's size** | All four channels, channel-aware placement, more lanes or kernel instances, a higher clock, the shared card allocator; the command sequencer ([BCU1525_SEQ_PLAN](BCU1525_SEQ_PLAN.md)) | Per item |

## 5. Risks

1. **The host's storage:** 1.6 GB of persistent space on the live stick.  Model weights
   do not fit (Qwen3-0.6B's 8-bit set alone is 953 MB).  An SSD, or storage shared from
   the development PC, is needed by phase 4.
2. **A stalled register bus froze the host.**  Reading an uncalibrated controller's
   registers stalls the whole BAR0 bus; reloading the card in that state froze the host
   (2026-12-29, hard reset).  The runtime and the tests touch only calibrated channels; the
   loader must reset the PCIe link before a reload.
3. **Host-op traffic:** every host op on a tensor a kernel produced costs a DMA copy each
   way (about 0.1–0.2 ms plus 10 GB/s).  The small per-row syncs (KV-cache rows,
   descriptor chains) need batching.
4. **The XDMA driver** is out of tree and needs rebuilding for each host kernel.
5. **No power telemetry:** with the MSP432 silent there are no power readings; the
   SYSMON gives the die temperatures and the FPGA's supply voltages.  Four DIMMs add heat;
   the card relies on the fan duct.
6. **VCCINT below its nominal:** the SYSMON reads 0.786–0.789 V at the die, idle at 39 °C,
   against the regulators' 0.85 V (VCCBRAM reads 0.853 V on the same sensor, so the reading
   is real; the card's controller presumably sets it, as mining firmware does).  Timing is
   signed off at 0.85 V.  The -2L part's low-voltage mode, 0.72 V, bounds it from below:
   the routed designs are re-timed there.  If they fail, the fixes are VCCINT back at
   0.85 V through the PMBus header J1 (an adapter; the host's SMBus doesn't reach U41) or
   lower kernel clocks.  Result (§6): both fail at 0.72 V, the AMD PCIe and DDR4 IP as
   much as the kernels, so only VCCINT back at 0.85 V puts the card in spec.

## 6. Log

- 2026-12-29: phase 0 started (branch `bcu1525`).  Before it, in scratch designs: PCIe
  bring-up, DDR4 bring-up of C1 (64 GB, DDR4-2133), the DMA throughput work (§1), and the
  four-channel design.  C0 and C3 fail write leveling; the swap test is open (done
  2026-12-30, below).
- 2026-12-30: phase 0 done.
  - **Packaging:** `make synthesize_bcu1525` packages the five int16 IPs and
    `make synthesize_bcu1525_i8` the four 8-bit ones (no MatmulKernel8), all for
    `xcvu9p-fsgd2104-2L-e`.
  - **Scheduler:** a test model's generated project has the same kernel calls on `bcu1525`
    as on `kv260`.  Only the predicted call times differ: the card has no performance model
    yet, so the analytic cost model is used.  `test_platform_bcu1525.py` checks that both
    card platforms resolve like their KV260 counterparts.
  - **Out-of-context timing and size on the VU9P** (`make synth_<k>_rtl`, the KV260 checks'
    3.333 ns, i.e. 300 MHz; place and route of the kernel alone):

    | Kernel | WNS | Fmax | LUTs | FFs | BRAM36 | URAM | DSP |
    |---|---|---|---|---|---|---|---|
    | ConvKernel | +0.109 ns | 310 MHz | 13 570 | 36 154 | 60 | 48 | 518 |
    | MatmulKernel | +0.447 ns | 347 MHz | 13 919 | 12 114 | 38 | 0 | 138 |
    | VectorOPKernel | +0.394 ns | 340 MHz | 9 548 | 10 714 | 30 | 0 | 35 |
    | PoolingKernel | +0.356 ns | 336 MHz | 10 642 | 10 355 | 3 | 0 | 29 |
    | RowOpsKernel | +0.185 ns | 318 MHz | 27 012 | 21 564 | 6 | 9 | 125 |
    | ConvKernel8 | +0.093 ns | 309 MHz | 29 615 | 49 472 | 71.5 | 50 | 582 |
    | VectorOPKernel8 | +0.230 ns | 322 MHz | 13 638 | 15 080 | 34 | 0 | 43 |
    | PoolingKernel8 | +0.366 ns | 337 MHz | 10 769 | 10 788 | 4 | 0 | 11 |
    | RowOpsKernel8 | +0.328 ns | 333 MHz | 25 401 | 22 033 | 10 | 9 | 125 |

  - **Margin:** the same checks on the KV260 give MatmulKernel +0.006 ns, ConvKernel
    +0.026 ns and PoolingKernel +0.184 ns.  The VU9P's -2L grade at 0.85 V is faster than
    the xck26's -2LV at 0.72 V.
  - **Size:**
    - The int16 set takes 74.7 k LUTs, 845 DSP, 137 BRAM36 and 57 URAM.  That is 6.3 % of
      the VU9P's LUTs and 12.4 % of its DSPs, or 19 % of one die's LUTs (SLR1, beside the
      XDMA and two memory controllers).
    - The 8-bit set takes 79.4 k LUTs, 761 DSP, 119.5 BRAM36 and 59 URAM.
- 2026-12-30: phase 1 started.
  - `hw/bcu1525/scripts/bd.tcl` builds the design for a kernel set and a channel list;
    `build.tcl` runs it in a fresh project; `bcu_card.py` loads a bitstream on the host and
    checks the card.
  - Both block designs validate with C1 and C2: 13 kernel masters (int16) or 10 (8-bit)
    plus the XDMA reach both channels through one SmartConnect.  The kernel MMCM runs at
    exactly 250 MHz (×4.75 ÷ 4.75) or 285.714 MHz (×4 ÷ 3.5) from the XDMA's 250 MHz.
  - SYSMON and a UART are in BAR0, at the user's request, for the card only.  The die
    temperatures of all three SLRs are enabled.
  - The design ID reads `0xBC151616` (int16, C1 + C2) or `0xBC151608` (8-bit).
- 2026-12-30: the int16 bitstream `dbe8e2986cb0` (`make build_hw_bcu1525`, 2 h 10 min).
  - Timing met at 0.85 V: setup +0.021 ns, hold +0.010 ns (+0.283 ns after placement).
  - Size: 209.5k LUTs (17.7 %), 249.8k registers (10.6 %), 282 block RAMs (13.1 %),
    57 UltraRAMs, 851 DSPs (12.4 %); 173k of the LUTs in SLR1 (43.9 % of it).  Vivado
    estimates 21.7 W.
  - On the card (`bcu_card.py load`, 22 s over JTAG): the link comes back at Gen3 x16,
    C1 and C2 calibrate with ECC on, all five kernels answer idle, `selftest` is bit-exact
    on both channels (4096 Q8.8 pairs each).  SYSMON: die 39 °C, VCCINT 0.789 V
    (risk 6), VCCAUX 1.826 V, VCCBRAM 0.853 V.
  - The UART: a string from the FPGA arrives on `ttyUSB2` and one sent there arrives in
    the FPGA, at 115200 baud; BB20 is the FPGA's TX, BF18 its RX.  BAR0 accesses must be
    single 32-bit loads and stores: Python's `struct` copies on an mmap reached the card as
    four 1-byte writes, which the UART's TX FIFO took as four characters (`bcu_card.py`
    uses `ctypes`).
- 2026-12-30: the 8-bit bitstream `690230dec9c1` (one synthesis job at a time: two at once
  ran this PC out of memory with its swap full).
  - Timing met at 0.85 V: setup +0.020 ns, hold +0.010 ns at 285.714 MHz; no critical
    warnings (SYSMON's unused VP / VN input is off).
  - Size: 208.8k LUTs (17.7 %), 264.5 block RAMs, 59 UltraRAMs, 767 DSPs; Vivado
    estimates 22.3 W.
  - On the card: ID `0xBC151608`, C1 and C2 calibrate with ECC on, the four 8-bit kernels
    answer idle, `selftest` bit-exact on both channels, the UART works both ways.
- 2026-12-30: both routed designs re-timed at VCCINT 0.72 V (risk 6).
  - Both fail: setup −1.763 ns (int16) / −1.833 ns (8-bit).  The worst paths are inside
    the SYSMON (its register port at 250 MHz, the primitive's limit); a slower SYSMON
    clock removes them.
  - Without the SYSMON: kernels −0.616 / −0.846 ns (ConvKernel's sweep geometry; ConvKernel8's
    DSP inputs), the C1 controller −0.749 / −0.728 and C2's −0.511 / −0.710 (their
    transaction FIFOs), the XDMA's DMA engine and BAR0 crossbar −0.550 / −0.702, the PCIe
    pipe clock −0.597 / −0.505.  AMD's IP fails as much as ours, so the card's 0.79 V (below the 0.85 V mode's 0.825 V minimum) is out of spec
    for the design at any of its clocks; it works because the model assumes the slowest
    silicon at 100 °C.
- 2026-12-30: the swap test.  The good Samsung moved from J12 to J14 and a failing one from
  J14 to J12.  The scratch four-channel design calibrates C0 and C2, not C1 and C3: the
  failure follows the module.  C0 (J14, SLR0) then passes the 64 GB address test with
  ECC on and no corrected errors, at 11.3 GB/s host to card and 10.4 card to host.
  Also rules out the low VCCINT as the cause: C0's controller sits on SLR0 at the same
  voltage.
- 2026-12-30: the two failing modules replaced by Samsung M393A4K40CB2-CTD (32 GB 2Rx4,
  8 Gb, DDR4-2666) in J12 (C1) and J2 (C3).  Under the scratch design's 64 GB settings:
  - C3 calibrates: ECC clean, 11.3 / 10.4 GB/s.  Its 16–32 GB wraps onto 0–16 GB, as
    expected from the 64 GB module's extra row bit; the right settings are Vivado's
    MTA36ASF4G72PZ-2G3 (Micron, the same geometry).
  - C1 fails write latency calibration (stage 13, after write leveling passes): "data too
    early" on rank 0, byte 0, read over JTAG.  Swapping the two 32 GB modules moved
    nothing: the other one fails in J12 at the same stage, byte and pattern, and the first
    calibrates in J2.  J12 (C1) fails with these modules under these settings, while it
    calibrated the 64 GB module for days.
- 2026-12-30, calibration design with the 32 GB settings (scratch, memory-only: XDMA and four
  controllers, no kernels; `6447fd8b393a`, WNS +0.009 / WHS +0.010).  C1 / C3 as Micron's
  MTA36ASF4G72PZ-2G3 at DDR4-2133 (CWL 14 instead of the 64 GB part's 11; 17 row bits).
  - C0, C2 and C3 calibrate.  Each passes the address test over its whole module (64 / 64 /
    32 GB), with ECC counters at 0 and no channel's writes landing in another.  C3 no longer
    wraps at 16 GB.  Each runs 11.3–11.9 GB/s host to card and 10.4 card to host.
  - C1 still fails: stage 13, write latency calibration, "data too early" on rank 0, byte 0,
    the same pattern as under the 64 GB settings.  So the correct module settings don't fix
    J12 with these modules.
- 2026-12-30, J14 ↔ J12 swap: the 64 GB Samsung in J12 (C1), a 32 GB module in J14 (C0).
  Checked with the four-channel scratch design, all RDIMM slots at the 64 GB settings.
  - C1, C2 and C3 calibrate.  C1's 64 GB module passes the address test over its whole
    64 GB at 11.43 / 10.45 GB/s, with ECC counters at 0.
  - C0 now fails the same way as C1 did: stage 13, write latency calibration, "data too
    early", this time on rank 1, byte 4.
  - So the 32 GB modules calibrate in J2 only; J14 and J12 take the 64 GB module.
- 2026-12-30, three channels: the bitstreams drive C1, C2 and C3 (160 GB).  `build.tcl` and
  `BCU1525_CHANNELS` now default to `1,2,3`, and `bd.tcl`'s module list matches the slots.
  A17 has moved to `ddr4_c<c>_a17.xdc`, which `build.tcl` adds only where the channel's
  address port is 18 bits wide (C1's 64 GB module), so C3's 32 GB module leaves the pin
  unconstrained.  Design IDs: `0xBC151E16` (int16) and `0xBC151E08` (8-bit).
- 2026-12-30, what AMD's IP allows at VCCINT 0.72 V.  Vivado treats 0.72 V as the part
  variant `xcvu9p-fsgd2104-2LV-e`, the same silicon with 0.72 V timing; VCCBRAM stays at
  0.85 V.  On that part:
  - XDMA allows at most Gen3 x8 or Gen2 x16 (256-bit); Gen3 x16 is refused.
  - The DDR4 IP takes dual-rank RDIMMs only up to DDR4-1866 (1071 ps, input 3332 ps) and
    the LRDIMM up to 2133 (938 ps).
  - So a design in spec at the card's measured 0.79 V would have about half today's
    PCIe bandwidth.
  - A memory-only calibration design built for that part is under way (scratch
    `build_cal72.tcl`, ID `0xBC152508`): all four channels, the RDIMMs at 1866, the
    LRDIMM at 2133, Gen2 x16.
- 2026-12-30, the 0.72 V calibration design (`3457845fa897`, part `-2LV`) closes timing at
  VCCINT 0.72 V with WNS +0.020 and WHS +0.010.  On the card all four channels calibrate,
  J14 (C0) with its 32 GB module at DDR4-1866 included.
  - Each passes the address test over its whole module (32 / 64 / 64 / 32 GB), with ECC
    counters at 0 and no channel's writes landing in another.
  - Gen2 x16 caps each channel at 6.9 GB/s each way.  Writing one module while reading
    another runs 6.0–6.3 + 6.2 GB/s, and the same module 5.6 + 5.9 GB/s.
  - What fixed J14 can't be told apart from this build alone: the slower memory clock, or
    the design being timed for 0.72 V.
- 2026-12-30, the card's designs move to 0.72 V.
  - The platforms' part is now `xcvu9p-fsgd2104-2LV-e`, and CMake passes it to
    `build.tcl -part`.  `bd.tcl` then picks Gen2 x16 (256-bit), the RDIMMs at 1866 and the
    LRDIMM at 2133.
  - Kernel clocks are 200 MHz (int16) and 214.286 MHz (8-bit), about 0.3–0.4 ns above what
    the 0.72 V re-timing showed the kernels need.
  - SYSMON moves to the MMCM's second output, 100 MHz, with its own reset.
  - `build.tcl` defaults to all four channels at 0.72 V and to C1–C3 on the 0.85 V part.
  - Both block designs validate: `0xBC151F16` and `0xBC151F08`.
- 2026-12-31, the int16 bitstream at 0.72 V: `d07e38c821d6`, ID `0xBC151F16`.
  - **Timing:** met at VCCINT 0.72 V: setup +0.024 ns, hold +0.005 ns at 200 MHz. Routing
    ended at −0.006 ns and post-route optimization closed it.
  - **Worst paths:** the kernel clock's is a ConvKernel engine wire, 4.9 ns of routing with no
    logic. The XDMA clock's worst is +0.027 ns.
  - **On the card:**
    - the link trains at Gen2 x16;
    - all four channels calibrate, with ECC on and 0 corrected errors;
    - the five kernels are idle;
    - SYSMON reads VCCINT 0.789 V;
    - `selftest` is bit-exact in C0–C3.
  - **Throughput** (huge-page buffers, two threads): 6.81–6.84 GB/s host → card and
    6.77–6.78 GB/s card → host per channel.
  - **`bcu_card.py status`** now reads SYSMON only when the kernel MMCM has locked, since its
    clock comes from that MMCM.
- 2026-12-31, the int16 0.72 V bitstream `d07e38c821d6` against the kernels' RTL fixtures on
  the card.
  - **The run:** a scratch runner on the host (not in the repo) drove each kernel through BAR0
    and the DMA channels, with the Verilator testbenches' placements and checks. Those cover
    16-byte sub-page offsets, outputs filled with a pattern beforehand, stray-write checks over
    each case's region, and the ISR done bit.
  - **Result:** all 416 cases bit-exact, cycling over C0–C3 and again in reverse channel
    order. VectorOP 212, Matmul 50, Conv 66, Pool 45, RowOps 45 (43 single jobs after the
    table load, plus the 2 descriptor chains).
  - **ECC:** after the first passes all four controllers read 255 corrected errors (the
    counter's ceiling), with every result still bit-exact. Cleared and rerun over the same
    addresses: 0 on every channel. (The status register was first read the wrong way round: bit
    1 is the corrected-error flag, bit 0 the uncorrectable one.)
    - **Cause, measured on 2026-12-31 with the 8-bit bitstream `1cab999bd4d0`:** the
      controllers refresh every 7.8 µs while the design runs. A 64 MiB pattern per channel
      read back unchanged after 120 s, with no ECC events. Nothing refreshes the DIMMs during a
      reload (31 s with the JTAG load), since the designs don't use the controllers'
      self-refresh save / restore. A pattern verified before a reload read back with an
      uncorrectable error after it.
    - **What counts them:** read-modify-writes. When a write covers only part of a 64-byte
      line, the controller first reads the old line, and that read's ECC check counts the
      stale data's errors. After a reload, with an ECC check after every case, 24 of the 448
      8-bit fixture cases logged errors (3 of them an uncorrectable one). Every one was a
      read-modify-write, and all 448 stayed bit-exact.
    - **Where the partial writes come from:** the fixtures' 16-byte placements, and DMA writes
      from host buffers that aren't page-aligned. From an ordinary Python buffer, the writes
      met read-modify-writes, the first failing line always at offset 0x1C0 of a 512-byte
      block. From a page-aligned buffer, 64 MiB per channel went in with none.
    - **An uncorrectable error on a read returns an AXI SLVERR**, and the DMA read of that line
      times out.
    - **For phase 2:** after a load, the runtime should write (zero) its card buffers once,
      from page-aligned host buffers. Otherwise reads of stale lines fail, and the ECC counters
      fill with stale-data errors that hide real ones.
- 2026-12-31, 8-bit BERT-SQuAD on the card, before phase 2: the KV260's 8-bit project with
  a scratch PCIe backend (not in the repo), the host issuing, on the 8-bit sequencer
  bitstream `5cc74fb89de1`.  Bit-exact: the 50 examples' logits equal the KV260's
  (SHA-256 `5e5c054d8072a86c…`, EM / F1 88.0 / 90.27).  231.8 ms an inference against the
  KV260's 144.6 ms; the kernel clock is 214 MHz here against 286 there.
- 2026-12-31, phase 2 done: the `LINUX_PCIE` target (§3.2) and the sequencer backend
  ([BCU1525_SEQ_PLAN](BCU1525_SEQ_PLAN.md) §8.4).
  - **Host:** `test/test_runtime_seq.py` runs both runtime files against a fake card
    (device files as regular files, a thread playing the sequencer) and builds a generated
    project for `LINUX_PCIE`; the scheduler suite passes.
  - **Card:** the 8-bit BERT-SQuAD project, regenerated with this code and built for
    `LINUX_PCIE`, is bit-exact with the sequencer on and off (the logits above).  The
    sequencer leaves the latency as it was (231.6 ms) and cuts the host's CPU from a
    busy core to 2 % of one.
- 2027-01-02, the stale-line ECC errors fixed (the wide 8-bit bitstream `5ae12b9564de`,
  [CONV8_WIDE_PLAN](CONV8_WIDE_PLAN.md) E4).
  - **Seen:** right after a load, `selftest` left 2 / 2 / 1 / 1 corrected errors on C0–C3
    and the status flags set (both bits, sticky); the first BERT run with the sequencer
    added 2 on C0.  Every result stayed bit-exact.
  - **Causes:** both wrote lines a load had left stale (above, 2026-12-31).
    - `bcu_card.py selftest` wrote from ordinary Python buffers, so its DMA writes covered
      parts of lines, and its 34-word program ended inside one.
    - `inference_seq.c` never wrote its program ring whole.  Each program's last line was
      a read-modify-write of a stale line.
  - **Fixes:**
    - `selftest` writes through `put()`: a page-aligned buffer, zero-padded to whole pages.
    - `inference_seq.c` writes the ring whole, as zeros, when it sets it up, and sends
      each program in whole 64-byte lines.
  - **Checked after a fresh load of the same bitstream:** `selftest` was bit-exact on C0–C3,
    directly and through the sequencer.  `test_inference` passed with the sequencer on and
    off, and the 50 SQuAD examples gave the same logits (`5e5c054d8072a86c…`).  The ECC
    counters and status stayed 0 on every channel after each step.  Latency was unchanged:
    170.8 ms with the sequencer, 171.8 ms with the host issuing.
