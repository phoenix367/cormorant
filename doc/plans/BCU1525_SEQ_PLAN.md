# BCU-1525 command sequencer

**Status:** S0 done, 2026-12-31: the RTL (`hw/bcu1525/rtl/bcu_seq*.sv`) and
its Verilator testbench (`TestBcuSeqRtl`, §8.1); not yet in the block design
(S1).  Hardware for the BCU-1525 card only ([BCU1525_PLAN](BCU1525_PLAN.md)).

A module in the card's block design that executes an inference's kernel calls
by itself.  The host writes a program into card memory once and starts it.
The program lists the calls' register values, Starts and waits, in order.
The host then sleeps until one interrupt at the end, or one per host op.  No
event per kernel call crosses PCIe.

## 1. Why

- **On the KV260** the CPU issuing the calls sits next to the kernels.  The
  R5 replays a recorded command stream at 1.0 µs a call plus 10.6 µs a batch
  ([RPU_PLAN](RPU_PLAN.md) §10.1).
- **On the card** the host is across PCIe:
  - each register write is a PCIe transaction;
  - each completion the host waits for is an MSI through the XDMA driver,
    then a user process waking up;
  - a SmolLM2-135M decode step is 543 kernel calls (the int16 library,
    RPU_PLAN §9), so even
    10 µs of host overhead per call would cost 5 ms a token, against
    24.8 ms a token for the whole 8-bit decode on the KV260.
- **The sequencer** takes the issue and the waits off PCIe.  It writes the
  registers over an on-chip control bus and watches the kernels' interrupt
  lines directly.
- **No new format:** it executes the R5's command stream.  The generated
  libraries already record it (`runtime/inference_rpu.c`, protocol v5): the
  register block of every call, only the registers that changed, the Start
  and the lane waits.  The flush points where the R5 hands back to the host
  (host ops, the output sync) become the program's yields.
- **Resources** aren't the limit: the module is a few thousand LUTs out of
  the VU9P's 1.18 M.  What it buys is the ability to use more of the device.
  More kernel instances (BCU1525_PLAN phase 5) only pay off if issuing calls
  to them costs nothing on the host.

## 2. The program

A program is an array of 32-bit words in card memory, 16-byte aligned.  A
command is a header word, `op[7:0] | lane[15:8] | n[31:16]` (`RPU_CMD_WORD`),
followed by its operands.  A lane is the kernel's BAR0 slot − 1, the R5's
numbering (`RPU_LANE_*`): VectorOP 0, Matmul 1, Conv 2, Pool 3, RowOps 4.
The 8-bit set uses lanes 0, 2, 3 and 4, and lanes up to 15 are reserved for
more kernel instances.

| op | Name | Operands | Action |
|---|---|---|---|
| 1 | `REGS` | n words | Write the lane's argument registers from offset 0x10: n ≤ 124 words (`RPU_REG_WORDS_MAX`) |
| 4 | `REGSO` | first, n words | Write n registers from 0x10 + 4·first: the ones that changed since the lane's last call |
| 2 | `START` | — | Start the lane's kernel; if the lane still has a job in flight, wait for it first (never two jobs a lane) |
| 3 | `WAIT` | — | Stop issuing until the lane's job is done; a no-op when none is in flight |
| 5 | `YIELD` | n = id | Interrupt the host (reason YIELD, id) and stop issuing until RESUME; jobs in flight keep running and their completions are kept |
| 6 | `END` | — | Wait for every lane in flight, then interrupt the host (DONE) and go idle |
| 7 | `WAITALL` | n = lane mask | WAIT on each lane of the mask |
| 8 | `MARK` | n = id | A trace record with the id (no other effect) |
| 9 | `CALC` | n entries of 4 words | ISA 2: write n of the lane's registers, each computed from a variable register (below) |
| 0 | `NOP` | — | Padding |

Opcodes 1–4 are protocol v5's, unchanged, so a recorded R5 batch is already a
valid program body.

**Order:** commands issue strictly in order, and only `START`, `WAIT`,
`WAITALL`, `YIELD` and `END` stall (and `REGS` / `REGSO` on a lane with a job
in flight, below).  Two lanes overlap the way the generated code overlaps
them: start A, start B, wait A, …  A lane number above 15, or of a kernel the
bitstream doesn't have (lane 1 in the 8-bit set), stops the program with
error 2; so does a `WAITALL` mask naming one.

**Register writes:**
- In v1 the sequencer never writes a lane's registers while that lane has a
  job in flight: a `REGS` / `REGSO` on such a lane waits for it first.  The
  recorded streams already order the wait before the next call's registers,
  so this costs nothing and keeps RowOpsKernel safe.  Its documentation
  doesn't say when it latches its arguments.
- ConvKernel (`cv_core` takes `q_*` only while idle), MatmulKernel ("latched
  at ap_start"), VectorOP and Pool (their job FSMs latch at start) would
  allow early writes (§8, S4).

**Dynamic values** (the decode position, Moonshine's valid length): in ISA 1
the host records the run's stream as it does for the R5 and sends it whole.
ISA 2 (2027-01-02, [CONV8_WIDE_PLAN](CONV8_WIDE_PLAN.md) §9) computes them on
the card, so a decode step's programs are the same at every position and stay
in card memory.  A `CALC` entry is four words:

| word | bits | field |
|---|---|---|
| 0 | `[6:0]` r, `[7]` w64, `[9:8]` var, `[13:10]` q, `[31:16]` A (signed) | register word r (offset 0x10 + 4r); w64: r + 1 takes the high word |
| 1 | `[15:0]` M, `[31:16]` C | the scale; the clamp (0: none) |
| 2, 3 | B | the base, 64 bits (low word first) |

The value is `min(roundup(VAR<var> + A, 2^q), C) · M + B` (the sum 32 bits,
its low 26 bits into the product, the result 64 bits).  r + w64 ≥ 124 is
error 3.  A `CALC` follows the call's `REGS` / `REGSO` and comes before its
`START`; like them, it waits for the lane's job in flight.

## 3. The module: `hw/bcu1525/rtl/bcu_seq.sv`

```
                 BAR0 (ic_lite)                                      card memory (ic_mem)
                    │ s_ctrl 0xC0000                                         ▲  m_mem (AXI4 128-bit)
                    ▼                                                        │  program reads, trace writes
   ┌──────────────────────────────────────────────────────────────────────────┴──────┐
   │ control / status / counters ── issue FSM ◄── decoder ◄── fetch FIFO (8 KiB)    │
   │                                  │   ▲                                           │
   │                    REGS / START  │   │ done (level)       trace writer ────────► │
   │                                  ▼   │                                           │
   │   lane l:  register engine ──► arbiter ──► m_kern[l] ──► kernel l's s_axi_ctrl   │
   │            done detector  ◄──────────────────────────── kernel l's interrupt     │
   │            s_host[l] (the host's path from ic_lite) ──► arbiter                  │
   └───────────────────────────────────────────────────────────────────────────────────┘
        irq_host ──► bcu_status ──► XDMA usr_irq_req[5]
        kirq_host[l]: kernel interrupts forwarded to the host only while the sequencer does not own the lane
```

### 3.1 Interfaces

The module runs on the kernel clock (200 / 214.286 MHz at 0.72 V).  The
kernels' control slaves and interrupt lines are already in that domain.  Its
reset is the kernels' reset (`kernel_rst`).

| Port | Type | To |
|---|---|---|
| `s_ctrl` | AXI4-Lite slave, 64 KiB, 32-bit accesses (no write strobes) | `ic_lite`, BAR0 0xC0000 |
| `s_host[l]` | AXI4-Lite slave | `ic_lite`'s master port for kernel l (the host's direct path) |
| `m_kern[l]` | AXI4-Lite master, 12-bit addresses | kernel l's `s_axi_ctrl` |
| `m_mem` | AXI4 master, 128-bit, read + write: reads of ≤ 16 beats that never cross 256 bytes, writes of 4 beats (one 64-byte trace line) | one more slave port on `ic_mem` (kernel-clock side), reaching every channel |
| `irq_in[l]` | level | kernel l's `interrupt` |
| `kirq_host[l]` | level | `bcu_status`'s kernel interrupt inputs (usr_irq bits 0–4) |
| `irq_host` | level | `bcu_status`, usr_irq bit 5 (`n_irq` 5 → 6) |

### 3.2 Units

- **Fetch** (`bcu_seq_fetch.sv`):
  - program words come from card memory into an 8 KiB FIFO (512 × 128 bits,
    two BRAM36), in bursts that run to the next 256-byte boundary (≤ 16
    beats); a burst is issued whenever the FIFO has room for it and for every
    beat still in flight;
  - the decoder takes one word a cycle (0.86 GB/s at 214 MHz), so a full
    FIFO covers about 9.6 µs, far more than a DDR4 read;
  - at START (and at an error) the beats still in flight are discarded;
  - a read error (`RRESP` ≠ OKAY) on a word it keeps stops the program
    (error 5).
- **Issue FSM** (`bcu_seq.sv`): decodes the commands, keeps the lanes' in-flight
  bits and stalls as §2 says.
- **Takeover, on a lane's first `REGS` / `REGSO` / `START` in a program:**
  1. the lane is owned: its arbiter finishes the host write in progress and
     switches to the sequencer;
  2. CTRL is read: a kernel the host left running (ap_idle low) stops the
     program (error 10) before anything is written;
  3. IER = 1; ISR is read and toggled clear if the host left bits set; GIE = 1.
- **Lane done detector:** uses levels, never counted edges, as the R5
  firmware does since RPU_PLAN §10.2, where two designs that counted
  completions hung under load.
  - A job is done when `irq_in[l]` is high.  The sequencer then writes ISR = 1
    (bit 0 toggles clear) and waits until the line reads low before the lane
    counts as idle again.
  - A `START` that finds the line already high (a completion nobody issued)
    stops the program (error 11).
  - The offsets 0x00 CTRL, 0x04 GIE, 0x08 IER and 0x0C ISR are the same in all
    ten kernels, the five int16 and the five 8-bit ones (`*_ctrl_s_axi.sv`).
- **Release, at `END`:** after every lane is idle, GIE = 0 on each owned lane
  and the lanes go back to the host (IER stays 1, ISR is clear).  RESET
  releases the same way after an error or an ABORT, and also clears IER and
  ISR.
- **Register engine:**
  - one AXI-Lite access at a time: AW and W together, the next after B;
  - the kernels' control slaves take a write every 3 cycles (WR_IDLE →
    WR_DATA → WR_RESP: `awready` only in WR_IDLE), so more outstanding writes
    would buy nothing.  The testbench measures 3.00 cycles a register word
    and 18 more per call (§8.1): a 20-word `REGSO` + `START` + `WAIT` takes
    78 cycles, 0.36 µs at 214 MHz, plus the job;
  - an error response, to a write or a read, stops the program (error 4; the
    lane, register offset and response in `ERR_INFO`).
- **Arbiter, one per lane** (`bcu_seq_arb.sv`): an AXI-Lite 2 : 1 in front of
  the kernel's control slave, replacing the direct `ic_lite → s_axi_ctrl`
  connection.  The channels pass straight through (no register stage); only
  the grants are registered and change between transactions.
  - Host transactions pass through while the lane isn't owned.
  - While it is owned the sequencer has priority for reads, and the host may
    still read every register, for debugging.
  - A host write to an owned lane gets SLVERR, never reaches the kernel, and
    counts in `HOST_WR_REJ`.  That guards a running program against a library
    left in direct mode.
- **Interrupt routing:** `kirq_host[l]` = `irq_in[l]` & ~owned[l], so an owned
  lane's interrupts go to the sequencer only.
- **Trace (optional, `bcu_seq_trace.sv`):**
  - one 64-bit record per event, `event[63:60] | arg[59:48] | cycle[47:0]`
    (kernel clock, 48 bits: 15 days at 214 MHz):

    | event | arg |
    |---|---|
    | 8 BEGIN | 0 (the program started) |
    | 1 START, 2 DONE | the lane |
    | 3 YIELD, 4 RESUME, 5 MARK | the id's low 12 bits |
    | 6 END | 0 |
    | 7 ERROR | the error code |
    | 0 | padding (an all-zero record) |

  - START carries the cycle its Start write is issued, DONE the cycle the line
    was seen high: their difference is the job's length within 12 cycles (the
    testbench's check);
  - records gather in two 8-record (64-byte) line buffers; each full line is
    one 4-beat burst to `TRACE_ADDR` + 64 · (line mod lines);
  - at `YIELD`, `END` and an error the open line is flushed, its rest written
    as padding, so `TRACE_HEAD` is always a multiple of 8, and the host's
    interrupt comes after the line's write response;
  - the ring wraps over its oldest records; when both line buffers wait on
    memory, new events are dropped and counted in `TRACE_LOST`, so the trace
    never stalls a program;
  - a write error stops the program (error 9).
- **Watchdog:** `WAIT_TIMEOUT` cycles (0 = off) from a lane's START, checked
  while the sequencer waits on that lane.  Expiring stops issuing (error 6,
  the lane in `ERR_INFO`).  A kernel can't be aborted (`ap_ctrl_hs`), so a
  hung job stays hung and the host reloads the bitstream, as today.

### 3.3 Registers (BAR0 0xC0000 + offset)

| Offset | Name | Access | Content |
|---|---|---|---|
| 0x000 | `ID` | R | `0x53455131` ("SEQ1") |
| 0x004 | `VERSION` | R | `LANES[31:16]` (lanes built) \| `NL[15:8]` (lanes wired) \| ISA version `[7:0]`: 1, 2 with `CALC` and the variables (2027-01-02) |
| 0x008 | `CTRL` | W | b0 START (from IDLE or DONE), b1 RESUME (from YIELD), b2 ABORT (while running or at a YIELD: stop issuing, wait for the lanes in flight, error 8), b3 RESET (from IDLE, DONE or ERROR: release the lanes, IDLE; counters kept) |
| 0x00C | `STATE` | R | `[2:0]` 0 IDLE, 1 RUN, 2 YIELD, 3 DONE, 4 ERROR (RUN also while a RESET releases the lanes); `[23:8]` the lanes in flight |
| 0x010 | `IRQ_STATUS` | R / W1C | b0 DONE, b1 YIELD, b2 ERROR |
| 0x014 | `IRQ_ENABLE` | RW | the same bits; `irq_host` = status & enable |
| 0x018 / 0x01C | `PROG_ADDR` | RW | card address of the program (16-byte aligned: bits 3:0 read 0) |
| 0x020 | `PROG_WORDS` | RW | its length; running past it without `END` is error 7 |
| 0x024 | `PC` | R | word index of the command being executed |
| 0x028 | `YIELD_ID` | R | the id of the last `YIELD` |
| 0x02C | `ERR_CODE` | R | 1 bad opcode, 2 bad lane, 3 n out of range (`REGS` > 124 words, `REGSO` or `CALC` past word 123), 4 kernel access error, 5 fetch error, 6 watchdog, 7 past `PROG_WORDS`, 8 aborted, 9 trace write error, 10 kernel busy at takeover, 11 kernel interrupt with no job |
| 0x030 | `ERR_INFO` | R | `[17:16]` the response, `[15:4]` the register offset, `[3:0]` the lane (errors 4, 6, 10, 11; the lane alone for 2) |
| 0x034 | `WAIT_TIMEOUT` | RW | cycles, 0 = off |
| 0x038 | `LANES` | R | `[31:16]` the lanes owned, `[15:0]` the kernels' interrupt lines |
| 0x040 / 0x044 | `TRACE_ADDR` | RW | card address of the trace ring (64-byte aligned; 0 = trace off) |
| 0x048 | `TRACE_WORDS` | RW | ring size in 64-bit records (a power of two, ≥ 8) |
| 0x04C | `TRACE_HEAD` | R | records written since START (mod 2^32) |
| 0x050 | `TRACE_LOST` | R | events dropped because both line buffers were waiting on memory |
| 0x060–0x06C | `VAR0` … `VAR3` | RW | ISA 2: the variables `CALC` reads (reset 0, kept across programs; the host writes them before START) |
| 0x080–0x0B4 | counters | R | 64-bit, low word first, cleared at START: cycles running (`0x080`), waiting on a lane (`0x088`), waiting on fetch (`0x090`), at a YIELD (`0x098`); calls (`0x0A0`); register words written (`0x0A8`); `HOST_WR_REJ` (`0x0B0`) |

### 3.4 Size and timing

Estimated, to be confirmed in S1:
- **Logic:** under 5 k LUTs and 5 k registers.
- **Memory:** two BRAM36 (the fetch FIFO); the trace's line buffers (2 × 64
  bytes) are registers.
- **Placement:** near the PCIe block's SLR (SLR1), where `ic_lite` is.  The
  arbiters pass the channels through without a register stage, so each adds
  a 2 : 1 mux to the kernel's control path; S1 adds register slices on
  `m_kern[l]` if the kernels in other SLRs need them.

Measured in S1 (int16, §8.2): 2,541 LUTs (32 of them memory), 2,924
registers, 2 BRAM tiles, no DSPs.  No register slices were needed: the
design's worst paths are inside a DDR4 controller.

## 4. Block-design changes (`hw/bcu1525/scripts/bd.tcl`)

- **The sequencer at 0xC0000,** after the ECC blocks (0x80000–0xBFFFF), on
  `ic_lite`.  The kernels' `ic_lite` ports go to its `s_host[l]`, and its
  `m_kern[l]` to the kernels.
- **Memory:** `m_mem` is one more slave port on `ic_mem`, on the kernel
  clock (`aclk1`), so it reaches every channel at c << 36.
- **Interrupts:**
  - `xdma_num_usr_irq` 5 → 6; usr_irq bit 5 is the sequencer, reaching the
    host as `/dev/xdma0_events_5`;
  - `bcu_status` takes its kernel interrupts from `kirq_host`.
- **Both kernel sets:** the lanes built follow the set's slots.
- **The design ID's layout version goes 1 → 2,** since the BAR0 map and the
  interrupt count change.  `bcu_card.py status` then reads the sequencer
  block, and `selftest` runs its VectorOP ADDs once directly and once as a
  one-call program.
- **As built (S1):** the cell is `rtl/bcu_seq_bd.v`, a Verilog top for the
  block design's module reference (its top can't be SystemVerilog), with
  16-bit addresses on every lane port; each BAR0 block is placed by its own
  address segment, and each `m_kern[l]` sees its kernel's 64 KiB at 0.  A
  module reference's interface parameters are read-only in the block
  design, so `m_mem` declares its limits in the HDL (32 reads and 4 writes
  in flight, bursts of at most 16 beats) for the SmartConnect to size its
  slot.  Both kernel sets validate: IDs `0xBC152F16` and `0xBC152F08`.

## 5. Software

The software comes after BCU1525_PLAN phase 2: the `LINUX_PCIE` backend,
with card buffers, BAR0 registers and the XDMA event files.

- **One recorder:** the sequencer backend (`runtime/inference_seq.c`)
  implements the R5 backend's API (`inference_rpu_*`, `runtime/inference_rpu.h`),
  so the generated code doesn't change, and records with the R5 backend's
  functions: `enable` (the shadow pages), `room`, `inference_rpu_start` (the
  REGS / REGSO diff, START) and `inference_rpu_wait` are copied word for word
  from `runtime/inference_rpu.c`, and `test/test_runtime_seq.py` fails when
  the two copies differ.  The plan was one shared `inference_cmd.c`; the copy
  keeps the R5 backend, which runs in production on the KV260, byte for byte
  as it is.  The R5 backend submits its batches to the R5's ring, the
  sequencer backend to card memory.
- **Mode 1, streamed (first; S2, §8.4):** each batch, between two flush
  points, ends with END and goes to a card buffer in one DMA; then
  `CTRL.START` and a timed wait: the generated code's predictions
  (`INFERENCE_KERNEL_EXPECT`, through `inference_rpu_expect()`) replayed over
  the batch's STARTs and WAITs, scaled by what batches of the same shape
  measured, give its end.  The host sleeps with the interrupt armed
  (`/dev/xdma0_events_5`, DONE / ERROR) until `INFERENCE_SEQ_EARLY_US` (1000)
  before it, spins on STATE until `INFERENCE_SEQ_SPIN_US` (100) past it, then
  sleeps in `poll()` on the interrupt with a 10 ms re-check of STATE
  (`INFERENCE_SEQ_WAIT=poll`: spin only).  The first design, the spin and
  then the sleep, lost a third of SmolLM2-135M's decode speed to the host's
  wake from its deep idle states (CONV8_WIDE_PLAN §6).  This is the R5
  protocol's shape on the card.  An ERROR
  prints the code, the command and the lane's registers against what the
  host recorded, and the sequencer is reset.
- **Mode 2, resident:**
  - the run's whole stream, with `YIELD` at each flush point and `END` last,
    stays in card memory per entry;
  - each run the library records the stream again on the host (no PCIe:
    shadow writes only) and compares it with the image on the card;
  - only the changed spans are sent: positions and lengths for decode,
    nothing for static entries;
  - then one START, a RESUME after each host op, and the DONE interrupt.
- **As built instead (ISA 2, 2027-01-02, CONV8_WIDE_PLAN §9): programs kept
  in card memory.**  No YIELD, no patching:
  - the generated code names the registers that follow the position
    (`INFERENCE_SEQ_CALC` → `inference_rpu_calc()`: the decode attention's
    key counts, the RoPE and KV-cache row addresses, the softmax mask); the
    recorder sends each as a `CALC` entry with its base, writes zeros for
    those words in `REGS` / `REGSO`, and sends them again at the lane's next
    call (`calc_start`; a call without them is recorded by the R5's
    function, `record_start`, as before);
  - the host writes `VAR0` = the position before START;
  - every program is kept in a 16 MiB range of card memory
    (`INFERENCE_SEQ_CACHE_KB`), indexed by its words: a program recorded
    before starts where it is, without its DMA; a full range starts over;
  - the base comes from the value the call wrote, so a wrong annotation
    costs only the reuse, never a wrong register (the fake card's random
    annotations, `test/test_runtime_seq.py`).
  With the decode softmax on the card, SmolLM2-135M's decode step is two
  programs, the same at every position.
- **Policy:** on the card the sequencer drives every entry.  Host issue over
  PCIe costs more than the sequencer at every size, so there's no per-entry
  choice like the R5's (RPU_PLAN §9.3).  `INFERENCE_SEQ=0` falls back to
  direct issue, for debugging and the gates.
- **One program at a time:** the libraries share the sequencer through a
  lock file in `/dev/shm` (`flock`, so libraries in one process and in
  several processes alike); a flush first brings the sequencer to IDLE.
- **Profiling:** the trace gives each call's start and done cycles with no
  host in the loop, so `perf_calibrate.py` on the card measures the kernels
  alone, and each host op costs YIELD → RESUME.

## 6. What it costs and saves (estimates, measured in S1 / S2)

| | Host issues over PCIe | Sequencer |
|---|---|---|
| A call's registers (~20 words) | 9.4 µs a call with its Start and the done poll (S1, §8.2) | 70 cycles (0.35 µs at 200 MHz) from one job's done to the next Start (S1; S0: 3 cycles a word + 18 a call) |
| A completion the host waits for | MSI → driver → process wake-up: tens of µs (to be measured) | a few cycles after ap_done |
| SmolLM2-135M decode, 543 calls | several ms a token | about 0.2 ms a token of issue at 20 words a call, much of it overlapped with other lanes' jobs |
| Host ops (151 batches a token on the int16 KV260 decode) | one round trip each | still one round trip each: YIELD, DMA of the op's data both ways, RESUME |

## 7. What it does not solve: host ops

Each host op is still a PCIe round trip: the interrupt, DMA of its inputs to
the host, the computation, DMA of its outputs back, RESUME.  On the card that
likely becomes the larger cost per token.  The trace measures it as the time
spent in YIELD.  Two levers follow, neither part of this module:

- **More ops on the kernels:** RPU_PLAN track A continues; the 8-bit
  configuration already moved many.
- **An on-card host-op engine:** for example soft RISC-V cores (MicroBlaze V)
  running the host ops' C helpers on card memory, started by a new `CALL`
  opcode and finished like a lane.  It would need its own study once the
  YIELD time is known: the host ops compute in double precision.

## 8. Phases

| Phase | Content | Done when |
|---|---|---|
| **S0 RTL** (done, §8.1) | `bcu_seq.sv`, Verilator testbench: kernel stubs (the control-slave map, ISR / IER / GIE, random job lengths, the registers checked at each Start), an AXI memory model for fetch and trace, random programs against a C++ reference checker | Every check passes on both lane sets; lint clean; the control slaves' write rate measured |
| **S1 Hardware** (int16 done, §8.2; 8-bit done, §8.3) | `bd.tcl` (§4), both kernel sets at 0.72 V; the fixture runner's 416 int16 cases (and the 8-bit fixtures) as sequencer programs | Timing met; every fixture bit-exact through the sequencer; trace timings next to the direct runs; issue cost per call measured |
| **S2 Streamed** (8-bit BERT done, §8.4; the phase 3 suites wait for BCU1525_PLAN phase 3) | After BCU1525_PLAN phase 2: the sequencer backend with the R5 backend's recorder (§5), mode 1; a fake card on the host instead of recorded streams in the testbench | The phase 3 gates bit-exact with `INFERENCE_SEQ` on and off |
| **S3 Resident** | Mode 2: per-entry images, compare and patch, YIELD / RESUME | Decode bit-exact; patched bytes per token, host CPU per token and latency measured |
| **S4 Options** | Early register writes for kernels that latch at Start (RowOps verified first), lanes for more kernel instances, `CALL` (§7) | Per item, from S1–S3's traces |

### 8.1 S0 results (2026-12-31)

- **Files:** `hw/bcu1525/rtl/bcu_seq.sv` (control block, issue FSM, register
  engine, takeover / release), `bcu_seq_arb.sv`, `bcu_seq_fetch.sv`,
  `bcu_seq_trace.sv`; the testbench `hw/bcu1525/tb/` (`tb_kernel.sv` the
  kernel stub with the control slave of `vo_ctrl_s_axi.sv`, `tb_seq.sv`,
  `tb_main.cpp`); `hw/bcu1525/CMakeLists.txt`: `TestBcuSeqRtl` builds the
  testbench for both lane sets (all five lanes; lane 1 unbuilt, the 8-bit
  set), ctest runs each on 1000 random programs (`BCU_SEQ_RANDOM_PROGRAMS`),
  about 7 s each; `lint_bcu_seq` lints both.
- **What the testbench checks:**
  - random programs (1–400 calls, the lanes and the `REGS` / `REGSO` blocks
    random, `WAIT` / `WAITALL` / `MARK` / `NOP` / `YIELD` sprinkled in), with
    random READY / VALID timing and latencies on the memory, random job
    lengths (5 % of 100–1500 cycles), and the host reading every lane and
    writing to them while programs run;
  - every job's 124 argument words at its Start equal the program's writes
    so far (and the host's, between programs); no write or Start reaches a
    kernel with a job pending;
  - jobs start in program order, after every job a `WAIT` / `WAITALL` before
    them waited on, after the RESUME of every `YIELD` before them; every job
    is done before DONE;
  - the trace record by record, the counters, the host's refused writes and
    `kirq_host` every cycle;
  - directed tests: all eleven error codes, the PC and `ERR_INFO` they leave,
    RESET after each (the stub can answer one access with SLVERR and raise
    ap_done with no job); ABORT during a wait and at a YIELD; takeover of a
    kernel the host left running and of one with ISR bits and GIE set; host
    access to an owned lane; START while running; polling with
    `IRQ_ENABLE` = 0; the trace off and an 8-record ring that wraps.
- **Runs:** 24 seeds × 400 programs on each lane set, all passing (per seed
  on average 21 700 calls, 870 YIELDs, 14 300 host writes served and 28 600
  refused).
- **Bugs fixed:** found in review, a host write accepted in the cycle the
  arbiter handed the lane back, a trace write response counted before its
  burst, and a YIELD interrupt raised before its last Start had landed; found
  by the testbench, a trace write error at `END` raising both DONE and ERROR.
- **Cost of a call:** 3.00 cycles a register word (the control slave's
  limit) and 18 cycles besides (header, Start, the done detection and ISR
  clear on a zero-length job): 30 cycles for a 4-word call, 318 for 100 words.
- **Not done in S0:** programs recorded from real libraries.  The recorder
  runs only with the R5 attached on the KV260; on the card it comes with the
  `LINUX_PCIE` backend (S2), whose streams the testbench takes first.

### 8.2 S1 results (2026-12-31, int16)

- **Bitstream `5cbe36b1d42f`** (design ID `0xBC152F16`, layout 2, kernels
  at 200 MHz, 0.72 V part): WNS +0.010 ns, WHS +0.005 ns after the
  post-route optimisation; the worst paths are inside DDR4 controller C1.
  3 h 50 min to build with `-jobs 1`.
- **On the card:** all four channels calibrate; every kernel answers through
  the sequencer's pass-through.  `bcu_card.py selftest` is bit-exact on
  C0–C3 directly and as a one-call program (an ADD of 4096 pairs, about
  1,100 kernel cycles from Start to DONE).
- **Fixtures:** all 418 cases (VectorOP 212, Matmul 50, Conv 66, Pool 45,
  RowOps 43 + 2 descriptor chains) are bit-exact both directly and as
  sequencer programs (one call each: the arguments written by REGSO, Start,
  WAIT, END).  Before a program the runner writes 0 to each argument
  register through the host's path and reads it back, so a correct result
  shows the sequencer wrote them.  The trace holds exactly one START and one
  DONE per program; no host write was refused.
- **ap_done after a program:** the sequencer completes a job on the kernel's
  interrupt and never reads CTRL, so the kernel's clear-on-read ap_done
  stays set until the next CTRL read (the sequencer's own takeover read, or
  the host's).  The fixture runner reads it once after each program, as the
  direct runner's wait does.  S2's backend must not take a set ap_done
  after a program for a new job's.
- **ECC:** the first sequencer run after the load counted 67 / 6 / 255 / 36
  corrected errors on C0–C3, the stale-line effect of BCU1525_PLAN; with the
  counters cleared, a second run left all four at 0.
- **Fixture times** (one call a program, so the sequencer's fixed costs are
  not shared): the median time beyond the kernel's own job is 1.7–2.3 µs
  host-driven and 3.3–3.7 µs as a program (the host's Start of the
  sequencer, the program's fetch from card memory, about 63 cycles, the
  takeover and the argument writes); all 419 jobs: kernels 3.42 ms,
  host-driven 4.27 ms, programs 4.90 ms.
- **Issue cost** (`seq_issue.py`: a VectorOP ADD of 8 elements, a job of
  about 155 cycles, repeated in one program):

  | Calls in the program | all 20 argument words | size only (1 word) | no registers |
  |---|---|---|---|
  | 1 | 373 cycles a call | 315 | 394 |
  | 10 | 245 | 182 | 180 |
  | 100 | 227 | 176 | 175 |
  | 1000 | 223 (1.12 µs) | 174 (0.87 µs) | 169 (0.85 µs) |

  From one job's DONE to the next Start: 70 cycles with 20 argument words,
  13 with one, 9 with none (0.35 / 0.07 / 0.05 µs), so about 3 cycles a
  word, as S0 measured.  The same ADD driven by the host costs 9.4 µs a
  call (its registers, Start and the done poll over PCIe): for 1000 calls
  9.4 ms against 0.87–1.12 ms as one program.

### 8.3 S1 results (2026-12-31, 8-bit)

- **Bitstream `5cc74fb89de1`** (design ID `0xBC152F08`, layout 2, the four
  8-bit kernels — VectorOPKernel8, ConvKernel8, PoolingKernel8, RowOpsKernel8;
  no MatmulKernel — at 214.286 MHz, 0.72 V part): WNS +0.003 ns, WHS +0.005 ns.
  Built with `-jobs 1`.  The AXI-IIC added to `bd.tcl` for board sensors
  (BCU1525_PLAN) is not in this bitstream — it was added after the build.
- **On the card:** PCIe links Gen2 x16; all four channels (C0 J14, C1 J12,
  C2 J5, C3 J2) calibrate.  `bcu_card.py selftest` is bit-exact on C0–C3
  directly and as a one-call program (an ADD of 4096 Q8.8 pairs, about
  1,100–1,200 kernel cycles; VectorOPKernel8 runs the int16-compatible ADD).
- **Fixtures:** all 448 cases are bit-exact both directly and as sequencer
  programs, on all four channels — VectorOPKernel8 227 (the Q8.8 set and the
  int8 / table-mode set), ConvKernel8 86, PoolingKernel8 71, RowOpsKernel8 64.
  No host write was refused during any program.
- **ECC:** after the runs the corrected-error counters read 255 on all four
  channels (the 8-bit counter saturates), the stale-line effect of
  BCU1525_PLAN (the DRAM is not refreshed during the ~54 s JTAG load); every
  error is corrected (single-bit CE) and all 448 + 448 cases are bit-exact,
  so correctness holds.
- **Issue cost** (`seq_issue.py`: a VectorOP ADD of 8 Q8.8 elements, a job of
  about 158 cycles, at the 8-bit 214.286 MHz clock):

  | Calls in the program | all argument words (REGS) | size only (1 word) | no registers |
  |---|---|---|---|
  | 1 | 455 cycles a call (2.12 µs) | 326 (1.52) | 392 (1.83) |
  | 10 | 284 (1.32) | 192 (0.90) | 193 (0.90) |
  | 100 | 281 (1.31) | 173 (0.81) | 170 (0.79) |
  | 1000 | 279 (1.30) | 172 (0.80) | 168 (0.78) |

  From one job's DONE to the next Start: 100 cycles with all argument words,
  13 with one, 9 with none.  The same ADD driven by the host over PCIe costs
  about 10.2 µs a call: for 1000 calls 10.2 ms against 0.80–1.30 ms as one
  program — the sequencer's per-call overhead is ~13 cycles (61 ns) for a
  recorded stream's typical one-word diff.

### 8.4 S2 results (2026-12-31)

- **What it is:**
  - `runtime/inference_pcie.[ch]`: the card from an x86 host — the XDMA
    device files, BAR0, DMA in 64 MiB pieces, and the card-memory allocator
    every library on the host shares (a table in `/dev/shm` under `flock`,
    each range tagged with its process; a range whose process is gone is
    reused).  `inference_pcie_open()` checks the design ID's magic and kernel
    set, the kernel clock's lock and that the memory region's channels have
    calibrated.
  - `runtime/inference_seq.c`: the sequencer backend (§5).
  - The generated code's `LINUX_PCIE` target (BCU1525_PLAN §3.2).
- **On the host:** `test/test_runtime_seq.py` builds the two runtime files
  against a fake card (`runtime/test/test_inference_seq.c`: the device files
  as regular files, a thread playing the sequencer).  1200 random jobs over
  three lanes, across 4 runs and flushes of a full program, each start with
  exactly the registers the host wrote; an error program stops before its
  job and the next program runs; the allocator's first fit, reuse, a dead
  process's range and a full region; the design checks.  It also checks the
  recorder copy (§5), the generated `inference_buf.c` and CMake, and builds a
  generated int16 project for `LINUX_PCIE` without warnings.
- **On the card** (bitstream `5cc74fb89de1`): the 8-bit BERT-SQuAD project,
  regenerated (the code is the KV260's apart from the generation time),
  built for `LINUX_PCIE` on the development PC.
  - `test_inference` passes.
  - 50 SQuAD examples: the logits' SHA-256 is `5e5c054d8072a86c…` with
    `INFERENCE_SEQ=0` and with the sequencer, the same as the KV260's.
  - Latency: 231.8 ms with the host issuing, 231.6 ms with the sequencer
    (mean of 50; the KV260 runs 144.6 ms).  BERT on the card is bound by the
    kernels' run time, not by the issue.
  - Host CPU for the 51 runs (with one host-op thread): 11.86 s with the host
    issuing (user + sys: a core busy all the time) against 0.24 s with the
    sequencer, at the same wall time (11.9 s).
  - Per inference, 2 programs (the one host op, `BertMaskLen`, splits it) and
    605 kernel calls; about 6 630 words a program.  The interrupt ended
    the wait of all 102 programs; each wait re-checked STATE about 11 times
    (the 10 ms timeout) before it.

## 9. Risks

1. **Host ops dominate on PCIe** (§7): the sequencer still pays for itself
   on the kernel calls, and its trace measures what is left.
2. **The arbiters change every kernel's control path:** a mux at the kernel
   clock, tested in S0 with the host path and the sequencer competing; S1
   checks its timing in the kernels' SLRs.
3. **Interrupt latency through the XDMA user interrupts** decides the cost
   of each YIELD.  S2 showed the interrupt arriving (it ended the wait of
   every one of BERT's 102 programs, §8.4); its latency is not measured yet.
4. **A wrong program can hang a lane.**  The watchdog stops issuing, and a
   bitstream reload clears the hung kernel, as it does today.
