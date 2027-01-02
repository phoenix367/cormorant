# BCU-1525 hardware

The Cormorant block design for the BCU-1525 PCIe card (the Xilinx VCU1525 board, a VU9P),
recreated from scripts.  It is built for the part's 0.72 V variant, `xcvu9p-fsgd2104-2LV-e`: the
card's VCCINT measures 0.79 V, below the 0.85 V mode's minimum, and a design timed at 0.72 V holds
there.  At 0.72 V AMD's IP allows PCIe Gen2 x16 (not Gen3), the RDIMMs at DDR4-1866 and the
LRDIMM at 2133, and the kernels run at 200 MHz (int16) and 214.286 MHz (8-bit).  The design, the address map and the phases are in
[`doc/plans/BCU1525_PLAN.md`](../../doc/plans/BCU1525_PLAN.md).

| Path | What |
|---|---|
| `scripts/bd.tcl` | The block design: XDMA (Gen2 x16 at 0.72 V, Gen3 x16 at 0.85 V), one DDR4 controller per channel built, the kernels of one set on an MMCM clock, the command sequencer in front of their control ports, BAR0 (ID, status, the kernels' control blocks, SYSMON, UART, the controllers' ECC registers, the sequencer, an AXI IIC on `iic_main` for the board sensors) |
| `scripts/build.tcl` | A fresh Vivado project from `bd.tcl`, synthesis, implementation, the bitstream and its ID |
| `scripts/bcu_card.py` | On the card's host, as root: `load BIT` (JTAG, PCIe rescan, driver), `status` (ID, calibration, kernels, SYSMON, ECC, the sequencer) and `selftest` (one VectorOP ADD per calibrated channel, bit-exact against Python, directly and as a one-call sequencer program) |
| `constraints/bcu1525.xdc` | PCIe reference clock and PERST#, LEDs, UART, the DIMMs' reset gate, configuration |
| `constraints/ddr4_c<c>.xdc` | Channel c's pins; loaded only when c is built |
| `constraints/ddr4_c<c>_a17.xdc` | Channel c's address bit A17 (C0, C1, C3); loaded only when c's module has 18 row address bits |
| `rtl/bcu_status.v` | Status and calibration bits, the interrupts' synchronisers, `USR_ACCESS`, LEDs |
| `rtl/bcu_seq*.sv` | The command sequencer: runs a program of kernel calls from card memory ([`doc/plans/BCU1525_SEQ_PLAN.md`](../../doc/plans/BCU1525_SEQ_PLAN.md)) |
| `rtl/bcu_seq_bd.v` | Its block-design cell (a Verilog top for the module reference): one AXI4-Lite pair per lane, the control block, the card-memory master with its burst limits |
| `tb/` | Its Verilator testbench (`make TestBcuSeqRtl`, ctest `TestBcuSeqRtl` / `TestBcuSeqRtl_i8`; `make lint_bcu_seq`) |
| `scripts/lint_waivers.vlt` | Verilator lint waivers of the sequencer and its testbench |
| `mem/M393A8G40AB2.csv` | The Samsung 64 GB RDIMM as a custom DDR4 part (Vivado does not list it) |

## Build

```bash
mkdir build_bcu1525 && cd build_bcu1525
cmake .. -DAXI_PLATFORM=bcu1525          # or bcu1525_i8: the 8-bit kernels
make build_hw_bcu1525                    # packages the kernel IPs, then Vivado (about 1.5-2 h)
```

The outputs are in `build_bcu1525/hw_bcu1525/`: `bcu1525_int16.bit` / `.bin`, `bitstream_id.txt`
(the first 12 hex digits of the `.bin`'s SHA-256), `address_map.txt`, the timing and utilisation
reports.  `-DBCU1525_CHANNELS=1,2,3` builds other DDR4 channels (default: all four at 0.72 V;
`1,2,3` at 0.85 V, where slot J14's 32 GB module doesn't calibrate at DDR4-2133).  A17 is constrained only on channels whose module
uses it (`constraints/ddr4_c<c>_a17.xdc`, added when the channel's address port is 18 bits wide).
`build.tcl` takes the same settings directly:

```bash
vivado -mode batch -source hw/bcu1525/scripts/build.tcl -tclargs \
    -kernels int16 -ip-repo build_bcu1525/rtl_ip -out /path/out [-bd-only] [-jobs 1] \
    [-part xcvu9p-fsgd2104-2L-e] [-mhz F] [-channels 1,2,3]
```

`-part` defaults to the 0.72 V variant; the 0.85 V part (`-2L-e`) gives Gen3 x16, the memory at
2133 / 2400 and the KV260's kernel clocks (250 / 285.714 MHz), out of spec at the card's 0.79 V.

Synthesis runs two jobs at a time: four DDR4 controllers synthesised at once ran a 46 GB machine
out of memory.  `-jobs 1` lowers the peak further, at about 30 minutes more.

## Load

On the card's host (JTAG over the card's USB port, channel A of its FT4232):

```bash
make -C board/bcu1525/cormorant_xdma/xdma      # the XDMA driver, once per host kernel
sudo hw/bcu1525/scripts/bcu_card.py load bcu1525_int16.bit --driver board/bcu1525/cormorant_xdma/xdma/cormorant_xdma.ko
sudo hw/bcu1525/scripts/bcu_card.py status
sudo hw/bcu1525/scripts/bcu_card.py selftest
```

The load is volatile: a power cycle brings back the card's flash image.  `status` reads a DDR4
controller's registers only when it calibrated: an uncalibrated controller stalls the whole BAR0
bus.
