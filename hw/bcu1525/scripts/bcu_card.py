#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0
"""Load a BCU-1525 bitstream and check the card (doc/plans/BCU1525_PLAN.md §3.1); runs as root on the card's host.

  bcu_card.py load BIT [--driver KO] [--bdf 0000:01:00.0]   JTAG load, PCIe rescan, the driver, then the status
  bcu_card.py status [--json]                               the design's ID, calibration, kernels, SYSMON, ECC,
                                                            the command sequencer (layout 2)
  bcu_card.py selftest                                      one VectorOP ADD per calibrated channel, bit-exact;
                                                            from layout 2 also as a one-call sequencer program;
                                                            from layout 3 also in the interleaved window

load: the card's PCIe device is removed before the JTAG load (the old design's link goes down with it), the bitstream
goes in over the card's FT4232 (openFPGALoader -c ft4232), then the bus is rescanned (with a link retrain and a
secondary bus reset of the upstream port when the device does not come back) and KO is inserted: Xilinx's XDMA
driver built as cormorant_xdma (board/bcu1525/cormorant_xdma/), which still names its device files /dev/xdma0_*.  The driver in
is unloaded first: cormorant_xdma, or Xilinx's driver under its own name, xdma, but never the kernel's own xdma
(drivers/dma/xilinx, a different driver without the device files, which `modprobe xdma` would load).

selftest needs the XDMA driver: random Q8.8 a and b go to the card (/dev/xdma0_h2c_0), VectorOPKernel adds them
(op 0, saturating), the sum comes back (/dev/xdma0_c2h_0) and is compared with Python's.  From layout 2 (the command
sequencer at BAR0 0xC0000, doc/plans/BCU1525_SEQ_PLAN.md) the same ADD runs again as a program in card memory
(REGS, START, WAIT, END on lane 0), polled to DONE.  From layout 3 (the interleaved window at 1 << 38, whose 4 KiB
pages go round robin over channels 0 .. 2^k - 1: doc/plans/CONV8_WIDE_PLAN.md §7) the ADD runs once more there, its
a, b and c starting on pages of different channels so that every channel serves a part.  Everything goes to the card from page-aligned buffers in whole
pages (put()): after a load the lines never written hold stale data, and a write that covers part of a 64-byte ECC
line (a partial line, or a DMA from an unaligned buffer) makes the controller read the old line and count its errors
(doc/plans/BCU1525_PLAN.md §6).

status reads BAR0 through sysfs (resource0), so it needs no driver.  It touches a block in another clock domain only
when that clock runs: a DDR4 controller's ECC registers only when it calibrated, the kernels' control blocks and SYSMON
(on the kernel MMCM's second output since the 0.72 V designs) only when the kernel MMCM locked.  An uncalibrated controller's registers stall the whole BAR0 bus (it froze the host once).
"""
import argparse
import ctypes
import json
import mmap
import os
import random
import subprocess
import sys
import time
from array import array

BAR0_BYTES = 1 << 20
MAGIC = 0xBC15
SETS = {0x16: "int16", 0x08: "i8"}
# BAR0 slot -> kernel (bd.tcl): slot << 16 is its control block, usr_irq_req bit slot - 1
KERNELS = {"int16": {1: "VectorOPKernel", 2: "MatmulKernel", 3: "ConvKernel", 4: "PoolingKernel", 5: "RowOpsKernel"},
           "i8": {1: "VectorOPKernel8", 3: "ConvKernel8", 4: "PoolingKernel8", 5: "RowOpsKernel8"}}
ID, STATUS, USR_ACCESS = 0x0000, 0x1000, 0x1008
SYSMON, ECC = 0x60000, 0x80000
MODULES = {0: "J14", 1: "J12", 2: "J5", 3: "J2"}
# The command sequencer (layout 2; doc/plans/BCU1525_SEQ_PLAN.md §3.3)
SEQ = 0xC0000
SEQ_ID, SEQ_VERSION, SEQ_CTRL, SEQ_STATE, SEQ_IRQ_STATUS, SEQ_IRQ_ENABLE = 0x00, 0x04, 0x08, 0x0C, 0x10, 0x14
SEQ_PROG_ADDR, SEQ_PROG_WORDS, SEQ_PC, SEQ_ERR_CODE, SEQ_ERR_INFO, SEQ_LANES = 0x18, 0x20, 0x24, 0x2C, 0x30, 0x38
SEQ_TRACE_ADDR, SEQ_CYCLES = 0x40, 0x80
SEQ_MAGIC = 0x53455131
SEQ_STATES = {0: "IDLE", 1: "RUN", 2: "YIELD", 3: "DONE", 4: "ERROR"}
OP_REGS, OP_START, OP_WAIT, OP_END = 1, 2, 3, 6


def seq_cmd(op, lane=0, n=0):
    """A command header: op[7:0] | lane[15:8] | n[31:16]."""
    return op | lane << 8 | n << 16


class Bar0:
    def __init__(self, bdf):
        self.fd = os.open(f"/sys/bus/pci/devices/{bdf}/resource0", os.O_RDWR | os.O_SYNC)
        self.m = mmap.mmap(self.fd, BAR0_BYTES, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

    # one 32-bit load / store each: struct's copies can reach the card as four 1-byte writes, which a register
    # that ignores the byte enables (the UART's TX FIFO) takes as four writes
    def rd(self, a):
        return ctypes.c_uint32.from_buffer(self.m, a).value

    def wr(self, a, v):
        ctypes.c_uint32.from_buffer(self.m, a).value = v & 0xFFFFFFFF

    def wr64(self, a, v):
        self.wr(a, v)
        self.wr(a + 4, v >> 32)

    def close(self):
        self.m.close()
        os.close(self.fd)


def usr_access_time(v):
    """BITSTREAM.CONFIG.USR_ACCESS TIMESTAMP: ddddd MMMM yyyyyy hhhhh mmmmmm ssssss."""
    d, mo, y = v >> 27, (v >> 23) & 0xF, (v >> 17) & 0x3F
    h, mi, s = (v >> 12) & 0x1F, (v >> 6) & 0x3F, v & 0x3F
    return f"{2000 + y:04d}-{mo:02d}-{d:02d} {h:02d}:{mi:02d}:{s:02d}"


def status(bdf):
    b = Bar0(bdf)
    try:
        ident = b.rd(ID)
        out = {"id": f"0x{ident:08x}"}
        if ident >> 16 != MAGIC:
            out["error"] = "not a Cormorant BCU-1525 design (no 0xBC15 in the ID's upper half)"
            return out
        kset = SETS.get(ident & 0xFF, f"unknown 0x{ident & 0xFF:02x}")
        built = [c for c in range(4) if (ident >> 8) & (1 << c)]
        st = b.rd(STATUS)
        cal = [c for c in range(4) if st & (1 << c)]
        locked = bool(st & 0x10)
        out.update(layout=(ident >> 12) & 0xF, kernels=kset, built=built, calibrated=cal, kernel_clock_locked=locked,
                   build_time=usr_access_time(b.rd(USR_ACCESS)))
        # SYSMON (UG580 transfer functions, the internal reference): 16-bit codes; its clock comes from the kernel MMCM
        out["sysmon"] = {}
        if locked:
            t, vint, vaux, vbram = (b.rd(SYSMON + 0x400 + 4 * r) & 0xFFFF for r in (0x00, 0x01, 0x02, 0x06))
            out["sysmon"] = {"temp_c": round(t * 509.3140064 / 65536 - 280.2308787, 1),
                             "vccint": round(vint * 3 / 65536, 3), "vccaux": round(vaux * 3 / 65536, 3),
                             "vccbram": round(vbram * 3 / 65536, 3)}
        out["ecc"] = {}
        for c in built:
            if c in cal:
                a = ECC + (c << 16)
                out["ecc"][f"C{c}"] = {"status": b.rd(a), "on_off": b.rd(a + 0x8), "ce_cnt": b.rd(a + 0xC)}
        out["kernel_ctrl"] = {}
        if locked:
            for slot, name in KERNELS.get(kset, {}).items():
                ctrl = b.rd(slot << 16)
                out["kernel_ctrl"][name] = {"ap_ctrl": f"0x{ctrl:08x}", "idle": bool(ctrl & 0x4)}
        out["seq"] = {}
        if locked and out["layout"] >= 2:
            ver, st, lanes = b.rd(SEQ + SEQ_VERSION), b.rd(SEQ + SEQ_STATE), b.rd(SEQ + SEQ_LANES)
            out["seq"] = {"id": f"0x{b.rd(SEQ + SEQ_ID):08x}", "isa": ver & 0xFF, "lanes_built": f"0x{ver >> 16:04x}",
                          "state": SEQ_STATES.get(st & 7, str(st & 7)), "in_flight": f"0x{(st >> 8) & 0xFFFF:04x}",
                          "owned": f"0x{lanes >> 16:04x}", "err_code": b.rd(SEQ + SEQ_ERR_CODE)}
        return out
    finally:
        b.close()


def report(s):
    if "error" in s:
        return f"ID {s['id']}: {s['error']}"
    lines = [f"ID {s['id']}: layout {s['layout']}, {s['kernels']} kernels, built {', '.join(f'C{c}' for c in s['built'])};"
             f" bitstream built {s['build_time']}"]
    for c in s["built"]:
        ok = c in s["calibrated"]
        ecc = s["ecc"].get(f"C{c}")
        lines.append(f"  C{c} ({MODULES[c]}): {'calibrated' if ok else 'NOT calibrated'}"
                     + (f", ECC on/off {ecc['on_off']}, corrected errors {ecc['ce_cnt']}" if ecc else ""))
    sm = s["sysmon"]
    if sm:
        lines.append(f"  die {sm['temp_c']} °C, VCCINT {sm['vccint']} V, VCCAUX {sm['vccaux']} V, VCCBRAM {sm['vccbram']} V")
    if not s["kernel_clock_locked"]:
        lines.append("  kernel clock NOT locked: the kernels' control blocks and SYSMON were not read")
    for n, k in s["kernel_ctrl"].items():
        lines.append(f"  {n}: ap_ctrl {k['ap_ctrl']} ({'idle' if k['idle'] else 'NOT idle'})")
    q = s.get("seq")
    if q:
        lines.append(f"  sequencer: ID {q['id']}, ISA {q['isa']}, lanes built {q['lanes_built']}, {q['state']}"
                     + (f" (error {q['err_code']})" if q["state"] == "ERROR" else "")
                     + f", lanes owned {q['owned']}, in flight {q['in_flight']}")
    return "\n".join(lines)


def healthy(s):
    seq_ok = s.get("layout", 1) < 2 or (s.get("seq", {}).get("id") == f"0x{SEQ_MAGIC:08x}"
                                         and s["seq"]["state"] in ("IDLE", "DONE"))
    return ("error" not in s and s["kernel_clock_locked"] and set(s["built"]) <= set(s["calibrated"])
            and all(k["idle"] for k in s["kernel_ctrl"].values()) and seq_ok
            and len(s["kernel_ctrl"]) == len(KERNELS.get(s["kernels"], {None: None})))


# VectorOPKernel (and VectorOPKernel8's Q8.8 mode, fmt 0): the registers of xvectoropkernel_hw.h
VO_A, VO_B, VO_C, VO_SIZE, VO_OP, VO_OUTER, VO_A_INC, VO_B_INC, VO_ACT, VO_FMT = \
    0x10, 0x1C, 0x28, 0x34, 0x3C, 0x44, 0x4C, 0x54, 0x5C, 0x84


def put(h2c, card, data):
    """data into card memory at card (a 4 KiB boundary) from a page-aligned buffer, zero-padded to whole pages, so
    every 64-byte ECC line is written whole: no read-modify-write of a stale line."""
    buf = mmap.mmap(-1, -(-len(data) // mmap.PAGESIZE) * mmap.PAGESIZE)
    try:
        buf[:len(data)] = data
        if os.pwrite(h2c, buf, card) != len(buf):
            sys.exit(f"bcu_card: short H2C write at 0x{card:x}")
    finally:
        buf.close()


def selftest(bdf, n=4096):
    s = status(bdf)
    if not healthy(s):
        sys.exit(report(s) + "\nbcu_card: the card is not healthy; no selftest")
    for dev in ("/dev/xdma0_h2c_0", "/dev/xdma0_c2h_0"):
        if not os.path.exists(dev):
            sys.exit(f"bcu_card: {dev} missing: load the XDMA driver")
    rnd = random.Random(1525)
    a = array("h", (rnd.randint(-32768, 32767) for _ in range(n)))
    b = array("h", (rnd.randint(-32768, 32767) for _ in range(n)))
    want = array("h", (max(-32768, min(32767, x + y)) for x, y in zip(a, b, strict=True)))
    h2c = os.open("/dev/xdma0_h2c_0", os.O_WRONLY)
    c2h = os.open("/dev/xdma0_c2h_0", os.O_RDONLY)
    bar = Bar0(bdf)
    vo = 1 << 16
    ok = True

    def check(c, pa, pc, how):
        got = array("h", os.pread(c2h, 2 * n, pc))
        bad = sum(x != y for x, y in zip(got, want, strict=True)) if len(got) == n else n
        print(f"{c}: VectorOP ADD of {n} Q8.8 pairs at 0x{pa:x}: "
              + ("bit-exact" if not bad else f"{bad} of {n} WRONG") + f" {how}")
        return bad == 0

    # (label, a, b, c): 1 GiB into each calibrated channel; from layout 3 the window 1 GiB in, a on channels 0-1, b on
    # 2-3, c on 1-2 (with four channels; each buffer is two 4 KiB pages)
    targets = [(f"C{c}", *((c << 36) + (1 << 30) + o for o in (0, 0x10000, 0x20000))) for c in s["calibrated"]]
    win = {0xF: 2, 0x3: 1}.get(sum(1 << c for c in s["built"])) if s["layout"] >= 3 else None
    if win and all(c in s["calibrated"] for c in range(1 << win)):
        targets.append(("window", *((1 << 38) + (1 << 30) + o for o in (0, 0x12000, 0x21000))))
    try:
        for c, pa, pb, pc in targets:
            base = pa
            put(h2c, pa, a.tobytes())
            put(h2c, pb, b.tobytes())
            put(h2c, pc, b"\xa5" * (2 * n))
            # the argument registers from 0x10 (the gaps between them written 0: the control slaves ignore them)
            regs = {VO_A: pa & 0xFFFFFFFF, VO_A + 4: pa >> 32, VO_B: pb & 0xFFFFFFFF, VO_B + 4: pb >> 32,
                    VO_C: pc & 0xFFFFFFFF, VO_C + 4: pc >> 32, VO_SIZE: n, VO_OP: 0, VO_OUTER: 1, VO_A_INC: n,
                    VO_B_INC: n, VO_ACT: 0}
            if s["kernels"] == "i8":
                regs[VO_FMT] = 0
            for reg, v in regs.items():
                bar.wr(vo + reg, v)
            t0 = time.perf_counter()
            bar.wr(vo, 1)
            while not bar.rd(vo) & 0x6:
                if time.perf_counter() - t0 > 2:
                    sys.exit(f"bcu_card: {c}: VectorOPKernel did not finish in 2 s")
            us = (time.perf_counter() - t0) * 1e6
            ok &= check(c, pa, pc, f"({us:.0f} us with the polling)")
            if s["layout"] >= 2:
                # the same ADD as a program: REGS from 0x10, START, WAIT, END on lane 0 (VectorOP)
                put(h2c, pc, b"\xa5" * (2 * n))
                words = [0] * ((max(regs) - 0x10) // 4 + 1)
                for reg, v in regs.items():
                    words[(reg - 0x10) // 4] = v
                prog = [seq_cmd(OP_REGS, 0, len(words)), *words, seq_cmd(OP_START), seq_cmd(OP_WAIT), seq_cmd(OP_END)]
                pp = base + 0x30000
                put(h2c, pp, array("I", prog).tobytes())
                bar.wr(SEQ + SEQ_IRQ_ENABLE, 0)
                bar.wr(SEQ + SEQ_IRQ_STATUS, 7)
                bar.wr64(SEQ + SEQ_PROG_ADDR, pp)
                bar.wr(SEQ + SEQ_PROG_WORDS, len(prog))
                bar.wr64(SEQ + SEQ_TRACE_ADDR, 0)
                t0 = time.perf_counter()
                bar.wr(SEQ + SEQ_CTRL, 1)
                while (st := bar.rd(SEQ + SEQ_STATE) & 7) not in (3, 4):
                    if time.perf_counter() - t0 > 2:
                        sys.exit(f"bcu_card: {c}: the sequencer's program did not finish in 2 s (state {st})")
                if st == 4:
                    sys.exit(f"bcu_card: {c}: the sequencer stopped with error {bar.rd(SEQ + SEQ_ERR_CODE)}"
                             f" (info 0x{bar.rd(SEQ + SEQ_ERR_INFO):x}, PC {bar.rd(SEQ + SEQ_PC)})")
                cyc = bar.rd(SEQ + SEQ_CYCLES) | bar.rd(SEQ + SEQ_CYCLES + 4) << 32
                ok &= check(c, pa, pc, f"through the sequencer ({len(prog)} words, {cyc} kernel-clock cycles)")
    finally:
        bar.close()
        os.close(h2c)
        os.close(c2h)
    return ok


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"bcu_card: '{cmd}' failed ({r.returncode}): {r.stderr.strip() or r.stdout.strip()}")
    return r


def present(bdf):
    return os.path.exists(f"/sys/bus/pci/devices/{bdf}")


def load(args):
    bdf = args.bdf
    port = os.path.basename(os.path.dirname(os.path.realpath(f"/sys/bus/pci/devices/{bdf}"))) if present(bdf) \
        else args.port
    loaded = sh("lsmod", check=False).stdout.split()
    if "cormorant_xdma" in loaded:
        sh("rmmod cormorant_xdma")
    if "xdma" in loaded and os.path.exists("/sys/module/xdma/parameters/poll_mode"):   # Xilinx's, not the kernel's
        sh("rmmod xdma")
    if present(bdf):
        with open(f"/sys/bus/pci/devices/{bdf}/remove", "w") as f:
            f.write("1")
    t0 = time.time()
    r = sh(f"openFPGALoader -c ft4232 --freq {args.freq} {args.bit}", check=False)
    if r.returncode:
        sys.exit(f"bcu_card: the JTAG load failed:\n{(r.stdout + r.stderr)[-2000:]}")
    print(f"JTAG load: {time.time() - t0:.0f} s")
    time.sleep(2)

    def rescan():
        with open("/sys/bus/pci/rescan", "w") as f:
            f.write("1")
        time.sleep(1)
        return present(bdf)

    if not rescan() and port:
        print(f"retraining the link at {port}")
        sh(f"setpci -s {port} CAP_EXP+10.w=0x20:0x20")
        time.sleep(1)
        if not rescan():
            print(f"secondary bus reset at {port}")
            sh(f"setpci -s {port} BRIDGE_CONTROL.w=0x40:0x40")
            time.sleep(0.2)
            sh(f"setpci -s {port} BRIDGE_CONTROL.w=0x00:0x40")
            time.sleep(1.5)
            rescan()
    if not present(bdf):
        sys.exit(f"bcu_card: {bdf} did not come back after the load")
    print(sh(f"lspci -nn -s {bdf}").stdout.strip())
    print(" ".join(sh(f"lspci -vv -s {bdf}").stdout.split("LnkSta:")[1].split(",")[:2]).strip())
    if args.driver:
        sh(f"insmod {args.driver}")
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bdf", default="0000:01:00.0", help="the card's PCIe address")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lo = sub.add_parser("load", help="JTAG load + PCIe rescan + driver, then the status")
    lo.add_argument("bit")
    lo.add_argument("--driver", help="the XDMA driver module to insert after the load (cormorant_xdma.ko)")
    lo.add_argument("--freq", type=int, default=15000000, help="JTAG clock (Hz)")
    lo.add_argument("--port", default="0000:00:01.0", help="the upstream port, when the card is absent before the load")
    st = sub.add_parser("status", help="ID, calibration, kernels, SYSMON, ECC")
    st.add_argument("--json", action="store_true")
    sub.add_parser("selftest", help="one VectorOP ADD per calibrated channel against Python's sum")
    args = ap.parse_args()
    if os.geteuid():
        sys.exit("bcu_card: run as root")
    if args.cmd == "selftest":
        sys.exit(0 if selftest(args.bdf) else 1)
    if args.cmd == "load":
        load(args)
    s = status(args.bdf)
    print(json.dumps(s, indent=1) if getattr(args, "json", False) else report(s))
    sys.exit(0 if healthy(s) else 1)


if __name__ == "__main__":
    main()
