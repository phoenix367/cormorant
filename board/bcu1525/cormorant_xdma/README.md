# cormorant_xdma: the card host's XDMA driver

Xilinx's XDMA reference driver for Linux, which the BCU-1525 card's host uses to reach the
card ([BCU1525_PLAN](../../../doc/plans/BCU1525_PLAN.md) §2): BAR0 through
`/dev/xdma0_user`, the DMA channels through `/dev/xdma0_h2c_N` / `/dev/xdma0_c2h_N`, the user
interrupts through `/dev/xdma0_events_N`.  The runtime (`inference-scheduler/runtime/inference_pcie.c`)
and `hw/bcu1525/scripts/bcu_card.py` use those device files.

## Source

[Xilinx/dma_ip_drivers](https://github.com/Xilinx/dma_ip_drivers) at commit
`a918c5196a09f95756af244a607d543d9dce5bfb` (driver version 2025.2.0; the GitHub archive of
`master`, SHA-256 `09499ef7a4ffc1cc9788e4d2027605485c97586fa7296b97f7ee7c46d528c592`):
`XDMA/linux-kernel/` with `xdma/`, `include/`, `COPYING`, `LICENSE`, `RELEASE` and
`readme.txt`.  Its `tests/` and `tools/` are left out.  The sources are under the GNU General
Public License, version 2 (their headers, `COPYING`; the module declares "Dual BSD/GPL"), not
the repository's Apache License.

## The change

The module and its PCI driver are named `cormorant_xdma` (`xdma/Makefile` `TARGET_MODULE`,
`xdma/xdma_mod.c` `DRV_MODULE_NAME`, which also names the interrupts and the log lines).
Nothing else changes, and the device files keep their names (`XDMA_NODE_NAME`).

Under its own name, `xdma`, the driver shares its name with the kernel's XDMA driver
(`drivers/dma/xilinx/xdma.ko`, a different driver for AMD's platform devices, without the
device files).  So `modprobe xdma poll_mode=1` loads the kernel's driver, which ignores the
parameter and leaves the card without device files (2027-01-02, CONV8_WIDE_PLAN §8).

## Build

On the card's host, once per host kernel (with `gcc`, `make` and `linux-headers-$(uname -r)`):

```bash
make -C board/bcu1525/cormorant_xdma/xdma      # -> board/bcu1525/cormorant_xdma/xdma/cormorant_xdma.ko
```

## Load

`bcu_card.py load` inserts it after a bitstream load (and first unloads `cormorant_xdma`, or
Xilinx's driver under its old name):

```bash
sudo hw/bcu1525/scripts/bcu_card.py load BIT --driver board/bcu1525/cormorant_xdma/xdma/cormorant_xdma.ko
```

By hand, with the design already loaded: `sudo insmod cormorant_xdma.ko` (parameters as in
`readme.txt`, e.g. `poll_mode=1`; they show in `/sys/module/cormorant_xdma/parameters/`).

Verified on 2027-01-02 (Ubuntu 24.04, kernel 6.8.0-163, bitstream `5ae12b9564de`):
- The module built from the unchanged source has the `srcversion` of the `xdma.ko` it
  replaced.
- With `cormorant_xdma`: the 23 device files, `bcu_card.py selftest` bit-exact, SmolLM2-135M's
  bench and BERT's logits as before, ECC 0.
