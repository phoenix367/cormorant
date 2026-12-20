#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# gen_driver.py — writes the C driver of PoolingKernel8 (the 8-bit build's
# copy of the RTL PoolingKernel, doc/plans/INT8_PLAN.md §10.8) and checks its
# register table against the RTL.
#
# The driver has the API the Vitis HLS generators give every kernel
# (xpoolingkernel8.h: XPoolingkernel8_Initialize / _Start / _IsDone /
# _Set_<arg> / _Get_<arg> / interrupt calls; Linux UIO and bare-metal back
# ends).  The generator is the RTL MatmulKernel's
# (kernels/matmul_rtl/scripts/gen_driver.py) with this kernel's name and
# register table: the RTL PoolingKernel's and the int8 mode's two;
# rtl/pl8_ctrl_s_axi.sv must agree with REGS (--check).
#
#   gen_driver.py --out DIR            write DIR/PoolingKernel8_v1_0/{src,data}/
#   gen_driver.py --check [--hls-driver DIR] [--json]
# ---------------------------------------------------------------------------
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "matmul_rtl", "scripts"))
import gen_driver as g  # noqa: E402  (the MatmulKernel generator, not this file)

g.KERNEL_DIR = os.path.dirname(HERE)
g.RTL_CTRL = os.path.join(g.KERNEL_DIR, "rtl", "pl8_ctrl_s_axi.sv")
g.NAME = "PoolingKernel8"
g.PREFIX = "XPoolingkernel8"
g.FILE = "xpoolingkernel8"
g.MACRO = "XPOOLINGKERNEL8"
g.GENERATOR = "kernels/pool_i8_rtl/scripts/gen_driver.py"
g.ALSO_COMPATIBLE = ["xlnx,PoolingKernel-1.0"]   # packaged under the int16 VLNV in the 8-bit design

# Arguments in register order: name, offset, bits, RTL localparams (lo[, hi]).
g.REGS = [
    ("x",                 0x10, 64, ("A_X0", "A_X1")),
    ("y",                 0x1C, 64, ("A_Y0", "A_Y1")),
    ("batch",             0x28, 32, ("A_BATCH",)),
    ("channels",          0x30, 32, ("A_CHANNELS",)),
    ("in_h",              0x38, 32, ("A_IN_H",)),
    ("in_w",              0x40, 32, ("A_IN_W",)),
    ("out_h",             0x48, 32, ("A_OUT_H",)),
    ("out_w",             0x50, 32, ("A_OUT_W",)),
    ("pool_h",            0x58, 32, ("A_POOL_H",)),
    ("pool_w",            0x60, 32, ("A_POOL_W",)),
    ("stride_h",          0x68, 32, ("A_STRIDE_H",)),
    ("stride_w",          0x70, 32, ("A_STRIDE_W",)),
    ("pad_top",           0x78, 32, ("A_PAD_TOP",)),
    ("pad_left",          0x80, 32, ("A_PAD_LEFT",)),
    ("dil_h",             0x88, 32, ("A_DIL_H",)),
    ("dil_w",             0x90, 32, ("A_DIL_W",)),
    ("pool_type",         0x98, 32, ("A_POOL_TYPE",)),
    ("lp_order",          0xA0, 32, ("A_LP_ORDER",)),
    ("count_include_pad", 0xA8, 32, ("A_CIP",)),
    # the int8 mode (doc/plans/INT8_PLAN.md §10.8)
    ("fmt",               0xB0, 32, ("A_FMT",)),
    ("shift",             0xB8, 32, ("A_SHIFT",)),
]

if __name__ == "__main__":
    sys.exit(g.main())
