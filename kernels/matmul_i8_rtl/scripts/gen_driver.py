#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# gen_driver.py — writes the C driver of MatmulKernel8, the 8-bit MatmulKernel
# (doc/plans/INT8_PLAN.md §10.1), and checks its register table against the RTL.
#
# The driver has the API of the HLS-style MatmulKernel driver (xmatmulkernel8.h:
# XMatmulkernel8_Initialize / _Start / _IsDone / _Set_<arg> / _Get_<arg> /
# interrupt calls; Linux UIO and bare-metal back ends).  The generator is the
# RTL MatmulKernel's (kernels/matmul_rtl/scripts/gen_driver.py) with this
# kernel's name and register table; rtl/m8_ctrl_s_axi.sv must agree with REGS
# (--check).
#
#   gen_driver.py --out DIR            write DIR/MatmulKernel8_v1_0/{src,data}/
#   gen_driver.py --check [--json]
# ---------------------------------------------------------------------------
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "matmul_rtl", "scripts"))
import gen_driver as g  # noqa: E402  (the MatmulKernel generator, not this file)

g.KERNEL_DIR = os.path.dirname(HERE)
g.RTL_CTRL = os.path.join(g.KERNEL_DIR, "rtl", "m8_ctrl_s_axi.sv")
g.NAME = "MatmulKernel8"
g.PREFIX = "XMatmulkernel8"
g.FILE = "xmatmulkernel8"
g.MACRO = "XMATMULKERNEL8"
g.GENERATOR = "kernels/matmul_i8_rtl/scripts/gen_driver.py"

# Arguments in register order: name, offset, bits, RTL localparams (lo[, hi]).
g.REGS = [
    ("a",              0x10, 64, ("A_A0", "A_A1")),
    ("b",              0x1C, 64, ("A_B0", "A_B1")),
    ("c",              0x28, 64, ("A_C0", "A_C1")),
    ("n",              0x34, 32, ("A_N",)),
    ("k",              0x3C, 32, ("A_K",)),
    ("m",              0x44, 32, ("A_M",)),
    ("batch",          0x4C, 32, ("A_BATCH",)),
    ("a_batch_stride", 0x54, 32, ("A_AS",)),
    ("b_batch_stride", 0x5C, 32, ("A_BS",)),
    ("c_batch_stride", 0x64, 32, ("A_CS",)),
    ("b_packed",       0x6C, 32, ("A_BP",)),
    ("gemv_kw",        0x74, 32, ("A_KW",)),
    ("d",              0x7C, 64, ("A_D0", "A_D1")),
    ("d_batch_stride", 0x88, 32, ("A_DS",)),
    ("p",              0x90, 64, ("A_P0", "A_P1")),
    ("p_batch_stride", 0x9C, 32, ("A_PS",)),
    ("fmt",            0xA4, 32, ("A_FMT",)),
]

if __name__ == "__main__":
    sys.exit(g.main())
