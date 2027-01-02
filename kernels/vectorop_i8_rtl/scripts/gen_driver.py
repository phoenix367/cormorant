#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# gen_driver.py — writes the C driver of VectorOPKernel8 (the 8-bit build's
# VectorOPKernel, doc/plans/INT8_PLAN.md §10.4) and checks its register table
# against the RTL.
#
# The driver has the API of the one Vitis HLS generates for the HLS
# VectorOPKernel (xvectoropkernel.h: XVectoropkernel_Initialize / _Start /
# _IsDone / _Set_<arg> / _Get_<arg> / interrupt calls; Linux UIO and
# bare-metal back ends), so generated inference projects, the benchmarks and
# the calibration runner build against either IP unchanged.  The generator is
# the RTL MatmulKernel's (kernels/matmul_rtl/scripts/gen_driver.py) with this
# kernel's name and register table; rtl/vo8_ctrl_s_axi.sv must agree with REGS
# (--check): the RTL VectorOPKernel's (kernels/vectorop_rtl), the int8
# mode's four and the table mode's two.
#
#   gen_driver.py --out DIR            write DIR/VectorOPKernel8_v1_0/{src,data}/
#   gen_driver.py --check [--json]
# ---------------------------------------------------------------------------
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "matmul_rtl", "scripts"))
import gen_driver as g  # noqa: E402  (the MatmulKernel generator, not this file)

g.KERNEL_DIR = os.path.dirname(HERE)
g.RTL_CTRL = os.path.join(g.KERNEL_DIR, "rtl", "vo8_ctrl_s_axi.sv")
g.NAME = "VectorOPKernel8"
g.PREFIX = "XVectoropkernel8"
g.FILE = "xvectoropkernel8"
g.MACRO = "XVECTOROPKERNEL8"
g.GENERATOR = "kernels/vectorop_i8_rtl/scripts/gen_driver.py"
g.ALSO_COMPATIBLE = ["xlnx,VectorOPKernel-1.0"]   # packaged under the int16 VLNV in the 8-bit design

# Arguments in register order: name, offset, bits, RTL localparams (lo[, hi]).
g.REGS = [
    ("a",     0x10, 64, ("A_A0", "A_A1")),
    ("b",     0x1C, 64, ("A_B0", "A_B1")),
    ("c",     0x28, 64, ("A_C0", "A_C1")),
    ("size",  0x34, 32, ("A_SIZE",)),
    ("op",    0x3C, 32, ("A_OP",)),
    ("outer", 0x44, 32, ("A_OUTER",)),
    ("a_inc", 0x4C, 32, ("A_AINC",)),
    ("b_inc", 0x54, 32, ("A_BINC",)),
    ("act",   0x5C, 32, ("A_ACT",)),
    ("alpha", 0x64, 32, ("A_ALPHA",)),
    ("smx_cm",   0x6C, 32, ("A_SCM",)),
    ("smx_cfg",  0x74, 32, ("A_SCFG",)),
    ("smx_mask", 0x7C, 32, ("A_SMASK",)),
    # the int8 mode (INT8_PLAN §10.4)
    ("fmt",      0x84, 32, ("A_FMT",)),
    ("shift",    0x8C, 32, ("A_SHIFT",)),
    ("clip_lo",  0x94, 32, ("A_CLO",)),
    ("clip_hi",  0x9C, 32, ("A_CHI",)),
    # the table activation mode (fmt 0x11; INT8_PLAN §11.8)
    ("tab",      0xA4, 64, ("A_TAB0", "A_TAB1")),
    ("split",    0xB0, 32, ("A_SPLIT",)),
    ("smx_ncol", 0xB8, 32, ("A_SNCOL",)),   # the narrow softmax (SMX_NARROW builds)
]

if __name__ == "__main__":
    sys.exit(g.main())
