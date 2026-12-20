#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# gen_driver.py — writes the C driver of ConvKernel8, the 8-bit ConvKernel
# (doc/plans/INT8_PLAN.md §10.3), and checks its register table against the RTL.
#
# The driver has the API of the HLS-style ConvKernel driver (xconvkernel8.h:
# XConvkernel8_Initialize / _Start / _IsDone / _Set_<arg> / _Get_<arg> /
# interrupt calls; Linux UIO and bare-metal back ends).  The generator is the
# RTL MatmulKernel's (kernels/matmul_rtl/scripts/gen_driver.py) with this
# kernel's name and register table; rtl/cv8_ctrl_s_axi.sv must agree with REGS
# (--check).
#
#   gen_driver.py --out DIR            write DIR/ConvKernel8_v1_0/{src,data}/
#   gen_driver.py --check [--json]
# ---------------------------------------------------------------------------
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "matmul_rtl", "scripts"))
import gen_driver as g  # noqa: E402  (the MatmulKernel generator, not this file)

g.KERNEL_DIR = os.path.dirname(HERE)
g.RTL_CTRL = os.path.join(g.KERNEL_DIR, "rtl", "cv8_ctrl_s_axi.sv")
g.NAME = "ConvKernel8"
g.PREFIX = "XConvkernel8"
g.FILE = "xconvkernel8"
g.MACRO = "XCONVKERNEL8"
g.GENERATOR = "kernels/conv_i8_rtl/scripts/gen_driver.py"
g.ALSO_COMPATIBLE = ["xlnx,ConvKernel-1.0"]   # packaged under the int16 VLNV in the 8-bit design

# Arguments in register order: name, offset, bits, RTL localparams (lo[, hi]).
g.REGS = [
    ("x",            0x10, 64, ("A_X0", "A_X1")),
    ("weight",       0x1C, 64, ("A_WEIGHT0", "A_WEIGHT1")),
    ("bias",         0x28, 64, ("A_BIAS0", "A_BIAS1")),
    ("y",            0x34, 64, ("A_Y0", "A_Y1")),
    ("batch",        0x40, 32, ("A_BATCH",)),
    ("in_ch",        0x48, 32, ("A_IN_CH",)),
    ("in_h",         0x50, 32, ("A_IN_H",)),
    ("in_w",         0x58, 32, ("A_IN_W",)),
    ("out_ch",       0x60, 32, ("A_OUT_CH",)),
    ("out_h",        0x68, 32, ("A_OUT_H",)),
    ("out_w",        0x70, 32, ("A_OUT_W",)),
    ("kh",           0x78, 32, ("A_KH",)),
    ("kw",           0x80, 32, ("A_KW",)),
    ("stride_h",     0x88, 32, ("A_STRIDE_H",)),
    ("stride_w",     0x90, 32, ("A_STRIDE_W",)),
    ("dilation_h",   0x98, 32, ("A_DIL_H",)),
    ("dilation_w",   0xA0, 32, ("A_DIL_W",)),
    ("pad_top",      0xA8, 32, ("A_PAD_TOP",)),
    ("pad_left",     0xB0, 32, ("A_PAD_LEFT",)),
    ("has_bias",     0xB8, 32, ("A_HAS_BIAS",)),
    ("is_depthwise", 0xC0, 32, ("A_IS_DW",)),
    # the y channel pattern (RPU_PLAN §13.2): 0 = the dense NCHW output
    ("y_cs",         0xC8, 32, ("A_Y_CS",)),
    ("y_cn",         0xD0, 32, ("A_Y_CN",)),
    ("y_gs",         0xD8, 32, ("A_Y_GS",)),
    # the 8-bit kernel's (doc/plans/INT8_PLAN.md §10.3)
    # fmt: b1:0 x, b2 y int16, b3 / b4 y blocked, b5 conv weights int16, b6 int8 blocked,
    # b5 + b6 int16 rounded into blocks on load (doc/kernels/CONV_I8_RTL_KERNEL.md)
    ("fmt",          0xE0, 32, ("A_FMT",)),
    ("xpad",         0xE8, 32, ("A_XPAD",)),
    ("d",            0xF0, 64, ("A_D0", "A_D1")),
    ("dy",           0xF8, 64, ("A_DY0", "A_DY1")),
    # blocked int8 conv weights' δ plane (fmt b6, INT8_PLAN §11.11): past 0xFF, a 9-bit map
    ("wd",           0x100, 64, ("A_WD0", "A_WD1")),
]

if __name__ == "__main__":
    sys.exit(g.main())
