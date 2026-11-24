#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0
#
# gen_act_rom.py — writes rtl/vo8_act_rom.sv, VectorOPKernel8's copy of the RTL
# VectorOPKernel's SiLU / GELU tables: kernels/vectorop_rtl/scripts/gen_act_rom.py's
# text with the module names vo_* -> vo8_* (the same tables), and checks it.
#
#   gen_act_rom.py               write rtl/vo8_act_rom.sv
#   gen_act_rom.py --check       exit 1 if rtl/vo8_act_rom.sv is not what it writes
#   gen_act_rom.py --exact       also check the tables against mpmath
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "vo_gen_act_rom", os.path.join(HERE, "..", "..", "vectorop_rtl", "scripts", "gen_act_rom.py"))
g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g)

g.OUT = os.path.join(os.path.dirname(HERE), "rtl", "vo8_act_rom.sv")
g.GENERATOR = "kernels/vectorop_i8_rtl/scripts/gen_act_rom.py"
_render = g.render
g.render = lambda tables: _render(tables).replace("vo_", "vo8_")

if __name__ == "__main__":
    sys.exit(g.main())
