# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# RTL source list (compile order) shared by the Vivado scripts.
set rtl_files [list \
  $root/rtl/cv8_pkg.sv \
  $root/rtl/cv8_fifo.sv \
  $root/rtl/cv8_lutram.sv \
  $root/rtl/cv8_div.sv \
  $root/rtl/cv8_ctrl_s_axi.sv \
  $root/rtl/cv8_mac_chain.sv \
  $root/rtl/cv8_engine.sv \
  $root/rtl/cv8_xload.sv \
  $root/rtl/cv8_patch.sv \
  $root/rtl/cv8_wload.sv \
  $root/rtl/cv8_bias.sv \
  $root/rtl/cv8_drain.sv \
  $root/rtl/cv8_ywriter.sv \
  $root/rtl/cv8_rdn.sv \
  $root/rtl/cv8_core.sv \
  $root/rtl/ConvKernel8.v \
]
