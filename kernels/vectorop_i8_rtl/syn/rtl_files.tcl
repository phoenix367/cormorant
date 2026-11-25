# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# RTL source list (compile order) shared by the Vivado scripts.
set rtl_files [list \
  $root/rtl/vo8_pkg.sv \
  $root/rtl/vo8_fifo.sv \
  $root/rtl/vo8_rs.sv \
  $root/rtl/vo8_ctrl_s_axi.sv \
  $root/rtl/vo8_burstgen.sv \
  $root/rtl/vo8_rd_port.sv \
  $root/rtl/vo8_wr_port.sv \
  $root/rtl/vo8_act_rom.sv \
  $root/rtl/vo8_act.sv \
  $root/rtl/vo8_tab.sv \
  $root/rtl/vo8_compute.sv \
  $root/rtl/vo8_smx_rom.sv \
  $root/rtl/vo8_smx.sv \
  $root/rtl/vo8_core.sv \
  $root/rtl/VectorOPKernel8.v \
]
