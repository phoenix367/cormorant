# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# RTL source list (compile order) shared by the Vivado scripts.
set rtl_files [list \
  $root/rtl/m8_pkg.sv \
  $root/rtl/m8_fifo.sv \
  $root/rtl/m8_rs.sv \
  $root/rtl/m8_gearbox.sv \
  $root/rtl/m8_axi_rd.sv \
  $root/rtl/m8_axi_wr.sv \
  $root/rtl/m8_packer.sv \
  $root/rtl/m8_ctrl_s_axi.sv \
  $root/rtl/m8_walker.sv \
  $root/rtl/m8_rungen.sv \
  $root/rtl/m8_abuf.sv \
  $root/rtl/m8_awr.sv \
  $root/rtl/m8_xpf.sv \
  $root/rtl/m8_mac.sv \
  $root/rtl/m8_lane.sv \
  $root/rtl/m8_drain.sv \
  $root/rtl/m8_core.sv \
  $root/rtl/MatmulKernel8.v \
]
