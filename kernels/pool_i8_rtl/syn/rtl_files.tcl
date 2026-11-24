# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# RTL source list (compile order) shared by the Vivado scripts.
set rtl_files [list \
  $root/rtl/pl8_pkg.sv \
  $root/rtl/pl8_fifo.sv \
  $root/rtl/pl8_rs.sv \
  $root/rtl/pl8_lutram.sv \
  $root/rtl/pl8_ctrl_s_axi.sv \
  $root/rtl/pl8_loader.sv \
  $root/rtl/pl8_emit.sv \
  $root/rtl/pl8_reduce.sv \
  $root/rtl/pl8_writer.sv \
  $root/rtl/pl8_core.sv \
  $root/rtl/PoolingKernel8.v \
]
