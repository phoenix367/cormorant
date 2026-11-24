# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# RTL source list (compile order) shared by the Vivado scripts.
set rtl_files [list \
  $root/rtl/ro8_pkg.sv \
  $root/rtl/ro8_fifo.sv \
  $root/rtl/ro8_rs.sv \
  $root/rtl/ro8_ctrl_s_axi.sv \
  $root/rtl/ro8_burstgen.sv \
  $root/rtl/ro8_rd_port.sv \
  $root/rtl/ro8_wr_port.sv \
  $root/rtl/ro8_rd_arb.sv \
  $root/rtl/ro8_prm_ram.sv \
  $root/rtl/ro8_param.sv \
  $root/rtl/ro8_sig_ram.sv \
  $root/rtl/ro8_stream.sv \
  $root/rtl/ro8_rsqrt_ram.sv \
  $root/rtl/ro8_mul32.sv \
  $root/rtl/ro8_norm.sv \
  $root/rtl/ro8_rope.sv \
  $root/rtl/ro8_xpose.sv \
  $root/rtl/ro8_fold.sv \
  $root/rtl/ro8_core.sv \
  $root/rtl/RowOpsKernel8.v \
]
