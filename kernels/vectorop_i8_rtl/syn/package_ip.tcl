# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# package_ip.tcl — packages VectorOPKernel8 (the 8-bit build's VectorOPKernel,
# doc/plans/INT8_PLAN.md §10.4) as a Vivado IP for the 8-bit block design:
#
#   VLNV            xilinx.com:hls:VectorOPKernel8:1.0
#   interfaces      s_axi_ctrl (64 KiB register block "Reg"), m_axi_gmem0/1/2
#                   (address spaces Data_m_axi_gmem0/1/2, 64-bit; the HLS
#                   export's bus parameters), ap_clk,
#                   ap_rst_n (active low), interrupt (level high)
#   drivers         VectorOPKernel8_v1_0, written by scripts/gen_driver.py (the
#                   API and register map of the HLS-generated xvectoropkernel, as xvectoropkernel8)
#
#   vivado -mode batch -source syn/package_ip.tcl \
#          -tclargs <kernel dir> <driver dir> [part [SMX_NARROW=0|1]]
#
# SMX_NARROW=1: the softmax's narrow column mode (the BCU-1525's build, platform
# kernels.vectorop.smx_narrow; doc/plans/CONV8_WIDE_PLAN.md §9).
#
# <driver dir> holds VectorOPKernel8_v1_0/ (gen_driver.py --out <driver dir>).
# Output: ./VectorOPKernel8_ip (IP repository root) and ./VectorOPKernel8_ip.zip.
# ---------------------------------------------------------------------------
set root    [file normalize [lindex $argv 0]]
set drvroot [file normalize [lindex $argv 1]]
set part    [expr {[llength $argv] > 2 ? [lindex $argv 2] : "xck26-sfvc784-2LV-c"}]
set narrow  0
foreach a [lrange $argv 3 end] {
  if {![regexp {^SMX_NARROW=([01])$} $a -> narrow]} { error "package_ip.tcl: '$a' is not SMX_NARROW=0|1" }
}
set ipdir   [file normalize ./VectorOPKernel8_ip]

file delete -force $ipdir ./proj ./VectorOPKernel8_ip.zip
source $root/syn/rtl_files.tcl

create_project -force pkg ./proj -part $part
add_files -norecurse $rtl_files
set_property file_type SystemVerilog [get_files -of_objects [get_filesets sources_1] *.sv]
set_property top VectorOPKernel8 [current_fileset]
update_compile_order -fileset sources_1

ipx::package_project -root_dir $ipdir -vendor xilinx.com -library hls \
    -taxonomy /VITIS_HLS_IP -import_files -set_current true
set core [ipx::current_core]
set_property name         VectorOPKernel8 $core
set_property version      1.0 $core
set_property display_name VectorOPKernel8 $core
set_property description  "The 8-bit build's element-wise vector kernel (SystemVerilog RTL): the RTL\
 VectorOPKernel's Q8.8 ops and an int8 mode (INT8_PLAN 10.4); 128-bit gmem0/1/2" $core
set_property supported_families {zynquplus Production virtexuplus Production} $core
set_property core_revision 2 $core

# The configuration, then every parameter read only (the interface widths are fixed by the
# RTL: the HLS parameter names).
foreach {n v} [list SMX_NARROW $narrow] {
  set up [ipx::get_user_parameters $n -of_objects $core]
  if {$up eq ""} { error "package_ip.tcl: VectorOPKernel8 has no parameter $n" }
  set_property value $v $up
  set hp [ipx::get_hdl_parameters $n -of_objects $core]
  if {$hp ne ""} { set_property value $v $hp }
}
foreach p [ipx::get_user_parameters -of_objects $core] {
  set_property enablement_value false $p
}
puts "INFO: VectorOPKernel8 SMX_NARROW $narrow"

# Like the HLS export: *USER ports exist in the HDL but are hidden unless
# C_M_AXI_GMEMn_ENABLE_USER_PORTS is set (inputs then read 0); ID ports stay.
foreach g {GMEM0 GMEM1 GMEM2} {
  set gl [string tolower $g]
  foreach {pn def} [list ENABLE_USER_PORTS false ENABLE_ID_PORTS true] {
    set up [ipx::add_user_parameter C_M_AXI_${g}_$pn $core]
    set_property value_resolve_type user $up
    set_property value_format bool $up
    set_property value $def $up
    set_property enablement_value false $up
  }
  foreach ch {AWUSER WUSER ARUSER RUSER BUSER} {
    set port [ipx::get_ports m_axi_${gl}_$ch -of_objects $core]
    set_property enablement_dependency "\$C_M_AXI_${g}_ENABLE_USER_PORTS = 1" $port
    if {[get_property direction $port] eq "in"} { set_property driver_value 0 $port }
  }
}

# Clock / reset / interrupt ----------------------------------------------------------
foreach bi {s_axi_ctrl m_axi_gmem0 m_axi_gmem1 m_axi_gmem2} {
  ipx::associate_bus_interfaces -busif $bi -clock ap_clk $core
}
# m_axi properties, the HLS export's values (vo8_pkg RD_BURST / RD_OUTS / WR_BURST
# / WR_OUTS): the block design sizes each crossbar slot's acceptance from the
# outstanding counts and leaves out the unused direction.  Without them a port
# is taken as read-write with 2 outstanding bursts, which throttles reads.
foreach {g mode rb wb} {gmem0 READ_ONLY 64 16  gmem1 READ_ONLY 64 16  gmem2 WRITE_ONLY 16 256} {
  set bi [ipx::get_bus_interfaces m_axi_$g -of_objects $core]
  foreach {n v} [list NUM_READ_OUTSTANDING 16 NUM_WRITE_OUTSTANDING 16 \
                      MAX_READ_BURST_LENGTH $rb MAX_WRITE_BURST_LENGTH $wb MAX_BURST_LENGTH 256 \
                      PROTOCOL AXI4 READ_WRITE_MODE $mode HAS_BURST 0 \
                      SUPPORTS_NARROW_BURST 0 ADDR_WIDTH 64] {
    set bp [ipx::get_bus_parameters $n -of_objects $bi]
    if {$bp eq ""} { set bp [ipx::add_bus_parameter $n $bi] }
    set_property value $v $bp
  }
}
set rst [ipx::get_bus_interfaces ap_rst_n -of_objects $core]
set pol [ipx::get_bus_parameters POLARITY -of_objects $rst]
if {$pol eq ""} { set pol [ipx::add_bus_parameter POLARITY $rst] }
set_property value ACTIVE_LOW $pol
set irq [ipx::get_bus_interfaces interrupt -of_objects $core]
if {$irq ne ""} {
  set sens [ipx::get_bus_parameters SENSITIVITY -of_objects $irq]
  if {$sens eq ""} { set sens [ipx::add_bus_parameter SENSITIVITY $irq] }
  set_property value LEVEL_HIGH $sens
}

# Register block --------------------------------------------------------------------------
foreach mm [ipx::get_memory_maps -of_objects $core] { ipx::remove_memory_map [get_property name $mm] $core }
set mm [ipx::add_memory_map s_axi_ctrl $core]
set_property slave_memory_map_ref s_axi_ctrl [ipx::get_bus_interfaces s_axi_ctrl -of_objects $core]
set blk [ipx::add_address_block Reg $mm]
set_property range 65536 $blk
set_property width 32 $blk
set_property usage register $blk
set_property access read-write $blk

# Master address spaces (names as in the HLS export) ----------------------------------------
foreach as [ipx::get_address_spaces -of_objects $core] { ipx::remove_address_space [get_property name $as] $core }
foreach g {gmem0 gmem1 gmem2} {
  set as [ipx::add_address_space Data_m_axi_$g $core]
  set_property range 16E $as
  set_property width 64 $as
  set_property master_address_space_ref Data_m_axi_$g \
      [ipx::get_bus_interfaces m_axi_$g -of_objects $core]
}

# Software driver ----------------------------------------------------------------------------
set drv $drvroot/VectorOPKernel8_v1_0
if {![file isdirectory $drv]} {
  error "no driver at $drv (run scripts/gen_driver.py --out $drvroot)"
}
file mkdir $ipdir/drivers
file copy -force $drv $ipdir/drivers/
set fg [ipx::add_file_group -type software_driver {} $core]
foreach f [lsort [glob -directory $ipdir/drivers/VectorOPKernel8_v1_0 -tails data/* src/*]] {
  set rel drivers/VectorOPKernel8_v1_0/$f
  set fo [ipx::add_file $rel $fg]
  switch -glob $f {
    *.mdd  { set_property type mdd $fo }
    *.tcl  { set_property type tclSource $fo }
    *.c    { set_property type cSource $fo }
    *.h    { set_property type cSource $fo }
    default { set_property type unknown $fo }
  }
}
puts "INFO: packaged the driver from $drv"

ipx::create_xgui_files $core
ipx::update_checksums $core
ipx::check_integrity $core
ipx::save_core $core
ipx::archive_core ./VectorOPKernel8_ip.zip $core
puts "RESULT packaged [get_property vlnv $core] -> $ipdir"
