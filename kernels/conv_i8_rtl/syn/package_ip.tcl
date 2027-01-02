# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# package_ip.tcl — packages ConvKernel8, the 8-bit ConvKernel
# (doc/plans/INT8_PLAN.md §10.3), as a Vivado IP for the 8-bit block design:
#
#   VLNV            xilinx.com:hls:ConvKernel8:1.0
#   interfaces      s_axi_ctrl (64 KiB register block "Reg"), m_axi_gmem0..3
#                   (x, weight, bias, y; address spaces Data_m_axi_gmem0..3,
#                   64-bit; the HLS export's bus parameters), ap_clk,
#                   ap_rst_n (active low), interrupt (level high)
#   drivers         ConvKernel8_v1_0, written by scripts/gen_driver.py (the
#                   API of the HLS-style ConvKernel driver, xconvkernel8)
#
#   vivado -mode batch -source syn/package_ip.tcl \
#          -tclargs <kernel dir> <driver dir> [part] [NAME=VALUE ...]
#
# NAME=VALUE sets a parameter of ConvKernel8 in the packaged IP: XB, NPIX, PBANK,
# CBAL (doc/plans/CONV8_WIDE_PLAN.md §3; the card: XB=64 NPIX=4 PBANK=1 CBAL=1,
# CMake passes the platform's kernels.conv values); gmem0 / gmem1 / gmem3 are
# 8 XB bits wide, gmem2 (bias) 128.
#
# <driver dir> holds ConvKernel8_v1_0/ (gen_driver.py --out <driver dir>).
# Output: ./ConvKernel8_ip (IP repository root) and ./ConvKernel8_ip.zip.
# ---------------------------------------------------------------------------
set root    [file normalize [lindex $argv 0]]
set drvroot [file normalize [lindex $argv 1]]
set part    [expr {[llength $argv] > 2 ? [lindex $argv 2] : "xck26-sfvc784-2LV-c"}]
array set cfg {XB 16 NPIX 2 PBANK 0 CBAL 0}
foreach a [lrange $argv 3 end] {
  if {![regexp {^(XB|NPIX|PBANK|CBAL)=(\d+)$} $a -> n v]} { error "package_ip.tcl: '$a' is not XB|NPIX|PBANK|CBAL=<n>" }
  set cfg($n) $v
}
if {[lsearch {16 32 64} $cfg(XB)] < 0 || [lsearch {2 4} $cfg(NPIX)] < 0 || $cfg(PBANK) > 1 || $cfg(CBAL) > 1} {
  error "package_ip.tcl: XB $cfg(XB) NPIX $cfg(NPIX) PBANK $cfg(PBANK) CBAL $cfg(CBAL) is not a configuration of ConvKernel8"
}
set ipdir   [file normalize ./ConvKernel8_ip]

file delete -force $ipdir ./proj ./ConvKernel8_ip.zip
source $root/syn/rtl_files.tcl

create_project -force pkg ./proj -part $part
add_files -norecurse $rtl_files
set_property file_type SystemVerilog [get_files -of_objects [get_filesets sources_1] *.sv]
set_property top ConvKernel8 [current_fileset]
update_compile_order -fileset sources_1

ipx::package_project -root_dir $ipdir -vendor xilinx.com -library hls \
    -taxonomy /VITIS_HLS_IP -import_files -set_current true
set core [ipx::current_core]
set_property name         ConvKernel8 $core
set_property version      1.0 $core
set_property display_name ConvKernel8 $core
set_property description  "8-bit 2-D convolution kernel (SystemVerilog RTL): int8 (or blocked int8, or int16) weights,\
 int8 (blocked) or int16 x, per-channel bias and shift, int8 or int16 y; gmem0 / gmem1 / gmem3 [expr {8 * $cfg(XB)}] bits,\
 gmem2 128" $core
set_property supported_families {zynquplus Production virtexuplus Production} $core
set_property core_revision 1 $core

# The configuration (XB, NPIX, PBANK, CBAL and the data widths that follow from XB),
# then every parameter read only: the interface widths are the packaged ones.
set dw [expr {8 * $cfg(XB)}]
foreach {n v} [list XB $cfg(XB) NPIX $cfg(NPIX) PBANK $cfg(PBANK) CBAL $cfg(CBAL) \
                    C_M_AXI_GMEM0_DATA_WIDTH $dw C_M_AXI_GMEM1_DATA_WIDTH $dw C_M_AXI_GMEM3_DATA_WIDTH $dw] {
  set up [ipx::get_user_parameters $n -of_objects $core]
  if {$up eq ""} { error "package_ip.tcl: ConvKernel8 has no parameter $n" }
  set_property value $v $up
  set hp [ipx::get_hdl_parameters $n -of_objects $core]
  if {$hp ne ""} { set_property value $v $hp }
}
foreach p [ipx::get_user_parameters -of_objects $core] {
  set_property enablement_value false $p
}
puts "INFO: ConvKernel8 XB $cfg(XB) NPIX $cfg(NPIX) PBANK $cfg(PBANK) CBAL $cfg(CBAL), gmem0 / gmem1 / gmem3 $dw bits"

# Like the HLS export: *USER ports exist in the HDL but are hidden unless
# C_M_AXI_GMEMn_ENABLE_USER_PORTS is set (inputs then read 0); ID ports stay.
foreach g {GMEM0 GMEM1 GMEM2 GMEM3} {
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
foreach bi {s_axi_ctrl m_axi_gmem0 m_axi_gmem1 m_axi_gmem2 m_axi_gmem3} {
  ipx::associate_bus_interfaces -busif $bi -clock ap_clk $core
}
# m_axi properties, the HLS export's values (cv8_pkg *_BURST / *_OUTS; gmem1's
# G1_OUTS: since the x stream it also carries half of a GEMV's x): the block
# design sizes each crossbar slot's acceptance from the outstanding counts and
# leaves out the unused direction.  Without them a port is taken as read-write
# with 2 outstanding bursts, which throttles reads.
foreach {g mode ro wo rb wb} {gmem0 READ_ONLY 16 16 16 16   gmem1 READ_ONLY 16 16 128 16
                               gmem2 READ_ONLY 2 16 256 16  gmem3 WRITE_ONLY 16 8 16 64} {
  set bi [ipx::get_bus_interfaces m_axi_$g -of_objects $core]
  foreach {n v} [list NUM_READ_OUTSTANDING $ro NUM_WRITE_OUTSTANDING $wo \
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
foreach g {gmem0 gmem1 gmem2 gmem3} {
  set as [ipx::add_address_space Data_m_axi_$g $core]
  set_property range 16E $as
  set_property width 64 $as
  set_property master_address_space_ref Data_m_axi_$g \
      [ipx::get_bus_interfaces m_axi_$g -of_objects $core]
}

# Software driver ----------------------------------------------------------------------------
set drv $drvroot/ConvKernel8_v1_0
if {![file isdirectory $drv]} {
  error "no driver at $drv (run scripts/gen_driver.py --out $drvroot)"
}
file mkdir $ipdir/drivers
file copy -force $drv $ipdir/drivers/
set fg [ipx::add_file_group -type software_driver {} $core]
foreach f [lsort [glob -directory $ipdir/drivers/ConvKernel8_v1_0 -tails data/* src/*]] {
  set rel drivers/ConvKernel8_v1_0/$f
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
ipx::archive_core ./ConvKernel8_ip.zip $core
puts "RESULT packaged [get_property vlnv $core] -> $ipdir"
