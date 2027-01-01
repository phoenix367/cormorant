# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

# ---------------------------------------------------------------------------
# synth_ooc.tcl — out-of-context synthesis, placement and routing of the
# 8-bit ConvKernel (ConvKernel8) on the KV260 part, for utilisation and
# timing reports.
#
#   vivado -mode batch -source syn/synth_ooc.tcl -tclargs <kernel dir> [period_ns] [part] [NAME=VALUE ...]
#
# NAME=VALUE sets a parameter of ConvKernel8 (the card's configuration: XB=64
# NPIX=4 PBANK=1, doc/plans/CONV8_WIDE_PLAN.md); SLR=n places the kernel in
# that SLR of a multi-SLR part (a pblock), as the card's block design does.
#
# Reports land in the current directory (make synth_conv_rtl ->
# <build>/kernels/conv_rtl/synth/).
# ---------------------------------------------------------------------------
set root   [file normalize [lindex $argv 0]]
set period [expr {[llength $argv] > 1 ? [lindex $argv 1] : 3.333}]
set part   [expr {[llength $argv] > 2 ? [lindex $argv 2] : "xck26-sfvc784-2LV-c"}]
set gen    {}
set slr    ""
foreach a [lrange $argv 3 end] {
    if {[regexp {^SLR=(\d+)$} $a -> n]} { set slr $n } else { lappend gen -generic $a }
}

source $root/syn/rtl_files.tcl
read_verilog -sv $rtl_files

synth_design -top ConvKernel8 -part $part -mode out_of_context \
             -flatten_hierarchy rebuilt -directive PerformanceOptimized {*}$gen

create_clock -name ap_clk -period $period [get_ports ap_clk]
if {$slr ne ""} {
    create_pblock pb_kernel
    resize_pblock pb_kernel -add SLR$slr
    add_cells_to_pblock pb_kernel -top
}

report_utilization -file utilization_synth.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file utilization_synth_hier.rpt

opt_design
place_design -directive ExtraTimingOpt
phys_opt_design
route_design
phys_opt_design

report_utilization -file utilization.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file utilization_hier.rpt
report_timing_summary -max_paths 20 -file timing.rpt
# one path per endpoint, the 400 worst: every path family, not only the worst one
report_timing -max_paths 400 -nworst 1 -unique_pins -sort_by slack -file timing_paths.rpt
report_design_analysis -logic_level_distribution -file logic_levels.rpt

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "RESULT period=${period}ns WNS=${wns}ns Fmax~[format %.1f [expr {1000.0 / ($period - $wns)}]]MHz"
