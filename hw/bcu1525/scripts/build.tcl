# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0
#
# BCU-1525 bitstream build (doc/plans/BCU1525_PLAN.md §3.1): a fresh Vivado project, the block design of bd.tcl (with
# the command sequencer, doc/plans/BCU1525_SEQ_PLAN.md), the constraints of the channels built, synthesis,
# implementation, the bitstream.
#
#   vivado -mode batch -source build.tcl -tclargs -ip-repo DIR [options]
#
#   -kernels int16|i8   the kernel set (default int16)
#   -part P             the FPGA part (default xcvu9p-fsgd2104-2LV-e: VCCINT 0.72 V, the card's measured 0.79 V lies
#                       above it; -2L-e: 0.85 V, Gen3 x16 and faster memory, BCU1525_PLAN §1)
#   -mhz F              the kernel clock (default at 0.72 V 200 for int16, 214.286 for i8; at 0.85 V 250 and 285.714,
#                       the KV260 builds')
#   -channels 0,1,2,3   the DDR4 channels built (default all four at 0.72 V; 1,2,3 at 0.85 V, where J14's 32 GB
#                       module doesn't calibrate at DDR4-2133, BCU1525_PLAN §1)
#   -dimm C=PART        the memory part in channel C (repeatable; default the modules of BCU1525_PLAN §1)
#   -ip-repo DIR        the kernels' packaged IPs (<build>/rtl_ip of a build configured for the platform)
#   -out DIR            outputs and the project (default ./bcu1525_<set>)
#   -jobs N             synthesis jobs (default 2: two DDR4 controllers' syntheses at once; four ran a 46 GB PC
#                       out of memory)
#   -impl-jobs N        implementation jobs (default 4)
#   -strategy S         implementation strategy (default Performance_ExplorePostRoutePhysOpt)
#   -bd-only            stop after the block design: validate it and write the address map
#
# Outputs in -out: bcu1525_<set>.bit / .bin, bitstream_id.txt (the first 12 hex digits of the .bin's SHA-256),
# address_map.txt, timing_summary.rpt, utilization.rpt.  Exit status 1 when timing is not met (the bitstream is
# still written).

set hw [file dirname [file dirname [file normalize [info script]]]]
source [file join $hw scripts bd.tcl]

array set opt {-kernels int16 -part xcvu9p-fsgd2104-2LV-e -mhz {} -channels {} -ip-repo {} -out {} -jobs 2 -impl-jobs 4
               -strategy Performance_ExplorePostRoutePhysOpt -bd-only 0}
set dimms {}
for {set i 0} {$i < [llength $argv]} {incr i} {
    set a [lindex $argv $i]
    switch -- $a {
        -bd-only { set opt(-bd-only) 1 }
        -dimm { lappend dimms [lindex $argv [incr i]] }
        default {
            if {![info exists opt($a)]} { error "build.tcl: unknown option '$a'" }
            set opt($a) [lindex $argv [incr i]]
        }
    }
}
set kset $opt(-kernels)
set lowv [string match {*-2LV-*} $opt(-part)]
if {$opt(-mhz) eq ""} {
    set opt(-mhz) [expr {$lowv ? ($kset eq "i8" ? 214.286 : 200) : ($kset eq "i8" ? 285.714 : 250)}]
}
if {$opt(-channels) eq ""} { set opt(-channels) [expr {$lowv ? "0,1,2,3" : "1,2,3"}] }
set channels [split $opt(-channels) ,]
foreach d $dimms {
    if {![regexp {^([0-3])=(\S+)$} $d -> c part]} { error "build.tcl: -dimm C=PART, not '$d'" }
    dict set bcu::dimm $c $part
}
if {$opt(-out) eq ""} { set opt(-out) [file join [pwd] bcu1525_$kset] }
set out [file normalize $opt(-out)]
if {$opt(-ip-repo) eq ""} { error "build.tcl: -ip-repo DIR (the kernels' packaged IPs) is required" }
file mkdir $out

create_project bcu1525 [file join $out vivado] -part $opt(-part) -force
set_property ip_repo_paths [list [file normalize $opt(-ip-repo)]] [current_project]
update_ip_catalog
add_files -norecurse [file join $hw rtl bcu_status.v]
# the command sequencer (doc/plans/BCU1525_SEQ_PLAN.md): its block-design wrapper and the module
foreach f {bcu_seq_bd.v bcu_seq.sv bcu_seq_arb.sv bcu_seq_fetch.sv bcu_seq_trace.sv} {
    add_files -norecurse [file join $hw rtl $f]
}
add_files -fileset constrs_1 -norecurse [file join $hw constraints bcu1525.xdc]
foreach c [lsort -integer -unique $channels] {
    add_files -fileset constrs_1 -norecurse [file join $hw constraints ddr4_c$c.xdc]
}
update_compile_order -fileset sources_1

bcu::create_bd $kset $channels $opt(-mhz) $hw
validate_bd_design
save_bd_design
set fp [open [file join $out address_map.txt] w]
puts $fp [bcu::address_map]
close $fp
puts [bcu::address_map]
make_wrapper -files [get_files bd.bd] -top
set wrapper [glob [file join $out vivado bcu1525.gen sources_1 bd bd hdl bd_wrapper.v]]
add_files -norecurse $wrapper
# A17 only where the channel's module has 18 row address bits (the 64 GB RDIMMs): the port is then 18 bits wide
set fp [open $wrapper]; set wtext [read $fp]; close $fp
foreach c [lsort -integer -unique $channels] {
    if {[regexp "\\\[17:0\\\]ddr4_c${c}_adr;" $wtext]} {
        add_files -fileset constrs_1 -norecurse [file join $hw constraints ddr4_c${c}_a17.xdc]
        puts "ddr4_c$c: A17 constrained (18 address bits)"
    }
}
set_property top bd_wrapper [current_fileset]
update_compile_order -fileset sources_1
if {$opt(-bd-only)} { puts "BD ONLY: done"; return }

launch_runs synth_1 -jobs $opt(-jobs)
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} { error "build.tcl: synthesis failed" }
set_property strategy $opt(-strategy) [get_runs impl_1]
set_property STEPS.WRITE_BITSTREAM.ARGS.BIN_FILE true [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs $opt(-impl-jobs)
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "build.tcl: implementation failed" }

open_run impl_1
report_timing_summary -max_paths 20 -file [file join $out timing_summary.rpt]
report_utilization -file [file join $out utilization.rpt]
set wns [get_property SLACK [get_timing_paths -delay_type max]]
set whs [get_property SLACK [get_timing_paths -delay_type min]]
set dir [get_property DIRECTORY [get_runs impl_1]]
file copy -force [glob [file join $dir *.bit]] [file join $out bcu1525_$kset.bit]
file copy -force [glob [file join $dir *.bin]] [file join $out bcu1525_$kset.bin]
set id [string range [lindex [exec sha256sum [file join $out bcu1525_$kset.bin]] 0] 0 11]
set fp [open [file join $out bitstream_id.txt] w]
puts $fp $id
close $fp
set met [expr {$wns >= 0 && $whs >= 0}]
puts "TIMING: WNS $wns WHS $whs [expr {$met ? {met} : {NOT MET}}]"
puts "BITSTREAM: [file join $out bcu1525_$kset.bit] (id $id)"
if {!$met} { exit 1 }
