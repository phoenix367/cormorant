# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0
#
# The BCU-1525 block design (doc/plans/BCU1525_PLAN.md §3.1), sourced by build.tcl.  bcu::create_bd builds the design
# "bd" in the current project:
#  - XDMA PCIe (GTY quad 227) at 250 MHz (axi_aclk), two H2C and two C2H channels, BAR0 a 1 MB AXI-Lite window, the
#    kernels' interrupts on usr_irq_req (bit = BAR0 slot - 1) while the sequencer doesn't own them, the sequencer's on
#    bit 5: on the 0.72 V part (-2LV, the card's VCCINT) Gen2 x16 with AXI-MM 256 bits, the most the IP allows there;
#    on the 0.85 V part Gen3 x16, 512 bits;
#  - one DDR4 controller per channel built (72 bits with ECC): channel c at c << 36 (a 64 GB window; a 32 GB module
#    fills its lower half) for the XDMA and every kernel master, through one SmartConnect; a controller on another
#    SLR than the PCIe block sits behind an SLR-crossing register slice;
#  - with channels 0 .. 2^k - 1 (k 1 or 2; layout 3) the interleaved window at 1 << 38: its 4 KiB pages round robin
#    over the channels, through an address permutation on every memory master (rtl/bcu_mem_alias.v,
#    doc/plans/CONV8_WIDE_PLAN.md §7);
#  - the kernels of one set (int16: VectorOP, Matmul, Conv, Pool, RowOps; i8: the four 8-bit ones) on a kernel clock
#    from an MMCM fed by axi_aclk; the MMCM's second output, 100 MHz, clocks SYSMON (at 250 MHz its port fails 0.72 V);
#  - the command sequencer (rtl/bcu_seq_bd.v, doc/plans/BCU1525_SEQ_PLAN.md): between ic_lite and every kernel's
#    control port, reading its programs from card memory;
#  - BAR0: ID and status, the kernels' control blocks, SYSMON, a UART, the controllers' ECC registers, the sequencer.

namespace eval bcu {
    # the modules installed (BCU1525_PLAN §1), channel -> memory part; build.tcl -dimm C=PART overrides one
    variable dimm [dict create 0 M393A4K40CB2 1 M393A8G40AB2 2 MTA72ASS8G72LZ 3 M393A4K40CB2]
    # 1: the channel's controller is on another SLR than the PCIe block (SLR1)
    variable slr_cross [dict create 0 1 1 0 2 0 3 1]
    # BAR0 slot -> kernel, in the KV260's order (0xA000_0000 ...)
    variable kernels [dict create \
        int16 {1 VectorOPKernel 2 MatmulKernel 3 ConvKernel 4 PoolingKernel 5 RowOpsKernel} \
        i8    {1 VectorOPKernel8 3 ConvKernel8 4 PoolingKernel8 5 RowOpsKernel8}]
    # the design ID: 0xBC15 | layout version | channel mask | kernel set; layout 2: the sequencer at BAR0 0xC0000 and
    # on usr_irq bit 5 (BCU1525_SEQ_PLAN §4); layout 3: and the interleaved window at 1 << 38 over every channel
    # (built with channels 0 .. 2^k - 1, k 1 or 2; other channel sets stay at layout 2)
    variable set_code [dict create int16 0x16 i8 0x08]
    variable layout_version 3
    variable n_irq 6
    # 1 on the 0.72 V part (xcvu9p-...-2LV-e): the DDR4 and PCIe IP allow slower settings there (create_bd sets it)
    variable lowv 0
}

# the DDR4 IP settings of a memory part
proc bcu::ddr4_config {part hwdir} {
    variable lowv
    # at 0.72 V the IP takes dual-rank RDIMMs only up to DDR4-1866 (1071 ps; input 3332 ps, the board's 300 MHz) and
    # the LRDIMM up to 2133 (938 ps; input 3335 ps)
    set rdimm_clk [expr {$lowv ? {CONFIG.C0.DDR4_TimePeriod 1071 CONFIG.C0.DDR4_InputClockPeriod 3332}
                               : {CONFIG.C0.DDR4_TimePeriod 938 CONFIG.C0.DDR4_InputClockPeriod 3335}}]
    set lrdimm_clk [expr {$lowv ? {CONFIG.C0.DDR4_TimePeriod 938 CONFIG.C0.DDR4_InputClockPeriod 3335}
                                : {CONFIG.C0.DDR4_TimePeriod 833 CONFIG.C0.DDR4_InputClockPeriod 3332}}]
    switch -- $part {
        M393A8G40AB2 {
            # Samsung 64 GB RDIMM (2Rx4, 16 Gb chips): not in Vivado's list, so a custom part (mem/); DDR4-2133 at
            # 0.85 V, the fastest it validates at on this speed grade; the board's 300 MHz clock as the nearest period
            # the IP accepts with a 938 ps memory clock
            return [concat [list CONFIG.C0.DDR4_MemoryType {RDIMMs} CONFIG.C0.DDR4_isCustom {true} \
                CONFIG.C0.DDR4_CustomParts [file join $hwdir mem M393A8G40AB2.csv] \
                CONFIG.C0.DDR4_MemoryPart {M393A8G40AB2-2133}] $rdimm_clk]
        }
        M393A4K40CB2 {
            # Samsung 32 GB RDIMM (2Rx4, 8 Gb chips, DDR4-2666): not in Vivado's list; Micron's MTA36ASF4G72PZ-2G3 has
            # its geometry (17 row, 10 column, 2 bank and 2 bank-group bits).  DDR4-2133 at 0.85 V: the IP takes a
            # dual-rank RDIMM on this speed grade only at 938-1600 ps.  In J14 / J12 it calibrates only at 1866
            return [concat [list CONFIG.C0.DDR4_MemoryType {RDIMMs} CONFIG.C0.DDR4_MemoryPart {MTA36ASF4G72PZ-2G3}] \
                $rdimm_clk]
        }
        MTA72ASS8G72LZ {
            # Micron 64 GB LRDIMM (4Rx4, 8 Gb chips): Vivado's -2G3 part, DDR4-2400 at 0.85 V
            return [concat [list CONFIG.C0.DDR4_MemoryType {LRDIMMs} CONFIG.C0.DDR4_MemoryPart {MTA72ASS8G72LZ-2G3}] \
                $lrdimm_clk]
        }
        default { error "bcu: no DDR4 settings for memory part '$part'" }
    }
}

# kset: int16 | i8; channels: a list of 0..3; mhz: the kernel clock; hwdir: hw/bcu1525
proc bcu::create_bd {kset channels mhz hwdir} {
    variable dimm
    variable slr_cross
    variable kernels
    variable set_code
    variable layout_version
    variable n_irq
    variable lowv
    if {![dict exists $kernels $kset]} { error "bcu: the kernel set is int16 or i8, not '$kset'" }
    set lowv [string match {*-2LV-*} [get_property PART [current_project]]]
    set channels [lsort -integer -unique $channels]
    foreach c $channels { if {$c < 0 || $c > 3} { error "bcu: channel $c: the card has C0..C3" } }
    if {![llength $channels]} { error "bcu: no DDR4 channel" }
    create_bd_design bd

    # --- PCIe
    set xdma [create_bd_cell -type ip -vlnv xilinx.com:ip:xdma:4.2 xdma_0]
    # 0.72 V: Gen3 x16 is refused, Gen2 x16 keeps the lanes (about 6.9 GB/s each way instead of 12)
    set gen [expr {$lowv ? {5.0_GT/s} : {8.0_GT/s}}]
    set dw [expr {$lowv ? {256_bit} : {512_bit}}]
    set_property -dict [list CONFIG.mode_selection {Advanced} CONFIG.pl_link_cap_max_link_width {X16} \
        CONFIG.pl_link_cap_max_link_speed $gen CONFIG.en_gt_selection {true} CONFIG.select_quad {GTY_Quad_227} \
        CONFIG.axi_data_width $dw CONFIG.axisten_freq {250} CONFIG.pf0_device_id {903F} \
        CONFIG.axilite_master_en {true} CONFIG.axilite_master_size {1} CONFIG.axilite_master_scale {Megabytes} \
        CONFIG.xdma_rnum_chnl {2} CONFIG.xdma_wnum_chnl {2} CONFIG.xdma_num_usr_irq $n_irq] $xdma
    set refbuf [create_bd_cell -type ip -vlnv xilinx.com:ip:util_ds_buf:2.2 refclk_buf]
    set_property CONFIG.C_BUF_TYPE {IBUFDSGTE} $refbuf
    create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:diff_clock_rtl:1.0 pcie_refclk
    set_property CONFIG.FREQ_HZ 100000000 [get_bd_intf_ports pcie_refclk]
    connect_bd_intf_net [get_bd_intf_ports pcie_refclk] [get_bd_intf_pins refclk_buf/CLK_IN_D]
    connect_bd_net [get_bd_pins refclk_buf/IBUF_OUT] [get_bd_pins xdma_0/sys_clk_gt]
    connect_bd_net [get_bd_pins refclk_buf/IBUF_DS_ODIV2] [get_bd_pins xdma_0/sys_clk]
    create_bd_port -dir I -type rst pcie_perstn
    set_property CONFIG.POLARITY ACTIVE_LOW [get_bd_ports pcie_perstn]
    connect_bd_net [get_bd_ports pcie_perstn] [get_bd_pins xdma_0/sys_rst_n]
    make_bd_intf_pins_external [get_bd_intf_pins xdma_0/pcie_mgt]
    set_property name pcie_mgt [get_bd_intf_ports pcie_mgt_0]
    set perst_inv [create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic:2.0 perst_inv]
    set_property -dict [list CONFIG.C_OPERATION {not} CONFIG.C_SIZE {1}] $perst_inv
    connect_bd_net [get_bd_ports pcie_perstn] [get_bd_pins perst_inv/Op1]
    set aclk [get_bd_pins xdma_0/axi_aclk]
    set arstn [get_bd_pins xdma_0/axi_aresetn]

    # --- the kernel clock: an MMCM on axi_aclk, a reset synchronised to it
    set kc [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:6.0 kernel_clk]
    set_property -dict [list CONFIG.PRIM_SOURCE {No_buffer} CONFIG.PRIM_IN_FREQ {250} \
        CONFIG.CLKOUT1_REQUESTED_OUT_FREQ $mhz CONFIG.CLKOUT2_USED {true} CONFIG.CLKOUT2_REQUESTED_OUT_FREQ {100} \
        CONFIG.USE_LOCKED {true} CONFIG.USE_RESET {true} CONFIG.RESET_TYPE {ACTIVE_LOW}] $kc
    connect_bd_net $aclk [get_bd_pins kernel_clk/clk_in1]
    connect_bd_net $arstn [get_bd_pins kernel_clk/resetn]
    set kclk [get_bd_pins kernel_clk/clk_out1]
    create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 kernel_rst
    connect_bd_net $kclk [get_bd_pins kernel_rst/slowest_sync_clk]
    connect_bd_net $arstn [get_bd_pins kernel_rst/ext_reset_in]
    connect_bd_net [get_bd_pins kernel_clk/locked] [get_bd_pins kernel_rst/dcm_locked]
    set krstn [get_bd_pins kernel_rst/peripheral_aresetn]
    # SYSMON's 100 MHz clock and its reset
    set sclk [get_bd_pins kernel_clk/clk_out2]
    create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 sysmon_rst
    connect_bd_net $sclk [get_bd_pins sysmon_rst/slowest_sync_clk]
    connect_bd_net $arstn [get_bd_pins sysmon_rst/ext_reset_in]
    connect_bd_net [get_bd_pins kernel_clk/locked] [get_bd_pins sysmon_rst/dcm_locked]
    puts "kernel_clk: requested $mhz MHz, MMCM M [get_property CONFIG.MMCM_CLKFBOUT_MULT_F $kc]\
          D [get_property CONFIG.MMCM_DIVCLK_DIVIDE $kc] O [get_property CONFIG.MMCM_CLKOUT0_DIVIDE_F $kc],\
          SYSMON's O2 [get_property CONFIG.MMCM_CLKOUT1_DIVIDE $kc] (100 MHz)"

    # --- the kernels
    set masters {}
    set irq_src [dict create]
    set lite {}
    foreach {slot name} [dict get $kernels $kset] {
        if {![llength [get_ipdefs -all xilinx.com:hls:${name}:1.0]]} {
            error "bcu: IP xilinx.com:hls:${name}:1.0 is not in the IP catalog (package it: make synthesize_<platform>)"
        }
        set k [create_bd_cell -type ip -vlnv xilinx.com:hls:${name}:1.0 ${name}_0]
        connect_bd_net $kclk [get_bd_pins ${name}_0/ap_clk]
        connect_bd_net $krstn [get_bd_pins ${name}_0/ap_rst_n]
        foreach m [lsort -dictionary [get_bd_intf_pins -of_objects $k -filter {MODE == Master}]] { lappend masters $m }
        dict set irq_src [expr {$slot - 1}] ${name}_0/interrupt
    }

    # --- the command sequencer: lane l = BAR0 slot l + 1.  The host reaches a kernel through the sequencer's s_host<l>
    # (passed through while the sequencer doesn't own the lane), the sequencer through m_kern<l>; it reads programs and
    # writes its trace through ic_mem, on the kernel clock like the kernels
    set lanes 0
    foreach {slot name} [dict get $kernels $kset] { set lanes [expr {$lanes | (1 << ($slot - 1))}] }
    create_bd_cell -type module -reference bcu_seq_bd seq
    set_property CONFIG.LANES $lanes [get_bd_cells seq]
    connect_bd_net $kclk [get_bd_pins seq/clk]
    connect_bd_net $krstn [get_bd_pins seq/rst_n]
    foreach {slot name} [dict get $kernels $kset] {
        set l [expr {$slot - 1}]
        connect_bd_intf_net [get_bd_intf_pins seq/m_kern$l] [get_bd_intf_pins ${name}_0/s_axi_ctrl]
        lappend lite [list seq/s_host$l [expr {$slot << 16}] 64K]
    }
    lappend masters [get_bd_intf_pins seq/m_mem]
    set kc5 [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 kirq_cat]
    set_property CONFIG.NUM_PORTS 5 $kc5

    # --- the DDR4 controllers, each with its 300 MHz board clock
    set ui {}
    foreach c $channels {
        set m [create_bd_cell -type ip -vlnv xilinx.com:ip:ddr4:2.2 ddr4_c$c]
        set_property -dict [concat [ddr4_config [dict get $dimm $c] $hwdir] [list CONFIG.C0.DDR4_DataWidth {72} \
            CONFIG.C0.DDR4_Ecc {true} CONFIG.C0.DDR4_AxiDataWidth {512} CONFIG.C0.DDR4_Slot {Single}]] $m
        make_bd_intf_pins_external [get_bd_intf_pins ddr4_c$c/C0_DDR4]
        set_property name ddr4_c$c [get_bd_intf_ports C0_DDR4_0]
        make_bd_intf_pins_external [get_bd_intf_pins ddr4_c$c/C0_SYS_CLK]
        set_property name sysclk_c$c [get_bd_intf_ports C0_SYS_CLK_0]
        set_property CONFIG.FREQ_HZ 300000000 [get_bd_intf_ports sysclk_c$c]
        connect_bd_net [get_bd_pins perst_inv/Res] [get_bd_pins ddr4_c$c/sys_rst]
        set inv [create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic:2.0 ui_rst_inv$c]
        set_property -dict [list CONFIG.C_OPERATION {not} CONFIG.C_SIZE {1}] $inv
        connect_bd_net [get_bd_pins ddr4_c$c/c0_ddr4_ui_clk_sync_rst] [get_bd_pins ui_rst_inv$c/Op1]
        connect_bd_net [get_bd_pins ui_rst_inv$c/Res] [get_bd_pins ddr4_c$c/c0_ddr4_aresetn]
        lappend ui [get_bd_pins ddr4_c$c/c0_ddr4_ui_clk]
        lappend lite [list ddr4_c$c/C0_DDR4_S_AXI_CTRL [expr {0x80000 + ($c << 16)}] 64K]
        puts "ddr4_c$c: [get_property CONFIG.C0.DDR4_MemoryPart $m] [get_property CONFIG.C0.DDR4_MemoryType $m]\
              [get_property CONFIG.C0.DDR4_TimePeriod $m] ps, CL [get_property CONFIG.C0.DDR4_CasLatency $m],\
              AXI [get_property CONFIG.C0.DDR4_AxiDataWidth $m] bits / [get_property CONFIG.C0.DDR4_AxiAddressWidth $m]\
              address bits[expr {[dict get $slr_cross $c] ? ", SLR crossing" : ""}]"
    }

    # --- card memory: the XDMA and every kernel master to every channel, each through its alias where the
    # interleaved window is built
    set ab [bcu::alias_bits $channels]
    set nsi [expr {1 + [llength $masters]}]
    set mem [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 ic_mem]
    set_property -dict [list CONFIG.NUM_SI $nsi CONFIG.NUM_MI [llength $channels] \
        CONFIG.NUM_CLKS [expr {2 + [llength $channels]}]] $mem
    set i 0
    foreach {m clk rst} [list [get_bd_intf_pins xdma_0/M_AXI] $aclk $arstn \
                             {*}[concat {*}[lmap m $masters {list $m $kclk $krstn}]]] {
        if {$ab} { set m [bcu::alias $m $clk $rst $ab $i $hwdir] }
        connect_bd_intf_net $m [get_bd_intf_pins [format ic_mem/S%02d_AXI $i]]
        incr i
    }
    connect_bd_net $aclk [get_bd_pins ic_mem/aclk]
    connect_bd_net $kclk [get_bd_pins ic_mem/aclk1]
    connect_bd_net $arstn [get_bd_pins ic_mem/aresetn]
    set i 0
    foreach c $channels {
        set mi [get_bd_intf_pins [format ic_mem/M%02d_AXI $i]]
        if {[dict get $slr_cross $c]} {
            set rs [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_register_slice:2.1 slr_rs$c]
            set_property -dict [list CONFIG.REG_AW {15} CONFIG.REG_AR {15} CONFIG.REG_W {15} CONFIG.REG_R {15} \
                CONFIG.REG_B {15} CONFIG.NUM_SLR_CROSSINGS {1}] $rs
            connect_bd_intf_net $mi [get_bd_intf_pins slr_rs$c/S_AXI]
            connect_bd_intf_net [get_bd_intf_pins slr_rs$c/M_AXI] [get_bd_intf_pins ddr4_c$c/C0_DDR4_S_AXI]
            connect_bd_net [lindex $ui $i] [get_bd_pins slr_rs$c/aclk]
            connect_bd_net [get_bd_pins ui_rst_inv$c/Res] [get_bd_pins slr_rs$c/aresetn]
        } else {
            connect_bd_intf_net $mi [get_bd_intf_pins ddr4_c$c/C0_DDR4_S_AXI]
        }
        connect_bd_net [lindex $ui $i] [get_bd_pins ic_mem/aclk[expr {$i + 2}]]
        incr i
    }

    # --- BAR0 blocks: ID, status, SYSMON, UART
    set chmask 0
    foreach c $channels { set chmask [expr {$chmask | (1 << $c)}] }
    set id [format 0xBC15%X%X%02X [expr {$ab ? $layout_version : min($layout_version, 2)}] $chmask \
        [dict get $set_code $kset]]
    set g [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 id_gpio]
    set_property -dict [list CONFIG.C_IS_DUAL {1} CONFIG.C_ALL_INPUTS {1} CONFIG.C_GPIO_WIDTH {32} \
        CONFIG.C_ALL_OUTPUTS_2 {1} CONFIG.C_GPIO2_WIDTH {32}] $g
    set idc [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 id_const]
    set_property -dict [list CONFIG.CONST_WIDTH {32} CONFIG.CONST_VAL $id] $idc
    connect_bd_net [get_bd_pins id_const/dout] [get_bd_pins id_gpio/gpio_io_i]
    set s [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 stat_gpio]
    set_property -dict [list CONFIG.C_IS_DUAL {1} CONFIG.C_ALL_INPUTS {1} CONFIG.C_GPIO_WIDTH {32} \
        CONFIG.C_ALL_INPUTS_2 {1} CONFIG.C_GPIO2_WIDTH {32}] $s
    set sm [create_bd_cell -type ip -vlnv xilinx.com:ip:system_management_wiz:1.3 sysmon]
    # VP / VN off: nothing drives the dedicated analog input (its IOSTANDARD constraint fails on an internal pin)
    set smcfg [list CONFIG.DCLK_FREQUENCY {100} CONFIG.SEQUENCER_MODE {Continuous} CONFIG.CHANNEL_ENABLE_VCCINT {true} \
        CONFIG.CHANNEL_ENABLE_VCCAUX {true} CONFIG.CHANNEL_ENABLE_VBRAM {true} CONFIG.CHANNEL_ENABLE_VP_VN {false}]
    # the other dies' temperatures (an SSI device's slave SYSMONs), where the IP offers them
    foreach p [list_property $sm -regexp {CONFIG\.CHANNEL_ENABLE_TEMPERATURE_SLAVE[0-9]_SSIT}] { lappend smcfg $p true }
    set_property -dict $smcfg $sm
    set on {}
    foreach p [lsort [list_property $sm -regexp {CONFIG\.CHANNEL_ENABLE_.*}]] {
        if {[get_property $p $sm]} { lappend on [string range $p 22 end] }
    }
    puts "sysmon: channels [join $on { }]"
    set ua [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_uartlite:2.0 uart]
    set_property CONFIG.C_BAUDRATE {115200} $ua
    make_bd_intf_pins_external [get_bd_intf_pins uart/UART]
    set_property name uart [get_bd_intf_ports UART_0]

    # AXI IIC on the board's shared I2C bus (iic_main: SCL BF20, SDA BF17), reached over PCIe at BAR0 0xD0000.  It
    # reads the board sensors behind the PCA9546 mux at 0x74 — the DIMMs' TSOD temperature sensors and the regulators'
    # telemetry — without the board controller.  The IIC pins and the mux reset (BF19) are constrained in bcu1525.xdc
    # by hand (no board_part is set); the interface is left external so the wrapper inserts the SCL / SDA IOBUFs.
    set iic [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_iic:2.1 iic]
    set_property CONFIG.IIC_FREQ_KHZ {100} $iic
    make_bd_intf_pins_external [get_bd_intf_pins iic/IIC]
    set_property name iic_main [get_bd_intf_ports IIC_0]
    # PCA9546 reset (active low): software bit gpio_out[1] through an inverter, so the reset is released at power-up
    # (the output register resets to 0) and can be pulsed to recover a wedged mux.
    set mb [create_bd_cell -type ip -vlnv xilinx.com:ip:xlslice:1.0 mux_bit]
    set_property -dict [list CONFIG.DIN_WIDTH {32} CONFIG.DIN_FROM {1} CONFIG.DIN_TO {1}] $mb
    set mi [create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic:2.0 mux_inv]
    set_property -dict [list CONFIG.C_OPERATION {not} CONFIG.C_SIZE {1}] $mi
    connect_bd_net [get_bd_pins id_gpio/gpio2_io_o] [get_bd_pins mux_bit/Din]
    connect_bd_net [get_bd_pins mux_bit/Dout] [get_bd_pins mux_inv/Op1]
    create_bd_port -dir O iic_mux_rst_n
    connect_bd_net [get_bd_pins mux_inv/Res] [get_bd_ports iic_mux_rst_n]

    set lite [concat [list [list id_gpio/S_AXI 0x0 4K] [list stat_gpio/S_AXI 0x1000 4K]] $lite \
        [list [list sysmon/S_AXI_LITE 0x60000 64K] [list uart/S_AXI 0x70000 64K] [list seq/s_ctrl 0xC0000 64K] \
              [list iic/S_AXI 0xD0000 64K]]]

    # status, interrupts, LEDs (rtl/bcu_status.v)
    create_bd_cell -type module -reference bcu_status status
    set_property CONFIG.N_IRQ $n_irq [get_bd_cells status]
    connect_bd_net $aclk [get_bd_pins status/clk]
    connect_bd_net [get_bd_pins xdma_0/user_lnk_up] [get_bd_pins status/lnk_up]
    connect_bd_net [get_bd_pins id_gpio/gpio2_io_o] [get_bd_pins status/gpio_out]
    connect_bd_net [get_bd_pins kernel_clk/locked] [get_bd_pins status/kclk_locked]
    connect_bd_net [get_bd_pins status/status] [get_bd_pins stat_gpio/gpio_io_i]
    connect_bd_net [get_bd_pins status/usr_access] [get_bd_pins stat_gpio/gpio2_io_i]
    connect_bd_net [get_bd_pins status/usr_irq_req] [get_bd_pins xdma_0/usr_irq_req]
    create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 zero
    set_property -dict [list CONFIG.CONST_WIDTH {1} CONFIG.CONST_VAL {0}] [get_bd_cells zero]
    set cc [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 calib_cat]
    set_property CONFIG.NUM_PORTS {4} $cc
    for {set c 0} {$c < 4} {incr c} {
        set src [expr {[lsearch $channels $c] >= 0 ? "ddr4_c$c/c0_init_calib_complete" : "zero/dout"}]
        connect_bd_net [get_bd_pins $src] [get_bd_pins calib_cat/In$c]
    }
    connect_bd_net [get_bd_pins calib_cat/dout] [get_bd_pins status/calib]
    # the kernels' lines into the sequencer; to the host (usr_irq bits 0-4) the ones it doesn't own, then its own
    for {set b 0} {$b < 5} {incr b} {
        set src [expr {[dict exists $irq_src $b] ? [dict get $irq_src $b] : "zero/dout"}]
        connect_bd_net [get_bd_pins $src] [get_bd_pins kirq_cat/In$b]
    }
    connect_bd_net [get_bd_pins kirq_cat/dout] [get_bd_pins seq/irq_in]
    set ic [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 irq_cat]
    set_property -dict [list CONFIG.NUM_PORTS 2 CONFIG.IN0_WIDTH 5 CONFIG.IN1_WIDTH 1] $ic
    connect_bd_net [get_bd_pins seq/kirq_host] [get_bd_pins irq_cat/In0]
    connect_bd_net [get_bd_pins seq/irq_host] [get_bd_pins irq_cat/In1]
    connect_bd_net [get_bd_pins irq_cat/dout] [get_bd_pins status/irq_in]
    create_bd_port -dir O -from 2 -to 0 led
    connect_bd_net [get_bd_pins status/led] [get_bd_ports led]
    # DDR4_RESET_GATE (active high: the DIMMs held in self-refresh) driven low
    create_bd_port -dir O ddr4_reset_gate
    connect_bd_net [get_bd_pins zero/dout] [get_bd_ports ddr4_reset_gate]

    # --- the BAR0 interconnect
    set lc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 ic_lite]
    set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI [llength $lite] \
        CONFIG.NUM_CLKS [expr {3 + [llength $channels]}]] $lc
    connect_bd_intf_net [get_bd_intf_pins xdma_0/M_AXI_LITE] [get_bd_intf_pins ic_lite/S00_AXI]
    set i 0
    foreach l $lite {
        connect_bd_intf_net [get_bd_intf_pins [format ic_lite/M%02d_AXI $i]] [get_bd_intf_pins [lindex $l 0]]
        incr i
    }
    connect_bd_net $aclk [get_bd_pins ic_lite/aclk]
    connect_bd_net $kclk [get_bd_pins ic_lite/aclk1]
    connect_bd_net $arstn [get_bd_pins ic_lite/aresetn]
    set i 2
    foreach u $ui { connect_bd_net $u [get_bd_pins ic_lite/aclk$i]; incr i }
    connect_bd_net $sclk [get_bd_pins ic_lite/aclk$i]
    foreach p {id_gpio/s_axi_aclk stat_gpio/s_axi_aclk uart/s_axi_aclk iic/s_axi_aclk} {
        connect_bd_net $aclk [get_bd_pins $p]
    }
    foreach p {id_gpio/s_axi_aresetn stat_gpio/s_axi_aresetn uart/s_axi_aresetn iic/s_axi_aresetn} {
        connect_bd_net $arstn [get_bd_pins $p]
    }
    connect_bd_net $sclk [get_bd_pins sysmon/s_axi_aclk]
    connect_bd_net [get_bd_pins sysmon_rst/peripheral_aresetn] [get_bd_pins sysmon/s_axi_aresetn]

    # --- addresses: BAR0 as above, each block placed by its own segment; the sequencer's m_kern<l> sees its kernel's
    # registers at 0; channel c at c << 36 for every master
    set bar0 [get_bd_addr_spaces xdma_0/M_AXI_LITE]
    foreach l $lite {
        lassign $l intf off rng
        set seg [get_bd_addr_segs -of_objects [get_bd_intf_pins $intf]]
        if {[llength $seg] != 1} { error "bcu: $intf has [llength $seg] address blocks, not one" }
        assign_bd_address -target_address_space $bar0 -offset [format 0x%X $off] -range $rng $seg
    }
    foreach {slot name} [dict get $kernels $kset] {
        assign_bd_address -target_address_space [get_bd_addr_spaces seq/m_kern[expr {$slot - 1}]] -offset 0x0 \
            -range 64K [get_bd_addr_segs -of_objects [get_bd_intf_pins ${name}_0/s_axi_ctrl]]
    }
    assign_bd_address
    # the channels first out of the way (assign_bd_address packs them from 0), then to c << 36
    foreach pass {0 1} {
        foreach seg [get_bd_addr_segs -regexp {.*/SEG_ddr4_c[0-3]_C0_DDR4_ADDRESS_BLOCK}] {
            regexp {SEG_ddr4_c([0-3])_} [get_property NAME $seg] -> c
            set_property offset [format 0x%X [expr {($c + 8 * (1 - $pass)) << 36}]] $seg
        }
    }
    # a master behind an alias sees the alias's slave port: the channels' windows and the interleaved one, 512 GiB
    foreach seg [get_bd_addr_segs -regexp {.*/SEG_mem_alias[0-9]+_reg0}] {
        set_property range 512G $seg
        set_property offset 0x0 $seg
    }
    foreach sp [get_bd_addr_spaces] {
        foreach seg [get_bd_addr_segs -of_objects $sp] {
            set n [get_property NAME $seg]
            # a master's segments only (SEG_<cell>_<block>; the slaves' own maps list theirs too)
            if {![string match SEG_* $n] || [regexp {^SEG_ddr4_c([0-3])_C0_DDR4_ADDRESS_BLOCK$} $n]
                || [regexp {^SEG_mem_alias[0-9]+_reg0$} $n]} {
                continue
            } elseif {[string match */M_AXI_LITE $sp] || [string match */m_kern* $sp]} {
                # placed above
                continue
            } else {
                error "bcu: address segment $n in $sp is neither card memory nor BAR0"
            }
        }
    }
    puts "design ID $id: kernels $kset at $mhz MHz, channels $channels, PCIe $gen x16 ($dw), VCCINT [expr {$lowv ? 0.72 : 0.85}] V"
}

# k for channels 0 .. 2^k - 1 (k 1 or 2): the interleaved window's channel bits; 0: no window
proc bcu::alias_bits {channels} {
    foreach k {2 1} {
        if {$channels eq [lrange {0 1 2 3} 0 [expr {(1 << $k) - 1}]]} { return $k }
    }
    return 0
}

# master interface pin m (clock clk, reset rst) behind its interleaved alias mem_alias<i>: returns the alias's master
# pin (the alias registers AW and AR: a register slice with the address remapped on the way in).  A
# module reference's interface parameters are read-only, so the alias is a copy of rtl/bcu_mem_alias.v per set of
# m's declarations (READ_WRITE_MODE, the outstanding counts, ...), which its m_axi repeats: ic_mem sizes its buffers
# and ID tracking from them, and gives each slot 2 without (the RTL kernels' m_axi bus parameters)
proc bcu::alias {m clk rst bits i hwdir} {
    set cfg {}
    set tag {}
    foreach {k abbr} {READ_WRITE_MODE {} NUM_READ_OUTSTANDING r NUM_WRITE_OUTSTANDING w MAX_BURST_LENGTH b
                      NUM_READ_THREADS tr NUM_WRITE_THREADS tw} {
        set v [get_property CONFIG.$k $m]
        lappend cfg "$k $v"
        lappend tag [expr {$abbr eq {} ? [string map {READ_ONLY ro WRITE_ONLY wo READ_WRITE rw} $v] : "$abbr$v"}]
    }
    set name bcu_mem_alias_[join $tag _]
    set dir [file join [get_property DIRECTORY [current_project]] mem_alias]
    set f [file join $dir $name.v]
    if {![file exists $f]} {
        set fp [open [file join $hwdir rtl bcu_mem_alias.v]]; set src [read $fp]; close $fp
        set n [regsub {module bcu_mem_alias #\(} $src "module $name #(" src]
        incr n [regsub {X_INTERFACE_PARAMETER = "PROTOCOL AXI4[^"]*"} $src \
            "X_INTERFACE_PARAMETER = \"PROTOCOL AXI4, [join $cfg {, }], SUPPORTS_NARROW_BURST 0\"" src]
        if {$n != 2} { error "bcu: rtl/bcu_mem_alias.v: the module line or its m_axi parameters not found" }
        file mkdir $dir
        set fp [open $f w]; puts -nonewline $fp $src; close $fp
        add_files -norecurse $f
        update_compile_order -fileset sources_1
    }
    set a [create_bd_cell -type module -reference $name [format mem_alias%02d $i]]
    set_property -dict [list CONFIG.DATA_W [get_property CONFIG.DATA_WIDTH $m] \
        CONFIG.ID_W [expr {max(1, [get_property CONFIG.ID_WIDTH $m])}] CONFIG.CH_BITS $bits] $a
    connect_bd_net $clk [get_bd_pins $a/clk]
    connect_bd_net $rst [get_bd_pins $a/rst_n]
    connect_bd_intf_net $m [get_bd_intf_pins $a/s_axi]
    return [get_bd_intf_pins $a/m_axi]
}

# the address map, one line per master and segment
proc bcu::address_map {} {
    set out {}
    foreach sp [lsort [get_bd_addr_spaces]] {
        foreach seg [lsort [get_bd_addr_segs -of_objects $sp]] {
            if {![string match SEG_* [get_property NAME $seg]]} { continue }
            lappend out [format "%-40s %-46s %14s %s" $sp [get_property NAME $seg] [get_property offset $seg] \
                [get_property range $seg]]
        }
    }
    return [join $out \n]
}
