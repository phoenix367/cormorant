# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0
#
# BCU-1525 (the VCU1525 board, xcvu9p-fsgd2104-2L-e): the pins every card design uses.  The DDR4 channels' pins are in
# ddr4_c<c>.xdc.  Sources: AMD's VCU1525 board file (vcu1525 1.3, part0_pins.xml) and UG1268 v1.0
# (doc/plans/BCU1525_PLAN.md §1).

# PCIe: the reference clock of GTY quad 227 (the XDMA places its lanes from the quad) and PERST#
set_property PACKAGE_PIN AM11 [get_ports pcie_refclk_clk_p]
set_property PACKAGE_PIN AM10 [get_ports pcie_refclk_clk_n]
create_clock -name pcie_refclk -period 10.000 [get_ports pcie_refclk_clk_p]
set_property PACKAGE_PIN BD21 [get_ports pcie_perstn]
set_property IOSTANDARD LVCMOS12 [get_ports pcie_perstn]
set_property PULLUP true [get_ports pcie_perstn]
set_false_path -from [get_ports pcie_perstn]

# the three user LEDs (LED0 the PCIe link, LED1 a heartbeat, LED2 the ID register's bit 0)
set_property PACKAGE_PIN BC21 [get_ports {led[0]}]
set_property PACKAGE_PIN BB21 [get_ports {led[1]}]
set_property PACKAGE_PIN BA20 [get_ports {led[2]}]
set_property IOSTANDARD LVCMOS12 [get_ports {led[*]}]
set_property DRIVE 8 [get_ports {led[*]}]
set_false_path -to [get_ports {led[*]}]

# the FPGA's UART, FT4232 channel C (ttyUSB2 on the host), level-shifted: the FPGA transmits on BB20, receives on BF18
set_property PACKAGE_PIN BB20 [get_ports uart_txd]
set_property PACKAGE_PIN BF18 [get_ports uart_rxd]
set_property IOSTANDARD LVCMOS12 [get_ports {uart_txd uart_rxd}]
set_false_path -to [get_ports uart_txd]
set_false_path -from [get_ports uart_rxd]

# the board's shared I2C bus iic_main (open-drain, level-shifted): SCL BF20, SDA BF17, and the PCA9546 mux reset
# IIC_MUX_RESET_B on BF19 (active low).  The axi_iic drives them; the reads are asynchronous to the bus.
set_property PACKAGE_PIN BF20 [get_ports iic_main_scl_io]
set_property PACKAGE_PIN BF17 [get_ports iic_main_sda_io]
set_property PACKAGE_PIN BF19 [get_ports iic_mux_rst_n]
set_property IOSTANDARD LVCMOS12 [get_ports {iic_main_scl_io iic_main_sda_io iic_mux_rst_n}]
set_property DRIVE 8 [get_ports {iic_main_scl_io iic_main_sda_io iic_mux_rst_n}]
set_property SLEW SLOW [get_ports {iic_main_scl_io iic_main_sda_io iic_mux_rst_n}]
set_false_path -to [get_ports iic_mux_rst_n]

# DDR4_RESET_GATE (active high: it holds the DIMMs in self-refresh), driven low
set_property PACKAGE_PIN AU21 [get_ports {ddr4_reset_gate[0]}]
set_property IOSTANDARD LVCMOS12 [get_ports {ddr4_reset_gate[0]}]
set_property DRIVE 4 [get_ports {ddr4_reset_gate[0]}]
set_false_path -to [get_ports {ddr4_reset_gate[0]}]

# configuration; USR_ACCESS holds the build time (the status register's second word)
set_property CONFIG_VOLTAGE 1.8 [current_design]
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property BITSTREAM.CONFIG.UNUSEDPIN PULLNONE [current_design]
set_property BITSTREAM.CONFIG.USR_ACCESS TIMESTAMP [current_design]
