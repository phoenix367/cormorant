# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0
#
# BCU-1525 DDR4 channel C0 (slot J14, SLR0): address bit A17, which only a module with 18 row
# address bits uses (the 64 GB RDIMMs; 32 GB RDIMMs and the LRDIMM have 17).  Pin from UG1268 v1.0's master
# XDC.  build.tcl adds this file when the block design's ddr4_c0_adr port is 18 bits wide.
set_property PACKAGE_PIN AN35  [get_ports {ddr4_c0_adr[17]}]
