// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0
//
// BCU-1525 block design: status, interrupts and LEDs, in the XDMA's clock (axi_aclk).
//  - status: the DDR4 controllers' calibration bits (C0..C3 in bits 3:0) and the kernel MMCM's lock (bit 4),
//    synchronised; the status register's first word.
//  - usr_access: USR_ACCESS, the bitstream's build time (BITSTREAM.CONFIG.USR_ACCESS TIMESTAMP); its second word.
//  - usr_irq_req: the kernels' level interrupts (kernel clock), synchronised for the XDMA's usr_irq_req, which
//    holds a request until the line drops (the ISR clear).
//  - led: LED0 the PCIe link, LED1 a heartbeat (bit 27 of a counter: ~0.9 Hz at 250 MHz), LED2 bit 0 of the ID
//    register's output word.
// doc/plans/BCU1525_PLAN.md §3.1.
module bcu_status #(
    parameter integer N_IRQ = 5
) (
    input  wire             clk,
    input  wire             lnk_up,
    input  wire [31:0]      gpio_out,
    input  wire [3:0]       calib,
    input  wire             kclk_locked,
    input  wire [N_IRQ-1:0] irq_in,
    output wire [N_IRQ-1:0] usr_irq_req,
    output wire [31:0]      status,
    output wire [31:0]      usr_access,
    output wire [2:0]       led
);
    wire [4:0] st_sync;

    xpm_cdc_array_single #(
        .DEST_SYNC_FF(3), .INIT_SYNC_FF(0), .SIM_ASSERT_CHK(0), .SRC_INPUT_REG(0), .WIDTH(5)
    ) u_st_sync (
        .dest_out(st_sync), .dest_clk(clk), .src_clk(1'b0), .src_in({kclk_locked, calib})
    );

    xpm_cdc_array_single #(
        .DEST_SYNC_FF(3), .INIT_SYNC_FF(0), .SIM_ASSERT_CHK(0), .SRC_INPUT_REG(0), .WIDTH(N_IRQ)
    ) u_irq_sync (
        .dest_out(usr_irq_req), .dest_clk(clk), .src_clk(1'b0), .src_in(irq_in)
    );

    USR_ACCESSE2 u_usr_access (.CFGCLK(), .DATA(usr_access), .DATAVALID());

    reg [27:0] cnt = 28'd0;
    reg        lnk_q = 1'b0;
    always @(posedge clk) begin
        cnt   <= cnt + 28'd1;
        lnk_q <= lnk_up;
    end

    assign status = {27'd0, st_sync};
    assign led    = {gpio_out[0], cnt[27], lnk_q};
endmodule
