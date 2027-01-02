// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

/*
 * inference_pcie.h — the BCU-1525 card from an x86 host: INFERENCE_TARGET=
 * LINUX_PCIE (doc/plans/BCU1525_PLAN.md §3.2).  The XDMA driver's device files:
 *
 *   <dev>_user       BAR0 (1 MiB): the design ID (0x0000), the status block
 *                    (0x1000: bits 3:0 the calibrated DDR4 channels, bit 4 the
 *                    kernel clock locked), the kernels' control blocks at
 *                    slot << 16 (slot = the R5 lane + 1), the command sequencer
 *                    at 0xC0000 (layout 2)
 *   <dev>_h2c_0      card memory writes: pwrite at the card address
 *   <dev>_c2h_0      card memory reads: pread
 *   <dev>_events_N   usr_irq N: a blocking 4-byte read, or poll()
 *
 * <dev> is the environment variable INFERENCE_PCIE_DEV (default /dev/xdma0).
 *
 * Card memory: DDR4 channel c at c << 36; from layout 3 (design ID bits 15:12)
 * also the interleaved window at 1 << 38, whose 4 KiB pages go round robin over
 * channels 0 .. 2^k - 1 (every channel's bandwidth for one stream,
 * doc/plans/CONV8_WIDE_PLAN.md §7).  The buffers come from one
 * allocator that every library of every process on the host shares: its
 * table is a file in /dev/shm (cormorant-xdma0-mem for /dev/xdma0), changed under a
 * file lock, each range tagged with its process — a range whose process is
 * gone is reused.  The region is INFERENCE_PCIE_MEM = "base:bytes" (default
 * 0x100000000:0x200000000: channel 0 from 4 GiB, 8 GiB; layout 3: the window
 * from 4 GiB into each channel, 8 GiB: 0x4400000000 with four); its channels must
 * have calibrated (an uncalibrated controller stalls the card's bus, which
 * froze the host once), or inference_pcie_open() refuses.
 */
#ifndef INFERENCE_PCIE_H
#define INFERENCE_PCIE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define INFERENCE_PCIE_SET_INT16  0x16u   /* the design ID's kernel set (bits 7:0) */
#define INFERENCE_PCIE_SET_I8     0x08u
#define INFERENCE_PCIE_SEQ        0xC0000u /* the command sequencer's block in BAR0 */

/* Open the card (counted: the last close releases it).  kernel_set: the
 * design ID's bits 7:0 this library was generated for (0: any).  0 on
 * success, -1 (printed) when the devices are missing, the design is not a
 * Cormorant BCU-1525 one or of another kernel set, the kernel clock is not
 * locked or the memory region's channels did not calibrate. */
int      inference_pcie_open(unsigned kernel_set);
void     inference_pcie_close(void);

uint32_t inference_pcie_design_id(void);
/* BAR0 as 32-bit words (one load / store per access), or NULL when closed. */
volatile uint32_t *inference_pcie_bar(void);
/* A kernel's control block: BAR0 + slot << 16, or NULL when closed. */
void    *inference_pcie_kernel(unsigned slot);

/* Card memory through the DMA channels; 0 on success, -1 (printed). */
int      inference_pcie_write(uint64_t card, const void *src, size_t bytes);
int      inference_pcie_read(uint64_t card, void *dst, size_t bytes);

/* A card range of at least bytes (rounded up to 4 KiB, 4 KiB aligned), or 0
 * when the region is full; inference_pcie_free() gives it back. */
uint64_t inference_pcie_alloc(size_t bytes);
void     inference_pcie_free(uint64_t card);

/* The file descriptor of <dev>_events_n (opened once), or -1. */
int      inference_pcie_events(unsigned n);
/* The file descriptor of the lock file cormorant-xdma0-<what>.lock (for
 * /dev/xdma0) in /dev/shm (for flock(); every opener has its own, so libraries in one
 * process exclude each other too), or -1. */
int      inference_pcie_lock_file(const char *what);

typedef struct {
    uint64_t h2c_bytes, c2h_bytes;   /* DMA traffic of this library */
    uint64_t h2c_calls, c2h_calls;
    uint64_t alloc_bytes;            /* its card memory in use */
} inference_pcie_stats_t;
void     inference_pcie_stats(inference_pcie_stats_t *out);

#ifdef __cplusplus
}
#endif
#endif /* INFERENCE_PCIE_H */
