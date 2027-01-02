// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

/*
 * inference_rpu.h — drive the kernels from the Cortex-R5 (RPU_PLAN track B1).
 *
 * The firmware on the R5 (runtime/rpu/) knows no model: while it drives a
 * run, this library records every kernel call it would have issued — the
 * register block, the Start, the lane waits — into a command ring and
 * submits it in batches; the R5 replays them with interrupt-driven waits.
 * The weights, the DMA buffers, the host ops and the outputs stay on the
 * A53.  A batch ends where the host must see the kernels' results: before a
 * host op and before the output sync at the end of inference_run*()
 * (INFERENCE_RPU_FLUSH in the generated code), or when the ring is full.
 *
 * Who drives (src/rpu_policy.py, doc/plans/RPU_PLAN.md §9.3): the generated
 * inference_init() calls inference_rpu_select(), which attaches when the
 * firmware runs; each inference_run*() then follows its entry's
 * INFERENCE_RPU_RECOMMENDED — small models (few milliseconds, many calls
 * per millisecond) stay on the A53, large ones go to the R5.  The
 * environment overrides it: INFERENCE_RPU=0 never attaches, INFERENCE_RPU=1
 * puts every run on the R5.  Without the firmware nothing changes.
 *
 * Linux on the KV260 only (src/inference_rpu.c): the control block is the
 * RPU's BTCM through /dev/mem (rpu_ctrl.h), the ring an uncached DMA buffer
 * of this library.  While the R5 runs a batch the A53 spins for
 * INFERENCE_RPU_SPIN_US (default 50), then sleeps until the R5 rings the
 * doorbell (IPI channel 7, the rpu_ipi UIO device of
 * board/kv260/rpu/rpu-ipi.dts; without it the A53 spins).  Elsewhere (the
 * host emulation) the firmware is never found.
 */
#ifndef INFERENCE_RPU_H
#define INFERENCE_RPU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    unsigned  lane;        /* RPU_LANE_* (rpu_ctrl.h): the firmware's lane of this kernel */
    unsigned  reg_words;   /* its argument registers from offset 0x10, in 32-bit words */
    uint64_t *ctrl_base;   /* the driver instance's Ctrl_BaseAddress (swapped to a shadow page) */
} inference_rpu_kernel_t;

/* Generated (inference.c): the active kernels, indexed by kernel_id_t. */
const inference_rpu_kernel_t *inference_rpu_kernels(unsigned *count);

#define INFERENCE_RPU_MODE_A53   0   /* attached, the A53 drives every run */
#define INFERENCE_RPU_MODE_AUTO  1   /* each run follows its entry's INFERENCE_RPU_RECOMMENDED */
#define INFERENCE_RPU_MODE_R5    2   /* the R5 drives every run */

/* The policy's attach (the generated inference_init() calls it): attach when
 * the firmware runs, in INFERENCE_RPU_MODE_AUTO (INFERENCE_RPU=1:
 * INFERENCE_RPU_MODE_R5; INFERENCE_RPU=0: no attach).  ring_bytes 0 = the
 * default (1 MiB).  Returns 1 attached, 0 not (no firmware, INFERENCE_RPU=0),
 * <0 the firmware is there but unusable (printed; the A53 drives). */
int  inference_rpu_select(unsigned ring_bytes);

/* Attach (if not yet) and put every run on the R5: INFERENCE_RPU_MODE_R5.
 * 0 on success; -1 no firmware (control block without its magic), -2 the
 * firmware in error / another protocol version, -3 a kernel of this project
 * the bitstream's firmware has no lane for, -4 no memory for the ring, -5 a
 * kernel's argument registers reach past what the firmware writes
 * (rpu_ctrl.h reg_words_max: a firmware older than the kernel's map). */
int  inference_rpu_attach(unsigned ring_bytes);
/* Back to the A53 for good: the ring freed, the control block unmapped
 * (inference_deinit() calls it). */
void inference_rpu_detach(void);

/* Change the mode of an attached library (-1 when not attached). */
int  inference_rpu_set_mode(int mode);
/* The mode, or -1 when not attached. */
int  inference_rpu_mode(void);
/* 1 while the kernel calls go to the R5 (the current or last run's choice). */
int  inference_rpu_active(void);

/* For the generated code: the top of every inference_run*() — the run's
 * driver, from the mode and the entry's recommendation. */
void inference_rpu_enter(int recommended);
/* Submit what was recorded and wait for the R5 to finish it (no-op when
 * nothing is pending). */
void inference_rpu_flush(void);
/* The last flush's result: 0 ok, -1 the R5 did not answer in time, or the
 * firmware's rc (rpu_ctrl.h). */
int  inference_rpu_error(void);
/* Record a Start / a wait of kernel k (kernel_id_t). */
void inference_rpu_start(unsigned k);
void inference_rpu_wait(unsigned k);
/* The predicted length of kernel k's calls from here on, in microseconds (0:
 * unknown), from inference_irq_expect() — the generated code's
 * INFERENCE_KERNEL_EXPECT.  The BCU-1525's command sequencer backend
 * (inference_seq.c) times its wait for a program from them; elsewhere a weak
 * no-op (inference_irq.c). */
void inference_rpu_expect(unsigned k, unsigned us);
/* For the generated code (INFERENCE_SEQ_CALC, before a call's Start): the
 * argument register at byte offset `off` of kernel k's next Start follows a
 * variable — the position — as min(roundup(VAR + a, 2^q), c) * m + base (c 0:
 * no clamp; w64: the register and the next one hold a 64-bit value), VAR being
 * `val` in this call.  The BCU-1525's command sequencer (ISA 2, inference_seq.c)
 * computes such a register on the card from its variable register, so a decode
 * step's programs stay the same from token to token and are kept in card
 * memory (doc/plans/CONV8_WIDE_PLAN.md §9); the base comes from what the call
 * wrote, so a wrong annotation costs only that reuse.  Elsewhere a weak no-op
 * (inference_irq.c). */
void inference_rpu_calc(unsigned k, unsigned off, unsigned w64, unsigned var, uint32_t val,
                        int a, unsigned q, unsigned c, unsigned m);

typedef struct {
    uint32_t batches, calls, waits;   /* since the firmware started (every library) */
    uint32_t irq_count[8];            /* interrupts per RPU lane */
    uint32_t irq_missed[8];           /* waits served without an interrupt (should be 0) */
    uint32_t self_test_ok;            /* the firmware's software-interrupt self-test */
    uint32_t lanes;                   /* the firmware's lane mask */
    uint32_t flushes;                 /* this library's batches submitted */
    uint32_t words;                   /* command words submitted */
    uint32_t sleeps;                  /* waits that slept on the doorbell */
    uint32_t doorbell;                /* 1: the rpu_ipi doorbell is there (else the A53 spins) */
    uint32_t rings;                   /* this library's submissions that rang the sleeping R5 */
    uint32_t r5_sleeps, r5_rings;     /* the firmware's idle sleeps and the rings it took (every library) */
} inference_rpu_stats_t;
int  inference_rpu_stats(inference_rpu_stats_t *out);   /* -1 when not attached */

#ifdef __cplusplus
}
#endif
#endif /* INFERENCE_RPU_H */
