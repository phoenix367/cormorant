// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

/*
 * inference_seq.c — inference_rpu.h on the BCU-1525 (INFERENCE_TARGET=LINUX_PCIE):
 * the card's command sequencer drives the kernels instead of the host
 * (doc/plans/BCU1525_SEQ_PLAN.md §5, mode 1 "streamed").
 *
 * The recorder is the Cortex-R5 backend's (src/inference_rpu.c): while the
 * sequencer drives, each driver instance's Ctrl_BaseAddress points at a shadow
 * page, so the generated code's register writes land in host memory; every
 * Start copies the page's argument registers into the program (REGS on a
 * lane's first call of a run, then REGSO runs of the words that changed) with
 * a START, and every kernel_wait() records a WAIT.  enable(), room(),
 * inference_rpu_start() and inference_rpu_wait() are the R5 backend's, word
 * for word (test/test_runtime_seq.py checks it).
 *
 * A flush (before a host op, before the output sync, or when the program
 * buffer is full) appends END, writes the program into card memory with one
 * DMA, starts the sequencer and waits for DONE on its interrupt (usr_irq 5,
 * <dev>_events_5; INFERENCE_SEQ_WAIT=poll spins on STATE instead).  The wait is
 * timed: the generated code's predictions (INFERENCE_KERNEL_EXPECT, through
 * inference_rpu_expect()) replayed over the program's STARTs and WAITs give its
 * length, scaled by what programs of the same shape (the sequence of their
 * STARTs' and WAITs' lanes) measured against their prediction.  The host
 * sleeps with the interrupt armed until INFERENCE_SEQ_EARLY_US (default 1000;
 * "off": no timed wait) before that end, then spins on STATE until
 * INFERENCE_SEQ_SPIN_US (default 100) past it, then sleeps on the interrupt: a
 * program shorter than the margin is spun through.  Without a prediction it
 * spins INFERENCE_SEQ_SPIN_US first.  A wake on the interrupt costs about
 * 200 µs on the card's host (its cores' deep idle states), and a decode token
 * of SmolLM2-135M is tens of programs of ~0.2 ms: with the spin alone it ran
 * a third slower than polling; timed, within 3 %, at 30 % less CPU
 * (CONV8_WIDE_PLAN §6).  The libraries of every
 * process on the host take a file lock around a program: one runs at a time.
 *
 * Who drives: the sequencer, every run (SEQ_PLAN §5: issuing from the host over
 * PCIe costs more at every size, so there is no per-entry policy like the
 * R5's); INFERENCE_SEQ=0 issues from the host, for debugging and the gates.
 * A design without the sequencer (layout 1) issues from the host, silently.
 * INFERENCE_SEQ_STATS=1 prints the programs, calls and waits at detach.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <time.h>
#include <unistd.h>

#include "inference_pcie.h"
#include "inference_rpu.h"
#include "rpu_ctrl.h"

#define SHADOW_WORDS     (RPU_REG_WORDS_MAX + 4u)   /* 512 B: a kernel's control block, 0x00 .. 0x1FF */
#define DEFAULT_RING     (1u << 20)
#define FLUSH_TIMEOUT_S  60.0               /* INFERENCE_SEQ_TIMEOUT_S */
#define SPIN_US_DEFAULT  100u               /* INFERENCE_SEQ_SPIN_US */
#define EARLY_US_DEFAULT 1000               /* INFERENCE_SEQ_EARLY_US: the timed sleep ends this long before
                                             * the predicted end (the host's idle exit is 200 µs; 300 left
                                             * SmolLM2-135M's decode 5 % slower than polling, 1000 none) */
#define EXPECT_MARKS     8192u              /* prediction changes a program may carry */
#define SHAPES           256u               /* program shapes whose measured / predicted ratio is kept */
#define WATCHDOG_DEFAULT 0xFFFFFFFFu        /* cycles from a lane's START (~20 s at 214 MHz) */
#define SEQ_IRQ          5u                 /* usr_irq bit 5: <dev>_events_5 */
#define SEQ_MAGIC        0x53455131u        /* "SEQ1" */
#define SEQ_ISA          1u
#define SEQ_REGS_MAX     124u               /* REGS n, REGSO first + n (error 3 beyond) */
#define SEQ_OP_END       6u

/* the sequencer's registers (SEQ_PLAN §3.3), 32-bit words from BAR0 + 0xC0000 */
#define S_ID             (0x000u / 4u)
#define S_VERSION        (0x004u / 4u)
#define S_CTRL           (0x008u / 4u)
#define S_STATE          (0x00Cu / 4u)
#define S_IRQ_STATUS     (0x010u / 4u)
#define S_IRQ_ENABLE     (0x014u / 4u)
#define S_PROG_LO        (0x018u / 4u)
#define S_PROG_HI        (0x01Cu / 4u)
#define S_PROG_WORDS     (0x020u / 4u)
#define S_PC             (0x024u / 4u)
#define S_ERR_CODE       (0x02Cu / 4u)
#define S_ERR_INFO       (0x030u / 4u)
#define S_WAIT_TIMEOUT   (0x034u / 4u)
#define S_TRACE_LO       (0x040u / 4u)
#define S_TRACE_HI       (0x044u / 4u)
#define S_CALLS          (0x0A0u / 4u)      /* the program's calls (64-bit, low word first) */
#define CTRL_START       1u
#define CTRL_ABORT       4u
#define CTRL_RESET       8u
#define ST_IDLE          0u
#define ST_DONE          3u
#define ST_ERROR         4u
#define IRQ_DONE         1u
#define IRQ_ERROR        4u

static volatile uint32_t *s_ctrl;           /* the sequencer's registers; NULL = not attached */
static uint32_t *s_ring_words;              /* the program, recorded on the host (+ END) */
static uint32_t  s_ring_bytes;              /* what the recorder may fill: the program less END */
static uint64_t  s_prog;                    /* its card address */
static uint32_t  s_words;                   /* recorded, not yet submitted */
static uint64_t  s_saved_base[16];          /* the real Ctrl_BaseAddress per kernel id */
static uint32_t  s_shadow[RPU_LANES][SHADOW_WORDS] __attribute__((aligned(64)));
static const inference_rpu_kernel_t *s_kernels;
static unsigned  s_n_kernels;
static int       s_error;
static uint32_t  s_flushes, s_words_total, s_calls;
static int       s_enabled;                 /* the shadow pages are in place: calls are recorded */
static uint32_t  s_sent[RPU_LANES][SHADOW_WORDS];   /* the argument registers the sequencer last wrote */
static uint32_t  s_sent_valid;              /* bit per lane: s_sent holds what the kernel holds */
static int       s_mode = INFERENCE_RPU_MODE_A53;
static int       s_lock_fd = -1;            /* one program at a time, host-wide */
static int       s_events_fd = -1;          /* the sequencer's interrupt, or -1: spin */
static double    s_spin_s = SPIN_US_DEFAULT * 1e-6;
static double    s_timeout_s = FLUSH_TIMEOUT_S;
static uint32_t  s_watchdog = WATCHDOG_DEFAULT;
static uint32_t  s_sleeps, s_missed;        /* waits that slept; sleeps that ended without the interrupt */
static uint32_t  s_irqs;                    /* sleeps the interrupt ended */
/* The predictions (inference_rpu_expect), by RPU lane: the latest, and as the
 * recorded program began; a change within the program is a mark at the word
 * where the lane's next call will be recorded. */
static uint32_t  s_expect[RPU_LANES], s_expect0[RPU_LANES];
static struct { uint32_t at, lane, us; } s_marks[EXPECT_MARKS];
static uint32_t  s_n_marks;
static int       s_marks_lost;              /* more changes than marks: no prediction for this program */
static double    s_early_s = EARLY_US_DEFAULT * 1e-6;   /* < 0: no timed sleep */
static uint32_t  s_timed, s_predicted;      /* timed sleeps; programs with a prediction */
static double    s_pred_total_s, s_meas_total_s;        /* ... their predicted and measured lengths */
static struct { uint32_t key; double ratio; } s_shape[SHAPES];   /* measured / predicted, by shape */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int inference_rpu_active(void) { return s_ctrl != NULL && s_enabled; }
int inference_rpu_mode(void)   { return s_ctrl ? s_mode : -1; }
int inference_rpu_error(void)  { return s_error; }

/* The sequencer's state, waiting up to timeout_s while it is neither of a and b. */
static uint32_t state_wait(uint32_t a, uint32_t b, double timeout_s)
{
    const double t0 = now_s();
    uint32_t st;
    while ((st = s_ctrl[S_STATE] & 7u) != a && st != b && now_s() - t0 < timeout_s) { }
    return st;
}

/* Find the sequencer and allocate the program buffers; no mode change.  The
 * error codes of inference_rpu_attach(). */
static int attach_core(unsigned ring_bytes)
{
    volatile uint32_t *bar = inference_pcie_bar(), *q;
    uint32_t version;
    unsigned i;
    const char *env;
    void *host = NULL;

    if (s_ctrl) return 0;
    s_kernels = inference_rpu_kernels(&s_n_kernels);
    if (s_n_kernels == 0u) return -1;       /* nothing to drive */
    if (s_n_kernels > 16u) return -3;
    if (!bar || ((bar[0] >> 12) & 0xFu) < 2u) return -1;   /* no card, or a design without the sequencer */
    q = bar + INFERENCE_PCIE_SEQ / 4u;
    if (q[S_ID] != SEQ_MAGIC) return -1;
    version = q[S_VERSION];
    if ((version & 0xFFu) != SEQ_ISA) return -2;
    for (i = 0u; i < s_n_kernels; i++)
        if (!((version >> 16) & (1u << s_kernels[i].lane))) return -3;
    for (i = 0u; i < s_n_kernels; i++)
        if (s_kernels[i].reg_words > SEQ_REGS_MAX || 4u + s_kernels[i].reg_words > SHADOW_WORDS) return -5;
    if (ring_bytes == 0u) ring_bytes = DEFAULT_RING;
    ring_bytes = (ring_bytes + 4095u) & ~4095u;
    if (posix_memalign(&host, 4096, ring_bytes) != 0) return -4;
    s_prog = inference_pcie_alloc(ring_bytes);
    /* the ring written whole once, as zeros, as every buffer is (BCU1525_PLAN §6): after a
     * bitstream load a line never written holds stale data, and a program's partial last
     * line (a read-modify-write) or the fetch's read of it would count its ECC errors */
    memset(host, 0, ring_bytes);
    if (s_prog == 0u || inference_pcie_write(s_prog, host, ring_bytes) != 0) {
        inference_pcie_free(s_prog);
        s_prog = 0u;
        free(host);
        return -4;
    }
    s_ring_words = (uint32_t *)host;
    s_ring_bytes = ring_bytes - 4u;         /* the last word for END */
    s_words = 0u;
    s_n_marks = 0u;                         /* a program left unflushed took its marks with it */
    s_marks_lost = 0;
    memcpy(s_expect0, s_expect, sizeof s_expect);
    s_error = 0;
    s_enabled = 0;
    s_lock_fd = inference_pcie_lock_file("seq");
    env = getenv("INFERENCE_SEQ_WAIT");
    s_events_fd = env && !strcmp(env, "poll") ? -1 : inference_pcie_events(SEQ_IRQ);
    env = getenv("INFERENCE_SEQ_SPIN_US");
    if (env) s_spin_s = 1e-6 * (double)strtoul(env, NULL, 10);
    env = getenv("INFERENCE_SEQ_EARLY_US");
    if (env) s_early_s = !strcmp(env, "off") ? -1.0 : 1e-6 * (double)strtol(env, NULL, 10);
    env = getenv("INFERENCE_SEQ_TIMEOUT_S");
    if (env && strtod(env, NULL) > 0.0) s_timeout_s = strtod(env, NULL);
    env = getenv("INFERENCE_SEQ_WATCHDOG");
    if (env) s_watchdog = (uint32_t)strtoul(env, NULL, 0);
    s_ctrl = q;
    return 0;
}

/* The shadow pages in (on) or out (off).  A page starts as the kernel's
 * registers stand, so a register the generated code never writes keeps the
 * value the kernel holds; leaving the R5 first flushes what it recorded. */
static void enable(int on)
{
    unsigned i;
    if (!s_ctrl || on == s_enabled) return;
    if (on) {
        for (i = 0u; i < s_n_kernels; i++) {
            const inference_rpu_kernel_t *k = &s_kernels[i];
            const volatile uint32_t *real = (const volatile uint32_t *)(uintptr_t)*k->ctrl_base;
            unsigned w;
            s_saved_base[i] = *k->ctrl_base;
            for (w = 0u; w < SHADOW_WORDS; w++) s_shadow[k->lane][w] = 0u;
            for (w = 4u; w < 4u + k->reg_words; w++) s_shadow[k->lane][w] = real[w];
            *k->ctrl_base = (uint64_t)(uintptr_t)s_shadow[k->lane];
        }
        s_sent_valid = 0u;
        s_enabled = 1;
    } else {
        inference_rpu_flush();
        for (i = 0u; i < s_n_kernels; i++) *s_kernels[i].ctrl_base = s_saved_base[i];
        s_enabled = 0;
    }
}

int inference_rpu_set_mode(int mode)
{
    if (!s_ctrl || mode < INFERENCE_RPU_MODE_A53 || mode > INFERENCE_RPU_MODE_R5) return -1;
    s_mode = mode;
    if (mode == INFERENCE_RPU_MODE_A53) enable(0);
    else enable(1);                         /* AUTO is the sequencer too: no per-entry policy */
    return 0;
}

int inference_rpu_attach(unsigned ring_bytes)
{
    int rc = attach_core(ring_bytes);
    if (rc != 0) return rc;
    return inference_rpu_set_mode(INFERENCE_RPU_MODE_R5);
}

void inference_rpu_detach(void)
{
    const char *env = getenv("INFERENCE_SEQ_STATS");
    if (!s_ctrl) return;
    if (env && strcmp(env, "0") != 0)
        fprintf(stderr, "inference_seq: %u programs, %u words, %u kernel calls; waits: %u timed sleeps, "
                        "%u slept, %u woken by the interrupt%s; %u programs predicted at %.1f ms, "
                        "measured %.1f ms\n",
                s_flushes, s_words_total, s_calls, s_timed, s_sleeps, s_irqs,
                s_events_fd >= 0 ? "" : " (no interrupt: the host polls)",
                s_predicted, 1e3 * s_pred_total_s, 1e3 * s_meas_total_s);
    enable(0);
    s_ctrl = NULL;
    s_mode = INFERENCE_RPU_MODE_A53;
    inference_pcie_free(s_prog);
    s_prog = 0u;
    free(s_ring_words);
    s_ring_words = NULL;
    if (s_lock_fd >= 0) close(s_lock_fd);
    s_lock_fd = -1;
    s_events_fd = -1;                       /* inference_pcie.c owns it */
}

int inference_rpu_select(unsigned ring_bytes)
{
    const char *env = getenv("INFERENCE_SEQ");
    int rc;
    if (env && (!strcmp(env, "0") || !strcmp(env, "off") || !strcmp(env, "host"))) return 0;
    rc = attach_core(ring_bytes);
    if (rc == -1) return 0;                 /* no sequencer: the host issues, silently */
    if (rc != 0) {
        fprintf(stderr, "inference: the card's command sequencer is there but cannot be used (%s): "
                        "the host issues the kernel calls\n",
                rc == -2 ? "another ISA version" :
                rc == -3 ? "no lane for a kernel of this project" :
                rc == -5 ? "a kernel's registers reach past what it writes" :
                           "no memory for the program");
        return rc;
    }
    inference_rpu_set_mode(INFERENCE_RPU_MODE_R5);
    return 1;
}

void inference_rpu_enter(int recommended)
{
    (void)recommended;                      /* every run: no per-entry policy (SEQ_PLAN §5) */
    if (!s_ctrl) return;
    /* another library or the host may have driven the kernels since the last run:
     * every lane's first call of this run sends its whole block */
    s_sent_valid = 0u;
    enable(s_mode != INFERENCE_RPU_MODE_A53);
}

static const char *err_name(uint32_t code)
{
    static const char *names[] = {"none", "bad opcode", "bad lane", "n out of range", "kernel access error",
                                  "fetch error", "watchdog", "past PROG_WORDS", "aborted", "trace write error",
                                  "kernel busy at takeover", "kernel interrupt with no job"};
    return code < sizeof names / sizeof names[0] ? names[code] : "?";
}

/* A failed program, for the log: the commands before the one the sequencer
 * stopped at (decoded), and the lane's registers as the kernel holds them next
 * to what the generated code last wrote (its shadow page). */
static void dump_program(uint32_t pos, uint32_t lane)
{
    static const char *ops[] = {"NOP", "REGS", "START", "WAIT", "REGSO", "YIELD", "END", "WAITALL", "MARK"};
    uint32_t i = 0u, shown = 0u, start, k, hist[24];
    while (i < s_words && i <= pos) {
        const uint32_t h = s_ring_words[i], op = RPU_CMD_OP(h);
        hist[shown++ % 24u] = i;
        i += 1u + (op == RPU_OP_REGS ? RPU_CMD_N(h) : op == RPU_OP_REGSO ? 1u + RPU_CMD_N(h) : 0u);
    }
    start = shown > 24u ? shown - 24u : 0u;
    for (k = start; k < shown; k++) {
        const uint32_t at = hist[k % 24u], h = s_ring_words[at], op = RPU_CMD_OP(h), n = RPU_CMD_N(h);
        uint32_t j, first = op == RPU_OP_REGSO ? s_ring_words[at + 1u] : 0u;
        const uint32_t *v = s_ring_words + at + (op == RPU_OP_REGSO ? 2u : 1u);
        fprintf(stderr, "  [%5u] %-7s lane %u", at, op <= 8u ? ops[op] : "?", RPU_CMD_LANE(h));
        if (op == RPU_OP_REGS || op == RPU_OP_REGSO) {
            fprintf(stderr, " regs 0x%02x..:", 0x10u + 4u * first);
            for (j = 0u; j < n && j < 48u; j++) fprintf(stderr, " %x", v[j]);
        }
        fprintf(stderr, "\n");
    }
    for (k = 0u; k < s_n_kernels; k++) {
        const inference_rpu_kernel_t *kd = &s_kernels[k];
        const volatile uint32_t *real = (const volatile uint32_t *)(uintptr_t)s_saved_base[k];
        uint32_t w;
        if (kd->lane != lane) continue;
        fprintf(stderr, "  lane %u kernel: ap_ctrl %x gie %x ier %x isr %x\n  kernel :", lane,
                real[0], real[1], real[2], real[3]);
        for (w = 0u; w < kd->reg_words; w++) fprintf(stderr, " %x", real[4u + w]);
        fprintf(stderr, "\n  shadow :");
        for (w = 0u; w < kd->reg_words; w++) fprintf(stderr, " %x", s_shadow[lane][4u + w]);
        fprintf(stderr, "\n");
    }
}

void inference_rpu_expect(unsigned k, unsigned us)
{
    unsigned lane;
    if (k >= s_n_kernels) return;           /* the project's kernel k, as inference_rpu_start() takes it */
    lane = s_kernels[k].lane;               /* the predictions are kept by the program's lanes */
    if (lane >= RPU_LANES || s_expect[lane] == us) return;
    s_expect[lane] = us;
    if (s_words == 0u) {                    /* before the program's first command */
        s_expect0[lane] = us;
    } else if (s_n_marks < EXPECT_MARKS) {
        s_marks[s_n_marks].at = s_words;
        s_marks[s_n_marks].lane = lane;
        s_marks[s_n_marks].us = us;
        s_n_marks++;
    } else {
        s_marks_lost = 1;
    }
}

/* The recorded program's predicted length in seconds (0: unknown): its
 * STARTs and WAITs replayed with each lane's predicted call length.  A START
 * runs its lane from the sequencer's time (or the lane's last end, if later);
 * a WAIT moves the sequencer's time to its lane's end.  *key: the program's
 * shape, a hash of its STARTs' and WAITs' lanes in order. */
static double predict_s(uint32_t *key)
{
    double t = 0.0, end[RPU_LANES] = {0.0}, cur[RPU_LANES];
    uint32_t i = 0u, m = 0u, k, priced = 0u, h32 = 2166136261u;
    if (s_marks_lost) return 0.0;
    for (k = 0u; k < RPU_LANES; k++) cur[k] = 1e-6 * (double)s_expect0[k];
    while (i < s_words) {
        const uint32_t h = s_ring_words[i], op = RPU_CMD_OP(h), lane = RPU_CMD_LANE(h);
        for (; m < s_n_marks && s_marks[m].at <= i; m++) cur[s_marks[m].lane] = 1e-6 * (double)s_marks[m].us;
        if (lane < RPU_LANES && op == RPU_OP_START) {
            end[lane] = (t > end[lane] ? t : end[lane]) + cur[lane];
            priced += cur[lane] > 0.0;
            h32 = (h32 ^ (op << 8 | lane)) * 16777619u;
        } else if (lane < RPU_LANES && op == RPU_OP_WAIT) {
            if (end[lane] > t) t = end[lane];
            h32 = (h32 ^ (op << 8 | lane)) * 16777619u;
        }
        i += 1u + (op == RPU_OP_REGS ? RPU_CMD_N(h) : op == RPU_OP_REGSO ? 1u + RPU_CMD_N(h) : 0u);
    }
    for (k = 0u; k < RPU_LANES; k++) if (end[k] > t) t = end[k];
    *key = h32;
    return priced ? t : 0.0;
}

/* A program finished without its interrupt: after a few with none ever seen, spin. */
static void irq_missed(void)
{
    if (++s_missed >= 4u && s_irqs == 0u) {
        fprintf(stderr, "inference_seq: the sequencer's interrupt (usr_irq %u) does not arrive: "
                        "the host spins on its state (INFERENCE_SEQ_WAIT=poll)\n", SEQ_IRQ);
        s_events_fd = -1;
    }
}

/* Run the recorded program: END, one DMA into card memory, START, wait. */
void inference_rpu_flush(void)
{
    volatile uint32_t *q = s_ctrl;
    uint32_t st;
    double t0, raw, pred, wake, spin_end;
    uint32_t key = 0u, slot;
    int unseen = 0;                         /* it ended while the host slept, unannounced */
    if (!q || s_words == 0u) return;
    s_ring_words[s_words++] = RPU_CMD_WORD(SEQ_OP_END, 0u, 0u);
    /* the timed wait: asleep with the interrupt armed until s_early_s before the
     * predicted end (the replay, scaled by the shape's measured ratio), then a
     * spin to s_spin_s past it; without a prediction the spin runs from the start */
    raw = s_events_fd >= 0 && s_early_s >= 0.0 ? predict_s(&key) : 0.0;
    slot = key % SHAPES;
    pred = raw * (s_shape[slot].key == key && s_shape[slot].ratio > 0.0 ? s_shape[slot].ratio : 1.0);
    wake = raw > 0.0 && pred > s_early_s ? pred - s_early_s : 0.0;   /* raw > 0: s_early_s >= 0 */
    spin_end = (raw > 0.0 ? pred : 0.0) + s_spin_s;
    if (s_lock_fd >= 0) flock(s_lock_fd, LOCK_EX);
    /* from IDLE: a STATE read after the START write then shows RUN, DONE or ERROR,
     * never the last program's DONE (the card's AXI-Lite may order the two either
     * way).  A program another process left running finishes first. */
    st = state_wait(ST_IDLE, ST_IDLE, 0.0);
    if (st != ST_IDLE) {
        if (st != ST_DONE && st != ST_ERROR) st = state_wait(ST_DONE, ST_ERROR, s_timeout_s);
        q[S_CTRL] = CTRL_RESET;
        st = state_wait(ST_IDLE, ST_IDLE, 1.0);
    }
    if (st != ST_IDLE) {
        fprintf(stderr, "inference_seq: the sequencer does not come back to IDLE (state %u): "
                        "reload the bitstream\n", st);
        s_error = -1;
        goto out;
    }
    /* whole 64-byte lines (the controllers' ECC line): no read-modify-write; the words
     * past END are the ring's, never fetched */
    if (inference_pcie_write(s_prog, s_ring_words, (s_words * 4u + 63u) & ~63u) != 0) {
        s_error = -1;
        goto out;
    }
    if (s_events_fd >= 0) {                 /* an interrupt latched earlier (the driver keeps one) */
        struct pollfd pfd = {s_events_fd, POLLIN, 0};
        uint32_t ev;
        while (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) (void)!read(s_events_fd, &ev, sizeof ev);
    }
    q[S_IRQ_STATUS] = 7u;
    q[S_IRQ_ENABLE] = s_events_fd >= 0 ? IRQ_DONE | IRQ_ERROR : 0u;
    q[S_PROG_LO] = (uint32_t)s_prog;
    q[S_PROG_HI] = (uint32_t)(s_prog >> 32);
    q[S_PROG_WORDS] = s_words;
    q[S_TRACE_LO] = 0u;
    q[S_TRACE_HI] = 0u;
    q[S_WAIT_TIMEOUT] = s_watchdog;
    q[S_CTRL] = CTRL_START;
    t0 = now_s();
    for (;;) {
        double t;
        st = q[S_STATE] & 7u;
        if (st == ST_DONE || st == ST_ERROR) break;
        t = now_s() - t0;
        if (t > s_timeout_s) {
            fprintf(stderr, "inference_seq: a program of %u words did not finish in %.0f s (PC %u): aborted\n",
                    s_words, s_timeout_s, q[S_PC]);
            q[S_CTRL] = CTRL_ABORT;
            st = state_wait(ST_DONE, ST_ERROR, 1.0);
            break;
        }
        if (s_events_fd >= 0 && t < wake) {
            struct pollfd pfd = {s_events_fd, POLLIN, 0};
            const double d = wake - t < 1.0 ? wake - t : 1.0;
            struct timespec ts;
            uint32_t ev;
            ts.tv_sec = (time_t)d;
            ts.tv_nsec = (long)((d - (double)ts.tv_sec) * 1e9);
            s_timed++;
            if (ppoll(&pfd, 1, &ts, NULL) > 0 && (pfd.revents & POLLIN)) {
                (void)!read(s_events_fd, &ev, sizeof ev);   /* ended sooner than predicted */
                s_irqs++;
            } else if (((st = q[S_STATE] & 7u)) == ST_DONE || st == ST_ERROR) {
                unseen = 1;
                irq_missed();
                break;
            }
        } else if (s_events_fd >= 0 && t > spin_end) {
            struct pollfd pfd = {s_events_fd, POLLIN, 0};
            uint32_t ev;
            s_sleeps++;
            if (poll(&pfd, 1, 10) > 0 && (pfd.revents & POLLIN)) {
                (void)!read(s_events_fd, &ev, sizeof ev);
                s_irqs++;
            } else if (((st = q[S_STATE] & 7u)) == ST_DONE || st == ST_ERROR) {
                irq_missed();
                break;
            }
        }
    }
    if (st == ST_ERROR) {
        const uint32_t code = q[S_ERR_CODE], info = q[S_ERR_INFO], pc = q[S_PC];
        fprintf(stderr, "inference_seq: the program stopped with error %u (%s) at word %u of %u, "
                        "info 0x%x (lane %u, register 0x%03x, response %u)\n",
                code, err_name(code), pc, s_words, info, info & 0xFu, (info >> 4) & 0xFFFu, (info >> 16) & 3u);
        dump_program(pc, info & 0xFu);
        q[S_CTRL] = CTRL_RESET;
        (void)state_wait(ST_IDLE, ST_IDLE, 1.0);
        s_error = code ? (int)code : -1;
    } else if (st == ST_DONE) {
        s_calls += q[S_CALLS];
        if (raw > 0.0 && !unseen) {         /* the shape's ratio: a wake on the interrupt adds its
                                             * latency, less than the margin, so the next wait is
                                             * still early enough; an end found after a sleep
                                             * without the interrupt has no time */
            const double meas = now_s() - t0;
            double r = meas / raw;
            r = r < 0.0625 ? 0.0625 : r > 16.0 ? 16.0 : r;   /* the card's BERT: 0.2 of the cost model */
            if (s_shape[slot].key == key && s_shape[slot].ratio > 0.0) {
                s_shape[slot].ratio = 0.75 * s_shape[slot].ratio + 0.25 * r;
            } else {
                s_shape[slot].key = key;
                s_shape[slot].ratio = r;
            }
            s_predicted++;
            s_pred_total_s += pred;
            s_meas_total_s += meas;
        }
    } else {
        s_error = -1;
    }
    q[S_IRQ_ENABLE] = 0u;
    q[S_IRQ_STATUS] = 7u;
out:
    if (s_lock_fd >= 0) flock(s_lock_fd, LOCK_UN);
    s_flushes++;
    s_words_total += s_words;
    s_words = 0u;
    memcpy(s_expect0, s_expect, sizeof s_expect);   /* the next program starts from the latest */
    s_n_marks = 0u;
    s_marks_lost = 0;
}

static void room(uint32_t words)
{
    if (s_words + words > s_ring_bytes / 4u) inference_rpu_flush();
}

/* A Start: the lane's whole argument block on its first call of a run, then
 * only the runs of registers that changed (a gap of up to two unchanged words
 * is sent rather than split, a segment costs two header words). */
void inference_rpu_start(unsigned k)
{
    const inference_rpu_kernel_t *kd = &s_kernels[k];
    const uint32_t n = kd->reg_words, lane = kd->lane;
    const uint32_t *regs = &s_shadow[lane][4];
    uint32_t *sent = s_sent[lane];
    uint32_t *w;
    room(2u * n + 4u);
    w = s_ring_words + s_words;
    if (!(s_sent_valid & (1u << lane))) {
        w[0] = RPU_CMD_WORD(RPU_OP_REGS, lane, n);
        memcpy(w + 1, regs, n * 4u);
        memcpy(sent, regs, n * 4u);
        s_sent_valid |= 1u << lane;
        w += 1u + n;
    } else {
        uint32_t i = 0u;
        while (i < n) {
            uint32_t first, last, gap;
            if (regs[i] == sent[i]) { i++; continue; }
            first = last = i;
            for (i = i + 1u, gap = 0u; i < n && gap <= 2u; i++) {
                if (regs[i] != sent[i]) { last = i; gap = 0u; } else gap++;
            }
            i = last + 1u;
            w[0] = RPU_CMD_WORD(RPU_OP_REGSO, lane, last - first + 1u);
            w[1] = first;
            memcpy(w + 2, regs + first, (last - first + 1u) * 4u);
            memcpy(sent + first, regs + first, (last - first + 1u) * 4u);
            w += 2u + (last - first + 1u);
        }
    }
    w[0] = RPU_CMD_WORD(RPU_OP_START, lane, 0u);
    s_words = (uint32_t)(w + 1 - s_ring_words);
}

void inference_rpu_wait(unsigned k)
{
    room(1u);
    s_ring_words[s_words++] = RPU_CMD_WORD(RPU_OP_WAIT, s_kernels[k].lane, 0u);
}

int inference_rpu_stats(inference_rpu_stats_t *out)
{
    if (!s_ctrl) return -1;
    memset(out, 0, sizeof *out);
    out->batches = s_flushes;               /* this library's programs */
    out->calls = s_calls;                   /* the sequencer's count of them */
    out->lanes = s_ctrl[S_VERSION] >> 16;   /* the lanes built */
    out->irq_missed[SEQ_IRQ] = s_missed;
    out->flushes = s_flushes;
    out->words = s_words_total;
    out->sleeps = s_sleeps;
    out->doorbell = s_events_fd >= 0;       /* 1: the sequencer's interrupt is there (else the host spins) */
    return 0;
}
