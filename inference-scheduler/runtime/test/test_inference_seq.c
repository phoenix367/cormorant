// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

/*
 * test_inference_seq.c — runtime/inference_pcie.c and runtime/inference_seq.c
 * against a fake BCU-1525 (test/test_runtime_seq.py builds and runs it):
 *
 *   - the XDMA device files are regular files in DIR: xdma0_user (BAR0, 1 MiB)
 *     and the card memory, which xdma0_h2c_0 and xdma0_c2h_0 both name;
 *   - a thread plays the command sequencer (doc/plans/BCU1525_SEQ_PLAN.md
 *     §2-§3): it watches CTRL in BAR0, fetches the program from card memory,
 *     writes REGS / REGSO into the kernels' blocks and, at every START,
 *     records the lane's registers as the kernel would see them;
 *   - the test writes kernel registers the way the generated drivers do
 *     (through each instance's Ctrl_BaseAddress), starts and waits, and checks
 *     that every job the sequencer started saw exactly the registers the
 *     host had written for it — across ring-full flushes, runs (REGS again),
 *     an error program and the return to host issue.
 *
 * The sequencer's ISA 2 (doc/plans/CONV8_WIDE_PLAN.md §9): registers the host
 * names as computed (inference_rpu_calc) are CALC entries the fake card computes
 * from its VAR registers — every job still sees the host's registers, random
 * annotations and wrong ones included, on ISA 1 (ignored) and 2 — and a decode
 * step at other positions runs the same programs from card memory.
 *
 * Also the card-memory allocator: first fit, reuse after free, ranges of a
 * process that is gone, a full region; the design-ID checks of
 * inference_pcie_open(); and the timed wait (the fake kernels take
 * E_call_us a call, the events file is a FIFO the fake card writes at DONE):
 * a lost interrupt makes the host spin, the host sleeps through most of a
 * program it predicts, the interrupt ends a sleep that was predicted too long.
 *
 * usage: test_inference_seq DIR      (prints PASS / FAIL lines; exit 0 = all passed)
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "inference_pcie.h"
#include "inference_rpu.h"
#include "rpu_ctrl.h"

#define BAR0_BYTES  0x100000u
#define SEQ_W       (0xC0000u / 4u)
#define MEM_BASE    0x100000000ull
#define MEM_BYTES   0x10000000ull            /* 256 MiB */
#define MAX_JOBS    4096u
#define MAX_PROGS   4096u
#define BAD_VALUE   0xDEADBEEFu              /* a register value the fake kernel answers with SLVERR */

static int failures;
#define CHECK(cond, ...) do { if (!(cond)) { failures++; printf("FAIL %s:%d: ", __FILE__, __LINE__); \
                              printf(__VA_ARGS__); printf("\n"); } } while (0)

/* ---- the fake card ------------------------------------------------------ */

static volatile uint32_t *E;                 /* BAR0 as the "hardware" sees it */
static int E_mem = -1;                       /* card memory */
static volatile int E_stop;
typedef struct { unsigned lane; uint32_t regs[64]; } job_t;
static job_t E_jobs[MAX_JOBS];
static volatile unsigned E_n_jobs;
static unsigned E_programs;
static uint64_t E_prog_at[MAX_PROGS];        /* where each program started */
static uint32_t E_isa = 1u;                  /* 2: CALC and VAR0..3 */
static volatile unsigned E_call_us;          /* how long a fake kernel call takes */
static volatile int E_irq_on;                /* the fake card raises usr_irq 5 */
static int E_irq_fd = -1;                    /* its events file, a FIFO the card side holds open */

/* DONE / ERROR, as IRQ_STATUS bit b: the interrupt where IRQ_ENABLE has it */
static void seq_irq(volatile uint32_t *q, uint32_t b)
{
    const uint32_t ev = 1u;
    q[0x10 / 4] |= b;
    if (E_irq_on && E_irq_fd >= 0 && (q[0x14 / 4] & b))
        if (write(E_irq_fd, &ev, sizeof ev) != (ssize_t)sizeof ev) perror("fake interrupt");
}

static void seq_error(volatile uint32_t *q, uint32_t code, uint32_t info, uint32_t pc)
{
    q[0x2C / 4] = code;
    q[0x30 / 4] = info;
    q[0x24 / 4] = pc;
    q[0x0C / 4] = 4u;                        /* ERROR */
    seq_irq(q, 4u);
}

static void run_program(volatile uint32_t *q)
{
    const uint64_t at = (uint64_t)q[0x18 / 4] | (uint64_t)q[0x1C / 4] << 32;
    const uint32_t words = q[0x20 / 4];
    uint32_t *p = (uint32_t *)malloc((size_t)words * 4u + 4u), pc = 0u, calls = 0u;
    if (!p || pread(E_mem, p, (size_t)words * 4u, (off_t)at) != (ssize_t)words * 4) {
        seq_error(q, 5u, 0u, 0u);
        free(p);
        return;
    }
    if (E_programs < MAX_PROGS) E_prog_at[E_programs] = at;
    E_programs++;
    for (;;) {
        uint32_t h, op, lane, n, i;
        volatile uint32_t *k;
        if (pc >= words) { seq_error(q, 7u, 0u, pc); break; }
        h = p[pc];
        op = RPU_CMD_OP(h);
        lane = RPU_CMD_LANE(h);
        n = RPU_CMD_N(h);
        k = E + ((lane + 1u) << 16) / 4u;
        if (op == 6u) {                      /* END */
            q[0xA0 / 4] = calls;
            q[0x0C / 4] = 3u;                /* DONE */
            seq_irq(q, 1u);
            break;
        }
        if ((op == RPU_OP_REGS || op == RPU_OP_REGSO || op == RPU_OP_START || op == RPU_OP_WAIT) &&
            lane >= RPU_LANES) { seq_error(q, 2u, lane, pc); break; }
        if (op == RPU_OP_REGS) {
            if (n > 124u) { seq_error(q, 3u, lane, pc); break; }
            for (i = 0u; i < n; i++) k[4u + i] = p[pc + 1u + i];
            pc += 1u + n;
        } else if (op == RPU_OP_REGSO) {
            const uint32_t first = p[pc + 1u];
            if (first + n > 124u) { seq_error(q, 3u, lane, pc); break; }
            for (i = 0u; i < n; i++) k[4u + first + i] = p[pc + 2u + i];
            pc += 2u + n;
        } else if (op == RPU_OP_START) {
            int bad = 0;
            for (i = 0u; i < 64u; i++) bad |= k[4u + i] == BAD_VALUE;
            if (bad) { seq_error(q, 4u, (2u << 16) | (0x10u << 4) | lane, pc); break; }
            if (E_n_jobs < MAX_JOBS) {
                E_jobs[E_n_jobs].lane = lane;
                for (i = 0u; i < 64u; i++) E_jobs[E_n_jobs].regs[i] = k[4u + i];
                __atomic_store_n(&E_n_jobs, E_n_jobs + 1u, __ATOMIC_RELEASE);
            }
            if (E_call_us) usleep(E_call_us);
            calls++;
            pc++;
        } else if (op == RPU_OP_WAIT) {
            pc++;
        } else if (op == 9u && E_isa >= 2u) {   /* CALC: min(roundup(VAR + A, 2^q), C) * M + B */
            int bad = 0;
            if (lane >= RPU_LANES) { seq_error(q, 2u, lane, pc); break; }
            if (pc + 1u + 4u * n > words) { seq_error(q, 7u, 0u, pc); break; }
            for (i = 0u; i < n && !bad; i++) {
                const uint32_t *e = p + pc + 1u + 4u * i, r = e[0] & 0x7Fu, w64 = (e[0] >> 7) & 1u;
                const uint32_t mk = (1u << ((e[0] >> 10) & 15u)) - 1u, c = e[1] >> 16;
                uint32_t t = q[0x60 / 4 + ((e[0] >> 8) & 3u)] + (uint32_t)(int32_t)(int16_t)(e[0] >> 16);
                uint64_t v;
                if (r + w64 >= 124u) { seq_error(q, 3u, lane, pc); bad = 1; break; }
                t = (t + mk) & ~mk;
                if (c && t > c) t = c;
                v = (uint64_t)(t & 0x3FFFFFFu) * (e[1] & 0xFFFFu) + ((uint64_t)e[3] << 32 | e[2]);
                k[4u + r] = (uint32_t)v;
                if (w64) k[5u + r] = (uint32_t)(v >> 32);
            }
            if (bad) break;
            pc += 1u + 4u * n;
        } else {
            seq_error(q, 1u, 0u, pc);
            break;
        }
    }
    free(p);
}

static void *sequencer(void *arg)
{
    volatile uint32_t *q = E + SEQ_W;
    (void)arg;
    while (!E_stop) {
        const uint32_t c = q[0x08 / 4], st = q[0x0C / 4] & 7u;
        if (c == 0u) continue;
        q[0x08 / 4] = 0u;
        if (c & 8u) {                        /* RESET: from IDLE, DONE or ERROR */
            if (st == 0u || st == 3u || st == 4u) q[0x0C / 4] = 0u;
        } else if (c & 1u) {                 /* START: from IDLE or DONE */
            if (st == 0u || st == 3u) {
                q[0x0C / 4] = 1u;
                run_program(q);
            }
        }
    }
    return NULL;
}

static int make_card(const char *dir)
{
    char path[512], mem[512];
    int fd;
    snprintf(path, sizeof path, "%s/xdma0_user", dir);
    fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0 || ftruncate(fd, BAR0_BYTES) != 0) return -1;
    E = (volatile uint32_t *)mmap(NULL, BAR0_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (E == MAP_FAILED) return -1;
    snprintf(mem, sizeof mem, "%s/card_memory", dir);
    E_mem = open(mem, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (E_mem < 0) return -1;
    snprintf(path, sizeof path, "%s/xdma0_h2c_0", dir);
    unlink(path);
    if (symlink(mem, path) != 0) return -1;
    snprintf(path, sizeof path, "%s/xdma0_c2h_0", dir);
    unlink(path);
    if (symlink(mem, path) != 0) return -1;
    /* the sequencer's interrupt: held open read-write, so the library's read-only open
     * does not block */
    snprintf(path, sizeof path, "%s/xdma0_events_5", dir);
    unlink(path);
    if (mkfifo(path, 0644) != 0) return -1;
    E_irq_fd = open(path, O_RDWR | O_NONBLOCK);
    return E_irq_fd < 0 ? -1 : 0;
}

/* layout 2 (the sequencer), channel C0 built, kernel set; C0 calibrated, kernel clock locked */
static void set_design(uint32_t set, uint32_t status)
{
    E[0] = 0xBC150000u | 2u << 12 | 1u << 8 | set;
    E[0x1000 / 4] = status;
    E[SEQ_W] = 0x53455131u;
    E[SEQ_W + 1] = 0x1Fu << 16 | 5u << 8 | E_isa;
}

/* ---- the library's side --------------------------------------------------- */

static uint64_t g_base[3];
static inference_rpu_kernel_t g_kernels[3] = {
    {RPU_LANE_VECTOROP, 28u, &g_base[0]},
    {RPU_LANE_CONV, 51u, &g_base[1]},
    {RPU_LANE_ROWOPS, 27u, &g_base[2]},
};

const inference_rpu_kernel_t *inference_rpu_kernels(unsigned *count)
{
    *count = 3u;
    return g_kernels;
}

static uint32_t g_model[3][64];              /* what each kernel's registers should hold */
static job_t g_expect[MAX_JOBS];
static unsigned g_n_expect;

static uint32_t rnd(void)
{
    static uint64_t x = 0x9E3779B97F4A7C15ull;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (uint32_t)x;
}

/* A job as a generated run_*() issues it: some registers written through the
 * driver's base (the shadow page while the sequencer drives), Start, a wait
 * (wait < 0: maybe). */
static void job_w(unsigned k, unsigned changes, int wait)
{
    volatile uint32_t *r = (volatile uint32_t *)(uintptr_t)g_base[k];
    unsigned i;
    for (i = 0u; i < changes; i++) {
        const unsigned w = rnd() % g_kernels[k].reg_words;
        uint32_t v = rnd();
        if (v == BAD_VALUE) v++;
        r[4u + w] = v;
        g_model[k][w] = v;
    }
    g_expect[g_n_expect].lane = g_kernels[k].lane;
    memcpy(g_expect[g_n_expect].regs, g_model[k], sizeof g_model[k]);
    g_n_expect++;
    inference_rpu_start(k);
    if (wait < 0 ? (int)(rnd() & 1u) : wait) inference_rpu_wait(k);
}

static void job(unsigned k, unsigned changes) { job_w(k, changes, -1); }

static void check_jobs(const char *what)
{
    unsigned i, bad = 0u;
    CHECK(E_n_jobs == g_n_expect, "%s: the sequencer started %u jobs, the host issued %u", what, E_n_jobs,
          g_n_expect);
    for (i = 0u; i < g_n_expect && i < E_n_jobs; i++) {
        const unsigned k = g_expect[i].lane == RPU_LANE_VECTOROP ? 0u : g_expect[i].lane == RPU_LANE_CONV ? 1u : 2u;
        if (E_jobs[i].lane != g_expect[i].lane ||
            memcmp(E_jobs[i].regs, g_expect[i].regs, g_kernels[k].reg_words * 4u) != 0) {
            if (bad++ < 3u) printf("  job %u: lane %u (expected %u), registers differ\n", i, E_jobs[i].lane,
                                   g_expect[i].lane);
        }
    }
    CHECK(bad == 0u, "%s: %u jobs started with other registers than the host wrote", what, bad);
    if (!bad && E_n_jobs == g_n_expect) printf("PASS %s (%u jobs)\n", what, g_n_expect);
}

/* job(), with up to three of the call's registers named as computed: random
 * variables (their values change now and then: a new program), terms and
 * widths — whether they hold or not, the job must see the host's registers. */
static uint32_t g_val[4];
static void job_calc(unsigned k, unsigned changes)
{
    const unsigned n = rnd() % 4u, words = g_kernels[k].reg_words;
    unsigned i;
    if ((rnd() & 15u) == 0u) g_val[rnd() % 4u] = rnd() % 5000u;
    for (i = 0u; i < n; i++) {
        const unsigned r = rnd() % words, w64 = (rnd() & 1u) && r + 1u < words, var = rnd() % 4u;
        inference_rpu_calc(k, 0x10u + 4u * r, w64, var, g_val[var], (int)(rnd() % 64u) - 32,
                           rnd() % 6u, (rnd() & 1u) ? rnd() % 4096u : 0u, rnd() & 0xFFFFu);
    }
    job_w(k, changes, -1);
}

static void set_reg(unsigned k, unsigned w, uint32_t v)
{
    ((volatile uint32_t *)(uintptr_t)g_base[k])[4u + w] = v;
    g_model[k][w] = v;
}

static void start_wait(unsigned k)
{
    g_expect[g_n_expect].lane = g_kernels[k].lane;
    memcpy(g_expect[g_n_expect].regs, g_model[k], sizeof g_model[k]);
    g_n_expect++;
    inference_rpu_start(k);
    inference_rpu_wait(k);
}

/* A decode step at `pos`, as the generated code issues it: a KV-cache row address
 * (RowOps' 64-bit c at 0x40) at base + 64 pos, a key count (ConvKernel's out_ch at
 * 0x60, VectorOP's size at 0x34) min(roundup(pos + 1, 16), 1024), the softmax mask
 * (0x7C) pos + 1 | 1 << 16; a host op between two programs.  calc: the registers
 * named (INFERENCE_SEQ_CALC). */
static void decode_step(uint32_t pos, int calc)
{
    const uint32_t keys = (pos + 16u) / 16u * 16u > 1024u ? 1024u : (pos + 16u) / 16u * 16u;
    const uint64_t kv = 0x123400000ull + 64ull * pos;
    inference_rpu_enter(0);
    set_reg(2u, 12u, (uint32_t)kv);
    set_reg(2u, 13u, (uint32_t)(kv >> 32));
    set_reg(2u, 3u, 7u);
    if (calc) inference_rpu_calc(2u, 0x40u, 1u, 0u, pos, 0, 0u, 0u, 64u);
    start_wait(2u);
    set_reg(1u, 20u, keys);
    set_reg(1u, 5u, 0x55u);
    if (calc) inference_rpu_calc(1u, 0x60u, 0u, 0u, pos, 1, 4u, 1024u, 1u);
    start_wait(1u);
    set_reg(1u, 20u, 64u);                       /* = keys at pos 48 .. 63: sent all the same */
    start_wait(1u);
    inference_rpu_flush();                       /* a host op */
    set_reg(0u, 9u, keys);
    set_reg(0u, 27u, (pos + 1u) | 1u << 16);
    if (calc) {
        inference_rpu_calc(0u, 0x34u, 0u, 0u, pos, 1, 4u, 1024u, 1u);
        inference_rpu_calc(0u, 0x7Cu, 0u, 0u, pos, 1, 0u, 0u, 1u);
    }
    start_wait(0u);
    set_reg(2u, 12u, 0x777u);                    /* RowOps' c again: the last CALC wrote it */
    set_reg(2u, 13u, 0u);
    start_wait(2u);
    inference_rpu_flush();
}

static void test_calc(void)
{
    static const uint32_t pos[] = {5u, 17u, 50u, 300u, 1000u, 1023u, 2000u};
    const int before = failures;
    unsigned i, r, p;
    int rc;
    uint64_t first[2] = {0u, 0u};

    /* random calls with random annotations, on ISA 1 (ignored) and on 2; the cache small
     * enough to start over */
    for (E_isa = 1u; E_isa <= 2u; E_isa++) {
        set_design(0x16u, 0x11u);
        setenv("INFERENCE_SEQ_CACHE_KB", "64", 1);
        E_n_jobs = g_n_expect = 0u;
        rc = inference_rpu_select(4096u);
        CHECK(rc == 1, "ISA %u: select %d", E_isa, rc);
        for (r = 0u; r < 6u; r++) {
            inference_rpu_enter(0);
            for (i = 0u; i < 250u; i++) job_calc(rnd() % 3u, rnd() % 6u);
            inference_rpu_flush();
        }
        CHECK(inference_rpu_error() == 0, "ISA %u: error %d", E_isa, inference_rpu_error());
        inference_rpu_detach();
        unsetenv("INFERENCE_SEQ_CACHE_KB");
        check_jobs(E_isa == 1u ? "ISA 1, annotations ignored: sequencer jobs == host registers" :
                                 "ISA 2, computed registers: sequencer jobs == host registers");
    }
    E_isa = 2u;

    /* a decode step at seven positions: the same two programs from card memory */
    E_n_jobs = g_n_expect = 0u;
    CHECK(inference_rpu_select(0u) == 1, "select");
    for (p = 0u; p < sizeof pos / sizeof pos[0]; p++) {
        const unsigned at = E_programs;
        decode_step(pos[p], 1);
        CHECK(E_programs == at + 2u, "pos %u: %u programs", pos[p], E_programs - at);
        if (p == 0u) {
            first[0] = E_prog_at[at];
            first[1] = E_prog_at[at + 1u];
            CHECK(first[0] != first[1], "two programs at one address");
        } else {
            CHECK(E_prog_at[at] == first[0] && E_prog_at[at + 1u] == first[1],
                  "pos %u: programs at 0x%llx, 0x%llx, not where pos %u's are", pos[p],
                  (unsigned long long)E_prog_at[at], (unsigned long long)E_prog_at[at + 1u], pos[0]);
        }
    }
    /* without the annotations the programs carry the position: others */
    {
        const unsigned at = E_programs;
        decode_step(301u, 0);
        decode_step(302u, 0);
        CHECK(E_prog_at[at] != E_prog_at[at + 2u], "unannotated programs at two positions: one program");
    }
    CHECK(inference_rpu_error() == 0, "error %d", inference_rpu_error());
    inference_rpu_detach();
    check_jobs("decode steps: sequencer jobs == host registers");
    if (failures == before) printf("PASS decode steps: one program set at every position\n");
    E_isa = 1u;
    set_design(0x16u, 0x11u);
}

static double now(clockid_t c)
{
    struct timespec ts;
    clock_gettime(c, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* One program on ConvKernel's lane: `calls` jobs, each waited on; its wall and
 * this thread's CPU time. */
static void timed_program(unsigned calls, double *wall, double *cpu)
{
    const double w0 = now(CLOCK_MONOTONIC), c0 = now(CLOCK_THREAD_CPUTIME_ID);
    unsigned i;
    inference_rpu_enter(0);
    for (i = 0u; i < calls; i++) job_w(1u, 2u, 1);
    inference_rpu_flush();
    *wall = now(CLOCK_MONOTONIC) - w0;
    *cpu = now(CLOCK_THREAD_CPUTIME_ID) - c0;
}

static void test_timed_wait(void)
{
    inference_rpu_stats_t st;
    double wall, cpu, walls = 0.0, cpus = 0.0, first = 0.0;
    unsigned i;
    const int before = failures;
    unsetenv("INFERENCE_SEQ_WAIT");              /* the interrupt, the timed wait (1000 us early) */
    E_call_us = 2000u;

    /* the interrupt lost, a prediction 10x too long (4 calls: 80 ms, 8 run): the
     * host sleeps to the prediction, then after four such programs it spins */
    E_irq_on = 0;
    CHECK(inference_rpu_select(1u << 16) == 1 && inference_rpu_stats(&st) == 0 && st.doorbell == 1u,
          "no interrupt to wait on");
    inference_rpu_expect(1u, 20000u);
    for (i = 0u; i < 4u; i++) {
        timed_program(4u, &wall, &cpu);
        if (i == 0u) first = wall;
    }
    CHECK(first > 0.060, "the first program did not sleep to its prediction: %.1f ms", 1e3 * first);
    CHECK(inference_rpu_stats(&st) == 0 && st.doorbell == 0u && st.irq_missed[5] == 4u,
          "four programs without their interrupt: still sleeping on it (missed %u)", st.irq_missed[5]);
    timed_program(4u, &wall, &cpu);
    CHECK(wall < 0.040, "spinning, a program of 8 ms took %.1f ms", 1e3 * wall);
    inference_rpu_detach();

    /* the interrupt there, the prediction right (4 calls of 5 ms): asleep most of the time */
    E_irq_on = 1;
    E_call_us = 5000u;
    CHECK(inference_rpu_select(1u << 16) == 1, "select");
    inference_rpu_expect(1u, 5000u);
    for (i = 0u; i < 6u; i++) {
        timed_program(4u, &wall, &cpu);
        walls += wall;
        cpus += cpu;
    }
    CHECK(cpus < 0.5 * walls, "programs of 20 ms predicted right: %.1f ms of CPU in %.1f ms", 1e3 * cpus,
          1e3 * walls);
    /* predicted 10x too long: the interrupt ends the sleep */
    inference_rpu_expect(1u, 50000u);
    timed_program(4u, &wall, &cpu);
    CHECK(wall < 0.100, "a program of 20 ms predicted at 200: the interrupt did not end the sleep (%.1f ms)",
          1e3 * wall);
    CHECK(inference_rpu_error() == 0, "error %d", inference_rpu_error());
    inference_rpu_detach();
    E_call_us = 0u;
    check_jobs("timed wait: sequencer jobs == host registers");
    if (failures == before)
        printf("PASS timed wait (asleep %.0f %% of the programs)\n", 100.0 * (1.0 - cpus / walls));
}

static void test_allocator(void)
{
    uint64_t a, b, c, d, big;
    int fds[2];
    pid_t pid;
    a = inference_pcie_alloc(5000u);
    b = inference_pcie_alloc(4096u);
    CHECK(a == MEM_BASE && b == MEM_BASE + 8192u, "first fit: a 0x%llx b 0x%llx", (unsigned long long)a,
          (unsigned long long)b);
    inference_pcie_free(a);
    c = inference_pcie_alloc(4096u);
    CHECK(c == a, "a freed range is reused: 0x%llx", (unsigned long long)c);
    /* a process that takes a range and dies without freeing it */
    if (pipe(fds) != 0) { CHECK(0, "pipe"); return; }
    pid = fork();
    if (pid == 0) {
        uint64_t x = inference_pcie_alloc(1u << 20);
        if (write(fds[1], &x, sizeof x) != (ssize_t)sizeof x) _exit(2);
        _exit(0);
    }
    if (read(fds[0], &d, sizeof d) != (ssize_t)sizeof d) d = 0u;
    waitpid(pid, NULL, 0);
    close(fds[0]);
    close(fds[1]);
    CHECK(d == MEM_BASE + 12288u, "the child's range at 0x%llx", (unsigned long long)d);
    d = inference_pcie_alloc(1u << 20);
    CHECK(d == MEM_BASE + 12288u, "a dead process's range is reused: 0x%llx", (unsigned long long)d);
    big = inference_pcie_alloc((size_t)MEM_BYTES);
    CHECK(big == 0u, "a range larger than the region's rest: 0x%llx", (unsigned long long)big);
    inference_pcie_free(b);
    inference_pcie_free(c);
    inference_pcie_free(d);
    if (!failures) printf("PASS allocator\n");
}

/* layout 3: without INFERENCE_PCIE_MEM the region is the interleaved window, 4 GiB into each of
 * the four channels, and every channel must have calibrated; layout 2 has no window */
static void test_window(void)
{
    uint64_t a;
    const int before = failures;
    inference_pcie_close();                  /* the design checks left it open once */
    unsetenv("INFERENCE_PCIE_MEM");
    E[0] = 0xBC150000u | 3u << 12 | 0xFu << 8 | 0x16u;
    E[0x1000 / 4] = 0x1Fu;
    CHECK(inference_pcie_open(INFERENCE_PCIE_SET_INT16) == 0, "a layout-3 design does not open");
    a = inference_pcie_alloc(4096u);
    CHECK(a == 0x4400000000ull, "the layout-3 default region starts at 0x%llx", (unsigned long long)a);
    inference_pcie_free(a);
    inference_pcie_close();
    E[0x1000 / 4] = 0x17u;
    CHECK(inference_pcie_open(INFERENCE_PCIE_SET_INT16) != 0, "opens the window with C3 not calibrated");
    E[0] = 0xBC150000u | 2u << 12 | 0xFu << 8 | 0x16u;
    E[0x1000 / 4] = 0x1Fu;
    setenv("INFERENCE_PCIE_MEM", "0x4400000000:0x10000000", 1);
    CHECK(inference_pcie_open(INFERENCE_PCIE_SET_INT16) != 0, "a layout-2 design opens a region in the window");
    setenv("INFERENCE_PCIE_MEM", "0x100000000:0x10000000", 1);
    set_design(0x16u, 0x11u);
    CHECK(inference_pcie_open(INFERENCE_PCIE_SET_INT16) == 0, "the layout-2 design does not open again");
    if (failures == before) printf("PASS interleaved window\n");
}

int main(int argc, char **argv)
{
    char dev[512];
    pthread_t th;
    unsigned i, r;
    int rc;
    inference_rpu_stats_t st;

    if (argc != 2) { fprintf(stderr, "usage: %s DIR\n", argv[0]); return 2; }
    if (make_card(argv[1]) != 0) { perror("fake card"); return 2; }
    snprintf(dev, sizeof dev, "%s/xdma0", argv[1]);
    setenv("INFERENCE_PCIE_DEV", dev, 1);
    setenv("INFERENCE_PCIE_MEM", "0x100000000:0x10000000", 1);
    setenv("INFERENCE_SEQ_WAIT", "poll", 1);     /* no events file here */

    /* the design checks */
    set_design(0x16u, 0x11u);
    CHECK(inference_pcie_open(INFERENCE_PCIE_SET_I8) != 0, "an 8-bit library opens an int16 design");
    set_design(0x16u, 0x10u);
    CHECK(inference_pcie_open(INFERENCE_PCIE_SET_INT16) != 0, "opens with C0 not calibrated");
    set_design(0x16u, 0x01u);
    CHECK(inference_pcie_open(INFERENCE_PCIE_SET_INT16) != 0, "opens with the kernel clock not locked");
    set_design(0x16u, 0x11u);
    CHECK(inference_pcie_open(INFERENCE_PCIE_SET_INT16) == 0, "does not open a good design");
    CHECK(inference_pcie_open(INFERENCE_PCIE_SET_INT16) == 0, "second open");
    inference_pcie_close();
    CHECK(inference_pcie_bar() != NULL, "closed by the first of two closes");
    if (failures) return 1;
    printf("PASS design checks\n");

    test_window();
    test_allocator();

    /* the kernels' blocks as the bitstream left them; the drivers' Initialize */
    for (i = 0u; i < 3u; i++) {
        volatile uint32_t *k = E + ((g_kernels[i].lane + 1u) << 16) / 4u;
        unsigned w;
        k[0] = 4u;                           /* ap_idle */
        for (w = 0u; w < 64u; w++) g_model[i][w] = k[4u + w] = 0x1000u * (i + 1u) + w;
        g_base[i] = (uint64_t)(uintptr_t)inference_pcie_kernel(g_kernels[i].lane + 1u);
    }
    if (pthread_create(&th, NULL, sequencer, NULL) != 0) { perror("thread"); return 2; }

    setenv("INFERENCE_SEQ", "0", 1);
    CHECK(inference_rpu_select(0u) == 0 && !inference_rpu_active(), "INFERENCE_SEQ=0 attaches");
    unsetenv("INFERENCE_SEQ");
    rc = inference_rpu_select(4096u);            /* a small program: flushes when it is full */
    CHECK(rc == 1 && inference_rpu_active(), "select: %d", rc);
    CHECK(g_base[0] != (uint64_t)(uintptr_t)inference_pcie_kernel(1u), "the shadow pages are not in place");

    /* runs of random jobs: each run sends every lane's whole block again */
    for (r = 0u; r < 4u; r++) {
        inference_rpu_enter(0);
        for (i = 0u; i < 300u; i++) job(rnd() % 3u, rnd() % 6u);
        inference_rpu_flush();
    }
    check_jobs("sequencer jobs == host registers");
    CHECK(E_programs > 4u, "the program never filled up (%u programs)", E_programs);
    CHECK(inference_rpu_error() == 0, "error %d", inference_rpu_error());

    /* a program that stops: the error, then the next program runs */
    {
        volatile uint32_t *k = (volatile uint32_t *)(uintptr_t)g_base[1];
        const unsigned before = E_n_jobs;
        k[4u + 3u] = BAD_VALUE;
        inference_rpu_start(1u);
        inference_rpu_flush();
        CHECK(inference_rpu_error() == 4, "the program's error: %d", inference_rpu_error());
        CHECK(E_n_jobs == before, "a job started after the error");
        k[4u + 3u] = g_model[1][3] = 0x77u;
        inference_rpu_enter(0);                  /* the kernel's block is unknown: REGS again */
        g_n_expect = before;
        job(1u, 1u);
        inference_rpu_flush();
        CHECK(E_n_jobs == before + 1u && E_jobs[before].regs[3] == 0x77u, "no recovery after the error");
        if (inference_rpu_error() == 4 && E_n_jobs == before + 1u) printf("PASS error, then recovery\n");
    }

    CHECK(inference_rpu_stats(&st) == 0 && st.flushes >= E_programs && st.calls == E_n_jobs,
          "stats: %u flushes, %u calls (%u programs, %u jobs)", st.flushes, st.calls, E_programs, E_n_jobs);

    /* back to host issue: the drivers' bases are the BAR0 slots again */
    inference_rpu_set_mode(INFERENCE_RPU_MODE_A53);
    CHECK(!inference_rpu_active(), "active after A53 mode");
    for (i = 0u; i < 3u; i++)
        CHECK(g_base[i] == (uint64_t)(uintptr_t)inference_pcie_kernel(g_kernels[i].lane + 1u),
              "kernel %u's base not restored", i);
    inference_rpu_detach();
    CHECK(inference_rpu_mode() == -1, "attached after detach");

    test_timed_wait();
    test_calc();

    E_stop = 1;
    pthread_join(th, NULL);
    inference_pcie_close();
    CHECK(inference_pcie_bar() == NULL, "open after the last close");
    printf(failures ? "FAILED (%d)\n" : "ALL PASSED\n", failures);
    return failures ? 1 : 0;
}
