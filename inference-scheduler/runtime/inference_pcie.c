// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

/*
 * inference_pcie.c — the BCU-1525 card through the XDMA driver (inference_pcie.h,
 * doc/plans/BCU1525_PLAN.md §3.2): BAR0, the DMA channels, the event files and
 * the card-memory allocator every library on the host shares.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "inference_pcie.h"

#define BAR0_BYTES        0x100000u
#define REG_ID            (0x0000u / 4u)
#define REG_STATUS        (0x1000u / 4u)     /* [3:0] calibrated channels, [4] kernel clock locked */
#define CHAN_SHIFT        36                 /* DDR4 channel c at c << 36 */
#define ALIAS_BIT         (1ull << 38)       /* layout 3: the interleaved window (channels 0 .. 2^k - 1) */
#define DMA_CHUNK         (64u << 20)
#define PAGE              4096u
#define MEM_BASE_DEFAULT  0x100000000ull     /* channel 0, 4 GiB in (layout 3: the window, 4 GiB in on each) */
#define MEM_BYTES_DEFAULT 0x200000000ull     /* 8 GiB */
#define MEM_MAGIC         0x434D454Du        /* "CMEM" */
#define MEM_VERSION       1u
#define MEM_ENTRIES       4096u
#define MAX_EVENTS        16u

struct mem_entry { uint64_t base, bytes; int32_t pid; uint32_t used; };
struct mem_table { uint32_t magic, version, entries, pad; struct mem_entry e[MEM_ENTRIES]; };

static int       s_refs;
static char      s_dev[200];
static volatile uint32_t *s_bar;
static uint32_t  s_id;
static int       s_user = -1, s_h2c = -1, s_c2h = -1;
static int       s_events[MAX_EVENTS];      /* valid where s_events_tried: the fd, or -1 */
static uint8_t   s_events_tried[MAX_EVENTS];
static int       s_mem_fd = -1;
static struct mem_table *s_mem;
static uint64_t  s_mem_base = MEM_BASE_DEFAULT, s_mem_bytes = MEM_BYTES_DEFAULT;
static int       s_mem_env;                 /* the region came from INFERENCE_PCIE_MEM */
static inference_pcie_stats_t s_stats;

/* /dev/shm/cormorant-<the device's path, /dev/ dropped, '/' -> '_'>-<what>:
 * /dev/xdma0 -> cormorant-xdma0-mem */
static void shm_path(char *out, size_t n, const char *what)
{
    char name[sizeof s_dev];
    const char *d = strncmp(s_dev, "/dev/", 5) == 0 ? s_dev + 5 : s_dev;
    size_t i;
    while (*d == '/') d++;
    for (i = 0u; d[i] && i + 1u < sizeof name; i++) name[i] = d[i] == '/' ? '_' : d[i];
    name[i] = '\0';
    snprintf(out, n, "/dev/shm/cormorant-%s-%s", name, what);
}

static void close_all(void)
{
    unsigned i;
    if (s_bar) munmap((void *)s_bar, BAR0_BYTES);
    s_bar = NULL;
    if (s_user >= 0) close(s_user);
    if (s_h2c >= 0) close(s_h2c);
    if (s_c2h >= 0) close(s_c2h);
    s_user = s_h2c = s_c2h = -1;
    for (i = 0u; i < MAX_EVENTS; i++) {
        if (s_events_tried[i] && s_events[i] >= 0) close(s_events[i]);
        s_events_tried[i] = 0u;
    }
    if (s_mem) munmap(s_mem, sizeof *s_mem);
    s_mem = NULL;
    if (s_mem_fd >= 0) close(s_mem_fd);
    s_mem_fd = -1;
}

static int open_dev(const char *suffix, int flags)
{
    char path[256];
    int fd;
    snprintf(path, sizeof path, "%s_%s", s_dev, suffix);
    fd = open(path, flags | O_CLOEXEC);
    if (fd < 0) fprintf(stderr, "inference_pcie: cannot open %s: %s\n", path, strerror(errno));
    return fd;
}

/* "base:bytes" (any base strtoull takes) */
static int parse_region(const char *s)
{
    char *end;
    uint64_t base = strtoull(s, &end, 0), bytes;
    if (*end != ':') return -1;
    bytes = strtoull(end + 1, &end, 0);
    if (*end != '\0' || bytes < PAGE || (base & (PAGE - 1u))) return -1;
    s_mem_base = base;
    s_mem_bytes = bytes & ~(uint64_t)(PAGE - 1u);
    return 0;
}

static int open_table(void)
{
    char path[256];
    struct stat st;
    void *p;
    shm_path(path, sizeof path, "mem");
    s_mem_fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    if (s_mem_fd < 0) {
        fprintf(stderr, "inference_pcie: cannot open the card-memory table %s: %s\n", path, strerror(errno));
        return -1;
    }
    (void)fchmod(s_mem_fd, 0666);           /* every user of the card, whatever the umask */
    flock(s_mem_fd, LOCK_EX);
    if (fstat(s_mem_fd, &st) != 0 || ((size_t)st.st_size < sizeof *s_mem &&
                                      ftruncate(s_mem_fd, (off_t)sizeof *s_mem) != 0)) {
        flock(s_mem_fd, LOCK_UN);
        fprintf(stderr, "inference_pcie: cannot size the card-memory table %s\n", path);
        return -1;
    }
    p = mmap(NULL, sizeof *s_mem, PROT_READ | PROT_WRITE, MAP_SHARED, s_mem_fd, 0);
    if (p == MAP_FAILED) { flock(s_mem_fd, LOCK_UN); return -1; }
    s_mem = (struct mem_table *)p;
    if (s_mem->magic != MEM_MAGIC || s_mem->version != MEM_VERSION || s_mem->entries != MEM_ENTRIES) {
        memset(s_mem, 0, sizeof *s_mem);
        s_mem->magic = MEM_MAGIC;
        s_mem->version = MEM_VERSION;
        s_mem->entries = MEM_ENTRIES;
    }
    flock(s_mem_fd, LOCK_UN);
    return 0;
}

int inference_pcie_open(unsigned kernel_set)
{
    const char *env;
    uint32_t status, chan, first, last, chmask, kbits;
    void *m;

    if (s_refs > 0) { s_refs++; return 0; }
    env = getenv("INFERENCE_PCIE_DEV");
    snprintf(s_dev, sizeof s_dev, "%s", env && *env ? env : "/dev/xdma0");
    env = getenv("INFERENCE_PCIE_MEM");
    s_mem_env = env && *env;
    if (s_mem_env && parse_region(env) != 0) {
        fprintf(stderr, "inference_pcie: INFERENCE_PCIE_MEM=%s is not base:bytes (4 KiB aligned)\n", env);
        return -1;
    }
    s_user = open_dev("user", O_RDWR | O_SYNC);
    s_h2c = open_dev("h2c_0", O_WRONLY);
    s_c2h = open_dev("c2h_0", O_RDONLY);
    if (s_user < 0 || s_h2c < 0 || s_c2h < 0) { close_all(); return -1; }
    m = mmap(NULL, BAR0_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, s_user, 0);
    if (m == MAP_FAILED) {
        fprintf(stderr, "inference_pcie: cannot map BAR0: %s\n", strerror(errno));
        close_all();
        return -1;
    }
    s_bar = (volatile uint32_t *)m;
    s_id = s_bar[REG_ID];
    if ((s_id >> 16) != 0xBC15u) {
        fprintf(stderr, "inference_pcie: design ID 0x%08x: not a Cormorant BCU-1525 design\n", s_id);
        close_all();
        return -1;
    }
    if (kernel_set && (s_id & 0xFFu) != kernel_set) {
        fprintf(stderr, "inference_pcie: design ID 0x%08x has kernel set 0x%02x, this library was generated "
                        "for 0x%02x\n", s_id, s_id & 0xFFu, kernel_set);
        close_all();
        return -1;
    }
    /* touch nothing behind a clock that does not run: the kernels' blocks need the
     * kernel MMCM, card memory a calibrated controller (bcu_card.py status) */
    status = s_bar[REG_STATUS];
    if (!(status & 0x10u)) {
        fprintf(stderr, "inference_pcie: the kernel clock is not locked (status 0x%08x)\n", status);
        close_all();
        return -1;
    }
    /* layout 3 (bd.tcl): every memory master reaches the interleaved window at 1 << 38, its
     * 4 KiB pages round robin over channels 0 .. 2^k - 1 — the default region there, on
     * every channel 4 GiB in (doc/plans/CONV8_WIDE_PLAN.md §7) */
    chmask = (s_id >> 8) & 0xFu;
    kbits = ((s_id >> 12) & 0xFu) < 3u ? 0u : chmask == 0xFu ? 2u : chmask == 0x3u ? 1u : 0u;
    if (!s_mem_env) s_mem_base = kbits ? ALIAS_BIT + ((uint64_t)MEM_BASE_DEFAULT << kbits) : MEM_BASE_DEFAULT;
    if (s_mem_base & ALIAS_BIT) {
        /* the window holds 2^k times the smallest module: 32 GB on the card */
        if (!kbits || s_mem_base + s_mem_bytes > ALIAS_BIT + ((32ull << 30) << kbits)) {
            fprintf(stderr, "inference_pcie: card memory 0x%llx:0x%llx is in the interleaved window, which "
                            "design ID 0x%08x %s\n", (unsigned long long)s_mem_base,
                    (unsigned long long)s_mem_bytes, s_id, kbits ? "ends below" : "does not have (layout 3)");
            close_all();
            return -1;
        }
        first = 0u;
        last = (1u << kbits) - 1u;
    } else {
        first = (uint32_t)(s_mem_base >> CHAN_SHIFT);
        last = (uint32_t)((s_mem_base + s_mem_bytes - 1u) >> CHAN_SHIFT);
    }
    for (chan = first; chan <= last; chan++) {
        if (chan > 3u || !((s_id >> 8) & (1u << chan)) || !(status & (1u << chan))) {
            fprintf(stderr, "inference_pcie: card memory 0x%llx:0x%llx reaches channel C%u, which is not built "
                            "or did not calibrate (ID 0x%08x, status 0x%08x)\n",
                    (unsigned long long)s_mem_base, (unsigned long long)s_mem_bytes, chan, s_id, status);
            close_all();
            return -1;
        }
    }
    if (open_table() != 0) { close_all(); return -1; }
    s_refs = 1;
    return 0;
}

void inference_pcie_close(void)
{
    if (s_refs <= 0 || --s_refs > 0) return;
    close_all();
}

uint32_t inference_pcie_design_id(void) { return s_bar ? s_id : 0u; }
volatile uint32_t *inference_pcie_bar(void) { return s_bar; }

void *inference_pcie_kernel(unsigned slot)
{
    return s_bar && slot < 16u ? (void *)((volatile uint8_t *)s_bar + ((size_t)slot << 16)) : NULL;
}

int inference_pcie_write(uint64_t card, const void *src, size_t bytes)
{
    const uint8_t *p = (const uint8_t *)src;
    s_stats.h2c_bytes += bytes;
    s_stats.h2c_calls++;
    while (bytes) {
        size_t chunk = bytes > DMA_CHUNK ? DMA_CHUNK : bytes;
        ssize_t w = pwrite(s_h2c, p, chunk, (off_t)card);
        if (w <= 0) {
            fprintf(stderr, "inference_pcie: H2C write of %zu bytes at 0x%llx: %s\n", chunk,
                    (unsigned long long)card, w < 0 ? strerror(errno) : "short");
            return -1;
        }
        p += w;
        card += (uint64_t)w;
        bytes -= (size_t)w;
    }
    return 0;
}

int inference_pcie_read(uint64_t card, void *dst, size_t bytes)
{
    uint8_t *p = (uint8_t *)dst;
    s_stats.c2h_bytes += bytes;
    s_stats.c2h_calls++;
    while (bytes) {
        size_t chunk = bytes > DMA_CHUNK ? DMA_CHUNK : bytes;
        ssize_t r = pread(s_c2h, p, chunk, (off_t)card);
        if (r <= 0) {
            fprintf(stderr, "inference_pcie: C2H read of %zu bytes at 0x%llx: %s\n", chunk,
                    (unsigned long long)card, r < 0 ? strerror(errno) : "short");
            return -1;
        }
        p += r;
        card += (uint64_t)r;
        bytes -= (size_t)r;
    }
    return 0;
}

/* A range in use whose process is gone. */
static int stale(const struct mem_entry *e)
{
    return e->pid != (int32_t)getpid() && kill((pid_t)e->pid, 0) != 0 && errno == ESRCH;
}

static int by_base(const void *a, const void *b)
{
    const struct mem_entry *x = *(const struct mem_entry *const *)a, *y = *(const struct mem_entry *const *)b;
    return x->base < y->base ? -1 : x->base > y->base;
}

/* First fit in the region, past every range in use (of any region: the table is
 * the whole host's). */
uint64_t inference_pcie_alloc(size_t bytes)
{
    struct mem_entry *busy[MEM_ENTRIES];
    const uint64_t end = s_mem_base + s_mem_bytes;
    uint64_t at = s_mem_base, need = ((uint64_t)bytes + PAGE - 1u) & ~(uint64_t)(PAGE - 1u);
    struct mem_entry *slot = NULL;
    unsigned i, n = 0u;
    if (!s_mem) return 0u;
    if (need == 0u) need = PAGE;
    flock(s_mem_fd, LOCK_EX);
    for (i = 0u; i < MEM_ENTRIES; i++) {
        struct mem_entry *e = &s_mem->e[i];
        if (e->used && stale(e)) e->used = 0u;
        if (!e->used) { if (!slot) slot = e; continue; }
        if (e->base < end && e->base + e->bytes > s_mem_base) busy[n++] = e;
    }
    qsort(busy, n, sizeof busy[0], by_base);
    for (i = 0u; i < n; i++) {
        if (busy[i]->base >= at + need) break;
        if (busy[i]->base + busy[i]->bytes > at) at = busy[i]->base + busy[i]->bytes;
    }
    if (!slot || at + need > end) {
        flock(s_mem_fd, LOCK_UN);
        fprintf(stderr, "inference_pcie: no card memory for %llu bytes in 0x%llx:0x%llx (%s)\n",
                (unsigned long long)need, (unsigned long long)s_mem_base, (unsigned long long)s_mem_bytes,
                slot ? "region full: INFERENCE_PCIE_MEM" : "allocation table full");
        return 0u;
    }
    slot->base = at;
    slot->bytes = need;
    slot->pid = (int32_t)getpid();
    slot->used = 1u;
    flock(s_mem_fd, LOCK_UN);
    s_stats.alloc_bytes += need;
    return at;
}

void inference_pcie_free(uint64_t card)
{
    unsigned i;
    if (!s_mem || card == 0u) return;
    flock(s_mem_fd, LOCK_EX);
    for (i = 0u; i < MEM_ENTRIES; i++) {
        struct mem_entry *e = &s_mem->e[i];
        if (e->used && e->base == card && e->pid == (int32_t)getpid()) {
            e->used = 0u;
            s_stats.alloc_bytes -= e->bytes;
            break;
        }
    }
    flock(s_mem_fd, LOCK_UN);
}

int inference_pcie_events(unsigned n)
{
    char name[24];
    if (!s_bar || n >= MAX_EVENTS) return -1;
    if (!s_events_tried[n]) {               /* opened once; -1 stays -1 */
        snprintf(name, sizeof name, "events_%u", n);
        s_events[n] = open_dev(name, O_RDONLY);
        s_events_tried[n] = 1u;
    }
    return s_events[n];
}

int inference_pcie_lock_file(const char *what)
{
    char path[256], name[64];
    int fd;
    snprintf(name, sizeof name, "%s.lock", what);
    shm_path(path, sizeof path, name);
    fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
    if (fd >= 0) (void)fchmod(fd, 0666);
    return fd;
}

void inference_pcie_stats(inference_pcie_stats_t *out)
{
    *out = s_stats;
}
