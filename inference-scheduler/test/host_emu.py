# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Run a generated project on the HOST: the generated inference.c and
test/test_inference.c are compiled unchanged against

  * software models of the VectorOPKernel, MatmulKernel, ConvKernel and
    RowOpsKernel drivers — the AXI-Lite register semantics of
    kernels/vectorop_rtl/model/include/VectorOP.h,
    kernels/matmul_rtl/model/include/MatmulKernel.h and
    kernels/conv_rtl/model/include/ConvKernel.h (ap_fixed<16,8>: exact products /
    sums, AP_TRN floor + AP_SAT on the result, C-style division; packed-B
    tile-major layout; ConvKernel's packed tile-major weights with the §2.34
    half last tile, depthwise stride, word-padded bias; NCHW x / y with
    implicit zero padding; whole-word tail writes zeroed) executed
    synchronously at Start;
  * a malloc-backed inference_buf implementation (phys == virt), whose
    buffers report ``cached`` = EMU_BUF_CACHED (default 1, the board's
    default: host ops work in place in the buffers; 0 exercises the
    non-cacheable staging path).  sync_to_device / sync_from_device are
    no-ops here (``test_host_ops.TestCoherency`` checks the emitted sync
    sequence instead) — unless ``incoherent=True`` (-DEMU_INCOHERENT): then
    every allocation has a separate "DDR" copy that the kernels read and
    write (phys) next to the CPU's copy (virt), a flush writes its whole range
    into DDR and an invalidate reloads the CPU copy from DDR — so a missing
    or too-narrow sync (e.g. a DMA state's row range) makes a kernel read
    stale data or the CPU read a stale result, and the outputs differ.  (Every
    flush of the generated code follows CPU stores to its whole range — a
    host op's output, host_store's chunks and gaps, an input, a state's rows
    — and a stored line is dirty even where a byte keeps its stale value: a
    slot a kernel wrote and only kernels read is never invalidated, so its
    CPU copy is stale when a host op reuses it.)

The harness fills the inputs, runs inference_run() and compares every output
bit for bit with the scheduler simulation's expected arrays, exactly as on
the board — so a PASS proves the generated host-op C code, its staging /
layout handling and the kernel call parameters all agree with _simulate.py.
Pool models are not supported (no software model).
"""

import os
import re
import shutil
import subprocess

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_BUF_EMU = r"""
#include "inference.h"
#include <stdlib.h>
#include <string.h>
#ifndef EMU_BUF_CACHED
#define EMU_BUF_CACHED 1
#endif
Data_t  *inference_buf_ptr(inference_buf_t *b)          { return (Data_t *)b->virt; }
uint64_t inference_buf_phys(const inference_buf_t *b)   { return b->phys; }
unsigned inference_buf_count(const inference_buf_t *b)  { return b->count; }
void inference_buf_init_view(inference_buf_t *v, inference_buf_t *base,
                             unsigned off, unsigned count)
{
    memset(v, 0, sizeof *v);
    v->virt  = (char *)base->virt + (size_t)off * INFERENCE_BYTES_PER_ELEM;
    v->phys  = base->phys + (uint64_t)off * INFERENCE_BYTES_PER_ELEM;
    v->count = count;
    v->cached = base->cached;
}
int  inference_buf_pool_init(void)   { return 0; }
void inference_buf_pool_deinit(void) {}
#ifdef EMU_INCOHERENT
/* CPU copy (virt) and DDR copy (phys: what the kernels access). */
typedef struct { unsigned char *cpu, *ddr; size_t bytes; } emu_alloc_t;
static emu_alloc_t emu_allocs[4096];
static unsigned    emu_nalloc;
static emu_alloc_t *emu_find(const void *p)
{
    unsigned i;
    for (i = 0; i < emu_nalloc; i++)
        if (emu_allocs[i].cpu && (const unsigned char *)p >= emu_allocs[i].cpu
                && (const unsigned char *)p < emu_allocs[i].cpu + emu_allocs[i].bytes)
            return &emu_allocs[i];
    return NULL;
}
#endif
inference_buf_t *inference_buf_alloc(unsigned n)
{
    size_t bytes = ((size_t)n * INFERENCE_BYTES_PER_ELEM + 63u) & ~(size_t)63u;
    inference_buf_t *b = (inference_buf_t *)calloc(1, sizeof *b);
    void *m = NULL;
    if (!b || posix_memalign(&m, 64, bytes ? bytes : 64)) { free(b); return NULL; }
    memset(m, 0xA5, bytes);            /* poison: nothing may rely on zeroed memory */
    b->virt = m; b->phys = (uint64_t)(uintptr_t)m; b->count = n;
    b->refcount = 1u; b->is_owner = 1u; b->cached = EMU_BUF_CACHED;
#ifdef EMU_INCOHERENT
    {
        emu_alloc_t *a = NULL;
        unsigned i;
        for (i = 0; i < emu_nalloc && !a; i++)
            if (!emu_allocs[i].cpu) a = &emu_allocs[i];
        if (!a && emu_nalloc < 4096u) a = &emu_allocs[emu_nalloc++];
        if (!a) { free(m); free(b); return NULL; }
        a->bytes = bytes ? bytes : 64;
        a->cpu = (unsigned char *)m;
        a->ddr = (unsigned char *)malloc(a->bytes);
        if (!a->ddr) return NULL;
        memset(a->ddr, 0xA5, a->bytes);
        b->phys = (uint64_t)(uintptr_t)a->ddr;
    }
#endif
    return b;
}
inference_buf_t *inference_buf_alloc_uncached(unsigned n) { return inference_buf_alloc(n); }
void inference_buf_retain(inference_buf_t *b)  { if (b && b->is_owner) b->refcount++; }
void inference_buf_release(inference_buf_t *b)
{
    if (b && b->is_owner && --b->refcount == 0u) {
#ifdef EMU_INCOHERENT
        emu_alloc_t *a = emu_find(b->virt);
        if (a) { free(a->ddr); memset(a, 0, sizeof *a); }
#endif
        free(b->virt); free(b);
    }
}
void inference_buf_free(inference_buf_t *b) { inference_buf_release(b); }
#ifdef EMU_INCOHERENT
void inference_buf_sync_to_device(inference_buf_t *b)
{
    emu_alloc_t *a = emu_find(b->virt);
    size_t o, n = (size_t)b->count * INFERENCE_BYTES_PER_ELEM;
    if (!a) return;
    o = (size_t)((unsigned char *)b->virt - a->cpu);
    if (o + n > a->bytes) n = a->bytes - o;
    memcpy(a->ddr + o, a->cpu + o, n);
}
void inference_buf_sync_from_device(inference_buf_t *b)
{
    emu_alloc_t *a = emu_find(b->virt);
    size_t o, n = (size_t)b->count * INFERENCE_BYTES_PER_ELEM;
    if (!a) return;
    o = (size_t)((unsigned char *)b->virt - a->cpu);
    if (o + n > a->bytes) n = a->bytes - o;
    memcpy(a->cpu + o, a->ddr + o, n);
}
#else
void inference_buf_sync_to_device(inference_buf_t *b)   { (void)b; }
void inference_buf_sync_from_device(inference_buf_t *b) { (void)b; }
#endif
@BUF_FLOAT_CONVERSIONS@
void inference_buf_fill_float(inference_buf_t *b, const float *s, unsigned n)
{ unsigned i; for (i = 0; i < n; i++) ((Data_t *)b->virt)[i] = buf_from_float(s[i]); }
void inference_buf_read_float(const inference_buf_t *b, float *d, unsigned n)
{ unsigned i; for (i = 0; i < n; i++) d[i] = buf_to_float(((const Data_t *)b->virt)[i]); }
"""

def buf_emu_source(dtype=None) -> str:
    """inference_buf_emu.c for a project whose Data_t is ``dtype`` (default
    ap_fixed<16,8>): the float fill / read helpers use its conversions."""
    from src.dtype import AP_FIXED_16_8
    d = dtype if dtype is not None else AP_FIXED_16_8
    return _BUF_EMU.replace("@BUF_FLOAT_CONVERSIONS@", d.c_buf_float_conversions())


_COMMON = r"""
#pragma once
#include <stdint.h>
#include <string.h>
typedef uint64_t u64;
static inline int16_t emu_sat(int64_t v)
{ return (int16_t)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v)); }
static inline int64_t emu_floor_shift(int64_t v, int s)   /* floor(v / 2^s) */
{ return v >= 0 ? (v >> s) : -((-v + ((int64_t)1 << s) - 1) >> s); }
"""

_VOP = r"""
#include "emu_common.h"
#include <math.h>
/* The activation unit's register (the generated code guards plain alpha
 * writes with this macro, xvectoropkernel_hw.h of IPs that have it). */
#define XVECTOROPKERNEL_CTRL_ADDR_ALPHA_DATA 0x64
#define XVECTOROPKERNEL_CTRL_ADDR_SMX_CM_DATA 0x6c
typedef struct { u64 Ctrl_BaseAddress; u64 a, b, c; uint32_t size, op, outer, a_inc, b_inc, act, alpha,
                 smx_cm, smx_cfg, smx_mask; } XVectoropkernel;
static inline int XVectoropkernel_Initialize(XVectoropkernel *p, const char *n)
{ (void)n; memset(p, 0, sizeof *p); return 0; }
#define VOP_SET(f) static inline void XVectoropkernel_Set_##f(XVectoropkernel *p, u64 v) { p->f = (uint32_t)v; }
static inline void XVectoropkernel_Set_a(XVectoropkernel *p, u64 v) { p->a = v; }
static inline void XVectoropkernel_Set_b(XVectoropkernel *p, u64 v) { p->b = v; }
static inline void XVectoropkernel_Set_c(XVectoropkernel *p, u64 v) { p->c = v; }
VOP_SET(size) VOP_SET(op) VOP_SET(outer) VOP_SET(a_inc) VOP_SET(b_inc) VOP_SET(act) VOP_SET(alpha)
VOP_SET(smx_cm) VOP_SET(smx_cfg) VOP_SET(smx_mask)
static inline uint32_t XVectoropkernel_Get_alpha(XVectoropkernel *p) { return p->alpha; }
static inline uint32_t XVectoropkernel_Get_smx_cm(XVectoropkernel *p) { return p->smx_cm; }
/* The softmax unit (ops 10 / 11): VectorOP.h smx_vector — the integer
 * specification of src/vectorop_smx.py; EMU_SMX_TAB is its table. */
static const int32_t emu_smx_tab[4096] = { EMU_SMX_TAB };
static void emu_smx_vector(const int16_t *x, size_t xs, unsigned n, unsigned v, uint32_t cm,
                           uint32_t cfg, int16_t *p, size_t ps)
{
    static int64_t e[2048];
    const unsigned cs = cfg & 63u, fp = (cfg >> 8) & 31u;
    int64_t m = INT64_MIN, S = 0;
    uint64_t R;
    unsigned j;
    cm &= 0xFFFFFFu;
    if (v > n) v = n;
    for (j = 0; j < v; j++) if (x[j * xs] > m) m = x[j * xs];
    for (j = 0; j < v; j++) {
        const uint64_t y = ((uint64_t)(m - x[j * xs]) * cm) >> cs, sh = y >> 12;
        e[j] = sh >= 63u ? 0 : (int64_t)emu_smx_tab[y & 4095u] >> sh;   /* 64-bit: sh may exceed 31 */
        S += e[j];
    }
    R = S > 0 ? ((uint64_t)1 << 40) / (uint64_t)S : 0u;
    for (j = 0; j < n; j++) {
        uint64_t q = 0;
        if (j < v) q = ((uint64_t)e[j] * R + ((uint64_t)1 << (39u - fp))) >> (40u - fp);
        p[j * ps] = (int16_t)(q > 32767u ? 32767u : q);
    }
}
static inline unsigned emu_smx_valid(unsigned q, unsigned n, uint32_t mask)
{
    const unsigned v = (mask & 0xFFFFu) + ((mask >> 16) ? q % (mask >> 16) : 0u);
    return v < n ? v : n;
}
/* LeakyReLU / SiLU / GELU / GELU tanh (acts 3..6): VectorOP.cpp act_fn in
 * double, rounded to nearest, ties to even, saturated. */
static inline int64_t emu_act(int64_t r, uint32_t act, uint32_t alpha)
{
    const double x = (double)r / 256.0;
    double y;
    switch (act) {
    case 3: y = x >= 0.0 ? x : x * ((double)(alpha & 0xFFFFu) / 65536.0); break;
    case 4: y = x / (1.0 + exp(-x)); break;
    case 5: y = x * (0.5 * (1.0 + erf(x / sqrt(2.0)))); break;
    case 6: y = x * (0.5 * (1.0 + tanh(sqrt(2.0 / 3.14159265358979323846)
                                       * (x + 0.044715 * (x * x * x))))); break;
    default: return r;
    }
    return emu_sat((int64_t)nearbyint(y * 256.0));
}
static inline int XVectoropkernel_IsDone(XVectoropkernel *p) { (void)p; return 1; }
static inline int XVectoropkernel_Release(XVectoropkernel *p) { (void)p; return 0; }
/* c[o*(a_inc+b_inc) + i] = act(op(a[o*a_inc+i], b[o*b_inc+i])) — an
 * activation op (6..9) applies its own activation (op - 3) instead of act;
 * the last 8-lane word of every run is written whole, tail lanes = 0. */
static inline void XVectoropkernel_Start(XVectoropkernel *p)
{
    const int16_t *a = (const int16_t *)(uintptr_t)p->a;
    const int16_t *b = (const int16_t *)(uintptr_t)p->b;
    int16_t *c = (int16_t *)(uintptr_t)p->c;
    unsigned o, i, words = (p->size + 7u) / 8u, c_inc = p->a_inc + p->b_inc;
    if (p->op == 10u || p->op == 11u) {
        /* softmax: row mode (rows at a_inc -> rows at b_inc) or column mode (s[size]
         * [outer] at row stride a_inc -> P[outer & ~15][size] at b_inc); every output
         * word written whole, tail lanes 0 */
        const int col = p->op == 11u;
        const unsigned rows = col ? (p->outer & ~15u) : p->outer;
        for (o = 0; o < rows; o++) {
            int16_t *out = c + (size_t)o * p->b_inc;
            if (col)
                emu_smx_vector(a + o, p->a_inc, p->size, emu_smx_valid(o, p->size, p->smx_mask),
                               p->smx_cm, p->smx_cfg, out, 1);
            else
                emu_smx_vector(a + (size_t)o * p->a_inc, 1, p->size,
                               emu_smx_valid(o, p->size, p->smx_mask), p->smx_cm, p->smx_cfg, out, 1);
            for (i = p->size; i < words * 8u; i++) out[i] = 0;
        }
        return;
    }
    const uint32_t jact = (p->op >= 6u && p->op <= 9u) ? p->op - 3u : p->act;
    for (o = 0; o < p->outer; o++)
        for (i = 0; i < words * 8u; i++) {
            int64_t x = 0, y = 0, r;
            if (i < p->size) {
                x = a[(size_t)o * p->a_inc + i];
                if (p->op <= 3u) y = b[(size_t)o * p->b_inc + i];
            }
            switch (p->op) {
            case 0: r = x + y; break;
            case 1: r = x - y; break;
            case 2: r = emu_floor_shift(x * y, 8); break;
            case 3: r = y ? (x * 256) / y : 0; break;          /* C division: trunc */
            case 4: r = x > 0 ? x : 0; break;
            case 5: r = x > 0 ? (x < 1536 ? x : 1536) : 0; break;
            default: r = x; break;                              /* 6..9, >= 10: pass */
            }
            r = emu_sat(r);
            if (jact == 1u && r < 0) r = 0;
            if (jact == 2u) r = r < 0 ? 0 : (r > 1536 ? 1536 : r);
            r = emu_act(r, jact, p->alpha);
            if (i >= p->size) r = 0;
            c[(size_t)o * c_inc + i] = (int16_t)r;
        }
}
"""

def vop_source() -> str:
    """The emulated xvectoropkernel.h: _VOP with the softmax unit's table
    (every emulator that builds a generated project writes this one)."""
    return _VOP.replace("EMU_SMX_TAB", _smx_tab())


def _as_8bit(text: str, kernel: str) -> str:
    """An int16 kernel's emulated driver as the 8-bit platform's (``kernels.rename_8bit``):
    the type and every function / macro name with the 8-bit driver's prefix."""
    import re
    import sys as _sys
    _sys.path.insert(0, _ROOT)
    from src.kernels import rename_8bit
    return re.sub(rf"\b{kernel}\b", f"{kernel}8", rename_8bit(text))


# VectorOPKernel8's int8 mode (src/vectorop8.py; int8_spec.vop8, the contract
# doc/kernels/VECTOROP_I8_RTL_KERNEL.md): its registers beyond VectorOPKernel's, and a
# Start that runs the int8 mode when fmt b0 is set, else the Q8.8 model (emu_vo16_start).
_VOP8_EXTRA = r"""
#include <stdlib.h>
#define XVECTOROPKERNEL8_CTRL_ADDR_FMT_DATA 0x84
static uint32_t emu_vo8_fmt, emu_vo8_shift;
static int32_t emu_vo8_lo = INT32_MIN, emu_vo8_hi = INT32_MAX;
static uint64_t emu_vo8_tab;
static int32_t emu_vo8_split;
static uint32_t emu_vo8_ncol;        /* smx_ncol: the softmax's narrow column mode (SMX_NARROW builds) */
static inline void XVectoropkernel8_Set_smx_ncol(XVectoropkernel8 *p, u64 v) { (void)p; emu_vo8_ncol = (uint32_t)v; }
/* the narrow column mode (op 11, smx_ncol b31; doc/plans/CONV8_WIDE_PLAN.md §9): min(outer, 8)
 * query columns of one word a key (s[size][8] at row stride a_inc) -> rows at stride b_inc,
 * column q at the shift min(Cs + smx_ncol[3q+2:3q], 63); tail lanes 0 */
static inline void emu_vo8_narrow(XVectoropkernel8 *p)
{
    const unsigned nq = p->outer < 8u ? p->outer : 8u, words = (p->size + 7u) / 8u;
    unsigned q, i;
    for (q = 0; q < nq; q++) {
        int16_t *out = (int16_t *)(uintptr_t)p->c + (size_t)q * p->b_inc;
        unsigned cs = (p->smx_cfg & 63u) + ((emu_vo8_ncol >> (3u * q)) & 7u);
        cs = cs > 63u ? 63u : cs;
        emu_smx_vector((const int16_t *)(uintptr_t)p->a + q, p->a_inc, p->size,
                       emu_smx_valid(q, p->size, p->smx_mask), p->smx_cm, (p->smx_cfg & ~63u) | cs, out, 1);
        for (i = p->size; i < words * 8u; i++) out[i] = 0;
    }
}
static inline void XVectoropkernel8_Set_tab(XVectoropkernel8 *p, u64 v) { (void)p; emu_vo8_tab = (uint64_t)v; }
static inline void XVectoropkernel8_Set_split(XVectoropkernel8 *p, u64 v) { (void)p; emu_vo8_split = (int32_t)(uint32_t)v; }
/* the table activation (fmt b4, int8_spec.act8_search): int16 a, int8 c, the job's 2 KiB table */
static inline void emu_vo8_act8(XVectoropkernel8 *p)
{
    const int32_t *T = (const int32_t *)(uintptr_t)emu_vo8_tab;
    const unsigned outer = p->outer ? p->outer : 1u, nw = (p->size + 15u) / 16u * 16u;
    unsigned o, i;
    for (o = 0; o < outer; o++) {
        const int16_t *A = (const int16_t *)(uintptr_t)p->a + (size_t)o * p->a_inc;
        int8_t *C = (int8_t *)(uintptr_t)p->c + (size_t)o * (p->a_inc + p->b_inc);
        for (i = 0; i < nw; i++) {
            int32_t x, xp, pos = 0, s;
            const int32_t *t;
            if (i >= p->size) { C[i] = 0; continue; }
            x = A[i];
            t = T + (x < emu_vo8_split ? 256 : 0);
            xp = x < emu_vo8_split ? -x : x;
            for (s = 7; s >= 0; s--)
                if (t[pos + (1 << s) - 1] <= xp) pos += 1 << s;
            C[i] = (int8_t)(pos - 128);
        }
    }
}
static inline void XVectoropkernel8_Set_fmt(XVectoropkernel8 *p, u64 v) { (void)p; emu_vo8_fmt = (uint32_t)v; }
static inline void XVectoropkernel8_Set_shift(XVectoropkernel8 *p, u64 v) { (void)p; emu_vo8_shift = (uint32_t)v; }
static inline void XVectoropkernel8_Set_clip_lo(XVectoropkernel8 *p, u64 v) { (void)p; emu_vo8_lo = (int32_t)(uint32_t)v; }
static inline void XVectoropkernel8_Set_clip_hi(XVectoropkernel8 *p, u64 v) { (void)p; emu_vo8_hi = (int32_t)(uint32_t)v; }
static inline int64_t emu_vo8_rne_shr(int64_t v, int s)
{
    int64_t fl, rem, half;
    if (s == 0) return v;
    fl = v >> s; rem = v - (fl << s); half = (int64_t)1 << (s - 1);
    return (rem > half || (rem == half && (fl & 1))) ? fl + 1 : fl;
}
static inline void XVectoropkernel8_Start(XVectoropkernel8 *p)
{
    const int sa = (int)(emu_vo8_shift & 15u), sb = (int)((emu_vo8_shift >> 8) & 15u);
    const int so = (int)((emu_vo8_shift >> 16) & 31u);
    const int xa = (emu_vo8_fmt >> 1) & 1u, xb = (emu_vo8_fmt >> 2) & 1u, xc = (emu_vo8_fmt >> 3) & 1u;
    const int64_t vlo = -((int64_t)1 << 24), vhi = ((int64_t)1 << 24) - 1;
    const int64_t lo = emu_vo8_lo < vlo ? vlo : emu_vo8_lo > vhi ? vhi : emu_vo8_lo;
    const int64_t hi = emu_vo8_hi < vlo ? vlo : emu_vo8_hi > vhi ? vhi : emu_vo8_hi;
    const unsigned outer = p->outer ? p->outer : 1u;
    unsigned o, i, nw;
    if (!(emu_vo8_fmt & 1u)) {
        if (p->op == 11u && (emu_vo8_ncol >> 31)) emu_vo8_narrow(p);
        else emu_vo16_start(p);
        return;
    }
    if (emu_vo8_fmt & 16u) { emu_vo8_act8(p); return; }
    nw = (p->size + 15u) / 16u * 16u;
    for (o = 0; o < outer; o++) {
        const int8_t *A = (const int8_t *)(uintptr_t)p->a + (size_t)o * p->a_inc;
        const int8_t *B = p->b ? (const int8_t *)(uintptr_t)p->b + (size_t)o * p->b_inc : NULL;
        int8_t *C = (int8_t *)(uintptr_t)p->c + (size_t)o * (p->a_inc + p->b_inc);
        for (i = 0; i < nw; i++) {
            int64_t av, bv, v, r;
            if (i >= p->size) { C[i] = 0; continue; }
            av = (int64_t)A[i] + (xa ? 128 : 0);
            bv = (p->op <= 2u && B) ? (int64_t)B[i] + (xb ? 128 : 0) : 0;
            v = p->op == 0u ? (av << sa) + (bv << sb) : p->op == 1u ? (av << sa) - (bv << sb)
                : p->op == 2u ? av * bv : (av << sa);
            v = v < lo ? lo : v > hi ? hi : v;
            r = emu_vo8_rne_shr(v, so);
            if (xc) { r = r < 0 ? 0 : r > 255 ? 255 : r; C[i] = (int8_t)(r - 128); }
            else C[i] = (int8_t)(r < -128 ? -128 : r > 127 ? 127 : r);
        }
    }
}
"""


def vop8_source() -> str:
    """The emulated xvectoropkernel8.h: the int16 model under the 8-bit driver's names
    (VectorOPKernel8's int16 modes are VectorOPKernel's, but DIV)."""
    src = _as_8bit(vop_source(), "XVectoropkernel")
    head = "static inline void XVectoropkernel8_Start(XVectoropkernel8 *p)"
    assert src.count(head) == 1
    return src.replace(head, "static inline void emu_vo16_start(XVectoropkernel8 *p)") + _VOP8_EXTRA


def _smx_tab() -> str:
    from src.vectorop_smx import TAB
    return ", ".join(str(int(v)) for v in TAB)


_MM = r"""
#include "emu_common.h"
#include <stdlib.h>
#ifndef EMU_TILE_M
#error EMU_TILE_M
#endif
typedef struct { u64 Ctrl_BaseAddress; u64 a, b, c, a_to_b; uint32_t n, k, m, batch, a_batch_stride, b_batch_stride,
                 c_batch_stride, b_packed, gemv_kw; } XMatmulkernel;
static inline int XMatmulkernel_Initialize(XMatmulkernel *p, const char *n)
{ (void)n; memset(p, 0, sizeof *p); return 0; }
static inline void XMatmulkernel_Set_a(XMatmulkernel *p, u64 v) { p->a = v; }
static inline void XMatmulkernel_Set_b(XMatmulkernel *p, u64 v) { p->b = v; }
static inline void XMatmulkernel_Set_c(XMatmulkernel *p, u64 v) { p->c = v; }
static inline void XMatmulkernel_Set_a_to_b(XMatmulkernel *p, u64 v) { p->a_to_b = v; }
#define MM_SET(f) static inline void XMatmulkernel_Set_##f(XMatmulkernel *p, u64 v) { p->f = (uint32_t)v; }
MM_SET(n) MM_SET(k) MM_SET(m) MM_SET(batch) MM_SET(a_batch_stride) MM_SET(b_batch_stride)
MM_SET(c_batch_stride) MM_SET(b_packed) MM_SET(gemv_kw)
static inline int XMatmulkernel_IsDone(XMatmulkernel *p) { (void)p; return 1; }
static inline int XMatmulkernel_Release(XMatmulkernel *p) { (void)p; return 0; }
/* Element offset of B[kk][j] in the GEMV image of kernel width kw
 * (MatmulKernel.h matmul_gemv_index; kw = 1: row-major). */
static inline size_t emu_gemv_index(unsigned kk, unsigned j, unsigned m, unsigned kw)
{
    unsigned c;
    if (kw <= 1u) return (size_t)kk * m + j;
    c = (kk / (16u * kw)) * 16u + kk % 16u;
    return ((size_t)c * m + j) * kw + (kk / 16u) % kw;
}
/* C = sat(floor(A.B / 256)); B row-major [k][m], packed tile-major
 * [ceil(m/T)][k][T], or the GEMV image of kernel width gemv_kw, per batch
 * slice (MatmulKernel.h).  GEMV: the hardware reaches B through a_to_b on
 * port a too; b itself is the same address. */
static inline void XMatmulkernel_Start(XMatmulkernel *p)
{
    unsigned bt, r, j, kk;
    if (p->gemv_kw && p->a + p->a_to_b != p->b) abort();
    for (bt = 0; bt < p->batch; bt++) {
        const int16_t *A = (const int16_t *)(uintptr_t)p->a + (size_t)bt * p->a_batch_stride;
        const int16_t *B = (const int16_t *)(uintptr_t)p->b + (size_t)bt * p->b_batch_stride;
        int16_t *C = (int16_t *)(uintptr_t)p->c + (size_t)bt * p->c_batch_stride;
        for (r = 0; r < p->n; r++)
            for (j = 0; j < p->m; j++) {
                int64_t acc = 0;
                for (kk = 0; kk < p->k; kk++) {
                    int64_t bv = p->gemv_kw
                        ? B[emu_gemv_index(kk, j, p->m, p->gemv_kw)]
                        : p->b_packed
                        ? B[((size_t)(j / EMU_TILE_M) * p->k + kk) * EMU_TILE_M + j % EMU_TILE_M]
                        : B[(size_t)kk * p->m + j];
                    acc += (int64_t)A[(size_t)r * p->k + kk] * bv;
                }
                C[(size_t)r * p->m + j] = emu_sat(emu_floor_shift(acc, 8));
            }
    }
}
"""

# ConvKernel8 (the 8-bit platform, src/conv8.py): the testbench oracle
# kernels/conv_i8_rtl/tb/verilator/cv8_ref.h behind the 8-bit driver's API (bit-exact
# with int8_spec): x int8 (x 2^(7 - δ)) or int16, xpad for a tap outside the input,
# int8 weights in their layout, the channel records, acc wrapped at 40 bits,
# y = sat(rne(acc / 2^s)) int16 or int8 through the y channel pattern; int16 weights
# read by the operand rule (fmt b5) or rounded on load into int8 blocks of two layout
# words (fmt b5 + b6, int8_spec.w16blk_round).  Blocked y (fmt b3 / b4) and blocked
# int8 weights (fmt b6 alone) are not modelled: the scheduler does not emit them yet.
_CV8 = r"""
#include "emu_common.h"
#include <stdlib.h>
typedef struct { u64 Ctrl_BaseAddress; u64 x, weight, bias, y, d, dy;
                 uint32_t batch, in_ch, in_h, in_w, out_ch, out_h, out_w, kh, kw, stride_h, stride_w,
                 dilation_h, dilation_w, pad_top, pad_left, has_bias, is_depthwise, y_cs, y_cn, y_gs,
                 fmt, xpad; } XConvkernel8;
static inline int XConvkernel8_Initialize(XConvkernel8 *p, const char *n)
{ (void)n; memset(p, 0, sizeof *p); return 0; }
#define CV8_SET64(f) static inline void XConvkernel8_Set_##f(XConvkernel8 *p, u64 v) { p->f = v; }
#define CV8_SET(f) static inline void XConvkernel8_Set_##f(XConvkernel8 *p, u64 v) { p->f = (uint32_t)v; }
CV8_SET64(x) CV8_SET64(weight) CV8_SET64(bias) CV8_SET64(y) CV8_SET64(d) CV8_SET64(dy)
CV8_SET(batch) CV8_SET(in_ch) CV8_SET(in_h) CV8_SET(in_w) CV8_SET(out_ch) CV8_SET(out_h) CV8_SET(out_w)
CV8_SET(kh) CV8_SET(kw) CV8_SET(stride_h) CV8_SET(stride_w) CV8_SET(dilation_h) CV8_SET(dilation_w)
CV8_SET(pad_top) CV8_SET(pad_left) CV8_SET(has_bias) CV8_SET(is_depthwise) CV8_SET(y_cs) CV8_SET(y_cn)
CV8_SET(y_gs) CV8_SET(fmt) CV8_SET(xpad)
static inline int XConvkernel8_IsDone(XConvkernel8 *p) { (void)p; return 1; }
static inline int XConvkernel8_Release(XConvkernel8 *p) { (void)p; return 0; }
static inline int64_t emu_cv8_wrap40(int64_t v)
{ const int64_t M = (int64_t)1 << 40; v &= M - 1; return v >= (M >> 1) ? v - M : v; }
static inline int64_t emu_cv8_rne_shr(int64_t v, int s)
{
    int64_t fl, rem, half;
    if (s == 0) return v;
    fl = v >> s; rem = v - (fl << s); half = (int64_t)1 << (s - 1);
    return (rem > half || (rem == half && (fl & 1))) ? fl + 1 : fl;
}
static inline void XConvkernel8_Start(XConvkernel8 *t)
{
    const int xf = (t->fmt & 3u) == 3u ? 2 : (int)(t->fmt & 3u);
    const int y16 = (t->fmt & 4u) != 0;
    const int wbr = (t->fmt & 96u) == 96u;   /* int16 rounded on load: int8_spec.w16blk_round */
    const int w16 = (t->fmt & 32u) != 0;     /* int16 conv weights (P4): int8_spec.w16_operand */
    const uint64_t hw = (uint64_t)t->in_h * t->in_w, ohw = (uint64_t)t->out_h * t->out_w;
    const uint64_t dws = ((uint64_t)t->kh * t->kw + 15u) / 16u * 16u;
    const uint64_t per_m = (uint64_t)t->kh * t->kw * ((t->in_ch + 15u) / 16u) * 16u;
    const int64_t xpad = (int16_t)(t->xpad & 0xFFFFu);
    const int64_t lo = y16 ? -32768 : -128, hi = y16 ? 32767 : 127;
    uint32_t ni, c, m, oy, ox, khi, kwi;
    uint64_t pp, e;
    int64_t *xs;
    uint8_t *bd = NULL;                                      /* wbr: each (channel, block)'s d */
    const uint64_t nbw = (per_m / 16u + 1u) / 2u;
    if (!y16 && (t->fmt & 24u)) abort();                     /* blocked y: not modelled */
    if ((t->fmt & 64u) && !wbr) abort();                     /* blocked int8 weights: not modelled */
    if (wbr) {
        bd = (uint8_t *)malloc((size_t)t->out_ch * nbw + 1u);
        for (m = 0; m < t->out_ch; m++)
            for (e = 0; e < nbw; e++) {
                int64_t mx = 0, th;
                int d = 0, dd;
                for (pp = 32u * e; pp < 32u * e + 32u && pp < per_m; pp++) {
                    const uint8_t *wb = (const uint8_t *)(uintptr_t)t->weight + 2u * ((uint64_t)m * per_m + pp);
                    const int64_t v = (int16_t)(wb[0] | (wb[1] << 8));
                    if ((v < 0 ? -v : v) > mx) mx = v < 0 ? -v : v;
                }
                for (dd = 1; dd <= 7; dd++) {
                    th = 255 * ((int64_t)1 << (7 - dd)) - 1;
                    if (mx <= th) d = dd;
                }
                bd[(size_t)m * nbw + e] = (uint8_t)d;
            }
    }
    xs = (int64_t *)malloc(sizeof(int64_t) * ((size_t)t->batch * t->in_ch * hw + 1u));
    for (ni = 0; ni < t->batch; ni++)
        for (c = 0; c < t->in_ch; c++)
            for (pp = 0; pp < hw; pp++) {
                e = ((uint64_t)ni * t->in_ch + c) * hw + pp;
                if (xf == 2) {
                    const uint8_t *b = (const uint8_t *)(uintptr_t)t->x + 2u * e;
                    xs[e] = (int16_t)(b[0] | (b[1] << 8));
                } else {
                    int dl = xf == 1 ? (((const uint8_t *)(uintptr_t)t->d)
                                        [((uint64_t)ni * ((t->in_ch + 31u) / 32u) + c / 32u) * hw + pp] & 7) : 0;
                    xs[e] = (int64_t)((const int8_t *)(uintptr_t)t->x)[e] * ((int64_t)1 << (7 - dl));
                }
            }
    for (ni = 0; ni < t->batch; ni++)
        for (m = 0; m < t->out_ch; m++) {
            const uint8_t *pr = (const uint8_t *)(uintptr_t)t->bias + 8u * (size_t)m;
            const int64_t bias = (int32_t)((uint32_t)pr[0] | ((uint32_t)pr[1] << 8) | ((uint32_t)pr[2] << 16)
                                           | ((uint32_t)pr[3] << 24));
            int s = pr[4] & 63;
            const uint32_t c0 = t->is_depthwise ? m : 0u, c1 = t->is_depthwise ? m + 1u : t->in_ch;
            const uint64_t cs = t->y_cs ? t->y_cs : ohw;
            const uint64_t yb = (uint64_t)ni * t->out_ch * ohw
                + (t->y_cn ? (uint64_t)(m % t->y_cn) * cs + (uint64_t)(m / t->y_cn) * t->y_gs : (uint64_t)m * cs);
            if (s > 40) s = 40;
            for (oy = 0; oy < t->out_h; oy++)
                for (ox = 0; ox < t->out_w; ox++) {
                    int64_t acc = bias, v;
                    for (c = c0; c < c1; c++)
                        for (khi = 0; khi < t->kh; khi++)
                            for (kwi = 0; kwi < t->kw; kwi++) {
                                const int64_t ih = (int64_t)oy * t->stride_h - t->pad_top + (int64_t)khi * t->dilation_h;
                                const int64_t iw = (int64_t)ox * t->stride_w - t->pad_left + (int64_t)kwi * t->dilation_w;
                                const int64_t xv = (ih < 0 || ih >= t->in_h || iw < 0 || iw >= t->in_w) ? xpad
                                    : xs[((uint64_t)ni * t->in_ch + c) * hw + (uint64_t)ih * t->in_w + (uint64_t)iw];
                                const uint64_t wi = t->is_depthwise ? (uint64_t)m * dws + khi * t->kw + kwi
                                    : (uint64_t)m * per_m + (uint64_t)(c / 16u) * t->kh * t->kw * 16u
                                      + ((uint64_t)khi * t->kw + kwi) * 16u + c % 16u;
                                int64_t wv;
                                if (wbr) {
                                    const uint8_t *wb = (const uint8_t *)(uintptr_t)t->weight + 2u * wi;
                                    const int d = bd[(size_t)m * nbw + (wi - (uint64_t)m * per_m) / 32u];
                                    int64_t q = emu_cv8_rne_shr((int16_t)(wb[0] | (wb[1] << 8)), 8 - d);
                                    q = q > 127 ? 127 : q < -127 ? -127 : q;
                                    wv = q * ((int64_t)1 << (7 - d));
                                } else if (w16) {
                                    const uint8_t *wb = (const uint8_t *)(uintptr_t)t->weight + 2u * wi;
                                    wv = (int16_t)(wb[0] | (wb[1] << 8));
                                    wv = wv > 32639 ? 32639 : wv < -32639 ? -32639 : wv;
                                    if ((wv & 0xFF) == 0x80) wv++;
                                } else {
                                    wv = ((const int8_t *)(uintptr_t)t->weight)[wi];
                                }
                                acc += xv * wv;
                            }
                    v = emu_cv8_rne_shr(emu_cv8_wrap40(acc), s);
                    v = v < lo ? lo : v > hi ? hi : v;
                    pp = yb + (uint64_t)oy * t->out_w + ox;
                    if (y16) { int16_t w16 = (int16_t)v; memcpy((uint8_t *)(uintptr_t)t->y + 2u * pp, &w16, 2); }
                    else ((int8_t *)(uintptr_t)t->y)[pp] = (int8_t)v;
                }
        }
    free(xs);
    free(bd);
}
"""

# PoolingKernel8 (the 8-bit platform, src/pool8.py): its Q8.8 MAX / AVG are the RTL
# PoolingKernel's (the simulator's _pool2d_ref: AVG = floor(sum * round(2^23 / d) / 2^23),
# saturated; a window without a tap in bounds gives MAX -32768), its int8 mode the
# testbench oracle kernels/pool_i8_rtl/tb/verilator/pl8_ref.h (int8_spec.pool8).
_PL8 = r"""
#include "emu_common.h"
#include <stdlib.h>
typedef struct { u64 Ctrl_BaseAddress; u64 x, y; uint32_t batch, channels, in_h, in_w, out_h, out_w, pool_h, pool_w,
                 stride_h, stride_w, pad_top, pad_left, dil_h, dil_w, pool_type, lp_order, count_include_pad,
                 fmt, shift; } XPoolingkernel8;
static inline int XPoolingkernel8_Initialize(XPoolingkernel8 *p, const char *n)
{ (void)n; memset(p, 0, sizeof *p); return 0; }
#define XPOOLINGKERNEL8_CTRL_ADDR_FMT_DATA 0xb0
#define PL8_SET64(f) static inline void XPoolingkernel8_Set_##f(XPoolingkernel8 *p, u64 v) { p->f = v; }
#define PL8_SET(f) static inline void XPoolingkernel8_Set_##f(XPoolingkernel8 *p, u64 v) { p->f = (uint32_t)v; }
PL8_SET64(x) PL8_SET64(y)
PL8_SET(batch) PL8_SET(channels) PL8_SET(in_h) PL8_SET(in_w) PL8_SET(out_h) PL8_SET(out_w) PL8_SET(pool_h)
PL8_SET(pool_w) PL8_SET(stride_h) PL8_SET(stride_w) PL8_SET(pad_top) PL8_SET(pad_left) PL8_SET(dil_h) PL8_SET(dil_w)
PL8_SET(pool_type) PL8_SET(lp_order) PL8_SET(count_include_pad) PL8_SET(fmt) PL8_SET(shift)
static inline int XPoolingkernel8_IsDone(XPoolingkernel8 *p) { (void)p; return 1; }
static inline int XPoolingkernel8_Release(XPoolingkernel8 *p) { (void)p; return 0; }
static inline int64_t emu_pl8_div_rne(int64_t S, int64_t d, int sh)      /* rne(S 2^sh / d), exactly */
{
    const int64_t num = sh >= 0 ? S * ((int64_t)1 << sh) : S;
    const int64_t den = sh >= 0 ? d : d * ((int64_t)1 << -sh);
    int64_t q = num / den, r = num % den;
    int up;
    if (r < 0) { q -= 1; r += den; }
    up = (2 * r > den) || (2 * r == den && (q & 1));
    return q + (up ? 1 : 0);
}
static inline void XPoolingkernel8_Start(XPoolingkernel8 *t)
{
    const int i8 = t->fmt & 1u, xoff = (t->fmt >> 1) & 1u, yoff = (t->fmt >> 2) & 1u;
    const int ash = (int)(int32_t)t->shift;
    uint32_t ni, ci, i, k, a, b;
    if (t->pool_type > 1u) abort();                           /* Lp: not in PoolingKernel8 */
    for (ni = 0; ni < t->batch; ni++)
        for (ci = 0; ci < t->channels; ci++) {
            const size_t xb = ((size_t)ni * t->channels + ci) * t->in_h * t->in_w;
            const size_t yb = ((size_t)ni * t->channels + ci) * t->out_h * t->out_w;
            for (i = 0; i < t->out_h; i++)
                for (k = 0; k < t->out_w; k++) {
                    int64_t mx = INT64_MIN, sum = 0, cnt = 0, r, d;
                    for (a = 0; a < t->pool_h; a++)
                        for (b = 0; b < t->pool_w; b++) {
                            const int64_t ih = (int64_t)i * t->stride_h - t->pad_top + (int64_t)a * t->dil_h;
                            const int64_t iw = (int64_t)k * t->stride_w - t->pad_left + (int64_t)b * t->dil_w;
                            int64_t v;
                            if (ih < 0 || iw < 0 || ih >= t->in_h || iw >= t->in_w) continue;
                            if (i8) {
                                const uint8_t byte = ((const uint8_t *)(uintptr_t)t->x)[xb + (size_t)ih * t->in_w + iw];
                                v = xoff ? (int64_t)(byte ^ 0x80u) : (int64_t)(int8_t)byte;
                            } else {
                                v = ((const int16_t *)(uintptr_t)t->x)[xb + (size_t)ih * t->in_w + iw];
                            }
                            if (v > mx) mx = v;
                            sum += v;
                            cnt++;
                        }
                    d = t->count_include_pad ? (int64_t)t->pool_h * t->pool_w : cnt;
                    if (i8) {
                        if (t->pool_type == 0u) r = cnt ? mx : INT64_MIN / 2;
                        else r = d ? emu_pl8_div_rne(sum, d, ash) : 0;
                        if (yoff) { r = r < 0 ? 0 : r > 255 ? 255 : r; r -= 128; }
                        else r = r < -128 ? -128 : r > 127 ? 127 : r;
                        ((int8_t *)(uintptr_t)t->y)[yb + (size_t)i * t->out_w + k] = (int8_t)r;
                    } else {
                        if (t->pool_type == 0u) r = cnt ? mx : -32768;
                        else {
                            const int64_t dd = d > 0 ? d : 1, inv = (((int64_t)1 << 23) + dd / 2) / dd;
                            r = emu_floor_shift(sum * inv, 23);
                        }
                        ((int16_t *)(uintptr_t)t->y)[yb + (size_t)i * t->out_w + k] = emu_sat(r);
                    }
                }
        }
}
"""

_CONV = r"""
#include "emu_common.h"
#include <stdlib.h>
#ifndef EMU_CONV_TILE_IC
#error EMU_CONV_TILE_IC
#endif
/* the y channel pattern's registers (RPU_PLAN §13.2; the generated code guards
 * their writes with this macro, xconvkernel_hw.h of IPs that have them) */
#define XCONVKERNEL_CTRL_ADDR_Y_CS_DATA 0xc8
typedef struct { u64 Ctrl_BaseAddress; u64 x, weight, bias, y;
                 uint32_t batch, in_ch, in_h, in_w, out_ch, out_h, out_w, kh, kw,
                          stride_h, stride_w, dilation_h, dilation_w, pad_top, pad_left,
                          has_bias, is_depthwise, y_cs, y_cn, y_gs; } XConvkernel;
static inline int XConvkernel_Initialize(XConvkernel *p, const char *n)
{ (void)n; memset(p, 0, sizeof *p); return 0; }
static inline void XConvkernel_Set_x(XConvkernel *p, u64 v)      { p->x = v; }
static inline void XConvkernel_Set_weight(XConvkernel *p, u64 v) { p->weight = v; }
static inline void XConvkernel_Set_bias(XConvkernel *p, u64 v)   { p->bias = v; }
static inline void XConvkernel_Set_y(XConvkernel *p, u64 v)      { p->y = v; }
#define CV_SET(f) static inline void XConvkernel_Set_##f(XConvkernel *p, u64 v) { p->f = (uint32_t)v; }
CV_SET(batch) CV_SET(in_ch) CV_SET(in_h) CV_SET(in_w) CV_SET(out_ch) CV_SET(out_h)
CV_SET(out_w) CV_SET(kh) CV_SET(kw) CV_SET(stride_h) CV_SET(stride_w) CV_SET(dilation_h)
CV_SET(dilation_w) CV_SET(pad_top) CV_SET(pad_left) CV_SET(has_bias) CV_SET(is_depthwise)
CV_SET(y_cs) CV_SET(y_cn) CV_SET(y_gs)
static inline int XConvkernel_IsDone(XConvkernel *p) { (void)p; return 1; }
static inline int XConvkernel_Release(XConvkernel *p) { (void)p; return 0; }
/* ConvKernel.h: y[n][m][oh][ow] = sat(floor((bias[m] + sum x * w) / 256)) with
 * x NCHW (zero outside [0,in_h) x [0,in_w)), the standard weight packed
 * tile-major [M][ceil(C/T)][kh][kw][lanes] (lanes = T, the last tile 8 when
 * it holds <= 8 channels), the depthwise one [M][roundup(kh*kw, 8)]. */
static inline void XConvkernel_Start(XConvkernel *p)
{
    const unsigned T = EMU_CONV_TILE_IC, KK = p->kh * p->kw;
    const unsigned tiles = (p->in_ch + T - 1u) / T;
    const unsigned last  = (p->in_ch - (tiles - 1u) * T) <= 8u ? 8u : T;
    const size_t per_m = p->is_depthwise ? (size_t)((KK + 7u) / 8u * 8u)
                                         : (size_t)KK * ((tiles - 1u) * T + last);
    const unsigned P = p->out_h * p->out_w;
    const unsigned CS = p->y_cs ? p->y_cs : P;          /* the y channel pattern */
    /* its contract (the RTL writes nothing beyond it) */
    if ((p->y_cn % 16u) != 0u || p->y_cn > 1280u || ((p->y_cs || p->y_cn) && p->batch != 1u))
        return;
    const int16_t *X = (const int16_t *)(uintptr_t)p->x;
    const int16_t *W = (const int16_t *)(uintptr_t)p->weight;
    const int16_t *B = (const int16_t *)(uintptr_t)p->bias;
    int16_t *Y = (int16_t *)(uintptr_t)p->y;
    int64_t *acc = (int64_t *)malloc((size_t)(P ? P : 1u) * sizeof *acc);
    unsigned n, m, c, khi, kwi, oh, ow;
    for (n = 0; n < p->batch; n++)
        for (m = 0; m < p->out_ch; m++) {
            const int64_t b0 = p->has_bias ? (int64_t)B[m] * 256 : 0;
            for (oh = 0; oh < P; oh++) acc[oh] = b0;
            for (c = 0; c < (p->is_depthwise ? 1u : p->in_ch); c++) {
                const unsigned ch = p->is_depthwise ? m : c;
                const unsigned ict = c / T;
                const unsigned lanes = ict + 1u == tiles ? last : T;
                const int16_t *xc = X + ((size_t)n * p->in_ch + ch) * p->in_h * p->in_w;
                for (khi = 0; khi < p->kh; khi++)
                    for (kwi = 0; kwi < p->kw; kwi++) {
                        const size_t wi = p->is_depthwise
                            ? (size_t)m * per_m + khi * p->kw + kwi
                            : (size_t)m * per_m + (size_t)ict * KK * T
                              + (size_t)(khi * p->kw + kwi) * lanes + c % T;
                        const int64_t wv = W[wi];
                        if (!wv) continue;
                        for (oh = 0; oh < p->out_h; oh++) {
                            const int ih = (int)(oh * p->stride_h + khi * p->dilation_h)
                                         - (int)p->pad_top;
                            if (ih < 0 || ih >= (int)p->in_h) continue;
                            for (ow = 0; ow < p->out_w; ow++) {
                                const int iw = (int)(ow * p->stride_w + kwi * p->dilation_w)
                                             - (int)p->pad_left;
                                if (iw < 0 || iw >= (int)p->in_w) continue;
                                acc[oh * p->out_w + ow] += wv * xc[(size_t)ih * p->in_w + iw];
                            }
                        }
                    }
            }
            const size_t yb = (size_t)n * p->out_ch * P +
                (p->y_cn ? (size_t)(m % p->y_cn) * CS + (size_t)(m / p->y_cn) * p->y_gs
                         : (size_t)m * CS);
            for (oh = 0; oh < P; oh++)
                Y[yb + oh] = emu_sat(emu_floor_shift(acc[oh], 8));
        }
    free(acc);
}
"""

_ROWOPS = r"""
#include "emu_common.h"
#include <stdlib.h>
/* RowOpsKernel (kernels/rowops_rtl, doc/kernels/ROWOPS_RTL_KERNEL.md): a C port of
 * the testbench's oracle rowops_ref.h — the integer specifications of
 * src/rowops_spec.py applied to a job's registers; the tables come from the
 * OP_TLOAD image, as in the hardware.  Every output row is written as whole
 * 16-byte words, the lanes past the row zero; TRANSPOSE's scattered granules
 * are written byte-exact. */
typedef __int128 i128;
/* descriptor chains (RPU_PLAN §13.3; the generated code guards their writes with
 * this macro, xrowopskernel_hw.h of IPs that have them) */
#define XROWOPSKERNEL_CTRL_ADDR_CHAIN_N_DATA 0x78
typedef struct { u64 Ctrl_BaseAddress; u64 a, b, c, p, eps; uint32_t op, n, rows, blocks, a_s1, a_s2, b_s1, b_s2,
                 c_s1, c_s2, aux, bq_sh, win_lo, win_hi; u64 chain; uint32_t chain_n; } XRowopskernel;
static inline int XRowopskernel_Initialize(XRowopskernel *q, const char *nm)
{ (void)nm; memset(q, 0, sizeof *q); return 0; }
#define RO_SET(f) static inline void XRowopskernel_Set_##f(XRowopskernel *q, u64 v) { q->f = (uint32_t)v; }
static inline void XRowopskernel_Set_a(XRowopskernel *q, u64 v)   { q->a = v; }
static inline void XRowopskernel_Set_b(XRowopskernel *q, u64 v)   { q->b = v; }
static inline void XRowopskernel_Set_c(XRowopskernel *q, u64 v)   { q->c = v; }
static inline void XRowopskernel_Set_p(XRowopskernel *q, u64 v)   { q->p = v; }
static inline void XRowopskernel_Set_eps(XRowopskernel *q, u64 v) { q->eps = v; }
RO_SET(op) RO_SET(n) RO_SET(rows) RO_SET(blocks) RO_SET(a_s1) RO_SET(a_s2) RO_SET(b_s1) RO_SET(b_s2)
RO_SET(c_s1) RO_SET(c_s2) RO_SET(aux) RO_SET(bq_sh) RO_SET(win_lo) RO_SET(win_hi) RO_SET(chain_n)
static inline void XRowopskernel_Set_chain(XRowopskernel *q, u64 v) { q->chain = v; }
static inline int XRowopskernel_IsDone(XRowopskernel *q) { (void)q; return 1; }
static inline int XRowopskernel_IsIdle(XRowopskernel *q) { (void)q; return 1; }
static inline int XRowopskernel_Release(XRowopskernel *q) { (void)q; return 0; }

static uint64_t ro_sig[4096];                 /* {D[i] (24 bits) << 25 | T[i] (25 bits)} */
static uint32_t ro_rsq[8192];
static int      ro_tables_loaded;

static inline i128 ro_rne_shr(i128 x, int k)
{
    i128 q, r, half;
    if (k <= 0) return x << (-k);
    q = x >> k; r = x - (q << k); half = (i128)1 << (k - 1);
    return q + ((r > half || (r == half && (q & 1))) ? 1 : 0);
}
static inline int64_t ro_sat16(i128 x) { return x > 32767 ? 32767 : x < -32768 ? -32768 : (int64_t)x; }
static inline int64_t ro_sat32(i128 x)
{ return x > 2147483647 ? 2147483647 : x < -2147483648LL ? -2147483648LL : (int64_t)x; }
static inline int ro_bitlen(i128 v) { int n = 0; while (v) { v >>= 1; n++; } return n; }
static void ro_rsqrt_bf(i128 D, u64 *Rm, int *sh)
{
    int e = ro_bitlen(D), d = e - 32;
    i128 Dm, y1;
    u64 y0, t, u;
    if (d & 1) d += 1;
    Dm = d >= 0 ? (D >> d) : (D << (-d));
    y0 = ro_rsq[(size_t)(Dm >> 19)];
    t  = (u64)(((i128)Dm * (i128)y0) >> 32);
    u  = (u64)(((i128)t * (i128)y0) >> 32);
    y1 = (i128)y0 + ((((i128)y0) * ((i128)((int64_t)1 << 30) - (i128)u)) >> 31);
    if (y1 < ((i128)1 << 31)) y1 = (i128)1 << 31;
    if (y1 > ((i128)1 << 32) - 1) y1 = ((i128)1 << 32) - 1;
    *Rm = (u64)y1;
    *sh = 47 + d / 2;
}
static int64_t ro_sig_q(int64_t gv)                  /* sigma(g) at 2^-24, g = gv 2^-14 */
{
    int64_t a = gv < 0 ? -gv : gv, sig;
    int big = a >= ((int64_t)16 << 14);
    int64_t ai = big ? ((int64_t)16 << 14) - 1 : a;
    uint64_t e = ro_sig[ai >> 6];
    int64_t t = (int64_t)(e & 0x1FFFFFF), dlt = (int64_t)((e >> 25) & 0xFFFFFF), frac = ai & 63;
    sig = t + ((dlt * frac) >> 6);
    if (big) sig = (int64_t)1 << 24;
    if (gv < 0) sig = ((int64_t)1 << 24) - sig;
    return sig;
}
static int64_t ro_silu_q(int64_t gv)                 /* silu(g) at 2^-20, g = gv 2^-14 */
{
    return (int64_t)ro_rne_shr((i128)gv * ro_sig_q(gv), 14 + 24 - 20);
}
static uint32_t ro_float_bits(int64_t v, int sh_c)   /* float32(v 2^-sh_c), round to nearest even */
{
    int neg, lz, exp;
    u64 mag, norm;
    uint32_t m24, m;
    if (v == 0) return 0;
    neg = v < 0;
    mag = neg ? (u64)(-v) : (u64)v;
    lz = 63 - __builtin_clzll(mag);
    norm = lz >= 31 ? mag >> (lz - 31) : mag << (31 - lz);
    m24 = (uint32_t)(norm >> 8);
    m24 += ((norm & 0x80) && ((norm & 0x7F) || (norm & 0x100))) ? 1u : 0u;
    exp = 127 + lz - sh_c + (int)((m24 >> 24) & 1u);
    m = m24 & 0x7FFFFFu;
    return ((uint32_t)neg << 31) | ((uint32_t)exp << 23) | m;
}
typedef struct { int32_t g, bq; unsigned sh_a, sh_b, sh_c; } ro_param_t;
static ro_param_t ro_param(const XRowopskernel *q, uint32_t c)
{
    const unsigned char *e = (const unsigned char *)(uintptr_t)(q->p + 16ull * ((q->op & (1u << 13)) ? 0u : c));
    ro_param_t r;
    uint32_t g, bq;
    memcpy(&g, e, 4); memcpy(&bq, e + 4, 4);
    r.g = (int32_t)g;
    r.bq = (int32_t)(bq << 10) >> 10;
    r.sh_a = e[8] & 63u; r.sh_b = e[9] & 63u; r.sh_c = e[10] & 63u;
    return r;
}
/* kinds: 0 int16, 1 int32, 2 float32, 3 int8 (RowOpsKernel8's K_I8, INT8_PLAN §10.10) */
static int64_t ro_elem(u64 addr, unsigned kind)
{
    if (kind == 0u) { int16_t v; memcpy(&v, (const void *)(uintptr_t)addr, 2); return v; }
    if (kind == 3u) return *(const int8_t *)(uintptr_t)addr;
    else { int32_t v; memcpy(&v, (const void *)(uintptr_t)addr, 4); return v; }
}
static inline int64_t ro_sat8(i128 x) { return x > 127 ? 127 : x < -127 ? -127 : (int64_t)x; }
static void ro_row_write(u64 addr, const int64_t *vals, unsigned n, unsigned kind)
{
    unsigned char *d = (unsigned char *)(uintptr_t)addr;
    unsigned nb = kind == 0u ? 2u : kind == 3u ? 1u : 4u, bytes = n * nb, c, i;
    for (c = 0; c < n; c++) {
        u64 x = (u64)vals[c];
        for (i = 0; i < nb; i++) d[c * nb + i] = (unsigned char)(x >> (8 * i));
    }
    for (i = bytes; i % 16u; i++) d[i] = 0;
}
static int64_t ro_fold(int64_t x, unsigned m, unsigned s)   /* rne(x / (m_x 2^s)), m_x = m for x < 0 */
{
    const int64_t u = x < 0 ? -x : x, den = (int64_t)(x < 0 ? m : 1u) << s;
    int64_t qq = u / den, r = u - qq * den;
    qq += (2 * r > den || (2 * r == den && (qq & 1))) ? 1 : 0;
    return x < 0 ? -qq : qq;
}
/* FOLD (op 9, HOSTOPS_PLAN §11): channel k reads the row at a + k a_s2 (signed); row r,
 * column j its column b_s2 + r b_s1 + j (b_s2 signed) where it lies in [win_lo, win_hi),
 * else 0; the output one contiguous run of blocks x rows x n, the last word's tail 0 */
static void ro_fold_job(const XRowopskernel *q)
{
    const unsigned s = q->aux & 15u, m = (q->aux >> 4) & 127u;
    unsigned char *d = (unsigned char *)(uintptr_t)q->c;
    u64 e = 0, k, r, j;
    if (q->n == 0u || q->rows == 0u || q->blocks == 0u || m == 0u) return;
    if ((q->a & 1u) || (q->a_s2 & 1u) || (q->c & 15u)) {
        fprintf(stderr, "rowops: unaligned FOLD: a %llx a_s2 %u c %llx\n", (unsigned long long)q->a, q->a_s2,
                (unsigned long long)q->c);
        abort();
    }
    for (k = 0; k < q->blocks; k++)
        for (r = 0; r < q->rows; r++)
            for (j = 0; j < q->n; j++, e++) {
                const int64_t col = (int64_t)(int32_t)q->b_s2 + (int64_t)r * q->b_s1 + (int64_t)j;
                int64_t y = 0;
                if (col >= (int64_t)q->win_lo && col < (int64_t)q->win_hi)
                    y = ro_fold(ro_elem(q->a + (u64)((int64_t)k * (int32_t)q->a_s2 + 2 * col), 0u), m, s);
                d[2 * e] = (unsigned char)y;
                d[2 * e + 1] = (unsigned char)(y >> 8);
            }
    for (e *= 2u; e % 16u; e++) d[e] = 0;
}
static void ro_job(XRowopskernel *q)
{
    const uint32_t op = q->op & 15u, n = q->n;
    const unsigned ak = (q->op >> 4) & 3u, bk = (q->op >> 6) & 3u, ck = (q->op >> 8) & 3u;
    const int ben = (q->op >> 12) & 1u, relu = (q->op >> 15) & 1u, ln = (q->op >> 16) & 1u;
    const int scale = (q->op >> 17) & 1u;          /* COPY / ADDX: the sum times G (RPU_PLAN §14.3) */
    int64_t *x, *vals;
    u64 i1, i2;
    uint32_t c;
    if (op == 8u) {                               /* TLOAD: the 64 KiB image, words in order */
        const unsigned char *src;
        unsigned w = 0, r, i;
        for (i2 = 0; i2 < q->blocks && w < 4096u; i2++)
            for (i1 = 0; i1 < q->rows && w < 4096u; i1++) {
                unsigned words = ak == 0u ? (n + 7u) / 8u : (n + 3u) / 4u;
                src = (const unsigned char *)(uintptr_t)(q->a + i2 * q->a_s2 + i1 * q->a_s1);
                for (r = 0; r < words && w < 4096u; r++, w++, src += 16) {
                    if (w < 2048u) {
                        memcpy(&ro_sig[2 * w], src, 8); memcpy(&ro_sig[2 * w + 1], src + 8, 8);
                        ro_sig[2 * w] &= ((uint64_t)1 << 49) - 1; ro_sig[2 * w + 1] &= ((uint64_t)1 << 49) - 1;
                    } else {
                        for (i = 0; i < 4; i++) memcpy(&ro_rsq[4 * (w - 2048u) + i], src + 4 * i, 4);
                    }
                }
            }
        ro_tables_loaded = 1;
        return;
    }
    if (op == 9u) {
        ro_fold_job(q);
        return;
    }
    if (n == 0u || q->rows == 0u || q->blocks == 0u || n > 4096u) return;
    /* the contract (ROWOPS_RTL_KERNEL.md §1.4): 16-byte-aligned bases and strides, TRANSPOSE's
     * destination (c, c_s1, c_s2 and the granule stride b_s2) 2-byte aligned */
    if ((q->a & 15u) || (q->b & 15u) || (q->p & 15u)
        || (q->rows > 1u && ((q->a_s1 & 15u) || (op != 7u && (q->b_s1 & 15u))))
        || (op == 7u && (q->aux & 15u) > 1u && (q->b_s1 & 15u))
        || (q->blocks > 1u && ((q->a_s2 & 15u) || (op != 7u && (q->b_s2 & 15u))))
        || (op != 7u && ((q->c & 15u) || (q->rows > 1u && (q->c_s1 & 15u)) || (q->blocks > 1u && (q->c_s2 & 15u))))
        || (op == 7u && ck != 3u && ((q->c & 1u) || (q->c_s1 & 1u) || (q->c_s2 & 1u) || (q->b_s2 & 1u)))) {
        fprintf(stderr, "rowops: unaligned job (op %u): a %llx b %llx c %llx p %llx strides %u %u %u %u %u %u\n",
                op, (unsigned long long)q->a, (unsigned long long)q->b, (unsigned long long)q->c,
                (unsigned long long)q->p, q->a_s1, q->a_s2, q->b_s1, q->b_s2, q->c_s1, q->c_s2);
        abort();
    }
    if ((op == 4u || op == 5u || op == 10u) && !ro_tables_loaded) abort();   /* a job before the table load */
    x = (int64_t *)malloc((size_t)n * sizeof *x);
    vals = (int64_t *)malloc((size_t)n * sizeof *vals);
    for (i2 = 0; i2 < q->blocks; i2++)
        for (i1 = 0; i1 < q->rows; i1++) {
            const u64 ra = q->a + i2 * q->a_s2 + i1 * q->a_s1;
            const u64 rb = q->b + i2 * q->b_s2 + i1 * q->b_s1;
            const u64 rc = q->c + i2 * q->c_s2 + i1 * q->c_s1;
            if (op <= 4u || op == 10u) {           /* COPY / ADDX / DEQUANT / MULACT / GATE */
                const int zero_a = (op == 1u || op == 2u) && (i1 < q->win_lo || i1 >= q->win_hi);
                for (c = 0; c < n; c++) {
                    const ro_param_t pr = ro_param(q, c);
                    int64_t xv = zero_a ? 0 : ro_elem(ra + (u64)(ak == 0u ? 2u : 4u) * c, ak);
                    int64_t yv = (ben && op != 3u) ? ro_elem(rb + (u64)(bk == 0u ? 2u : 4u) * c, bk) : 0;
                    int64_t r;
                    if (op == 1u || op == 2u) {
                        i128 s = ((i128)xv << pr.sh_a) + ((i128)yv << pr.sh_b) + ((i128)pr.bq << q->bq_sh);
                        i128 v = ro_rne_shr(scale ? s * (i128)pr.g : s, (int)pr.sh_c);
                        r = ck == 0u ? ro_sat16(v) : ck == 3u ? ro_sat8(v) : ro_sat32(v);
                        if (relu && r < 0) r = 0;
                    } else if (op == 3u) {
                        r = (int64_t)ro_float_bits(xv, (int)pr.sh_c);
                    } else if (op == 10u) {               /* GATE: tanh = 2 sigma(2a) - 1 */
                        const int64_t th = 2 * ro_sig_q(xv << pr.sh_a) - ((int64_t)1 << 24);
                        r = ro_sat16(ro_rne_shr((i128)th * ro_sig_q(yv << pr.sh_b), (int)pr.sh_c));
                        if (ck == 3u) r = ro_sat8(r);
                    } else {
                        r = ro_sat16(ro_rne_shr((i128)ro_silu_q(xv << pr.sh_a) * yv, (int)pr.sh_c));
                        if (ck == 3u) r = ro_sat8(r);
                    }
                    vals[c] = r;
                }
                ro_row_write(rc, vals, n, ck);
            } else if (op == 5u) {                 /* NORM */
                i128 S1 = 0, S2 = 0, D;
                u64 Rm; int sh;
                for (c = 0; c < n; c++) {
                    x[c] = ro_elem(ra + (u64)(ak == 0u ? 2u : 4u) * c, ak);
                    S1 += x[c];
                    S2 += (i128)x[c] * x[c];
                }
                D = ln ? ((i128)n * S2 - S1 * S1 + (i128)(int64_t)q->eps) : (S2 + (i128)(int64_t)q->eps);
                if (D <= 0) D = 1;
                ro_rsqrt_bf(D, &Rm, &sh);
                for (c = 0; c < n; c++) {
                    const ro_param_t pr = ro_param(q, c);
                    i128 A = ln ? ((i128)n * x[c] - S1) : (i128)x[c];
                    i128 P1 = (A * (i128)Rm) >> (sh - 24);
                    i128 s = P1 * (i128)pr.g + ((i128)pr.bq << q->bq_sh);
                    vals[c] = ro_sat16(ro_rne_shr(s, (int)pr.sh_c));
                }
                ro_row_write(rc, vals, n, 0u);
            } else if (op == 6u) {                 /* ROPE */
                const uint32_t HD = q->aux & 0xFFFu, half = HD / 2u;
                if (HD == 0u || (HD & 15u) || HD > 128u || n % HD) break;
                for (c = 0; c < n; c++) x[c] = ro_elem(ra + 2ull * c, 0u);
                for (c = 0; c < n; c++) {
                    const ro_param_t pr = ro_param(q, c);
                    uint32_t d = c % HD;
                    int64_t cs = ro_elem(rb + 4ull * d, 1u), sn = ro_elem(rb + 4ull * (HD + d), 1u);
                    int64_t rot = d < half ? -x[c + half] : x[c - half];
                    i128 s = (((i128)x[c] * cs) << pr.sh_a) + (((i128)rot * sn) << pr.sh_b);
                    vals[c] = ck == 3u ? ro_sat8(ro_rne_shr(s, (int)pr.sh_c)) : ro_sat16(ro_rne_shr(s, (int)pr.sh_c));
                }
                ro_row_write(rc, vals, n, ck == 3u ? 3u : 0u);
            } else if (op == 7u) {                 /* TRANSPOSE: tile (i2, i1), R rows of L (bytes: C = K_I8) */
                const uint32_t R = q->aux & 15u, L = n, eb = ck == 3u ? 1u : 2u;
                unsigned char *d = (unsigned char *)(uintptr_t)rc;
                uint32_t dd, r;
                if (R == 0u || R > 8u) break;
                for (dd = 0; dd < L; dd++)
                    for (r = 0; r < R; r++)
                        memcpy(d + (q->b_s2 == eb * R ? (size_t)dd * eb * R : (size_t)dd * q->b_s2) + eb * r,
                               (const void *)(uintptr_t)(ra + (u64)r * q->b_s1 + (u64)eb * dd), eb);
                if (q->b_s2 == eb * R) {           /* one run: the tail lanes zero */
                    size_t bytes = (size_t)L * eb * R, i;
                    for (i = bytes; i % 16u; i++) d[i] = 0;
                }
            }
        }
    free(x); free(vals);
}
/* Start: one job from the registers, or (chain_n != 0) the descriptor list at
 * chain — 128-byte descriptors, words 0..23 the argument registers 0x10..0x6C in
 * order, at most 16 (the RTL clamps) — run in order (ROWOPS_RTL_KERNEL.md §1.6). */
static inline void XRowopskernel_Start(XRowopskernel *q)
{
    uint32_t k, nj = q->chain_n > 16u ? 16u : q->chain_n;
    if (!nj) { ro_job(q); return; }
    for (k = 0; k < nj; k++) {
        const uint32_t *w = (const uint32_t *)(uintptr_t)(q->chain + 128u * (u64)k);
        XRowopskernel j = *q;
        j.op = w[0]; j.n = w[1]; j.rows = w[2]; j.blocks = w[3];
        j.a = w[4] | (u64)w[5] << 32; j.a_s1 = w[6]; j.a_s2 = w[7];
        j.b = w[8] | (u64)w[9] << 32; j.b_s1 = w[10]; j.b_s2 = w[11];
        j.c = w[12] | (u64)w[13] << 32; j.c_s1 = w[14]; j.c_s2 = w[15];
        j.p = w[16] | (u64)w[17] << 32; j.eps = w[18] | (u64)w[19] << 32;
        j.aux = w[20]; j.bq_sh = w[21]; j.win_lo = w[22]; j.win_hi = w[23];
        ro_job(&j);
    }
}
"""


def which_cc():
    return shutil.which("cc") or shutil.which("gcc")


def emu_files(dtype=None) -> list:
    """[(file name, text)] of the emulation's buffers and software kernels — the
    int16 kernels' and the 8-bit platform's (``x<kernel>8.h``) — that a generated
    project compiles against (build_and_run; demo/chat/scripts/llm_host_emu.py)."""
    return [("inference_buf_emu.c", buf_emu_source(dtype)), ("emu_common.h", _COMMON),
            ("xvectoropkernel.h", vop_source()), ("xmatmulkernel.h", _MM),
            ("xconvkernel8.h", _CV8), ("xvectoropkernel8.h", vop8_source()),
            ("xrowopskernel8.h", _as_8bit(_ROWOPS, "XRowopskernel")), ("xpoolingkernel8.h", _PL8),
            ("xconvkernel.h", _CONV), ("xrowopskernel.h", _ROWOPS)]


def build_and_run(cg, workdir, timeout=600, cached=True, threads=None, min_elems=None,
                  incoherent=False):
    """Write the project of CodeGenerator ``cg`` into ``workdir``, compile it
    against the software kernels and run test_inference.  Returns
    (returncode, combined output).

    ``cached``    buffers report a cacheable mapping (in-place host ops) or not
                  (staging through s_host_stage);
    ``threads``   INFERENCE_HOST_THREADS for the run (None: the default, 4);
    ``min_elems`` -DINFERENCE_HOST_MIN_ELEMS (1 splits even tiny host ops
                  over the threads);
    ``incoherent`` -DEMU_INCOHERENT: separate CPU / DDR copies, the syncs
                  move the data (see the module docstring)."""
    from src._conv_hw_config import CONV_TILE_IC
    from src._matmul_hw_config import MATMUL_TILE_M
    for kd in cg._active_kernels:
        if kd.name not in ("VectorOPKernel", "MatmulKernel", "ConvKernel", "RowOpsKernel") and not (
                kd.name == "PoolKernel" and kd.driver_prefix.endswith("8")):   # PoolingKernel8 only
            raise RuntimeError(f"host emulation has no model of {kd.name}")
        if kd.driver_prefix.endswith("8") and kd.name not in ("MatmulKernel", "ConvKernel", "VectorOPKernel",
                                                               "RowOpsKernel", "PoolKernel"):
            raise RuntimeError(f"host emulation has no model of the 8-bit {kd.name} yet")
    inc, src, tst, emu = (os.path.join(workdir, d) for d in ("include", "src", "test", "emu"))
    for d in (inc, src, tst, emu):
        os.makedirs(d, exist_ok=True)

    def w(path, text):
        with open(path, "w") as f:
            f.write(text)

    w(os.path.join(inc, "inference.h"), cg.generate_header())
    w(os.path.join(src, "inference.c"), cg.generate_source())
    w(os.path.join(tst, "test_inference.c"), cg.generate_test())
    for name, text in emu_files(cg._dtype):
        w(os.path.join(emu, name), text)
    shutil.copy(os.path.join(_ROOT, "runtime", "inference_prof.h"), inc)
    # the Cortex-R5 recorder (inference_rpu.h): linked, never attached here
    shutil.copy(os.path.join(_ROOT, "runtime", "inference_rpu.h"), inc)
    # the waits on the kernels' interrupts (inference_irq.h): no UIO here, every lane polls
    shutil.copy(os.path.join(_ROOT, "runtime", "inference_irq.h"), inc)
    shutil.copy(os.path.join(_ROOT, "runtime", "rpu", "rpu_ctrl.h"), inc)
    if cg.large_weight_tensors:
        os.makedirs(os.path.join(workdir, "weights"), exist_ok=True)
        for t in cg.large_weight_tensors:
            with open(os.path.join(workdir, "weights", f"{t.c_name}.dat"), "wb") as f:
                f.write(cg.generate_weight_dat(t))
    host_tables = cg.host_table_files() if hasattr(cg, "host_table_files") else []
    if host_tables:
        os.makedirs(os.path.join(workdir, "weights"), exist_ok=True)
        for name, tb in host_tables:
            with open(os.path.join(workdir, "weights", f"{name}.dat"), "wb") as f:
                f.write(tb.dat_bytes())
    if cg.large_expected_tensors:
        os.makedirs(os.path.join(workdir, "expected"), exist_ok=True)
        for t in cg.large_expected_tensors:
            with open(os.path.join(workdir, "expected", f"{t.c_name}.dat"), "wb") as f:
                f.write(cg.generate_expected_dat(t))

    # GCC 14's -Walloc-size (an error under -Werror) rejects malloc(0); older compilers
    # accept it, so the check runs here for them
    with open(os.path.join(src, "inference.c")) as f:
        zero = [ln.strip() for ln in f if "malloc(0u" in ln]
    if zero:
        return 1, "COMPILE FAILED\nzero-size malloc in inference.c (GCC 14 -Walloc-size): " + zero[0]
    exe = os.path.join(workdir, "test_inference")
    cmd = [which_cc(), "-std=gnu99", "-O2", "-Wall", "-Wextra", "-Werror",
           "-Wno-unused-function", "-Wno-error=parentheses",
           f"-DEMU_TILE_M={MATMUL_TILE_M}", f"-DEMU_CONV_TILE_IC={CONV_TILE_IC}",
           f"-DEMU_BUF_CACHED={1 if cached else 0}",
           *(["-DEMU_INCOHERENT"] if incoherent else []),
           *([f"-DINFERENCE_HOST_MIN_ELEMS={min_elems}u"] if min_elems else []), "-pthread",
           f'-DINFERENCE_WEIGHTS_DIR="{workdir}"', f'-DINFERENCE_EXPECTED_DIR="{workdir}"',
           "-I", inc, "-I", emu,
           os.path.join(src, "inference.c"), os.path.join(emu, "inference_buf_emu.c"),
           os.path.join(_ROOT, "runtime", "inference_rpu.c"),
           os.path.join(_ROOT, "runtime", "inference_irq.c"),
           os.path.join(tst, "test_inference.c"), "-lm", "-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return r.returncode, "COMPILE FAILED\n" + r.stdout + r.stderr
    env = dict(os.environ)
    if threads is not None:
        env["INFERENCE_HOST_THREADS"] = str(threads)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=timeout, cwd=workdir,
                       env=env)
    return r.returncode, r.stdout + r.stderr


def failures(output):
    return re.findall(r"^FAIL .*$", output, re.M)
