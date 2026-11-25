# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
Host-CPU operator nodes (BERT_PLAN phase 1b).

Ops the PL kernels cannot run are executed on the A53 inside
``inference_run()``: Softmax, fused LayerNormalization and Gelu (see
``fusion.py``), Transpose, Slice (lowered ``Split``), Gather, OneHot and
Cast.  ``SpaceToDepthNode`` (nodes.py) was the first host op; these nodes
generalise it and share its event-stream treatment: no lane
(``kernel_name == ""``), one synchronous ``('cpu', idx)`` event that waits
on in-flight producers first, liveness interval that starts and ends at
that event.

Numeric contract (identical in the generated C and in ``reference()``,
which the scheduler's fixed-point simulator runs):

  * inputs are read as double: ``Data_t`` elements through ``host_ld``
    (``(int16_t)bits / 256.0`` for ap_fixed<16,8>, exact), integer tensors
    (token ids, masks) as raw ``int16_t`` values through ``host_ld_int``;
  * all arithmetic is IEEE double, in the operation order written in the
    helper (reductions accumulate left to right; the generated project is
    compiled with ``-ffp-contract=off`` so no FMA contraction); exp / tanh /
    erf come from libm — the simulator calls Python's ``math`` module (the
    same glibc), never numpy's SIMD variants (``libm()`` below);
  * outputs are written back with ``host_st``: round half to even
    (``nearbyint`` under the default FE_TONEAREST mode == ``np.round``) and
    saturation to the Data_t range, NaN -> 0; integer outputs with
    ``host_st_int`` (truncate toward zero, saturate).

Performance (BERT_PLAN phase 2B), all without changing a single output bit:

  * Memory.  The XRT buffer objects are mapped CACHEABLE by default
    (``inference_buf.c``), so a host op reads its inputs and writes its
    output in place in the BO; ``inference_buf_sync_from_device`` invalidates
    a kernel-written input first and ``host_out_done`` flushes the output
    for the consuming kernel.  With the non-cacheable fallback
    (``INFERENCE_BUF_CACHEABLE=0``: a strided 2-byte read of a
    write-combine mapping costs ~100 ns) — and for advancing-strided
    layouts — the op goes through a malloc'd cached staging arena
    (``s_host_stage``, sized to the largest op) with one wide ``memcpy`` per
    buffer instead.  Gather always copies whole table rows straight out of
    the (possibly huge) table buffer.
  * Tables.  For an element type with <= 16 bits (``dtype.host_lut_bits``)
    GELU is a table over every Data_t bit pattern and Softmax's
    ``exp(x - max)`` a table over every possible ``(max - x)`` bit
    difference (``x - max`` is exactly ``-k / 2^F``); both are filled at
    init by the same double code / libm call, so the lookup returns the
    same bits as the per-element computation.
  * Threads.  Every helper splits its rows (Softmax, LayerNorm, copy,
    Gather, OneHot) or elements (GELU, Cast) into contiguous ranges run by
    the caller plus ``INFERENCE_HOST_THREADS - 1`` pthread workers; the
    per-row / per-element arithmetic and order are unchanged.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import ClassVar, Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import TensorProto

from .nodes import ReshapeNode, SchedulerError
from .tensor import TensorInfo


# ------------------------------------------------------------------ #
# Context handed to the factories                                      #
# ------------------------------------------------------------------ #

@dataclass
class HostContext:
    """Model-level facts a host-node factory needs besides the tensors."""
    opset: int                                   # default-domain opset
    consts: Dict[str, np.ndarray]                # raw initializer arrays (original dtype)
    frac_bits: int = 8                           # element type's fractional bits (the
                                                 # default power-of-two exponent)


def _attrs(node: onnx.NodeProto) -> dict:
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def _label(node: onnx.NodeProto) -> str:
    return node.name or node.op_type


def _prod(xs) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n


def _row_major_strides(shape) -> List[int]:
    st, acc = [], 1
    for d in reversed(list(shape)):
        st.append(acc)
        acc *= int(d)
    return list(reversed(st))


def _resolve(tensors: dict, name: str, node: onnx.NodeProto) -> TensorInfo:
    if name not in tensors:
        raise SchedulerError(
            f"{node.op_type} node '{_label(node)}': tensor '{name}' not found.")
    return tensors[name]


def _const(ctx: HostContext, tensors: dict, name: str, node: onnx.NodeProto,
           what: str) -> np.ndarray:
    """Raw value of a constant input (initializer), else SchedulerError."""
    if name in ctx.consts:
        return np.asarray(ctx.consts[name])
    t = tensors.get(name)
    if t is not None and t.data is not None:
        return np.asarray(t.data)
    raise SchedulerError(
        f"{node.op_type} node '{_label(node)}': {what} ('{name}') must be a "
        f"constant initializer.")


def _collapse(dims: List[int], sstr: List[int]) -> Tuple[List[int], List[int]]:
    """Merge adjacent output dims that are also adjacent in the source, drop
    size-1 dims, and left-pad to 5 dims for ``host_copy_nd``."""
    d, s = [], []
    for di, si in zip(dims, sstr, strict=True):
        if di == 1:
            continue
        if d and s[-1] == si * di:
            d[-1] *= di
            s[-1] = si
        else:
            d.append(int(di))
            s.append(int(si))
    if not d:
        d, s = [1], [1]
    if len(d) > 5:
        raise SchedulerError(
            f"host copy: {len(d)} non-mergeable dimensions (max 5): dims={dims}")
    pad = 5 - len(d)
    return [1] * pad + d, [0] * pad + s


# Transcendentals exactly as the generated C gets them: Python's math module
# is the platform libm (glibc), the library the host ops link on the board.
# numpy's own SIMD kernels are NOT used: np.tanh differs from glibc's tanh by
# up to 3 ulp on ~26 % of inputs (numpy 2.x, x86-64), and np.exp switches
# to SVML on AVX-512 hosts.
_LIBM = {name: np.vectorize(getattr(math, name), otypes=[np.float64])
         for name in ("exp", "tanh", "erf")}


def libm(name: str, x) -> np.ndarray:
    """Elementwise libm ``exp`` / ``tanh`` / ``erf`` of a float64 array."""
    x = np.asarray(x, np.float64)
    return _LIBM[name](x) if x.size else x.copy()


def _num(v) -> float:
    """Float from a numeric or (fusion-recorded, exact repr) string attribute."""
    return float(v.decode() if isinstance(v, bytes) else v)


def _c_float(v: float) -> str:
    """float32 literal that round-trips exactly."""
    v = float(np.float32(v))
    if not math.isfinite(v):
        raise SchedulerError(f"non-finite host-op constant {v}")
    s = "%.9g" % v
    if not any(c in s for c in ".eE"):
        s += ".0"
    return s + "f"


def _c_double(v: float) -> str:
    """double literal that round-trips exactly."""
    v = float(v)
    if not math.isfinite(v):
        raise SchedulerError(f"non-finite host-op constant {v}")
    s = repr(v)
    if not any(c in s for c in ".eE"):
        s += ".0"
    return s


# ------------------------------------------------------------------ #
# C helper library (emitted once per project, only the kinds in use)   #
# ------------------------------------------------------------------ #

HOST_C_COMMON = r"""/*
 * DMA-buffer access.  inference_buf.c maps the XRT buffer objects CACHEABLE by
 * default (buf->cached == 1; INFERENCE_BUF_CACHEABLE=0 selects the old
 * non-cacheable write-combine mapping).  A host op then computes straight
 * from / into the BO memory and the only extra work is the cache maintenance
 * at the hand-offs; with a non-cacheable mapping (or an advancing-strided
 * layout, which the helpers cannot index) it goes through the cached staging
 * arena with one wide memcpy per buffer:
 *
 *   host_in       — the input's elements, flat: the BO itself, or a compacted
 *                   copy in the stage (host_load).  A kernel-written input
 *                   must be invalidated (inference_buf_sync_from_device)
 *                   BEFORE host_in.
 *   host_out      — where the helper writes the output: the BO or the stage.
 *   host_out_done — a staged output is expanded + copied into its BO
 *                   (host_store); either way the BO range is then flushed
 *                   (inference_buf_sync_to_device) for the consuming kernel.
 *
 * host_load  — one wide memcpy DMA buffer -> stage.  An advancing-strided
 *              layout (n_chunks blocks of `stride` elements, the first `chunk`
 *              valid) is compacted in place.
 * host_store — the inverse (expand back to front, zero the gaps), one wide
 *              memcpy stage -> DMA buffer, then the flush.
 */
static void host_load(Data_t *dst, inference_buf_t *src,
                      unsigned n_chunks, unsigned chunk, unsigned stride)
{
    unsigned c;
    memcpy(dst, inference_buf_ptr(src),
           ((size_t)(n_chunks - 1u) * stride + chunk) * INFERENCE_BYTES_PER_ELEM);
    for (c = 1u; c < n_chunks && stride != chunk; c++)
        memmove(dst + (size_t)c * chunk, dst + (size_t)c * stride,
                (size_t)chunk * INFERENCE_BYTES_PER_ELEM);
}

static void host_store(inference_buf_t *dst, Data_t *src,
                       unsigned n_chunks, unsigned chunk, unsigned stride)
{
    unsigned c;
    size_t   n = (n_chunks > 1u) ? (size_t)n_chunks * stride : (size_t)chunk;
    if (n_chunks > 1u && stride != chunk) {
        for (c = n_chunks - 1u; c > 0u; c--)
            memmove(src + (size_t)c * stride, src + (size_t)c * chunk,
                    (size_t)chunk * INFERENCE_BYTES_PER_ELEM);
        for (c = 0u; c < n_chunks; c++)
            memset(src + (size_t)c * stride + chunk, 0,
                   (size_t)(stride - chunk) * INFERENCE_BYTES_PER_ELEM);
    }
    memcpy(inference_buf_ptr(dst), src, n * INFERENCE_BYTES_PER_ELEM);
    inference_buf_sync_to_device(dst);
}

/* 1 when the helper can use the BO memory itself: cacheable, flat layout. */
static int host_direct(const inference_buf_t *b,
                       unsigned n_chunks, unsigned chunk, unsigned stride)
{
    return inference_buf_is_cached(b) && (n_chunks <= 1u || stride == chunk);
}

static const Data_t *host_in(inference_buf_t *src, Data_t *stage,
                             unsigned n_chunks, unsigned chunk, unsigned stride)
{
    if (host_direct(src, n_chunks, chunk, stride))
        return inference_buf_ptr(src);
    host_load(stage, src, n_chunks, chunk, stride);
    return stage;
}

static Data_t *host_out(inference_buf_t *dst, Data_t *stage,
                        unsigned n_chunks, unsigned chunk, unsigned stride)
{
    return host_direct(dst, n_chunks, chunk, stride) ? inference_buf_ptr(dst) : stage;
}

static void host_out_done(inference_buf_t *dst, Data_t *out,
                          unsigned n_chunks, unsigned chunk, unsigned stride)
{
    if (out != inference_buf_ptr(dst))
        host_store(dst, out, n_chunks, chunk, stride);        /* copy + flush */
    else
        inference_buf_sync_to_device(dst);
}
"""

HOST_C_POOL = r"""/*
 * Host thread pool.  Every helper splits its rows / elements into at most
 * s_host_nthreads contiguous ranges; the calling thread runs range 0 and
 * INFERENCE_HOST_THREADS - 1 pthread workers (created in inference_init,
 * joined in inference_deinit) run the others.  Each row / element is still
 * computed by exactly the same code in the same order, so the results are
 * bit-identical for any thread count.
 *
 *   -DINFERENCE_HOST_THREADS=N   default thread count (4 = the four A53
 *                                cores; 1 compiles the pool out)
 *   env INFERENCE_HOST_THREADS   runtime override, 1 .. 64 (Linux)
 */
#ifndef INFERENCE_HOST_THREADS
#  define INFERENCE_HOST_THREADS 4
#endif
#if defined(__linux__) && INFERENCE_HOST_THREADS > 1
#  include <pthread.h>
#  define HOST_POOL 1
#else
#  define HOST_POOL 0
#endif

typedef void (*host_task_fn)(void *arg, unsigned begin, unsigned end);

static unsigned s_host_nthreads = 1u;

#ifndef INFERENCE_HOST_MIN_ELEMS
#  define INFERENCE_HOST_MIN_ELEMS 16384u   /* smallest range worth a thread */
#endif

#if HOST_POOL
/* Range t of nt over n items; inner boundaries rounded down to `align`. */
static void host_range(unsigned n, unsigned t, unsigned nt, unsigned align,
                       unsigned *b, unsigned *e)
{
    unsigned long long lo = (unsigned long long)n * t / nt;
    unsigned long long hi = (unsigned long long)n * (t + 1u) / nt;
    lo -= lo % align;
    if (t + 1u < nt)
        hi -= hi % align;
    else
        hi = n;
    *b = (unsigned)lo;
    *e = (unsigned)hi;
}

static struct {
    pthread_t      *th;
    unsigned        n_started;
    int             sync_ok;
    pthread_mutex_t mu;
    pthread_cond_t  go, done;
    unsigned long   gen;
    unsigned        busy;
    int             quit;
    host_task_fn    fn;
    void           *arg;
    unsigned        n, nt, align;
} s_hp;

static void *host_worker(void *p)
{
    unsigned      id = (unsigned)(uintptr_t)p;
    unsigned long seen = 0ul;
    for (;;) {
        host_task_fn fn;
        void        *arg;
        unsigned     n, nt, align, b = 0u, e = 0u;
        pthread_mutex_lock(&s_hp.mu);
        while (!s_hp.quit && s_hp.gen == seen)
            pthread_cond_wait(&s_hp.go, &s_hp.mu);
        if (s_hp.quit) {
            pthread_mutex_unlock(&s_hp.mu);
            return NULL;
        }
        seen = s_hp.gen;
        fn = s_hp.fn; arg = s_hp.arg; n = s_hp.n; nt = s_hp.nt; align = s_hp.align;
        pthread_mutex_unlock(&s_hp.mu);
        if (id < nt) {
            host_range(n, id, nt, align, &b, &e);
            if (b < e)
                fn(arg, b, e);
        }
        pthread_mutex_lock(&s_hp.mu);
        if (--s_hp.busy == 0u)
            pthread_cond_signal(&s_hp.done);
        pthread_mutex_unlock(&s_hp.mu);
    }
}
#endif

/* Run fn over [0, n): at most one range per thread and at least `grain`
 * items per range; range boundaries are multiples of `align` items. */
static void host_parallel(host_task_fn fn, void *arg, unsigned n,
                          unsigned grain, unsigned align)
{
#if HOST_POOL
    unsigned nt = s_host_nthreads;
    if (grain == 0u) grain = 1u;
    if (align == 0u) align = 1u;
    if (n / grain < nt) nt = n / grain;
    if (nt > s_hp.n_started + 1u) nt = s_hp.n_started + 1u;
    if (nt > 1u) {
        unsigned b, e;
        pthread_mutex_lock(&s_hp.mu);
        s_hp.fn = fn; s_hp.arg = arg; s_hp.n = n; s_hp.nt = nt; s_hp.align = align;
        s_hp.busy = s_hp.n_started;
        s_hp.gen++;
        pthread_cond_broadcast(&s_hp.go);
        pthread_mutex_unlock(&s_hp.mu);
        host_range(n, 0u, nt, align, &b, &e);
        if (b < e)
            fn(arg, b, e);
        pthread_mutex_lock(&s_hp.mu);
        while (s_hp.busy != 0u)
            pthread_cond_wait(&s_hp.done, &s_hp.mu);
        pthread_mutex_unlock(&s_hp.mu);
        return;
    }
#else
    (void)grain;
    (void)align;
#endif
    if (n > 0u)
        fn(arg, 0u, n);
}

static void host_pool_deinit(void)
{
#if HOST_POOL
    unsigned i;
    if (s_hp.sync_ok) {
        pthread_mutex_lock(&s_hp.mu);
        s_hp.quit = 1;
        pthread_cond_broadcast(&s_hp.go);
        pthread_mutex_unlock(&s_hp.mu);
        for (i = 0u; i < s_hp.n_started; i++)
            pthread_join(s_hp.th[i], NULL);
        pthread_cond_destroy(&s_hp.done);
        pthread_cond_destroy(&s_hp.go);
        pthread_mutex_destroy(&s_hp.mu);
    }
    free(s_hp.th);
    memset(&s_hp, 0, sizeof s_hp);
#endif
    s_host_nthreads = 1u;
}

static int host_pool_init(void)
{
    unsigned n = INFERENCE_HOST_THREADS;
#if HOST_POOL
    unsigned    i;
    const char *env = getenv("INFERENCE_HOST_THREADS");
    if (env && *env) {
        long v = strtol(env, NULL, 10);
        if (v >= 1 && v <= 64) n = (unsigned)v;
    }
    host_pool_deinit();
    s_hp.th = (pthread_t *)calloc(n, sizeof(pthread_t));
    if (!s_hp.th) return -1;
    if (pthread_mutex_init(&s_hp.mu, NULL) != 0) return -1;
    if (pthread_cond_init(&s_hp.go, NULL) != 0) {
        pthread_mutex_destroy(&s_hp.mu);
        return -1;
    }
    if (pthread_cond_init(&s_hp.done, NULL) != 0) {
        pthread_cond_destroy(&s_hp.go);
        pthread_mutex_destroy(&s_hp.mu);
        return -1;
    }
    s_hp.sync_ok = 1;
    for (i = 1u; i < n; i++) {
        if (pthread_create(&s_hp.th[i - 1u], NULL, host_worker, (void *)(uintptr_t)i) != 0)
            break;
        s_hp.n_started++;
    }
    if (s_hp.n_started + 1u < n)
        fprintf(stderr, "inference: started %u of %u host worker threads\n",
                s_hp.n_started, n - 1u);
    n = s_hp.n_started + 1u;
#else
    n = 1u;
#endif
    s_host_nthreads = n;
    return 0;
}

/* Rows per range so that every range holds >= INFERENCE_HOST_MIN_ELEMS. */
static inline unsigned host_row_grain(unsigned row_len)
{
    unsigned m = INFERENCE_HOST_MIN_ELEMS;
    return row_len >= m ? 1u : m / (row_len ? row_len : 1u);
}

typedef struct {
    const Data_t *x;
    Data_t       *y;
    unsigned      n;
} host_rows_t;
"""


def host_c_lut_map() -> str:
    return r"""/* y[i] = lut[bits of x[i]] — an elementwise op tabulated over every Data_t
 * bit pattern at init with the op's own double code path (bit-identical). */
typedef struct {
    const Data_t *x;
    Data_t       *y;
    const Data_t *lut;
} host_lut_map_t;

static void host_lut_map_range(void *p, unsigned i0, unsigned i1)
{
    const host_lut_map_t *a = (const host_lut_map_t *)p;
    unsigned i;
    for (i = i0; i < i1; i++)
        a->y[i] = a->lut[a->x[i]];
}

static void host_lut_map(const Data_t *x, Data_t *y, unsigned n, const Data_t *lut)
{
    host_lut_map_t a;
    a.x = x; a.y = y; a.lut = lut;
    host_parallel(host_lut_map_range, &a, n, INFERENCE_HOST_MIN_ELEMS, 64u);
}
"""


def _softmax_c(lut: bool) -> str:
    if lut:
        body = r"""        int    m = (int)(host_sint_t)x[0];
        double s = 0.0;
        for (j = 1u; j < n; j++) {
            int v = (int)(host_sint_t)x[j];
            if (v > m) m = v;
        }
        for (j = 0u; j < n; j++)
            s += e[m - (int)(host_sint_t)x[j]];
        for (j = 0u; j < n; j++)
            y[j] = host_st(e[m - (int)(host_sint_t)x[j]] / s);"""
        head = r"""/* Softmax over rows of n elements (ONNX Softmax, last axis; opset < 13
 * "coerce to 2-D" with n = prod(shape[axis:])):
 *   y[j] = exp(x[j] - max) / sum_k exp(x[k] - max),  sum left to right.
 * x and max are multiples of 1/HOST_LUT_SCALE, so x[j] - max is exactly
 * -k / HOST_LUT_SCALE with k = bits(max) - bits(x[j]) in [0, HOST_LUT_SIZE):
 * s_host_exp_lut[k] holds exp() of exactly that double, filled at init with
 * the same libm call — bit-identical to calling exp() per element. */
static double *s_host_exp_lut = NULL;

static void host_exp_lut_fill(void *p, unsigned k0, unsigned k1)
{
    unsigned k;
    (void)p;
    for (k = k0; k < k1; k++)
        s_host_exp_lut[k] = exp((double)(0 - (int)k) / HOST_LUT_SCALE);
}

static int host_exp_lut_init(void)
{
    s_host_exp_lut = (double *)malloc(HOST_LUT_SIZE * sizeof(double));
    if (!s_host_exp_lut) return -1;
    host_parallel(host_exp_lut_fill, NULL, HOST_LUT_SIZE, 1024u, 8u);
    return 0;
}

static void host_softmax_rows(void *p, unsigned r0, unsigned r1)
{
    const host_rows_t *a = (const host_rows_t *)p;
    const double      *e = s_host_exp_lut;
    unsigned           r, j, n = a->n;
    for (r = r0; r < r1; r++) {
        const Data_t *x = a->x + (size_t)r * n;
        Data_t       *y = a->y + (size_t)r * n;
"""
    else:
        body = r"""        double m = host_ld(x[0]), s = 0.0;
        for (j = 1u; j < n; j++) {
            double v = host_ld(x[j]);
            if (v > m) m = v;
        }
        for (j = 0u; j < n; j++)
            s += exp(host_ld(x[j]) - m);
        for (j = 0u; j < n; j++)                /* same exp() argument -> same value */
            y[j] = host_st(exp(host_ld(x[j]) - m) / s);"""
        head = r"""/* Softmax over rows of n elements (ONNX Softmax, last axis; opset < 13
 * "coerce to 2-D" with n = prod(shape[axis:])):
 *   y[j] = exp(x[j] - max) / sum_k exp(x[k] - max),  sum left to right. */
static void host_softmax_rows(void *p, unsigned r0, unsigned r1)
{
    const host_rows_t *a = (const host_rows_t *)p;
    unsigned           r, j, n = a->n;
    for (r = r0; r < r1; r++) {
        const Data_t *x = a->x + (size_t)r * n;
        Data_t       *y = a->y + (size_t)r * n;
"""
    return head + body + r"""
    }
}

static void host_softmax(const Data_t *x, Data_t *y, unsigned rows, unsigned n)
{
    host_rows_t a;
    a.x = x; a.y = y; a.n = n;
    host_parallel(host_softmax_rows, &a, rows, host_row_grain(n), 1u);
}
"""


_LAYERNORM_C = r"""/* LayerNormalization over rows of n elements, gamma / beta float32
 * (NULL = 1 / 0):
 *   mean = sum(x) / n,  var = sum((x - mean)^2) / n   (sums left to right)
 *   inv  = 1 / sqrt(var + eps)
 *   tf_form 1 (TensorFlow / BERT graph):  g = inv * gamma;
 *                                          y = x * g + (beta - mean * g)
 *   tf_form 0 (ONNX op):                   y = (x - mean) * inv * gamma + beta */
typedef struct {
    const Data_t *x;
    Data_t       *y;
    unsigned      n;
    const float  *gamma, *beta;
    double        eps;
    int           tf_form;
} host_layernorm_t;

static void host_layernorm_rows(void *p, unsigned r0, unsigned r1)
{
    const host_layernorm_t *a = (const host_layernorm_t *)p;
    const float            *gamma = a->gamma, *beta = a->beta;
    unsigned                r, j, n = a->n;
    for (r = r0; r < r1; r++) {
        const Data_t *x = a->x + (size_t)r * n;
        Data_t       *y = a->y + (size_t)r * n;
        double sum = 0.0, var = 0.0, mean, inv;
        for (j = 0u; j < n; j++)
            sum += host_ld(x[j]);
        mean = sum / (double)n;
        for (j = 0u; j < n; j++) {
            double d = host_ld(x[j]) - mean;
            var += d * d;
        }
        var = var / (double)n;
        inv = 1.0 / sqrt(var + a->eps);
        for (j = 0u; j < n; j++) {
            double xv = host_ld(x[j]);
            double ga = gamma ? (double)gamma[j] : 1.0;
            double be = beta  ? (double)beta[j]  : 0.0;
            if (a->tf_form) {
                double g = inv * ga;
                y[j] = host_st(xv * g + (be - mean * g));
            } else {
                y[j] = host_st((xv - mean) * inv * ga + be);
            }
        }
    }
}

static void host_layernorm(const Data_t *x, Data_t *y, unsigned rows, unsigned n,
                           const float *gamma, const float *beta, double eps,
                           int tf_form)
{
    host_layernorm_t a;
    a.x = x; a.y = y; a.n = n; a.gamma = gamma; a.beta = beta;
    a.eps = eps; a.tf_form = tf_form;
    host_parallel(host_layernorm_rows, &a, rows, host_row_grain(n), 1u);
}
"""


def _gelu_c(form: str, lut: bool) -> str:
    """GELU element function + (LUT) table fill / (no LUT) threaded loop."""
    if form == "tanh":
        f = r"""/* GELU, tanh approximation (BERT's graph form, constants as found):
 *   y = x * (0.5 * (1 + tanh(c2 * (x + c1 * x^3)))) */
static double host_gelu_tanh_f(double v, double p1, double p2)
{
    double u = p2 * (v + p1 * (v * v * v));
    return v * (0.5 * (1.0 + tanh(u)));
}
"""
    else:
        f = r"""/* GELU, exact form:  y = x * (0.5 * (1 + erf(u))),  u = x / k (div != 0) or x * k */
static double host_gelu_erf_f(double v, double p1, double p2)
{
    double u = (p2 != 0.0) ? v / p1 : v * p1;
    return v * (0.5 * (1.0 + erf(u)));
}
"""
    fn = f"host_gelu_{form}_f"
    if lut:
        return f + rf"""
/* The input is a Data_t, so the whole op is a table of HOST_LUT_SIZE outputs,
 * filled at init by {fn} + host_st — the per-element code path. */
typedef struct {{
    Data_t *lut;
    double  p1, p2;
}} host_gelu_{form}_fill_t;

static void host_gelu_{form}_fill(void *p, unsigned b0, unsigned b1)
{{
    const host_gelu_{form}_fill_t *a = (const host_gelu_{form}_fill_t *)p;
    unsigned b;
    for (b = b0; b < b1; b++)
        a->lut[b] = host_st({fn}(host_ld((Data_t)b), a->p1, a->p2));
}}

static int host_gelu_{form}_lut(Data_t **lut, double p1, double p2)
{{
    host_gelu_{form}_fill_t a;
    *lut = (Data_t *)malloc(HOST_LUT_SIZE * sizeof(Data_t));
    if (!*lut) return -1;
    a.lut = *lut; a.p1 = p1; a.p2 = p2;
    host_parallel(host_gelu_{form}_fill, &a, HOST_LUT_SIZE, 1024u, 64u);
    return 0;
}}
"""
    return f + rf"""
typedef struct {{
    const Data_t *x;
    Data_t       *y;
    double        p1, p2;
}} host_gelu_{form}_t;

static void host_gelu_{form}_range(void *p, unsigned i0, unsigned i1)
{{
    const host_gelu_{form}_t *a = (const host_gelu_{form}_t *)p;
    unsigned i;
    for (i = i0; i < i1; i++)
        a->y[i] = host_st({fn}(host_ld(a->x[i]), a->p1, a->p2));
}}

static void host_gelu_{form}(const Data_t *x, Data_t *y, unsigned n, double p1, double p2)
{{
    host_gelu_{form}_t a;
    a.x = x; a.y = y; a.p1 = p1; a.p2 = p2;
    host_parallel(host_gelu_{form}_range, &a, n, INFERENCE_HOST_MIN_ELEMS / 4u + 1u, 64u);
}}
"""


_COPY_ND_C = r"""/* Strided gather-copy (Transpose / Slice / non-contiguous Split): dst is
 * written sequentially in output order, dst[i0..i4] = src[sum ik * s[k]].
 * Split over the d[0]*d[1]*d[2]*d[3] output rows of d[4] elements. */
typedef struct {
    const Data_t   *src;
    Data_t         *dst;
    const unsigned *d, *s;
} host_copy_nd_t;

static void host_copy_nd_rows(void *p, unsigned r0, unsigned r1)
{
    const host_copy_nd_t *a = (const host_copy_nd_t *)p;
    const unsigned       *d = a->d, *s = a->s;
    Data_t               *dst = a->dst + (size_t)r0 * d[4];
    unsigned              r, t, i0, i1, i2, i3, i4;
    i3 = r0 % d[3]; t = r0 / d[3];
    i2 = t % d[2];  t /= d[2];
    i1 = t % d[1];  i0 = t / d[1];
    for (r = r0; r < r1; r++) {
        const Data_t *q = a->src + (size_t)i0 * s[0] + (size_t)i1 * s[1]
                                 + (size_t)i2 * s[2] + (size_t)i3 * s[3];
        if (s[4] == 1u) {
            memcpy(dst, q, (size_t)d[4] * sizeof(Data_t));
            dst += d[4];
        } else {
            for (i4 = 0u; i4 < d[4]; i4++)
                *dst++ = q[(size_t)i4 * s[4]];
        }
        if (++i3 == d[3]) {
            i3 = 0u;
            if (++i2 == d[2]) {
                i2 = 0u;
                if (++i1 == d[1]) { i1 = 0u; i0++; }
            }
        }
    }
}

static void host_copy_nd(const Data_t *src, Data_t *dst,
                         const unsigned d[5], const unsigned s[5])
{
    host_copy_nd_t a;
    unsigned rows = d[0] * d[1] * d[2] * d[3];
    if (rows == 0u)
        return;
    a.src = src; a.dst = dst; a.d = d; a.s = s;
    host_parallel(host_copy_nd_rows, &a, rows, host_row_grain(d[4]), 1u);
}
"""

_GATHER_C = r"""/* Gather, axis 0: dst row i = table row idx[i] (row_len elements, one
 * wide memcpy per row straight from the table buffer).  A negative index
 * counts from the end (ONNX); an index still outside [0, rows) is CLAMPED
 * to the nearest valid row (ONNX leaves it undefined). */
typedef struct {
    const Data_t *table, *idx;
    Data_t       *dst;
    unsigned      rows, row_len;
} host_gather_t;

static void host_gather_range(void *p, unsigned i0, unsigned i1)
{
    const host_gather_t *a = (const host_gather_t *)p;
    unsigned i;
    for (i = i0; i < i1; i++) {
        long k = (long)host_ld_int(a->idx[i]);
        if (k < 0) k += (long)a->rows;
        if (k < 0) k = 0;
        if (k >= (long)a->rows) k = (long)a->rows - 1;
        memcpy(a->dst + (size_t)i * a->row_len, a->table + (size_t)k * a->row_len,
               (size_t)a->row_len * sizeof(Data_t));
    }
}

static void host_gather_rows(const Data_t *table, unsigned rows, unsigned row_len,
                             const Data_t *idx, unsigned n_idx, Data_t *dst)
{
    host_gather_t a;
    a.table = table; a.idx = idx; a.dst = dst; a.rows = rows; a.row_len = row_len;
    host_parallel(host_gather_range, &a, n_idx, host_row_grain(row_len), 1u);
}
"""

_ONEHOT_C = r"""/* OneHot, axis -1: row i = `off` everywhere, `on` at idx[i] (negative
 * indices count from the end; out-of-range indices give an all-off row). */
typedef struct {
    const Data_t *idx;
    Data_t       *dst;
    unsigned      depth;
    Data_t        off, on;
} host_onehot_t;

static void host_onehot_range(void *p, unsigned i0, unsigned i1)
{
    const host_onehot_t *a = (const host_onehot_t *)p;
    unsigned i, j;
    for (i = i0; i < i1; i++) {
        Data_t *dst = a->dst + (size_t)i * a->depth;
        long    k = (long)host_ld_int(a->idx[i]);
        if (k < 0) k += (long)a->depth;
        for (j = 0u; j < a->depth; j++)
            dst[j] = a->off;
        if (k >= 0 && k < (long)a->depth)
            dst[k] = a->on;
    }
}

static void host_onehot(const Data_t *idx, unsigned n, unsigned depth,
                        Data_t off, Data_t on, Data_t *dst)
{
    host_onehot_t a;
    a.idx = idx; a.dst = dst; a.depth = depth; a.off = off; a.on = on;
    host_parallel(host_onehot_range, &a, n, host_row_grain(depth), 1u);
}
"""

_CAST_C = r"""/* Cast.  mode 0: integer -> Data_t (round/saturate)   1: Data_t -> integer
 * (truncate toward zero, saturate)   2: Data_t -> bool   3: integer -> bool */
typedef struct {
    const Data_t *x;
    Data_t       *y;
    unsigned      mode;
} host_cast_t;

static void host_cast_range(void *p, unsigned i0, unsigned i1)
{
    const host_cast_t *a = (const host_cast_t *)p;
    const Data_t      *x = a->x;
    Data_t            *y = a->y;
    unsigned           i;
    for (i = i0; i < i1; i++) {
        switch (a->mode) {
        case 0u:  y[i] = host_st(host_ld_int(x[i]));                     break;
        case 1u:  y[i] = host_st_int(host_ld(x[i]));                     break;
        case 2u:  y[i] = host_st_int(host_ld(x[i]) != 0.0 ? 1.0 : 0.0);  break;
        default:  y[i] = host_st_int(host_ld_int(x[i]) != 0.0 ? 1.0 : 0.0); break;
        }
    }
}

static void host_cast(const Data_t *x, Data_t *y, unsigned n, unsigned mode)
{
    host_cast_t a;
    a.x = x; a.y = y; a.mode = mode;
    host_parallel(host_cast_range, &a, n, INFERENCE_HOST_MIN_ELEMS, 64u);
}
"""


# Helper kinds in emission order.  ``lut_map`` is pulled in by the GELU kinds
# when the element type has lookup tables (``dtype.host_lut_bits``).
HOST_C_HELPER_ORDER = ("lut_map", "softmax", "layernorm", "gelu_tanh", "gelu_erf",
                       "copy_nd", "concat", "copy_nd8", "concat8", "gather_rows", "onehot", "cast")


def host_c_helper(kind: str, lut: bool) -> str:
    """C source of one helper kind; ``lut``: the element type is tabulated."""
    if kind == "lut_map":
        return host_c_lut_map()
    if kind == "softmax":
        return _softmax_c(lut)
    if kind == "gelu_tanh":
        return _gelu_c("tanh", lut)
    if kind == "gelu_erf":
        return _gelu_c("erf", lut)
    return {"layernorm": _LAYERNORM_C, "copy_nd": _COPY_ND_C, "gather_rows": _GATHER_C,
            "onehot": _ONEHOT_C, "cast": _CAST_C, "concat": _CONCAT_C,
            "copy_nd8": _as_int8(_COPY_ND_C, ("host_copy_nd",)),
            "concat8": _as_int8(_CONCAT_C, ("host_concat",))}[kind]


def _as_int8(src: str, names) -> str:
    """A copy helper on int8 tensors (the 8-bit platform's ``dma: "i8"``, one byte an
    element): the same C on ``int8_t`` elements, its functions and types suffixed 8."""
    src = src.replace("Data_t", "int8_t")
    for n in names:
        src = src.replace(n, n + "8")
    return src


def _i8(sn) -> bool:
    """A host copy on int8 tensors: every input and the output (raw bytes)."""
    ts = list(sn.inputs) + [sn.output]
    if not any(t.dma == "i8" for t in ts):
        return False
    if any(t.dma != "i8" or t.u8 != sn.output.u8 for t in ts):
        raise SchedulerError(f"{sn.onnx_node.op_type} node '{_label(sn.onnx_node)}': an int8 copy reads "
                             f"and writes int8 tensors of one format only")
    return True


# ------------------------------------------------------------------ #
# Base class                                                           #
# ------------------------------------------------------------------ #

@dataclass
class HostNode:
    """Common part of every host-CPU node (see module docstring).

    ``inputs`` are the RUNTIME tensors the node reads (DMA buffers: graph
    inputs, kernel / host outputs, or a weight read at run time such as a
    Gather table).  Constant operands (LayerNorm gamma / beta, OneHot depth
    / values, Slice starts / ends, ...) are baked into the node at
    construction and emitted as C literals, never as DMA weights.
    """

    kernel_name: ClassVar[str] = ""        # no hardware lane
    helpers:     ClassVar[Tuple[str, ...]] = ()

    onnx_node:   onnx.NodeProto
    inputs:      List[TensorInfo]
    output:      TensorInfo
    index:       int = 0
    align_elems: int = 8

    # Compatibility shims (read by the layout / header passes)
    outer_count:        int  = field(default=1,    init=False)
    chunk_size:         int  = field(default=0,    init=False)
    aligned_chunk_size: int  = field(default=0,    init=False)
    a_advances:         bool = field(default=True, init=False)
    b_advances:         bool = field(default=True, init=False)
    arity:              int  = field(default=1,    init=False)

    # ---- codegen interface ---------------------------------------- #

    def staged_inputs(self) -> List[TensorInfo]:
        """Inputs copied into the cached staging arena before compute."""
        return list(self.inputs)

    def direct_inputs(self) -> List[TensorInfo]:
        """Inputs read in place from their DMA buffer (whole-row memcpys)."""
        return []

    def scratch_bytes(self) -> int:
        return 0

    def c_file_consts(self, dtype) -> List[str]:  # noqa: ARG002
        """File-scope C declarations (per-node constant tables)."""
        return []

    def c_call(self, ins: List[str], out: str, scratch: str,
               direct: List[str], dtype) -> List[str]:
        raise NotImplementedError

    def reference(self, ins: List[np.ndarray], dtype) -> np.ndarray:
        """Output (logical shape, float64) exactly as the C helper computes it."""
        raise NotImplementedError

    def describe(self) -> str:
        return ""

    def c_helpers(self) -> Tuple[str, ...]:
        """Helper kinds (``host_c_helper``) this node calls."""
        return type(self).helpers

    def c_luts(self, dtype) -> List[Tuple[str, str]]:  # noqa: ARG002
        """Lookup tables this node reads: ``[(c_name, init_call)]``, where
        ``init_call`` is a C expression that allocates + fills ``c_name`` at
        init and returns 0 (tables of equal name are shared)."""
        return []

    @property
    def c_prefix(self) -> str:
        """Prefix for this node's file-scope C identifiers."""
        return f"_host_{self.output.c_name}"

    def emit_comment(self) -> str:
        ins = ", ".join(t.onnx_name for t in self.inputs)
        shp = " x ".join(str(t.shape) for t in self.inputs)
        det = self.describe()
        return (f"    /* [{self.index}] {self.onnx_node.op_type}({ins}) -> "
                f"{self.output.onnx_name}  {shp} → {self.output.shape}"
                f"{'  ' + det if det else ''}  (host CPU, no hardware call) */")

    def emit_call(self, layouts: dict) -> str:  # noqa: ARG002
        raise RuntimeError("host nodes are emitted by CodeGenerator._emit_host_block")

    def _reject_int(self, t: TensorInfo, what: str = "input") -> None:
        if t.is_int:
            raise SchedulerError(
                f"{self.onnx_node.op_type} node '{_label(self.onnx_node)}': {what} "
                f"'{t.onnx_name}' is an integer tensor ({t.dtype}); this host op "
                f"computes on Data_t values only.")


# ------------------------------------------------------------------ #
# Softmax                                                              #
# ------------------------------------------------------------------ #

@dataclass
class SoftmaxNode(HostNode):
    """ONNX Softmax on the host (double precision).

    opset >= 13: the axis must be the last one.  opset < 13: the input is
    coerced to 2-D ``[prod(shape[:axis]), prod(shape[axis:])]`` and the
    softmax runs over the second dimension (ONNX semantics) — for BERT's
    ``axis = 3`` on a rank-4 tensor that is the last axis.
    """
    helpers: ClassVar[Tuple[str, ...]] = ("softmax",)
    rows: int = 1
    n:    int = 1

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        x = _resolve(tensors, node.input[0], node)
        y = _resolve(tensors, node.output[0], node)
        a = _attrs(node)
        rank = len(x.shape)
        axis = int(a.get("axis", 1 if ctx.opset < 13 else -1))
        if axis < 0:
            axis += rank
        if not 0 <= axis < max(rank, 1):
            raise SchedulerError(f"Softmax node '{_label(node)}': axis {a.get('axis')} "
                                 f"out of range for rank {rank}.")
        if ctx.opset >= 13 and axis != rank - 1:
            raise SchedulerError(
                f"Softmax node '{_label(node)}': axis={axis} on a rank-{rank} "
                f"tensor (opset {ctx.opset}); only the last axis is supported.")
        n = _prod(x.shape[axis:]) if rank else 1
        sn = cls(onnx_node=node, inputs=[x], output=y, index=index,
                 align_elems=align_elems, rows=max(x.numel // max(n, 1), 1), n=n)
        sn._reject_int(x)
        if y.numel != x.numel:
            raise SchedulerError(f"Softmax node '{_label(node)}': output numel "
                                 f"{y.numel} != input numel {x.numel}.")
        return sn

    def describe(self) -> str:
        return f"rows={self.rows} n={self.n}"

    def c_luts(self, dtype):
        # exp() of every possible (x - max) of a tabulated element type
        return [("s_host_exp_lut", "host_exp_lut_init()")] if dtype.host_lut_bits else []

    def c_call(self, ins, out, scratch, direct, dtype):
        return [f"host_softmax({ins[0]}, {out}, {self.rows}u, {self.n}u);"]

    def reference(self, ins, dtype):
        x = np.asarray(ins[0], np.float64).reshape(self.rows, self.n)
        e = libm("exp", x - x.max(axis=1, keepdims=True))
        s = np.cumsum(e, axis=1)[:, -1:]                   # left-to-right sum
        return dtype.host_quantize(e / s).reshape(self.output.shape)


# ------------------------------------------------------------------ #
# LayerNormalization (native op or fused TF pattern)                    #
# ------------------------------------------------------------------ #

@dataclass
class LayerNormNode(HostNode):
    """LayerNormalization over the trailing ``prod(shape[axis:])`` elements.

    Created from a native ONNX ``LayerNormalization`` (``tf_form = 0``) or
    from the TensorFlow / BERT subgraph fused by ``fusion.fuse_patterns``
    (attribute ``axi_tf_form = 1``, which selects the graph's own
    ``x * g + (beta - mean * g)`` arrangement).  Scale / bias must be
    constants; they stay float32 (host-side C arrays), exactly the values
    in the model.
    """
    helpers: ClassVar[Tuple[str, ...]] = ("layernorm",)
    rows:    int = 1
    n:       int = 1
    eps:     float = 1e-5
    tf_form: int = 0
    gamma:   Optional[np.ndarray] = field(default=None, repr=False)
    beta:    Optional[np.ndarray] = field(default=None, repr=False)

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        x = _resolve(tensors, node.input[0], node)
        y = _resolve(tensors, node.output[0], node)
        a = _attrs(node)
        rank = len(x.shape)
        axis = int(a.get("axis", -1))
        if axis < 0:
            axis += rank
        if not 0 <= axis < rank:
            raise SchedulerError(f"LayerNormalization node '{_label(node)}': axis "
                                 f"{a.get('axis')} out of range for rank {rank}.")
        n = _prod(x.shape[axis:])

        def _param(i, what):
            if len(node.input) <= i or not node.input[i]:
                return None
            v = _const(ctx, tensors, node.input[i], node, what).astype(np.float32)
            if v.size != n:
                raise SchedulerError(
                    f"LayerNormalization node '{_label(node)}': {what} has {v.size} "
                    f"elements, expected {n} (= prod(shape[axis:])).")
            return v.reshape(-1).copy()

        # a fused pattern also records eps as a string: the float attribute is
        # float32, the graph's constant may not be
        eps = _num(a.get("axi_epsilon", a.get("epsilon", 1e-5)))
        sn = cls(onnx_node=node, inputs=[x], output=y, index=index,
                 align_elems=align_elems, rows=x.numel // n, n=n,
                 eps=eps, tf_form=int(a.get("axi_tf_form", 0)),
                 gamma=_param(1, "scale (gamma)"), beta=_param(2, "bias (beta)"))
        sn._reject_int(x)
        if len(node.output) > 1 and any(node.output[1:]):
            raise SchedulerError(f"LayerNormalization node '{_label(node)}': only "
                                 f"the Y output is supported (Mean / InvStdDev requested).")
        return sn

    def describe(self) -> str:
        form = "TF form" if self.tf_form else "ONNX form"
        return f"rows={self.rows} n={self.n} eps={self.eps:.3g} {form}"

    def c_file_consts(self, dtype):
        out = []
        for nm, arr in (("gamma", self.gamma), ("beta", self.beta)):
            if arr is None:
                continue
            lits = [_c_float(v) for v in arr]
            rows = ",\n".join("    " + ", ".join(lits[i:i + 6]) for i in range(0, len(lits), 6))
            out.append(f"/* [{self.index}] LayerNorm {nm} (float32, host-side constant) */\n"
                       f"static const float {self.c_prefix}_{nm}[{len(lits)}] = {{\n{rows}\n}};")
        return out

    def c_call(self, ins, out, scratch, direct, dtype):
        g = f"{self.c_prefix}_gamma" if self.gamma is not None else "NULL"
        b = f"{self.c_prefix}_beta" if self.beta is not None else "NULL"
        return [f"host_layernorm({ins[0]}, {out}, {self.rows}u, {self.n}u,",
                f"               {g}, {b}, {_c_double(self.eps)}, {self.tf_form});"]

    def reference(self, ins, dtype):
        x = np.asarray(ins[0], np.float64).reshape(self.rows, self.n)
        ga = (np.ones(self.n) if self.gamma is None else self.gamma.astype(np.float64))[None, :]
        be = (np.zeros(self.n) if self.beta is None else self.beta.astype(np.float64))[None, :]
        n = float(self.n)
        mean = np.cumsum(x, axis=1)[:, -1:] / n
        d = x - mean
        var = np.cumsum(d * d, axis=1)[:, -1:] / n
        inv = 1.0 / np.sqrt(var + self.eps)
        if self.tf_form:
            g = inv * ga
            y = x * g + (be - mean * g)
        else:
            y = d * inv * ga + be
        return dtype.host_quantize(y).reshape(self.output.shape)


# ------------------------------------------------------------------ #
# Gelu (native op or fused tanh / erf pattern)                          #
# ------------------------------------------------------------------ #

GELU_C1 = 0.044715
GELU_C2 = math.sqrt(2.0 / math.pi)
SQRT2 = math.sqrt(2.0)


@dataclass
class GeluNode(HostNode):
    """GELU on the host.  ``approximate == 'tanh'``:
    ``x * (0.5 * (1 + tanh(c2 * (x + c1 * x^3))))``; ``'none'``:
    ``x * (0.5 * (1 + erf(x / k)))`` (or ``x * k`` when the fused graph
    multiplies by 1/sqrt(2)).  A fused pattern carries the constants found
    in the graph (``axi_c1`` / ``axi_c2`` / ``axi_k`` / ``axi_div``, float32
    values as the reference implementation used them); a native ``Gelu``
    uses the exact double constants.
    """
    helpers: ClassVar[Tuple[str, ...]] = ("gelu_tanh", "gelu_erf")
    n:           int = 1
    approximate: str = "none"
    c1:          float = GELU_C1
    c2:          float = GELU_C2
    k:           float = SQRT2
    div:         int = 1

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        x = _resolve(tensors, node.input[0], node)
        y = _resolve(tensors, node.output[0], node)
        a = _attrs(node)
        approx = a.get("approximate", "none")
        if isinstance(approx, bytes):
            approx = approx.decode()
        if approx not in ("none", "tanh"):
            raise SchedulerError(f"Gelu node '{_label(node)}': approximate='{approx}'.")
        sn = cls(onnx_node=node, inputs=[x], output=y, index=index,
                 align_elems=align_elems, n=x.numel, approximate=approx,
                 c1=_num(a.get("axi_c1", GELU_C1)), c2=_num(a.get("axi_c2", GELU_C2)),
                 k=_num(a.get("axi_k", SQRT2)), div=int(a.get("axi_div", 1)))
        sn._reject_int(x)
        return sn

    @property
    def helper(self) -> str:
        return "gelu_tanh" if self.approximate == "tanh" else "gelu_erf"

    def c_helpers(self) -> Tuple[str, ...]:
        return (self.helper,)

    def describe(self) -> str:
        return ("tanh approximation" if self.approximate == "tanh" else "erf form") + f" n={self.n}"

    @property
    def _params(self) -> Tuple[float, float]:
        """(p1, p2) of ``host_gelu_<form>_f``: (c1, c2) or (k, div)."""
        if self.approximate == "tanh":
            return (self.c1, self.c2)
        return (self.k, float(self.div))

    @property
    def lut_name(self) -> str:
        """C name of this node's output table; nodes with the same form and
        constants share it."""
        tag = "_".join(f"{struct.unpack('<Q', struct.pack('<d', v))[0]:016x}"
                       for v in self._params)
        return f"s_host_gelu_{self.approximate}_lut_{zlib.crc32(tag.encode()):08x}"

    def c_luts(self, dtype):
        if not dtype.host_lut_bits:
            return []
        p1, p2 = self._params
        form = "tanh" if self.approximate == "tanh" else "erf"
        return [(self.lut_name,
                 f"host_gelu_{form}_lut(&{self.lut_name}, {_c_double(p1)}, {_c_double(p2)})")]

    def c_call(self, ins, out, scratch, direct, dtype):
        if dtype.host_lut_bits:
            return [f"host_lut_map({ins[0]}, {out}, {self.n}u, {self.lut_name});"
                    f"  /* {self.describe()} */"]
        p1, p2 = self._params
        return [f"{self.helper.replace('gelu_', 'host_gelu_')}({ins[0]}, {out}, {self.n}u, "
                f"{_c_double(p1)}, {_c_double(p2)});"]

    def values(self, v, dtype) -> np.ndarray:
        """This node's output for the flat float64 inputs ``v``, as written
        back (also how ``vectorop_act`` compares it with the kernel's GELU)."""
        v = np.asarray(v, np.float64).reshape(-1)
        if self.approximate == "tanh":
            y = v * (0.5 * (1.0 + libm("tanh", self.c2 * (v + self.c1 * (v * v * v)))))
        else:
            u = v / self.k if self.div else v * self.k
            y = v * (0.5 * (1.0 + libm("erf", u)))
        return dtype.host_quantize(y)

    def reference(self, ins, dtype):
        return self.values(ins[0], dtype).reshape(self.output.shape)


# ------------------------------------------------------------------ #
# Strided copies: Transpose and Slice (Split is lowered to Slices)      #
# ------------------------------------------------------------------ #

@dataclass
class _CopyNode(HostNode):
    helpers: ClassVar[Tuple[str, ...]] = ("copy_nd",)
    dims:   List[int] = field(default_factory=list)     # collapsed, 5 entries
    sstr:   List[int] = field(default_factory=list)     # source strides, 5 entries
    offset: int = 0                                      # source element offset

    def c_helpers(self) -> Tuple[str, ...]:
        return ("copy_nd8",) if _i8(self) else ("copy_nd",)

    def c_file_consts(self, dtype):
        d = ", ".join(f"{v}u" for v in self.dims)
        s = ", ".join(f"{v}u" for v in self.sstr)
        return [f"static const unsigned {self.c_prefix}_d[5] = {{{d}}};"
                f"  /* [{self.index}] {self.onnx_node.op_type} */\n"
                f"static const unsigned {self.c_prefix}_s[5] = {{{s}}};"]

    def c_call(self, ins, out, scratch, direct, dtype):
        if _i8(self):                   # int8 tensors: the same copy in bytes
            src = f"(const int8_t *){ins[0]}" + (f" + {self.offset}u" if self.offset else "")
            return [f"host_copy_nd8({src}, (int8_t *){out}, {self.c_prefix}_d, {self.c_prefix}_s);"]
        src = f"{ins[0]} + {self.offset}u" if self.offset else ins[0]
        return [f"host_copy_nd({src}, {out}, {self.c_prefix}_d, {self.c_prefix}_s);"]


@dataclass
class TransposeNode(_CopyNode):
    """ONNX Transpose (any perm) as a strided host copy; dtype-agnostic
    (integer tensors are copied bit for bit)."""
    perm: List[int] = field(default_factory=list)

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        x = _resolve(tensors, node.input[0], node)
        y = _resolve(tensors, node.output[0], node)
        rank = len(x.shape)
        perm = [int(p) for p in _attrs(node).get("perm", list(range(rank))[::-1])]
        if sorted(perm) != list(range(rank)):
            raise SchedulerError(f"Transpose node '{_label(node)}': bad perm {perm}.")
        out_shape = [x.shape[p] for p in perm]
        if list(y.shape) != out_shape:
            raise SchedulerError(f"Transpose node '{_label(node)}': output shape "
                                 f"{y.shape} != {out_shape}.")
        st = _row_major_strides(x.shape)
        dims, sstr = _collapse(out_shape, [st[p] for p in perm])
        return cls(onnx_node=node, inputs=[x], output=y, index=index,
                   align_elems=align_elems, dims=dims, sstr=sstr, perm=perm)

    def describe(self) -> str:
        return "perm=" + "".join(str(p) for p in self.perm)

    def reference(self, ins, dtype):
        return np.ascontiguousarray(np.transpose(np.asarray(ins[0]), self.perm)).reshape(
            self.output.shape)


@dataclass
class SliceNode(_CopyNode):
    """ONNX Slice with constant starts / ends / axes / positive steps; also
    every output of a ``Split`` (lowered to one Slice per output in
    ``fusion.lower_split``).

    ``is_view`` (decided by ``OnnxGraph._choose_slice_views``): a
    contiguous, 64-byte-aligned piece of an internal buffer becomes a
    zero-cost sub-buffer view (``inference_buf_init_view``) instead of a
    host copy.
    """
    is_view: bool = False
    starts:  List[int] = field(default_factory=list)
    steps:   List[int] = field(default_factory=list)
    out_dims: List[int] = field(default_factory=list)

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        x = _resolve(tensors, node.input[0], node)
        y = _resolve(tensors, node.output[0], node)
        a = _attrs(node)
        rank = len(x.shape)
        if "starts" in a:                                    # opset < 10
            starts, ends = list(a["starts"]), list(a["ends"])
            axes = list(a.get("axes", range(len(starts))))
            steps = [1] * len(starts)
        else:
            def _ints(i, what, default=None):
                if len(node.input) <= i or not node.input[i]:
                    return default
                return [int(v) for v in _const(ctx, tensors, node.input[i], node, what).reshape(-1)]
            starts = _ints(1, "starts")
            ends = _ints(2, "ends")
            axes = _ints(3, "axes", list(range(len(starts))))
            steps = _ints(4, "steps", [1] * len(starts))
        begin = [0] * rank
        step = [1] * rank
        size = list(x.shape)
        for s, e, ax, stp in zip(starts, ends, axes, steps, strict=True):
            ax = ax + rank if ax < 0 else ax
            dim = int(x.shape[ax])
            if stp <= 0:
                raise SchedulerError(f"Slice node '{_label(node)}': step {stp} "
                                     f"(only positive steps are supported).")
            s = s + dim if s < 0 else s
            e = e + dim if e < 0 else e
            s = min(max(s, 0), dim)
            e = min(max(e, 0), dim)
            begin[ax], step[ax] = s, stp
            size[ax] = max(0, -(-(e - s) // stp))
        if list(y.shape) != size:
            raise SchedulerError(f"Slice node '{_label(node)}': output shape {y.shape} "
                                 f"!= computed {size}.")
        st = _row_major_strides(x.shape)
        offset = sum(b * s for b, s in zip(begin, st, strict=True))
        dims, sstr = _collapse(size, [s * k for s, k in zip(st, step, strict=True)])
        return cls(onnx_node=node, inputs=[x], output=y, index=index,
                   align_elems=align_elems, dims=dims, sstr=sstr, offset=offset,
                   starts=begin, steps=step, out_dims=size)

    @property
    def is_contiguous(self) -> bool:
        """The piece is one contiguous run of the source buffer."""
        return (all(k == 1 for k in self.steps)
                and self.dims[:4] == [1, 1, 1, 1] and self.sstr[4] == 1)

    def describe(self) -> str:
        kind = "zero-cost view" if self.is_view else "host copy"
        return f"offset={self.offset} ({kind})"

    def emit_comment(self) -> str:
        if not self.is_view:
            return super().emit_comment()
        return (f"    /* [{self.index}] {self.onnx_node.op_type}({self.inputs[0].onnx_name})"
                f" -> {self.output.onnx_name}  {self.inputs[0].shape} → {self.output.shape}"
                f"  (sub-buffer view at element {self.offset}, no copy) */")

    def reference(self, ins, dtype):
        x = np.asarray(ins[0])
        sl = tuple(slice(b, b + n * k, k) for b, n, k in
                   zip(self.starts, self.out_dims, self.steps, strict=True))
        return np.ascontiguousarray(x[sl]).reshape(self.output.shape)


@dataclass
class ResizeNode(_CopyNode):
    """ONNX Resize, mode nearest by integer scales (an upsample: output
    pixel (y, x) reads input (y / s_h, x / s_w)) as a strided host copy with
    zero strides — bit-exact, dtype-agnostic.  Coordinate modes whose
    integer-scale nearest pick is that pixel: asymmetric with floor (YOLOv5's
    nn.Upsample), half_pixel / pytorch_half_pixel with round_prefer_floor /
    round_prefer_ceil."""
    scale: List[int] = field(default_factory=list)

    _MODES: ClassVar[Tuple[Tuple[str, str], ...]] = (
        ("asymmetric", "floor"), ("half_pixel", "round_prefer_floor"),
        ("half_pixel", "round_prefer_ceil"), ("pytorch_half_pixel", "round_prefer_floor"),
        ("pytorch_half_pixel", "round_prefer_ceil"))

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        x = _resolve(tensors, node.input[0], node)
        y = _resolve(tensors, node.output[0], node)
        a = _attrs(node)
        mode = a.get("mode", b"nearest")
        mode = mode.decode() if isinstance(mode, bytes) else str(mode)
        ctm = a.get("coordinate_transformation_mode", b"half_pixel")
        ctm = ctm.decode() if isinstance(ctm, bytes) else str(ctm)
        nm = a.get("nearest_mode", b"round_prefer_floor")
        nm = nm.decode() if isinstance(nm, bytes) else str(nm)
        if mode != "nearest" or (ctm, nm) not in cls._MODES:
            raise SchedulerError(f"Resize node '{_label(node)}': mode {mode}, coordinate "
                                 f"transformation {ctm}, nearest_mode {nm} (supported: nearest "
                                 f"with integer scales, {', '.join('/'.join(m) for m in cls._MODES)})")
        rank = len(x.shape)
        if list(y.shape)[:2] != list(x.shape)[:2] or rank != 4:
            raise SchedulerError(f"Resize node '{_label(node)}': only the spatial dims of an NCHW "
                                 f"tensor may scale ({x.shape} -> {y.shape})")
        scale = []
        for ax in (2, 3):
            q, r = divmod(int(y.shape[ax]), int(x.shape[ax]))
            if r or q < 1:
                raise SchedulerError(f"Resize node '{_label(node)}': {x.shape} -> {y.shape} is not "
                                     f"an integer upsample")
            scale.append(q)
        N, C, H, W = (int(v) for v in x.shape)
        dims, sstr = _collapse([N * C, H, scale[0], W, scale[1]], [H * W, W, 0, 1, 0])
        return cls(onnx_node=node, inputs=[x], output=y, index=index, align_elems=align_elems,
                   dims=dims, sstr=sstr, scale=scale)

    def describe(self) -> str:
        return f"nearest x{self.scale[0]} x {self.scale[1]}"

    def reference(self, ins, dtype):
        x = np.asarray(ins[0]).reshape(self.inputs[0].shape)
        return np.repeat(np.repeat(x, self.scale[0], axis=2), self.scale[1], axis=3).reshape(
            self.output.shape)


@dataclass
class ConcatNode(HostNode):
    """ONNX Concat as host copies: input k's [outer][c_k * inner] rows go to
    the output rows at their offset (outer = the product of the dims before
    the axis) — bit-exact, dtype-agnostic.  With outer = 1 the inputs are
    contiguous pieces of the output, and where each is written by one kernel
    node and read by the Concat alone, the code generator makes them views of
    the output (``in_place``, CodeGenerator._merge_in_place): the kernels
    write the output and the Concat emits nothing."""
    helpers: ClassVar[Tuple[str, ...]] = ("concat",)
    axis:  int = 1
    outer: int = 1
    rows:  List[int] = field(default_factory=list)
    in_place: bool = False      # set by the code generator

    def view_offsets(self) -> Optional[List[int]]:
        """Element offset of each input inside the output (outer = 1: the
        inputs are contiguous pieces of it), else None."""
        if self.outer != 1:
            return None
        return [int(v) for v in np.cumsum([0] + self.rows[:-1])]

    def views(self) -> List[Tuple[int, int]]:
        """(element offset, element count) of each input's view of the output (int8: in
        Data_t words, the offsets 64-byte aligned)."""
        if self.output.dma == "i8":
            return [(off // 2, t.alloc_numel) for off, t in zip(self.view_offsets(), self.inputs, strict=True)]
        return list(zip(self.view_offsets(), self.rows, strict=True))

    def c_helpers(self) -> Tuple[str, ...]:
        return ("concat8",) if _i8(self) else ("concat",)

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        xs = [_resolve(tensors, n, node) for n in node.input if n]
        y = _resolve(tensors, node.output[0], node)
        rank = len(y.shape)
        axis = int(_attrs(node).get("axis", 0))
        axis = axis + rank if axis < 0 else axis
        if not 0 <= axis < rank:
            raise SchedulerError(f"Concat node '{_label(node)}': axis {axis} of rank {rank}")
        for x in xs:
            if len(x.shape) != rank or any(int(x.shape[i]) != int(y.shape[i]) for i in range(rank) if i != axis):
                raise SchedulerError(f"Concat node '{_label(node)}': input {x.shape} does not match "
                                     f"output {y.shape} off axis {axis}")
            if x.is_int != y.is_int:
                raise SchedulerError(f"Concat node '{_label(node)}': mixed integer / Data_t inputs")
        if sum(int(x.shape[axis]) for x in xs) != int(y.shape[axis]):
            raise SchedulerError(f"Concat node '{_label(node)}': inputs do not add up to {y.shape}")
        outer = int(np.prod([int(v) for v in y.shape[:axis]], dtype=np.int64))
        inner = int(np.prod([int(v) for v in y.shape[axis + 1:]], dtype=np.int64))
        return cls(onnx_node=node, inputs=xs, output=y, index=index, align_elems=align_elems,
                   axis=axis, outer=outer, rows=[int(x.shape[axis]) * inner for x in xs])

    def describe(self) -> str:
        return f"axis {self.axis}: {len(self.inputs)} inputs, {self.outer} x {sum(self.rows)} elements"

    def c_file_consts(self, dtype):
        r = ", ".join(f"{v}u" for v in self.rows)
        return [f"static const unsigned {self.c_prefix}_r[{len(self.rows)}] = {{{r}}};"
                f"  /* [{self.index}] Concat */"]

    def c_call(self, ins, out, scratch, direct, dtype):
        n = len(ins)
        if _i8(self):                   # int8 tensors: the same copies in bytes
            return ["{",
                    f"    const int8_t *const _in[{n}] = {{ {', '.join(f'(const int8_t *){i}' for i in ins)} }};",
                    f"    host_concat8(_in, {self.c_prefix}_r, {n}u, {self.outer}u, (int8_t *){out});",
                    "}"]
        return ["{",
                f"    const Data_t *const _in[{n}] = {{ {', '.join(ins)} }};",
                f"    host_concat(_in, {self.c_prefix}_r, {n}u, {self.outer}u, {out});",
                "}"]

    def reference(self, ins, dtype):
        xs = [np.asarray(v).reshape(t.shape) for v, t in zip(ins, self.inputs, strict=True)]
        return np.concatenate(xs, axis=self.axis).reshape(self.output.shape)


_CONCAT_C = r"""/* Concat: out row o = in_0 row o | in_1 row o | ... (rows[k] elements of
 * input k), for the ``outer`` rows; split over the inputs x rows. */
typedef struct {
    const Data_t *const *in;
    const unsigned      *rows;
    unsigned             n, total;
    Data_t              *out;
} host_concat_t;

static void host_concat_part(void *p, unsigned u0, unsigned u1)
{
    const host_concat_t *a = (const host_concat_t *)p;
    unsigned             u;
    for (u = u0; u < u1; u++) {
        const unsigned o = u / a->n, k = u % a->n;
        size_t         off = 0;
        unsigned       j;
        for (j = 0u; j < k; j++)
            off += a->rows[j];
        memcpy(a->out + (size_t)o * a->total + off, a->in[k] + (size_t)o * a->rows[k],
               (size_t)a->rows[k] * sizeof(Data_t));
    }
}

static void host_concat(const Data_t *const *in, const unsigned *rows, unsigned n, unsigned outer,
                        Data_t *out)
{
    host_concat_t a;
    unsigned      k;
    a.in = in; a.rows = rows; a.n = n; a.out = out; a.total = 0u;
    for (k = 0u; k < n; k++)
        a.total += rows[k];
    host_parallel(host_concat_part, &a, outer * n, 1u, 1u);
}
"""


# ------------------------------------------------------------------ #
# Gather / OneHot / Cast                                               #
# ------------------------------------------------------------------ #

@dataclass
class GatherNode(HostNode):
    """ONNX Gather, axis 0, runtime integer indices (token ids).  Row i of
    the output is row ``idx[i]`` of the table (``prod(shape[1:])``
    elements), copied with one memcpy per row straight from the table's DMA
    buffer.  Negative indices count from the end; any index still outside
    ``[0, rows)`` is clamped (documented deviation — ONNX leaves it
    undefined)."""
    helpers: ClassVar[Tuple[str, ...]] = ("gather_rows",)
    rows:    int = 1
    row_len: int = 1
    n_idx:   int = 1

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        data = _resolve(tensors, node.input[0], node)
        idx = _resolve(tensors, node.input[1], node)
        y = _resolve(tensors, node.output[0], node)
        rank = len(data.shape)
        axis = int(_attrs(node).get("axis", 0))
        if axis < 0:
            axis += rank
        if axis != 0 or rank < 1:
            raise SchedulerError(f"Gather node '{_label(node)}': axis={axis}; only "
                                 f"axis 0 is supported.")
        if not idx.is_int or idx.is_weight:
            raise SchedulerError(
                f"Gather node '{_label(node)}': indices '{idx.onnx_name}' must be a "
                f"runtime integer tensor (got {'constant ' if idx.is_weight else ''}{idx.dtype}).")
        row_len = _prod(data.shape[1:])
        if y.numel != idx.numel * row_len:
            raise SchedulerError(f"Gather node '{_label(node)}': output numel {y.numel} "
                                 f"!= {idx.numel} x {row_len}.")
        return cls(onnx_node=node, inputs=[data, idx], output=y, index=index,
                   align_elems=align_elems, rows=int(data.shape[0]), row_len=row_len,
                   n_idx=idx.numel)

    def staged_inputs(self):
        return [self.inputs[1]]

    def direct_inputs(self):
        return [self.inputs[0]]

    def describe(self) -> str:
        return f"{self.n_idx} rows of {self.row_len} from a [{self.rows}] table"

    def c_call(self, ins, out, scratch, direct, dtype):
        return [f"host_gather_rows(inference_buf_ptr({direct[0]}), {self.rows}u, "
                f"{self.row_len}u, {ins[0]}, {self.n_idx}u, {out});"]

    def reference(self, ins, dtype):
        table = np.asarray(ins[0], np.float64).reshape(self.rows, self.row_len)
        k = np.asarray(ins[1], np.float64).reshape(-1).astype(np.int64)
        k = np.where(k < 0, k + self.rows, k)
        k = np.clip(k, 0, self.rows - 1)
        return table[k].reshape(self.output.shape)


@dataclass
class OneHotNode(HostNode):
    """ONNX OneHot, axis -1, runtime integer indices, constant depth and
    ``values = [off, on]`` (written back once with the output's
    encoding)."""
    helpers: ClassVar[Tuple[str, ...]] = ("onehot",)
    n:     int = 1
    depth: int = 1
    off:   float = 0.0
    on:    float = 1.0

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        idx = _resolve(tensors, node.input[0], node)
        y = _resolve(tensors, node.output[0], node)
        depth = int(np.asarray(_const(ctx, tensors, node.input[1], node, "depth")).reshape(-1)[0])
        vals = np.asarray(_const(ctx, tensors, node.input[2], node, "values"),
                          np.float64).reshape(-1)
        axis = int(_attrs(node).get("axis", -1))
        out_rank = len(y.shape)
        if axis not in (-1, out_rank - 1):
            raise SchedulerError(f"OneHot node '{_label(node)}': axis={axis}; only the "
                                 f"last axis (-1) is supported.")
        if not idx.is_int or idx.is_weight:
            raise SchedulerError(f"OneHot node '{_label(node)}': indices must be a "
                                 f"runtime integer tensor.")
        if depth < 1 or vals.size != 2 or y.numel != idx.numel * depth:
            raise SchedulerError(f"OneHot node '{_label(node)}': depth={depth}, "
                                 f"values={vals.tolist()}, output {y.shape}.")
        return cls(onnx_node=node, inputs=[idx], output=y, index=index,
                   align_elems=align_elems, n=idx.numel, depth=depth,
                   off=float(vals[0]), on=float(vals[1]))

    def _encoded(self, dtype):
        v = np.array([self.off, self.on], np.float64)
        if self.output.is_int:
            q = dtype.int_quantize(v)
            return q, dtype.int_to_storage(q)
        q = dtype.host_quantize(v)
        return q, dtype.float_to_storage(q)

    def describe(self) -> str:
        return f"depth={self.depth} values=[{self.off:g}, {self.on:g}]"

    def c_call(self, ins, out, scratch, direct, dtype):
        q, st = self._encoded(dtype)
        return [f"host_onehot({ins[0]}, {self.n}u, {self.depth}u, "
                f"(Data_t){dtype.format_literal(st[0])}, (Data_t){dtype.format_literal(st[1])},"
                f" {out});  /* off {q[0]:g}, on {q[1]:g} */"]

    def reference(self, ins, dtype):
        q, _ = self._encoded(dtype)
        k = np.asarray(ins[0], np.float64).reshape(-1).astype(np.int64)
        k = np.where(k < 0, k + self.depth, k)
        y = np.full((self.n, self.depth), q[0], np.float64)
        ok = (k >= 0) & (k < self.depth)
        y[np.nonzero(ok)[0], k[ok]] = q[1]
        return y.reshape(self.output.shape)


_FLOAT_TYPES = {TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16,
                TensorProto.BFLOAT16}
CAST_INT_TO_DATA, CAST_DATA_TO_INT, CAST_DATA_TO_BOOL, CAST_INT_TO_BOOL = 0, 1, 2, 3


@dataclass
class CastNode(HostNode):
    """ONNX Cast between the two storage kinds (Data_t <-> raw integer).
    Casts within a kind (float -> float, int -> int, bool -> int) change no
    bits and become ``ReshapeNode`` aliases instead (see
    ``make_cast_node``)."""
    helpers: ClassVar[Tuple[str, ...]] = ("cast",)
    n:    int = 1
    mode: int = CAST_INT_TO_DATA

    def describe(self) -> str:
        return {CAST_INT_TO_DATA: "int -> Data_t", CAST_DATA_TO_INT: "Data_t -> int",
                CAST_DATA_TO_BOOL: "Data_t -> bool", CAST_INT_TO_BOOL: "int -> bool"}[self.mode]

    def c_call(self, ins, out, scratch, direct, dtype):
        return [f"host_cast({ins[0]}, {out}, {self.n}u, {self.mode}u);  /* {self.describe()} */"]

    def reference(self, ins, dtype):
        v = np.asarray(ins[0], np.float64).reshape(-1)
        if self.mode == CAST_INT_TO_DATA:
            y = dtype.host_quantize(v)
        elif self.mode == CAST_DATA_TO_INT:
            y = dtype.int_quantize(v)
        else:
            y = (v != 0.0).astype(np.float64)
        return y.reshape(self.output.shape)


def make_cast_node(node, tensors, index, align_elems, ctx: HostContext):
    """Cast factory: a host ``CastNode`` when the storage kind changes, a
    zero-cost ``ReshapeNode`` alias when it does not."""
    x = _resolve(tensors, node.input[0], node)
    y = _resolve(tensors, node.output[0], node)
    to = int(_attrs(node).get("to", TensorProto.FLOAT))
    dst_float = to in _FLOAT_TYPES
    dst_bool = to == TensorProto.BOOL
    if x.numel != y.numel:
        raise SchedulerError(f"Cast node '{_label(node)}': numel mismatch.")
    if x.is_int:
        if dst_float:
            mode = CAST_INT_TO_DATA
        elif dst_bool and x.dtype != "bool":
            mode = CAST_INT_TO_BOOL
        else:
            return ReshapeNode.from_onnx_node(node, tensors, index, align_elems)
    else:
        if dst_float:
            return ReshapeNode.from_onnx_node(node, tensors, index, align_elems)
        mode = CAST_DATA_TO_BOOL if dst_bool else CAST_DATA_TO_INT
    return CastNode(onnx_node=node, inputs=[x], output=y, index=index,
                    align_elems=align_elems, n=x.numel, mode=mode)


# ------------------------------------------------------------------ #
# Registry                                                             #
# ------------------------------------------------------------------ #

HOST_OP_FACTORIES = {
    "Softmax":            SoftmaxNode.from_onnx_node,
    "LayerNormalization": LayerNormNode.from_onnx_node,
    "Gelu":               GeluNode.from_onnx_node,
    "Transpose":          TransposeNode.from_onnx_node,
    "Slice":              SliceNode.from_onnx_node,
    "Concat":             ConcatNode.from_onnx_node,
    "Resize":             ResizeNode.from_onnx_node,
    "Gather":             GatherNode.from_onnx_node,
    "OneHot":             OneHotNode.from_onnx_node,
    "Cast":               make_cast_node,
}

HOST_OP_TYPES: frozenset = frozenset(HOST_OP_FACTORIES)
