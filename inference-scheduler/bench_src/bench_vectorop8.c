// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

/* bench_vectorop8.c — VectorOPKernel8 (the 8-bit platform, doc/kernels/VECTOROP_I8_RTL_KERNEL.md)
 * latency / GB/s benchmark
 *
 * args: instance label op size fmt shift clip_lo clip_hi iters [warmup [layout]]
 *   one contiguous run of `size` elements (outer 1): int8 with fmt b0 (the int8 mode: shift =
 *   sa | sb << 8 | so << 16, the clamp [clip_lo, clip_hi]), else int16 (the int16 kernel's
 *   modes, fmt 0)
 * layout "OFF_A,OFF_B,OFF_C": byte offsets inside ONE buffer
 * output (stdout): one JSON line
 */
#include "inference.h"
#include "xvectoropkernel8.h"
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void run_once(XVectoropkernel8 *k, uint64_t ap, uint64_t bp, uint64_t cp, unsigned op, unsigned sz,
                     unsigned fmt, unsigned shift, unsigned lo, unsigned hi)
{
    XVectoropkernel8_Set_a(k, ap);
    XVectoropkernel8_Set_b(k, bp);
    XVectoropkernel8_Set_c(k, cp);
    XVectoropkernel8_Set_size(k, sz);
    XVectoropkernel8_Set_op(k, op);
    XVectoropkernel8_Set_outer(k, 1u);
    XVectoropkernel8_Set_a_inc(k, 0u);
    XVectoropkernel8_Set_b_inc(k, 0u);
    XVectoropkernel8_Set_act(k, 0u);
    XVectoropkernel8_Set_alpha(k, 0u);
    XVectoropkernel8_Set_fmt(k, fmt);
    XVectoropkernel8_Set_shift(k, shift);
    XVectoropkernel8_Set_clip_lo(k, lo);
    XVectoropkernel8_Set_clip_hi(k, hi);
    XVectoropkernel8_Start(k);
    while (!XVectoropkernel8_IsDone(k)) {}
}

int main(int argc, char **argv)
{
    if (argc < 10) {
        fprintf(stderr, "usage: %s instance label op size fmt shift clip_lo clip_hi iters [warmup [layout]]\n",
                argv[0]);
        return 1;
    }
    const char *inst  = argv[1];
    const char *label = argv[2];
    unsigned op    = (unsigned)strtoul(argv[3], NULL, 0);
    unsigned sz    = (unsigned)strtoul(argv[4], NULL, 0);
    unsigned fmt   = (unsigned)strtoul(argv[5], NULL, 0);
    unsigned shift = (unsigned)strtoul(argv[6], NULL, 0);
    unsigned lo    = (unsigned)strtol(argv[7], NULL, 0);
    unsigned hi    = (unsigned)strtol(argv[8], NULL, 0);
    unsigned iters = (unsigned)strtoul(argv[9], NULL, 0);
    unsigned warmup = (argc > 10) ? (unsigned)strtoul(argv[10], NULL, 0) : 10u;
    const char *layout = (argc > 11) ? argv[11] : NULL;
    const unsigned eb = (fmt & 1u) ? 1u : 2u, binary = op < 4u;
    const size_t bytes = ((size_t)sz * eb + 15u) / 16u * 16u;       /* the last word is written whole */
    unsigned counts[3] = { (unsigned)(bytes / 2u + 64u), (unsigned)(bytes / 2u + 64u),
                           (unsigned)(bytes / 2u + 64u) };

    if (inference_buf_pool_init() != 0) return 1;
    XVectoropkernel8 k;
    if (XVectoropkernel8_Initialize(&k, inst) != 0) {
        fprintf(stderr, "bench_vectorop8: init '%s' failed\n", inst); return 1;
    }
    inference_buf_t *bufs[3], *pool;
    if (inference_buf_alloc_layout(layout, 3, counts, bufs, &pool) != 0) {
        fprintf(stderr, "bench_vectorop8: alloc failed\n"); return 1;
    }
    unsigned i;
    for (i = 0; i < 3u; i++) {
        memset(inference_buf_ptr(bufs[i]), 1, (size_t)counts[i] * INFERENCE_BYTES_PER_ELEM);
        inference_buf_sync_to_device(bufs[i]);
    }
    uint64_t ap = inference_buf_phys(bufs[0]), bp = binary ? inference_buf_phys(bufs[1]) : 0u;
    uint64_t cp = inference_buf_phys(bufs[2]);
    for (i = 0; i < warmup; i++) {
        run_once(&k, ap, bp, cp, op, sz, fmt, shift, lo, hi);
        inference_buf_sync_from_device(bufs[2]);
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (i = 0; i < iters; i++) {
        run_once(&k, ap, bp, cp, op, sz, fmt, shift, lo, hi);
        inference_buf_sync_from_device(bufs[2]);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms  = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    double lat = ms / (double)iters;
    double gbs = (double)sz * eb * (binary ? 3.0 : 2.0) / (lat * 1e-3) / 1e9;
    printf("{\"kernel\":\"VectorOPKernel8\",\"label\":\"%s\",\"op\":%u,\"size\":%u,\"fmt\":%u,\"iters\":%u,"
           "\"lat_ms\":%.4f,\"gbs\":%.4f,\"phys\":%s}\n",
           label, op, sz, fmt, iters, lat, gbs, inference_buf_phys_json(3, bufs));
    inference_buf_free_layout(3, bufs, pool);
    XVectoropkernel8_Release(&k);
    inference_buf_pool_deinit();
    return 0;
}
