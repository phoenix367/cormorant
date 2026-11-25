// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

/* bench_matmul8.c — MatmulKernel8 (the 8-bit platform, doc/kernels/MATMUL_I8_RTL_KERNEL.md)
 * latency / GOps/s benchmark
 *
 * args: instance label n k m b_packed gemv_kw fmt iters [warmup [layout]]
 *   fmt  b1:0 A: 0 int8 static, 1 int8 blocked (a δ plane of n x k/32 bytes), 2 int16 (W8A16);
 *        b2 C int16 (else int8)
 *   B    int8: row-major / the kw image (k x m bytes) or packed tiles of 64 columns
 *        (k x roundup(m, 64) bytes); P the column records {int32 bias, u8 shift} (shift 8)
 * layout "OFF_A,OFF_B,OFF_C,OFF_P": byte offsets inside ONE buffer (PS_PORTS_PLAN §11)
 * output (stdout): one JSON line
 */
#include "inference.h"
#include "xmatmulkernel8.h"
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void run_once(XMatmulkernel8 *k, uint64_t ap, uint64_t bp, uint64_t cp, uint64_t pp, uint64_t dp,
                     unsigned n, unsigned kd, unsigned m, unsigned b_packed, unsigned gemv_kw, unsigned fmt)
{
    XMatmulkernel8_Set_a(k, ap);
    XMatmulkernel8_Set_b(k, bp);
    XMatmulkernel8_Set_c(k, cp);
    XMatmulkernel8_Set_n(k, n);
    XMatmulkernel8_Set_k(k, kd);
    XMatmulkernel8_Set_m(k, m);
    XMatmulkernel8_Set_batch(k, 1u);
    XMatmulkernel8_Set_a_batch_stride(k, 0u);
    XMatmulkernel8_Set_b_batch_stride(k, 0u);
    XMatmulkernel8_Set_c_batch_stride(k, 0u);
    XMatmulkernel8_Set_b_packed(k, b_packed);
    XMatmulkernel8_Set_gemv_kw(k, gemv_kw);
    XMatmulkernel8_Set_d(k, dp);
    XMatmulkernel8_Set_d_batch_stride(k, 0u);
    XMatmulkernel8_Set_p(k, pp);
    XMatmulkernel8_Set_p_batch_stride(k, 0u);
    XMatmulkernel8_Set_fmt(k, fmt);
    XMatmulkernel8_Start(k);
    while (!XMatmulkernel8_IsDone(k)) {}
}

int main(int argc, char **argv)
{
    if (argc < 10) {
        fprintf(stderr, "usage: %s instance label n k m b_packed gemv_kw fmt iters [warmup [layout]]\n", argv[0]);
        return 1;
    }
    const char *inst  = argv[1];
    const char *label = argv[2];
    unsigned n        = (unsigned)strtoul(argv[3], NULL, 0);
    unsigned kd       = (unsigned)strtoul(argv[4], NULL, 0);
    unsigned m        = (unsigned)strtoul(argv[5], NULL, 0);
    unsigned b_packed = (unsigned)strtoul(argv[6], NULL, 0);
    unsigned gemv_kw  = (unsigned)strtoul(argv[7], NULL, 0);
    unsigned fmt      = (unsigned)strtoul(argv[8], NULL, 0);
    unsigned iters    = (unsigned)strtoul(argv[9], NULL, 0);
    unsigned warmup   = (argc > 10) ? (unsigned)strtoul(argv[10], NULL, 0) : 10u;
    const char *layout = (argc > 11) ? argv[11] : NULL;
    if (gemv_kw) b_packed = 0u;
    const unsigned af = fmt & 3u, ab = af == 2u ? 2u : 1u, cb = (fmt & 4u) ? 2u : 1u;

    const size_t a_bytes = (size_t)n * kd * ab;
    const size_t b_bytes = (size_t)kd * (b_packed ? (m + 63u) / 64u * 64u : m);
    const size_t c_bytes = (size_t)n * m * cb;
    const size_t p_bytes = (size_t)m * 8u;
    const size_t d_bytes = af == 1u ? (size_t)n * (kd / 32u) : 16u;
    unsigned counts[5] = { (unsigned)((a_bytes + 1u) / 2u + 64u), (unsigned)((b_bytes + 1u) / 2u + 64u),
                           (unsigned)((c_bytes + 1u) / 2u + 64u), (unsigned)((p_bytes + 1u) / 2u + 64u),
                           (unsigned)((d_bytes + 1u) / 2u + 64u) };

    if (inference_buf_pool_init() != 0) return 1;
    XMatmulkernel8 k;
    if (XMatmulkernel8_Initialize(&k, inst) != 0) {
        fprintf(stderr, "bench_matmul8: init '%s' failed\n", inst); return 1;
    }
    inference_buf_t *bufs[5], *pool;
    if (inference_buf_alloc_layout(layout, 5, counts, bufs, &pool) != 0) {
        fprintf(stderr, "bench_matmul8: alloc failed\n"); return 1;
    }
    unsigned i;
    for (i = 0; i < 5u; i++) {
        memset(inference_buf_ptr(bufs[i]), (i == 3u || i == 4u) ? 0 : 1, (size_t)counts[i] * INFERENCE_BYTES_PER_ELEM);
    }
    {   /* the records: bias 0, shift 8 */
        uint8_t *pr = (uint8_t *)inference_buf_ptr(bufs[3]);
        for (i = 0; i < m; i++) pr[8u * i + 4u] = 8u;
    }
    for (i = 0; i < 5u; i++) inference_buf_sync_to_device(bufs[i]);
    uint64_t ap = inference_buf_phys(bufs[0]), bp = inference_buf_phys(bufs[1]);
    uint64_t cp = inference_buf_phys(bufs[2]), pp = inference_buf_phys(bufs[3]);
    uint64_t dp = af == 1u ? inference_buf_phys(bufs[4]) : 0u;

    for (i = 0; i < warmup; i++) {
        run_once(&k, ap, bp, cp, pp, dp, n, kd, m, b_packed, gemv_kw, fmt);
        inference_buf_sync_from_device(bufs[2]);
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (i = 0; i < iters; i++) {
        run_once(&k, ap, bp, cp, pp, dp, n, kd, m, b_packed, gemv_kw, fmt);
        inference_buf_sync_from_device(bufs[2]);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms  = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    double lat = ms / (double)iters;
    double gops = 2.0 * n * kd * m / (lat * 1e-3) / 1e9;
    printf("{\"kernel\":\"MatmulKernel8\",\"label\":\"%s\",\"n\":%u,\"k\":%u,\"m\":%u,\"b_packed\":%u,"
           "\"gemv_kw\":%u,\"fmt\":%u,\"iters\":%u,\"lat_ms\":%.4f,\"gops\":%.4f,\"phys\":%s}\n",
           label, n, kd, m, b_packed, gemv_kw, fmt, iters, lat, gops, inference_buf_phys_json(5, bufs));
    inference_buf_free_layout(5, bufs, pool);
    XMatmulkernel8_Release(&k);
    inference_buf_pool_deinit();
    return 0;
}
