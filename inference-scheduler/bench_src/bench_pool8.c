// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

/* bench_pool8.c — PoolingKernel8 (the 8-bit platform, doc/kernels/POOL_I8_RTL_KERNEL.md)
 * latency / GB/s benchmark
 *
 * args: instance label batch channels in_h in_w pool_h pool_w sh sw pt pl dh dw pool_type cip
 *       fmt shift iters [warmup [layout]]
 *   fmt b0: the int8 mode (int8 x and y; shift the AVG's output exponent minus the input's),
 *   else the int16 kernel's Q8.8 MAX / AVG (fmt 0, shift 0)
 * layout "OFF_X,OFF_Y": byte offsets inside ONE buffer
 * output (stdout): one JSON line
 */
#include "inference.h"
#include "xpoolingkernel8.h"
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void run_once(XPoolingkernel8 *k, uint64_t xp, uint64_t yp, const unsigned *g)
{
    XPoolingkernel8_Set_x(k, xp);
    XPoolingkernel8_Set_y(k, yp);
    XPoolingkernel8_Set_batch(k, g[0]);
    XPoolingkernel8_Set_channels(k, g[1]);
    XPoolingkernel8_Set_in_h(k, g[2]);
    XPoolingkernel8_Set_in_w(k, g[3]);
    XPoolingkernel8_Set_out_h(k, g[16]);
    XPoolingkernel8_Set_out_w(k, g[17]);
    XPoolingkernel8_Set_pool_h(k, g[4]);
    XPoolingkernel8_Set_pool_w(k, g[5]);
    XPoolingkernel8_Set_stride_h(k, g[6]);
    XPoolingkernel8_Set_stride_w(k, g[7]);
    XPoolingkernel8_Set_pad_top(k, g[8]);
    XPoolingkernel8_Set_pad_left(k, g[9]);
    XPoolingkernel8_Set_dil_h(k, g[10]);
    XPoolingkernel8_Set_dil_w(k, g[11]);
    XPoolingkernel8_Set_pool_type(k, g[12]);
    XPoolingkernel8_Set_lp_order(k, 0u);
    XPoolingkernel8_Set_count_include_pad(k, g[13]);
    XPoolingkernel8_Set_fmt(k, g[14]);
    XPoolingkernel8_Set_shift(k, g[15]);
    XPoolingkernel8_Start(k);
    while (!XPoolingkernel8_IsDone(k)) {}
}

int main(int argc, char **argv)
{
    unsigned g[18], i;
    if (argc < 20) {
        fprintf(stderr, "usage: %s instance label batch channels in_h in_w pool_h pool_w sh sw pt pl dh dw "
                        "pool_type cip fmt shift iters [warmup [layout]]\n", argv[0]);
        return 1;
    }
    const char *inst  = argv[1];
    const char *label = argv[2];
    for (i = 0; i < 16u; i++) g[i] = (unsigned)strtol(argv[3 + i], NULL, 0);
    unsigned iters  = (unsigned)strtoul(argv[19], NULL, 0);
    unsigned warmup = (argc > 20) ? (unsigned)strtoul(argv[20], NULL, 0) : 10u;
    const char *layout = (argc > 21) ? argv[21] : NULL;
    const unsigned batch = g[0], ch = g[1], ih = g[2], iw = g[3], ph = g[4], pw = g[5];
    const unsigned sh = g[6], sw = g[7], pt = g[8], pl = g[9], dh = g[10], dw = g[11], ptype = g[12];
    g[16] = (ih + 2u * pt - dh * (ph - 1u) - 1u) / sh + 1u;
    g[17] = (iw + 2u * pl - dw * (pw - 1u) - 1u) / sw + 1u;
    const unsigned eb = (g[14] & 1u) ? 1u : 2u;
    const size_t x_bytes = (size_t)batch * ch * ih * iw * eb, y_bytes = (size_t)batch * ch * g[16] * g[17] * eb;
    unsigned counts[2] = { (unsigned)((x_bytes + 1u) / 2u + 64u), (unsigned)((y_bytes + 1u) / 2u + 64u) };

    if (inference_buf_pool_init() != 0) return 1;
    XPoolingkernel8 k;
    if (XPoolingkernel8_Initialize(&k, inst) != 0) {
        fprintf(stderr, "bench_pool8: init '%s' failed\n", inst); return 1;
    }
    inference_buf_t *bufs[2], *pool;
    if (inference_buf_alloc_layout(layout, 2, counts, bufs, &pool) != 0) {
        fprintf(stderr, "bench_pool8: alloc failed\n"); return 1;
    }
    memset(inference_buf_ptr(bufs[0]), 1, (size_t)counts[0] * INFERENCE_BYTES_PER_ELEM);
    inference_buf_sync_to_device(bufs[0]);
    uint64_t xp = inference_buf_phys(bufs[0]), yp = inference_buf_phys(bufs[1]);
    for (i = 0; i < warmup; i++) {
        run_once(&k, xp, yp, g);
        inference_buf_sync_from_device(bufs[1]);
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (i = 0; i < iters; i++) {
        run_once(&k, xp, yp, g);
        inference_buf_sync_from_device(bufs[1]);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms  = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    double lat = ms / (double)iters;
    double gbs = (double)(x_bytes + y_bytes) / (lat * 1e-3) / 1e9;
    printf("{\"kernel\":\"PoolingKernel8\",\"label\":\"%s\",\"batch\":%u,\"channels\":%u,\"in_h\":%u,\"in_w\":%u,"
           "\"out_h\":%u,\"out_w\":%u,\"pool_h\":%u,\"pool_w\":%u,\"pool_type\":%u,\"fmt\":%u,\"iters\":%u,"
           "\"lat_ms\":%.4f,\"gbs\":%.3f,\"phys\":%s}\n",
           label, batch, ch, ih, iw, g[16], g[17], ph, pw, ptype, g[14], iters, lat, gbs,
           inference_buf_phys_json(2, bufs));
    inference_buf_free_layout(2, bufs, pool);
    XPoolingkernel8_Release(&k);
    inference_buf_pool_deinit();
    return 0;
}
