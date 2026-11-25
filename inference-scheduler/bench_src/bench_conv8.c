// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

/* bench_conv8.c — ConvKernel8 (the 8-bit platform, doc/kernels/CONV_I8_RTL_KERNEL.md)
 * latency / GOps/s benchmark
 *
 * args: instance label batch in_ch in_h in_w out_ch kh kw sh sw dh dw pt pl is_dw fmt iters
 *       [warmup [layout]]
 *   fmt  b1:0 x: 0 int8 static, 1 int8 blocked (a zero δ plane), 2 int16 (W8A16);
 *        b2 y int16 (else int8); b5 conv weights int16 (P4, INT8_PLAN §11.5)
 *   weights in the cv8 layout [M][ceil(C/16)][kh][kw][16] (depthwise [M][roundup(kh kw, 16)]),
 *   1 or 2 bytes an element; the channel records {int32 bias 0, u8 shift 8}
 * layout "OFF_X,OFF_W,OFF_P,OFF_Y,OFF_D": byte offsets inside ONE buffer
 * output (stdout): one JSON line
 */
#include "inference.h"
#include "xconvkernel8.h"
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void run_once(XConvkernel8 *k, uint64_t xp, uint64_t wp, uint64_t pp, uint64_t yp, uint64_t dp,
                     const unsigned *g, unsigned fmt)
{
    XConvkernel8_Set_x(k, xp);
    XConvkernel8_Set_weight(k, wp);
    XConvkernel8_Set_bias(k, pp);
    XConvkernel8_Set_y(k, yp);
    XConvkernel8_Set_batch(k, g[0]);
    XConvkernel8_Set_in_ch(k, g[1]);
    XConvkernel8_Set_in_h(k, g[2]);
    XConvkernel8_Set_in_w(k, g[3]);
    XConvkernel8_Set_out_ch(k, g[4]);
    XConvkernel8_Set_out_h(k, g[15]);
    XConvkernel8_Set_out_w(k, g[16]);
    XConvkernel8_Set_kh(k, g[5]);
    XConvkernel8_Set_kw(k, g[6]);
    XConvkernel8_Set_stride_h(k, g[7]);
    XConvkernel8_Set_stride_w(k, g[8]);
    XConvkernel8_Set_dilation_h(k, g[9]);
    XConvkernel8_Set_dilation_w(k, g[10]);
    XConvkernel8_Set_pad_top(k, g[11]);
    XConvkernel8_Set_pad_left(k, g[12]);
    XConvkernel8_Set_has_bias(k, 1u);
    XConvkernel8_Set_is_depthwise(k, g[13]);
    XConvkernel8_Set_y_cs(k, 0u);
    XConvkernel8_Set_y_cn(k, 0u);
    XConvkernel8_Set_y_gs(k, 0u);
    XConvkernel8_Set_fmt(k, fmt);
    XConvkernel8_Set_xpad(k, 0u);
    XConvkernel8_Set_d(k, dp);
    XConvkernel8_Set_dy(k, (u64)0);
    XConvkernel8_Start(k);
    while (!XConvkernel8_IsDone(k)) {}
}

int main(int argc, char **argv)
{
    unsigned g[17], i;
    if (argc < 19) {
        fprintf(stderr, "usage: %s instance label batch in_ch in_h in_w out_ch kh kw sh sw dh dw pt pl is_dw "
                        "fmt iters [warmup [layout]]\n", argv[0]);
        return 1;
    }
    const char *inst  = argv[1];
    const char *label = argv[2];
    for (i = 0; i < 14u; i++) g[i] = (unsigned)strtoul(argv[3 + i], NULL, 0);
    unsigned fmt    = (unsigned)strtoul(argv[17], NULL, 0);
    unsigned iters  = (unsigned)strtoul(argv[18], NULL, 0);
    unsigned warmup = (argc > 19) ? (unsigned)strtoul(argv[19], NULL, 0) : 10u;
    const char *layout = (argc > 20) ? argv[20] : NULL;
    const unsigned batch = g[0], ic = g[1], ih = g[2], iw = g[3], oc = g[4], kh = g[5], kw = g[6];
    const unsigned sh = g[7], sw = g[8], dh = g[9], dw = g[10], pt = g[11], pl = g[12], is_dw = g[13];
    const unsigned oh = (ih + 2u * pt - dh * (kh - 1u) - 1u) / sh + 1u;
    const unsigned ow = (iw + 2u * pl - dw * (kw - 1u) - 1u) / sw + 1u;
    g[15] = oh;
    g[16] = ow;
    const unsigned xf = fmt & 3u, xb = xf == 2u ? 2u : 1u, yb = (fmt & 4u) ? 2u : 1u, wb = (fmt & 32u) ? 2u : 1u;
    const size_t per_m = is_dw ? (size_t)(kh * kw + 15u) / 16u * 16u : (size_t)kh * kw * ((ic + 15u) / 16u) * 16u;
    const size_t x_bytes = (size_t)batch * ic * ih * iw * xb;
    const size_t w_bytes = (size_t)oc * per_m * wb;
    const size_t p_bytes = (size_t)oc * 8u;
    const size_t y_bytes = (size_t)batch * oc * oh * ow * yb;
    const size_t d_bytes = xf == 1u ? (size_t)batch * ((ic + 31u) / 32u) * ih * iw : 16u;
    unsigned counts[5] = { (unsigned)((x_bytes + 1u) / 2u + 64u), (unsigned)((w_bytes + 1u) / 2u + 64u),
                           (unsigned)((p_bytes + 1u) / 2u + 64u), (unsigned)((y_bytes + 1u) / 2u + 64u),
                           (unsigned)((d_bytes + 1u) / 2u + 64u) };

    if (inference_buf_pool_init() != 0) return 1;
    XConvkernel8 k;
    if (XConvkernel8_Initialize(&k, inst) != 0) {
        fprintf(stderr, "bench_conv8: init '%s' failed\n", inst); return 1;
    }
    inference_buf_t *bufs[5], *pool;
    if (inference_buf_alloc_layout(layout, 5, counts, bufs, &pool) != 0) {
        fprintf(stderr, "bench_conv8: alloc failed\n"); return 1;
    }
    for (i = 0; i < 5u; i++)
        memset(inference_buf_ptr(bufs[i]), (i == 2u || i == 4u) ? 0 : 1, (size_t)counts[i] * INFERENCE_BYTES_PER_ELEM);
    {   /* the records: bias 0, shift 8 */
        uint8_t *pr = (uint8_t *)inference_buf_ptr(bufs[2]);
        for (i = 0; i < oc; i++) pr[8u * i + 4u] = 8u;
    }
    for (i = 0; i < 5u; i++) inference_buf_sync_to_device(bufs[i]);
    uint64_t xp = inference_buf_phys(bufs[0]), wp = inference_buf_phys(bufs[1]), pp = inference_buf_phys(bufs[2]);
    uint64_t yp = inference_buf_phys(bufs[3]), dp = xf == 1u ? inference_buf_phys(bufs[4]) : 0u;

    for (i = 0; i < warmup; i++) {
        run_once(&k, xp, wp, pp, yp, dp, g, fmt);
        inference_buf_sync_from_device(bufs[3]);
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (i = 0; i < iters; i++) {
        run_once(&k, xp, wp, pp, yp, dp, g, fmt);
        inference_buf_sync_from_device(bufs[3]);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms  = (double)(t1.tv_sec - t0.tv_sec) * 1e3 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    double lat = ms / (double)iters;
    double macs = (double)batch * oc * oh * ow * kh * kw * (is_dw ? 1u : ic);
    double gops = 2.0 * macs / (lat * 1e-3) / 1e9;
    printf("{\"kernel\":\"ConvKernel8\",\"label\":\"%s\",\"batch\":%u,\"in_ch\":%u,\"in_h\":%u,\"in_w\":%u,"
           "\"out_ch\":%u,\"out_h\":%u,\"out_w\":%u,\"kh\":%u,\"kw\":%u,\"fmt\":%u,\"iters\":%u,"
           "\"lat_ms\":%.4f,\"gops\":%.4f,\"phys\":%s}\n",
           label, batch, ic, ih, iw, oc, oh, ow, kh, kw, fmt, iters, lat, gops, inference_buf_phys_json(5, bufs));
    inference_buf_free_layout(5, bufs, pool);
    XConvkernel8_Release(&k);
    inference_buf_pool_deinit();
    return 0;
}
