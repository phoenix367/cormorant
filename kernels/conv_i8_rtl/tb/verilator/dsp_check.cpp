// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// dsp_check — drives dsp_check.sv with random operands, shifts, seeds and
// accumulate patterns and compares the behavioural packed chain with the
// DSP48E2 model every cycle (each chain and field at its own shift: sha, shha,
// shb, shhb); also checks both window sums against a scalar model of the
// documented timing (cv8_mac_chain).
#include <cstdint>
#include <cstdio>
#include <vector>
#include <random>
#include "Vdsp_check.h"
#include "verilated.h"

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  Vdsp_check top;
  std::mt19937 rng(7);
  const int LH = 16, LN = 32, N = 200000;
  struct In { int16_t a[32]; int8_t b0[32], b1[32]; int sh[2][2]; int64_t c0, c1; bool crst, wfb; };
  // every instant generated up front: patch lane l at E + l (chain B's lane
  // LH + l at E + l - 1), weight lane l at E + (l mod LH) - 1, the shifts at
  // E + LH + 1, seeds / crst at E + LH + 3, wfb at E + LH + 4
  std::vector<In> ins(N + 4);
  auto w8 = [&](int mode) -> int8_t {      // a weight in [-127, 127]
    if (mode == 0) return (int8_t)((int)(rng() % 255) - 127);
    if (mode == 1) return (int8_t)((int)(rng() % 64) - 32);
    if (mode == 2) return (rng() % 4) ? 0 : (int8_t)((int)(rng() % 255) - 127);
    return (rng() % 2) ? 127 : -127;       // the field bound's extremes
  };
  auto x9 = [&](int mode) -> int16_t {     // a patch lane in [-128, 128]
    if (mode == 0) return (int16_t)((int)(rng() % 257) - 128);
    if (mode == 1) return (int16_t)((int)(rng() % 64) - 32);
    if (mode == 2) return (rng() % 4) ? 0 : (int16_t)((int)(rng() % 257) - 128);
    return (rng() % 2) ? 128 : -128;
  };
  for (int t = 0; t < N + 4; t++) {
    In& in = ins[t];
    const int mode = (t / 1000) % 4;       // full-range, small, zero-heavy, extreme operands
    for (int l = 0; l < LN; l++) {
      in.a[l]  = x9(mode);
      in.b0[l] = w8(mode);
      in.b1[l] = w8(mode);
    }
    // the codes 0..15 ([chain A / B][field 0 / 1]): an int8 x's 7 - δ, an int16 x's
    // 8 / 0, an int16 weight's high plane 15 - δ (INT8_PLAN §11.5; a quarter at the
    // top code 15), the same for both chains and fields; or field 1's (the paired
    // planes of an int16 weight, the high one in field 1) the low one's 7 - δ plus 8;
    // or blocked weights' (fmt b6) x's 7 - δ plus each chain and field's own 7 - δ
    // (0..14; a quarter at the extremes); or any code each
    {
      const int c = (rng() % 4) ? (int)(rng() % 16) : 15;
      const int m = (int)(rng() % 5);
      const int lo = (int)(rng() % 8), cx = (int)(rng() % 8);
      for (int h = 0; h < 2; h++)
        for (int k = 0; k < 2; k++) {
          const int cw = (rng() % 4) ? (int)(rng() % 8) : (cx < 4 ? 0 : 7);
          in.sh[h][k] = m < 2 ? c : m == 2 ? lo + 8 * k : m == 3 ? cx + cw : (int)(rng() % 16);
        }
    }
    in.c0   = (int64_t)(((uint64_t)rng() << 32) | rng()) << 24 >> 24;   // 40-bit signed
    in.c1   = (int64_t)(((uint64_t)rng() << 32) | rng()) << 24 >> 24;
    in.crst = (rng() % 3) != 0;
    in.wfb  = (rng() % 7) != 0;
  }
  long bad = 0, checked = 0;
  int64_t q0 = 0, q1 = 0;                  // scalar model of the two accumulating DSPs
  auto clk = [&] { top.clk = 0; top.eval(); top.clk = 1; top.eval(); };
  const uint64_t M40 = ((uint64_t)1 << 40) - 1;
  for (int t = 0; t < N; t++) {
    // instant E = t: patch lane l takes instant t - l (lane LH + l: t - l + 1),
    // weight lane l instant t - (l mod LH) + 1; the shifts instant t - LH - 1;
    // seeds, crst instant t - LH - 3; wfb instant t - LH - 4.
    // Ports: a 288 bits (lane l at [9l+8:9l]), b0 / b1 256 (lane l at [8l+7:8l]).
    uint32_t va[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int l = 0; l < LN; l++) {
      const int ia = l < LH ? t - l : t - (l - LH) + 1;
      const uint64_t v = (uint64_t)(uint16_t)(ia >= 0 ? ins[ia].a[l] : 0) & 0x1FF;
      const int bit = 9 * l;
      va[bit / 32] |= (uint32_t)(v << (bit % 32));
      if (bit % 32 > 32 - 9) va[bit / 32 + 1] |= (uint32_t)(v >> (32 - bit % 32));
    }
    for (int w = 0; w < 9; w++) top.a[w] = va[w];
    for (int w = 0; w < 8; w++) {
      uint32_t v0 = 0, v1 = 0;
      for (int h = 0; h < 4; h++) {
        const int l = 4 * w + h, ib = t - (l % LH) + 1;
        v0 |= (uint32_t)(uint8_t)(ib >= 0 ? ins[ib].b0[l] : 0) << (8 * h);
        v1 |= (uint32_t)(uint8_t)(ib >= 0 ? ins[ib].b1[l] : 0) << (8 * h);
      }
      top.b0[w] = v0;
      top.b1[w] = v1;
    }
    const int is = t - LH - 1, ic = t - LH - 3, iw = t - LH - 4;
    top.sha  = is >= 0 ? (1u << ins[is].sh[0][0]) : 1u;
    top.shha = is >= 0 ? (1u << ins[is].sh[0][1]) : 1u;
    top.shb  = is >= 0 ? (1u << ins[is].sh[1][0]) : 1u;
    top.shhb = is >= 0 ? (1u << ins[is].sh[1][1]) : 1u;
    top.c0   = ic >= 0 ? (uint64_t)ins[ic].c0 & M40 : 0;
    top.c1   = ic >= 0 ? (uint64_t)ins[ic].c1 & M40 : 0;
    top.crst = ic >= 0 ? ins[ic].crst : 1;
    top.wfb  = iw >= 0 ? ins[iw].wfb : 0;
    clk();
    // the model: instant E's sums are valid in cycle E + LH + 6, i.e. after
    // the edge of iteration E + LH + 5
    if (t >= LH + 5) {
      const In& s = ins[t - (LH + 5)];
      int64_t s0[2] = {0, 0}, s1[2] = {0, 0};          // per chain (A: lanes 0-15, B: 16-31)
      for (int l = 0; l < LN; l++) {
        s0[l / LH] += (int64_t)s.a[l] * s.b0[l];
        s1[l / LH] += (int64_t)s.a[l] * s.b1[l];
      }
      q0 = (s.wfb ? q0 : 0) + (s.crst ? 0 : s.c0) + (s0[0] << s.sh[0][0]) + (s0[1] << s.sh[1][0]);
      q1 = (s.wfb ? q1 : 0) + (s.crst ? 0 : s.c1) + (s1[0] << s.sh[0][1]) + (s1[1] << s.sh[1][1]);
    }
    if (t > 100) {
      checked++;
      const uint64_t m0 = (uint64_t)q0 & M40, m1 = (uint64_t)q1 & M40;
      if (top.p0_beh != top.p0_prim || top.p1_beh != top.p1_prim) {
        if (bad < 10) std::printf("t=%d beh %010llx %010llx prim %010llx %010llx\n", t,
                                  (unsigned long long)top.p0_beh, (unsigned long long)top.p1_beh,
                                  (unsigned long long)top.p0_prim, (unsigned long long)top.p1_prim);
        bad++;
      }
      if (top.p0_beh != m0 || top.p1_beh != m1) {
        if (bad < 10) std::printf("t=%d beh %010llx %010llx model %010llx %010llx\n", t,
                                  (unsigned long long)top.p0_beh, (unsigned long long)top.p1_beh,
                                  (unsigned long long)m0, (unsigned long long)m1);
        bad++;
      }
    }
  }
  std::printf("%ld cycles compared, %ld mismatches (behavioural vs DSP48E2 and vs the timing model)\n", checked, bad);
  return bad ? 1 : 0;
}
