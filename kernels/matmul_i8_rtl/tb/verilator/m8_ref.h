// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// m8_ref.h — the C++ oracle of MatmulKernel8 (doc/plans/INT8_PLAN.md §10.1):
// int8_spec.matmul / matmul_w8a16 / requant (inference-scheduler/src/int8_spec.py)
// on a job's DDR image, through the kernel's layouts.  The testbench checks the
// RTL against it, and it against the fixtures that scripts/gen_fixtures.py
// writes from the Python specification.
//
//   x'  = x · 2^(7 − δ)  (blocked int8)  |  x · 2^7  (static int8)  |  w16(x)  (int16: int8_spec.w16_operand)
//   acc = bias + Σ_k x'[k] · w[k][n]      (40 bits, wrapping)
//   C   = sat(rne(acc / 2^s))             (int8 or int16)
// ---------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <vector>

struct M8Job {
  uint32_t n = 1, k = 1, m = 1, batch = 1;
  uint32_t as = 0, bs = 0, cs = 0, ds = 0, ps = 0;   // strides: A / C elements, B / δ bytes, P records
  uint32_t packed = 0, kw = 0, fmt = 0;               // fmt b1:0 A (0 int8, 1 int8 blocked, 2 int16), b2 C int16
  uint64_t a = 0, b = 0, c = 0, d = 0, p = 0;         // byte addresses
};

inline int m8_afmt(const M8Job& t) { return (t.fmt & 3) == 3 ? 2 : (int)(t.fmt & 3); }
inline bool m8_c16(const M8Job& t) { return (t.fmt >> 2) & 1; }
inline uint32_t m8_ab(const M8Job& t) { return m8_afmt(t) == 2 ? 2 : 1; }   // bytes of an A element
inline uint32_t m8_cb(const M8Job& t) { return m8_c16(t) ? 2 : 1; }

// B element (kk, p) as a byte index into the B image of one batch slice.
inline uint64_t m8_b_index(const M8Job& t, uint32_t kk, uint32_t p) {
  if (t.kw >= 1) {
    const uint32_t kw = (t.kw == 2 || t.kw == 4 || t.kw == 8) ? t.kw : 1;
    if (kw == 1) return (uint64_t)kk * t.m + p;
    const uint64_t c = (kk / (16 * kw)) * 16 + kk % 16;
    const uint64_t j = (kk / 16) % kw;
    return (c * t.m + p) * kw + j;
  }
  if (t.packed) return ((uint64_t)(p / 64) * t.k + kk) * 64 + p % 64;   // tiles of 64 columns
  return (uint64_t)kk * t.m + p;
}

inline uint64_t m8_packed_m(uint32_t m) { return (m + 63) / 64 * 64; }

// Bytes one batch slice of B spans in its layout.
inline uint64_t m8_b_slice_bytes(const M8Job& t) {
  if (t.kw == 0 && t.packed) return (uint64_t)t.k * m8_packed_m(t.m);
  return (uint64_t)t.k * t.m;
}

inline int64_t m8_wrap40(int64_t v) {
  const int64_t M = (int64_t)1 << 40;
  v &= M - 1;
  return (v >= (M >> 1)) ? v - M : v;
}

// round half to even of v / 2^s, s >= 0 (int8_spec.rne_shr)
// The W8A16 int16 operand (int8_spec.w16_operand, INT8_PLAN §11.5): saturated to
// [-32639, 32639], a low byte 0x80 read one higher.
inline int64_t m8_w16(int64_t v) {
  v = v > 32639 ? 32639 : v < -32639 ? -32639 : v;
  return (v & 0xFF) == 0x80 ? v + 1 : v;
}

inline int64_t m8_rne_shr(int64_t v, int s) {
  if (s == 0) return v;
  const int64_t fl = v >> s;                       // arithmetic: floor
  const int64_t rem = v - (fl << s), half = (int64_t)1 << (s - 1);
  return (rem > half || (rem == half && (fl & 1))) ? fl + 1 : fl;
}

// C of the job as int32 values, [batch][n][m] (the DDR image through `rd8`).
template <class Mem>
void m8_reference(Mem& mem, const M8Job& t, std::vector<int32_t>& out) {
  const int af = m8_afmt(t);
  const bool c16 = m8_c16(t);
  const uint32_t ab = m8_ab(t);
  const uint32_t k = t.k > 4096 ? 4096 : t.k;
  out.assign((size_t)t.batch * t.n * t.m, 0);
  std::vector<int64_t> xs(k);
  std::vector<int64_t> wcol(k);
  for (uint32_t bi = 0; bi < t.batch; bi++) {
    const uint64_t a0 = t.a + (uint64_t)ab * bi * t.as, b0 = t.b + (uint64_t)bi * t.bs;
    const uint64_t d0 = t.d + (uint64_t)bi * t.ds, p0 = t.p + 8ull * bi * t.ps;
    for (uint32_t p = 0; p < t.m; p++) {
      for (uint32_t kk = 0; kk < k; kk++) wcol[kk] = (int8_t)mem.rd8(b0 + m8_b_index(t, kk, p));
      const uint64_t pr = p0 + 8ull * p;
      const int32_t bias = (int32_t)(mem.rd8(pr) | (mem.rd8(pr + 1) << 8) | (mem.rd8(pr + 2) << 16) |
                                     ((uint32_t)mem.rd8(pr + 3) << 24));
      int s = mem.rd8(pr + 4) & 63;
      if (s > 40) s = 40;
      for (uint32_t r = 0; r < t.n; r++) {
        const uint64_t arow = a0 + (uint64_t)ab * r * t.k;
        for (uint32_t kk = 0; kk < k; kk++) {
          if (af == 2) {
            xs[kk] = (int16_t)(mem.rd8(arow + 2 * kk) | (mem.rd8(arow + 2 * kk + 1) << 8));
            xs[kk] = m8_w16(xs[kk]);                       // int8_spec.w16_operand (INT8_PLAN §11.5)
          } else {
            const int dl = (af == 1) ? (mem.rd8(d0 + (uint64_t)r * (t.k / 32) + kk / 32) & 7) : 0;
            xs[kk] = (int64_t)(int8_t)mem.rd8(arow + kk) * ((int64_t)1 << (7 - dl));
          }
        }
        int64_t acc = bias;
        for (uint32_t kk = 0; kk < k; kk++) acc += xs[kk] * wcol[kk];
        int64_t q = m8_rne_shr(m8_wrap40(acc), s);
        const int64_t lo = c16 ? -32768 : -128, hi = c16 ? 32767 : 127;
        q = q < lo ? lo : q > hi ? hi : q;
        out[((size_t)bi * t.n + r) * t.m + p] = (int32_t)q;
      }
    }
  }
}
