// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// pl8_ref.h — the oracle of PoolingKernel8's int8 mode: the C++ port of
// inference-scheduler/src/int8_spec.py's pool8 (doc/plans/INT8_PLAN.md §10.8).
//
//   v    = the stored byte's value: q, or u = q + 128 for an offset x
//   MAX  r = the largest in-bounds tap (none: the output's low end)
//   AVG  r = rne(S * 2^sh / d) exactly (pool8_div): S the in-bounds taps' sum,
//        d = ph * pw with count_include_pad, else the in-bounds taps (0: r = 0)
//   y    = r saturated to [-128, 127], or to [0, 255] and stored as u - 128
// A tap (oh * sh - pt + a * dh, ow * sw - pl + b * dw) outside the input is
// padding.  The kernel's own division (int8_spec.pool8_div_hw: a reciprocal
// estimate and one correction) equals this for every S, d and sh in range.
// ---------------------------------------------------------------------------
#pragma once
#include <algorithm>
#include <cstdint>

namespace pl8 {

struct Job {
  uint32_t n = 1, c = 1, h = 1, w = 1, oh = 1, ow = 1, ph = 1, pw = 1, sh = 1, sw = 1;
  uint32_t pt = 0, pl = 0, dh = 1, dw = 1, type = 0, cip = 0;
  bool xoff = false, yoff = false;
  int ash = 0;                               // AVG: the output's exponent minus the input's
};

// rne(S * 2^sh / d), exactly (d >= 1)
inline int64_t div_rne(int64_t S, int64_t d, int sh) {
  const int64_t num = sh >= 0 ? S * (int64_t(1) << sh) : S;
  const int64_t den = sh >= 0 ? d : d * (int64_t(1) << -sh);
  int64_t q = num / den, r = num % den;
  if (r < 0) { q -= 1; r += den; }           // floor
  const bool up = (2 * r > den) || (2 * r == den && (q & 1));
  return q + (up ? 1 : 0);
}

inline uint8_t store(int64_t r, bool yoff) {
  if (yoff) return (uint8_t)(std::min<int64_t>(std::max<int64_t>(r, 0), 255) - 128);
  return (uint8_t)(int8_t)std::min<int64_t>(std::max<int64_t>(r, -128), 127);
}

// x: n * c * h * w stored bytes; y: n * c * oh * ow
inline void pool8(const Job& j, const uint8_t* x, uint8_t* y) {
  for (uint32_t ni = 0; ni < j.n; ni++)
    for (uint32_t ci = 0; ci < j.c; ci++) {
      const uint8_t* xp = x + ((uint64_t)ni * j.c + ci) * j.h * j.w;
      uint8_t* yp = y + ((uint64_t)ni * j.c + ci) * j.oh * j.ow;
      for (uint32_t i = 0; i < j.oh; i++)
        for (uint32_t k = 0; k < j.ow; k++) {
          int64_t mx = INT64_MIN, sum = 0, cnt = 0;
          for (uint32_t a = 0; a < j.ph; a++)
            for (uint32_t b = 0; b < j.pw; b++) {
              const int64_t ih = (int64_t)i * j.sh - j.pt + (int64_t)a * j.dh;
              const int64_t iw = (int64_t)k * j.sw - j.pl + (int64_t)b * j.dw;
              if (ih < 0 || iw < 0 || ih >= j.h || iw >= j.w) continue;
              const uint8_t byte = xp[ih * j.w + iw];
              const int64_t v = j.xoff ? (int64_t)byte ^ 0x80 : (int64_t)(int8_t)byte;
              mx = std::max(mx, v);
              sum += v;
              cnt++;
            }
          int64_t r;
          if (j.type == 0) {
            r = cnt ? mx : INT64_MIN / 2;
          } else {
            const int64_t d = j.cip ? (int64_t)j.ph * j.pw : cnt;
            r = d ? div_rne(sum, d, j.ash) : 0;
          }
          yp[(uint64_t)i * j.ow + k] = store(r, j.yoff);
        }
    }
}

}  // namespace pl8
