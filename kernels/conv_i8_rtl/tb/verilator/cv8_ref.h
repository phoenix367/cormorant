// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// cv8_ref.h — the C++ oracle of ConvKernel8 (doc/plans/INT8_PLAN.md §10.3):
// int8_spec's convolution (inference-scheduler/src/int8_spec.py: matmul over
// the im2col, requant) on a job's DDR image, through the kernel's layouts.
// The testbench checks the RTL against it, and it against the fixtures of
// scripts/gen_fixtures.py.
//
//   x'  = x · 2^(7 − δ)  (blocked int8)  |  x · 2^7  (static int8)  |  x  (int16)
//         xpad for a tap outside the input
//   w   = the int8 weight, or (fmt b5, INT8_PLAN §11.5) the int16 weight as
//         int8_spec.w16_operand reads it: saturated to [−32 639, 32 639], a low byte
//         0x80 read one higher, or (fmt b6, INT8_PLAN §11.11) a blocked int8 weight
//         as int8_spec.matmul_wblk reads it: max(w, −127) · 2^(7 − δ), δ its block's
//         (two words of the channel's row a block, a byte each at wd + m · wnb + word / 2),
//         or (fmt b5 + b6, INT8_PLAN §11.11 step 3) an int16 weight rounded on load: per
//         block (the same two words, in the int16 layout) d = the largest in [0, 7] whose
//         rne(w / 2^(8 − d)) all lie in [−127, 127] (none: 0), w' = that, saturated to
//         [−127, 127], · 2^(7 − d) — int8_spec.w16blk_round
//   acc = bias + Σ_taps x' · w            (40 bits, wrapping)
//   y   = sat(rne(acc / 2^s))             (per output channel; int8 or int16)
//   blocked y (fmt b3): per 32 pixels of a channel the largest d in [0, 7] at which
//   every rne(acc / 2^(s - d)) fits int8 (none: 0, saturated) — int8_spec.requant_blocked;
//   its byte at dy + e / 32 (e: the block's first element in y)
//   blocked y (fmt b4): the same per 32 channels of a pixel (each at its own s); its byte
//   at dy + (ni * ceil(oc / 32) + c / 32) * oh * ow + pixel
//
// Layouts: x NCHW (int8 or int16); the δ plane [N][ceil(C/32)][H][W] bytes;
// weights int8 [out_ch][ic_tiles][kh][kw][16] (depthwise [out_ch][roundup(kh·kw, 16)]),
// or int16 in the standard layout (2-byte little-endian elements: two words a position);
// blocked weights' δ plane [out_ch][ceil(ic_tiles · kh · kw / 2)] bytes (low 3 bits);
// parameters 8 bytes per output channel {int32 bias, uint8 shift}; y NCHW with
// the y channel pattern, int8 or int16.
// ---------------------------------------------------------------------------
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

struct Cv8Job {
  uint32_t n = 1, ic = 1, h = 1, w = 1, oc = 1, oh = 1, ow = 1, kh = 1, kw = 1;
  uint32_t sh = 1, sw = 1, dh = 1, dw = 1, pt = 0, pl = 0, dwm = 0;
  uint32_t ycs = 0, ycn = 0, ygs = 0;      // the y channel pattern; 0 0 0 = dense NCHW
  uint32_t fmt = 0;                         // b1:0 x (0 int8, 1 int8 blocked, 2 int16), b2 y int16,
                                            // b3 / b4 y blocked along pixels / channels,
                                            // b5 conv weights int16, b6 conv weights int8 blocked
  int32_t  xpad = 0;                        // 16-bit, the widened padding value
  uint64_t x = 0, wt = 0, b = 0, y = 0, d = 0, dy = 0;   // byte addresses
  uint64_t wdp = 0;                         // the blocked weights' δ plane (register wd)
};

inline int cv8_xfmt(const Cv8Job& t) { return (t.fmt & 3) == 3 ? 2 : (int)(t.fmt & 3); }
inline uint32_t cv8_xb(const Cv8Job& t) { return cv8_xfmt(t) == 2 ? 2 : 1; }
inline uint32_t cv8_yb(const Cv8Job& t) { return (t.fmt & 4) ? 2 : 1; }
inline bool cv8_yblk(const Cv8Job& t) { return (t.fmt & 8) && !(t.fmt & 4); }
inline uint64_t cv8_nyb(const Cv8Job& t) { return ((uint64_t)t.oh * t.ow + 31) / 32; }   // blocks per plane
inline bool cv8_ycblk(const Cv8Job& t) { return (t.fmt & 16) && !(t.fmt & 8) && !(t.fmt & 4); }
inline bool cv8_w16(const Cv8Job& t) { return (t.fmt & 32) != 0; }
// int16 weights inside their contract: an int8 x, standard, kh * kw <= 32
inline bool cv8_w16_ok(const Cv8Job& t) {
  return !cv8_w16(t) || (cv8_xfmt(t) != 2 && !t.dwm && t.kh * t.kw <= 32);
}
inline bool cv8_wblk(const Cv8Job& t) { return (t.fmt & 64) != 0; }
// fmt b5 + b6: int16 weights in memory, rounded into int8 blocks on load (no δ plane)
inline bool cv8_wbr(const Cv8Job& t) { return (t.fmt & 96) == 96; }
// blocked int8 weights inside their contract (int8 ones or int16 rounded on load): an int8 x,
// standard, kh * kw <= 16
inline bool cv8_wblk_ok(const Cv8Job& t) {
  return !cv8_wblk(t) || (cv8_xfmt(t) != 2 && !t.dwm && t.kh * t.kw <= 16);
}
// the largest |w| of a block that rounds into [-127, 127] at shift d (int8_spec.W16BLK_THRESH)
inline int64_t cv8_wbr_thresh(int d) { return 255 * ((int64_t)1 << (7 - d)) - 1; }
inline uint32_t cv8_wb(const Cv8Job& t) { return cv8_w16(t) && !t.dwm ? 2 : 1; }   // weight bytes
inline uint32_t cv8_ic_tiles(uint32_t ic) { return (ic + 15) / 16; }
inline uint32_t cv8_nb(uint32_t ic) { return (ic + 31) / 32; }
inline uint64_t cv8_per_m(const Cv8Job& t) {
  return (uint64_t)t.kh * t.kw * cv8_ic_tiles(t.ic) * 16 * cv8_wb(t);
}
inline uint64_t cv8_dw_stride(const Cv8Job& t) { return ((uint64_t)t.kh * t.kw + 15) / 16 * 16; }
inline uint64_t cv8_w_bytes(const Cv8Job& t) { return t.dwm ? t.oc * cv8_dw_stride(t) : t.oc * cv8_per_m(t); }
// blocked weights: a channel's δ bytes (its row's words in pairs), the block of weight (c, khi, kwi)
inline uint64_t cv8_wnb(const Cv8Job& t) { return ((uint64_t)cv8_ic_tiles(t.ic) * t.kh * t.kw + 1) / 2; }
inline uint64_t cv8_wblock(const Cv8Job& t, uint32_t c, uint32_t khi, uint32_t kwi) {
  return ((uint64_t)(c / 16) * t.kh * t.kw + khi * t.kw + kwi) / 2;
}
// byte index of weight (m, c, khi, kwi) (c: the input channel; depthwise: c = m, unused);
// an int16 weight's low byte
inline uint64_t cv8_w_index(const Cv8Job& t, uint32_t m, uint32_t c, uint32_t khi, uint32_t kwi) {
  if (t.dwm) return (uint64_t)m * cv8_dw_stride(t) + khi * t.kw + kwi;
  return (uint64_t)m * cv8_per_m(t) +
         ((uint64_t)(c / 16) * t.kh * t.kw * 16 + (khi * t.kw + kwi) * 16 + c % 16) * cv8_wb(t);
}
// int8_spec.w16_operand: the int16 conv weight as the kernel reads it (its planes
// hi = (w + 128) >> 8 and lo = w - 256 hi both in [-127, 127])
inline int64_t cv8_w16_operand(int16_t w) {
  int64_t v = std::min<int64_t>(32639, std::max<int64_t>(-32639, w));
  return ((v & 0xFF) == 0x80) ? v + 1 : v;
}
inline bool cv8_y_pattern(const Cv8Job& t) { return t.ycs || t.ycn || t.ygs; }
// element offset of image ni's channel c: (c mod y_cn) * y_cs + (c div y_cn) * y_gs
inline uint64_t cv8_y_base(const Cv8Job& t, uint32_t ni, uint32_t c) {
  const uint64_t hw = (uint64_t)t.oh * t.ow, cs = t.ycs ? t.ycs : hw;
  const uint64_t cb = t.ycn ? (uint64_t)(c % t.ycn) * cs + (uint64_t)(c / t.ycn) * t.ygs : c * cs;
  return (uint64_t)ni * t.oc * hw + cb;
}

inline int64_t cv8_wrap40(int64_t v) {
  const int64_t M = (int64_t)1 << 40;
  v &= M - 1;
  return (v >= (M >> 1)) ? v - M : v;
}

inline int64_t cv8_rne_shr(int64_t v, int s) {
  if (s == 0) return v;
  const int64_t fl = v >> s;
  const int64_t rem = v - (fl << s), half = (int64_t)1 << (s - 1);
  return (rem > half || (rem == half && (fl & 1))) ? fl + 1 : fl;
}

// y[ni][m][oh][ow] as int32 values (the DDR image through `rd8`); a blocked y also
// its blocks' d: dout[ni][m][block] (along pixels), dout[ni][block][pixel] (along channels).
template <class Mem>
void cv8_reference(Mem& mem, const Cv8Job& t, std::vector<int32_t>& out,
                   std::vector<uint8_t>* dout = nullptr) {
  const int xf = cv8_xfmt(t);
  const bool y16 = (t.fmt & 4) != 0, wbr = cv8_wbr(t) && !t.dwm, w16 = cv8_w16(t) && !t.dwm && !wbr,
             wblk = cv8_wblk(t) && !wbr;
  const uint64_t hw = (uint64_t)t.h * t.w, ohw = (uint64_t)t.oh * t.ow;
  out.assign((size_t)t.n * t.oc * ohw, 0);
  const bool yblk = cv8_yblk(t), ycblk = cv8_ycblk(t);
  const uint32_t nbc = cv8_nb(t.oc);
  if (dout) dout->assign(ycblk ? (size_t)t.n * nbc * ohw : (size_t)t.n * t.oc * cv8_nyb(t), 0);
  std::vector<int64_t> accs((size_t)t.oc * ohw);   // one image's accumulators, [m][pixel]
  std::vector<int> sh(t.oc);
  // int16 weights rounded on load: each (channel, block)'s d from the largest |w| of its two
  // words in memory (all 16 lanes of each, as the loader reads them)
  const uint64_t nwords = (uint64_t)cv8_ic_tiles(t.ic) * t.kh * t.kw, nbw = (nwords + 1) / 2;
  std::vector<uint8_t> wbr_d(wbr ? (size_t)t.oc * nbw : 0);
  for (uint32_t m = 0; wbr && m < t.oc; m++)
    for (uint64_t b = 0; b < nbw; b++) {
      int64_t mx = 0;
      for (uint64_t wi = 2 * b; wi < std::min(nwords, 2 * b + 2); wi++)
        for (int l = 0; l < 16; l++) {
          const uint64_t a = t.wt + m * cv8_per_m(t) + (wi * 16 + l) * 2;
          const int64_t v = (int16_t)(mem.rd8(a) | (mem.rd8(a + 1) << 8));
          mx = std::max<int64_t>(mx, v < 0 ? -v : v);
        }
      int d = 0;
      for (int dd = 1; dd <= 7; dd++)
        if (mx <= cv8_wbr_thresh(dd)) d = dd;
      wbr_d[(size_t)m * nbw + b] = (uint8_t)d;
    }
  // the widened input, [ni][c][ih][iw]
  std::vector<int32_t> xs((size_t)t.n * t.ic * hw);
  for (uint32_t ni = 0; ni < t.n; ni++)
    for (uint32_t c = 0; c < t.ic; c++)
      for (uint64_t p = 0; p < hw; p++) {
        const uint64_t e = ((uint64_t)ni * t.ic + c) * hw + p;
        int32_t v;
        if (xf == 2) {
          v = (int16_t)(mem.rd8(t.x + 2 * e) | (mem.rd8(t.x + 2 * e + 1) << 8));
        } else {
          const int dl = (xf == 1)
              ? (mem.rd8(t.d + ((uint64_t)ni * cv8_nb(t.ic) + c / 32) * hw + p) & 7) : 0;
          v = (int32_t)(int8_t)mem.rd8(t.x + e) * (1 << (7 - dl));
        }
        xs[e] = v;
      }
  const int64_t xpad = (int16_t)(t.xpad & 0xFFFF);
  const int64_t lo = y16 ? -32768 : -128, hi = y16 ? 32767 : 127;
  auto fits_at = [&](uint32_t m, uint64_t q, int dd) {
    const int64_t v = cv8_rne_shr(accs[(size_t)m * ohw + q], sh[m] - dd);
    return v >= -128 && v <= 127;
  };
  auto put = [&](uint32_t ni, uint32_t m, uint64_t q, int d) {
    int64_t v = cv8_rne_shr(accs[(size_t)m * ohw + q], sh[m] - d);
    v = v < lo ? lo : v > hi ? hi : v;
    out[((size_t)ni * t.oc + m) * ohw + q] = (int32_t)v;
  };
  for (uint32_t ni = 0; ni < t.n; ni++) {
    for (uint32_t m = 0; m < t.oc; m++) {
      const uint64_t pr = t.b + 8ull * m;
      const int32_t bias = (int32_t)(mem.rd8(pr) | (mem.rd8(pr + 1) << 8) | (mem.rd8(pr + 2) << 16) |
                                     ((uint32_t)mem.rd8(pr + 3) << 24));
      int s = mem.rd8(pr + 4) & 63;
      if (s > 40) s = 40;
      sh[m] = s;
      const uint32_t c0 = t.dwm ? m : 0, c1 = t.dwm ? m + 1 : t.ic;
      for (uint32_t oy = 0; oy < t.oh; oy++)
        for (uint32_t ox = 0; ox < t.ow; ox++) {
          int64_t acc = bias;
          for (uint32_t c = c0; c < c1; c++)
            for (uint32_t khi = 0; khi < t.kh; khi++)
              for (uint32_t kwi = 0; kwi < t.kw; kwi++) {
                const int64_t ih = (int64_t)oy * t.sh - t.pt + (int64_t)khi * t.dh;
                const int64_t iw = (int64_t)ox * t.sw - t.pl + (int64_t)kwi * t.dw;
                const int64_t xv = (ih < 0 || ih >= t.h || iw < 0 || iw >= t.w)
                    ? xpad : xs[((uint64_t)ni * t.ic + c) * hw + (uint64_t)ih * t.w + iw];
                const uint64_t wa = t.wt + cv8_w_index(t, m, c, khi, kwi);
                int64_t wv = w16 ? cv8_w16_operand((int16_t)(mem.rd8(wa) | (mem.rd8(wa + 1) << 8)))
                                 : (int64_t)(int8_t)mem.rd8(wa);
                if (wblk)                          // max(w, -127) * 2^(7 - δ)
                  wv = std::max<int64_t>(wv, -127) *
                       (1 << (7 - (mem.rd8(t.wdp + m * cv8_wnb(t) + cv8_wblock(t, c, khi, kwi)) & 7)));
                if (wbr) {                         // rne(w / 2^(8 - d)) in [-127, 127], * 2^(7 - d)
                  const int d = wbr_d[(size_t)m * nbw + cv8_wblock(t, c, khi, kwi)];
                  int64_t q = cv8_rne_shr((int16_t)(mem.rd8(wa) | (mem.rd8(wa + 1) << 8)), 8 - d);
                  q = std::min<int64_t>(127, std::max<int64_t>(-127, q));
                  wv = q * (1 << (7 - d));
                }
                acc += xv * wv;
              }
          accs[(size_t)m * ohw + (uint64_t)oy * t.ow + ox] = cv8_wrap40(acc);
        }
    }
    if (ycblk) {                                   // blocks of 32 channels of a pixel
      for (uint32_t b = 0; b < nbc; b++) {
        const uint32_t m0 = 32 * b, m1 = std::min<uint32_t>(t.oc, m0 + 32);
        for (uint64_t q = 0; q < ohw; q++) {
          int d = 0;
          for (int dd = 1; dd <= 7; dd++) {
            bool fits = true;
            for (uint32_t m = m0; m < m1 && fits; m++) fits = fits_at(m, q, dd);
            if (fits) d = dd;
          }
          for (uint32_t m = m0; m < m1; m++) put(ni, m, q, d);
          if (dout) (*dout)[((size_t)ni * nbc + b) * ohw + q] = (uint8_t)d;
        }
      }
      continue;
    }
    for (uint32_t m = 0; m < t.oc; m++)
      for (uint64_t b0 = 0; b0 < ohw; b0 += (yblk ? 32 : ohw)) {
        const uint64_t b1 = std::min<uint64_t>(ohw, b0 + (yblk ? 32 : ohw));
        int d = 0;
        if (yblk)
          for (int dd = 1; dd <= 7; dd++) {
            bool fits = true;
            for (uint64_t q = b0; q < b1 && fits; q++) fits = fits_at(m, q, dd);
            if (fits) d = dd;
          }
        for (uint64_t q = b0; q < b1; q++) put(ni, m, q, d);
        if (yblk && dout) (*dout)[((size_t)ni * t.oc + m) * cv8_nyb(t) + b0 / 32] = (uint8_t)d;
      }
  }
}
