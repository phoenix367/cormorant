// Copyright 2026 Ivan Gubochkin
// SPDX-License-Identifier: Apache-2.0

// ---------------------------------------------------------------------------
// vo8_ref.h — the C++ oracle of VectorOPKernel8's int8 mode
// (doc/plans/INT8_PLAN.md §10.4): int8_spec.vop8 per element
// (inference-scheduler/src/int8_spec.py), through the kernel's DDR walk.  The
// testbench checks the RTL against it, and it against the fixtures of
// scripts/gen_fixtures.py.
//
//   A = q, or u = q + 128 (fmt b1 / b2: an offset operand)
//   v = (A << sa) + (B << sb)  ADD | (A << sa) - (B << sb)  SUB | A * B  MUL | A << sa  else
//   v = min(max(v, lo'), hi')   the bounds saturated to v's 25 bits [-2^24, 2^24 - 1]
//   r = rne(v / 2^so)           so in [0, 31] (shift b20:16)
//   stored: sat(r) to int8, or to [0, 255] as u - 128 (fmt b3)
//
// The walk: 16 elements a word; outer runs of ceil(size / 16) words, run o of
// an operand at word o * (inc / 16) (a stride-0 operand: the same run), of the
// output at o * (c_inc / 16), c_inc = a_inc + b_inc; every output word written
// whole, in run order, the bytes of a run's last word past `size` zero.
//
// The table activation mode (fmt b0 + b4: 0x11; int8_spec.act8_search, INT8_PLAN
// §11.8): a holds int16 elements, 8 a word, run o at word o * (a_inc / 8); per
// element, with T[2][256] the int32 image at `tab` (T[0] then T[1]):
//   b = x < split;  x' = b ? -x : x;
//   pos = 0; for s = 7 .. 0: pos += 2^s where T[b][pos + 2^s - 1] <= x'
//   stored: pos - 128
// (the binary search itself: equal to the count of T[b][0..254] <= x' for
// sorted tables, and defined for any).  The output is int8 as above:
// ceil(size / 16) words a run at o * (c_inc / 16); op, act, shift, the clamp
// and the offset bits are ignored.
// ---------------------------------------------------------------------------
#pragma once

#include <cstdint>
#include <map>

struct Vo8Job {
  uint32_t size = 0, op = 0, outer = 0, a_inc = 0, b_inc = 0;
  uint32_t fmt = 1, shift = 0;
  int32_t  clip_lo = INT32_MIN, clip_hi = INT32_MAX;
  uint64_t a = 0, b = 0, c = 0;             // byte addresses
  uint64_t tab = 0;                         // the table mode: the image, and the split
  int32_t  split = 0;
};

inline bool vo8_binary(uint32_t op) { return op <= 2; }
inline bool vo8_table(uint32_t fmt) { return (fmt & 0x11) == 0x11; }

// The table mode's search on one int16 element (T: the image as int32).
inline uint8_t vo8_act_elem(const int32_t (&T)[2][256], int32_t split, int16_t x) {
  const int b = (int32_t)x < split;
  const int32_t xp = b ? -(int32_t)x : (int32_t)x;
  int pos = 0;
  for (int s = 7; s >= 0; s--)
    if (T[b][pos + (1 << s) - 1] <= xp) pos += 1 << s;
  return (uint8_t)(pos - 128);
}

inline int64_t vo8_rne_shr(int64_t v, int s) {
  if (s == 0) return v;
  const int64_t fl = v >> s;
  const int64_t rem = v - (fl << s), half = (int64_t)1 << (s - 1);
  return (rem > half || (rem == half && (fl & 1))) ? fl + 1 : fl;
}

// One element: the stored bytes qa, qb -> the stored output byte.
inline uint8_t vo8_elem(const Vo8Job& t, uint8_t qa, uint8_t qb) {
  const bool oa = t.fmt & 2, ob = t.fmt & 4, oc = t.fmt & 8;
  // u = q + 128 (q the stored int8) = the byte ^ 0x80
  const int64_t A = oa ? (int64_t)(uint8_t)(qa ^ 0x80) : (int64_t)(int8_t)qa;
  const int64_t B = ob ? (int64_t)(uint8_t)(qb ^ 0x80) : (int64_t)(int8_t)qb;
  const int sa = t.shift & 15, sb = (t.shift >> 8) & 15;
  const int so = (t.shift >> 16) & 31;
  int64_t v;
  switch (t.op) {
    case 0:  v = (A << sa) + (B << sb); break;
    case 1:  v = (A << sa) - (B << sb); break;
    case 2:  v = A * B; break;
    default: v = A << sa;
  }
  auto sat25 = [](int64_t x) { return std::min<int64_t>(std::max<int64_t>(x, -(1 << 24)), (1 << 24) - 1); };
  v = std::max<int64_t>(v, sat25(t.clip_lo));
  v = std::min<int64_t>(v, sat25(t.clip_hi));
  const int64_t r = vo8_rne_shr(v, so);
  if (oc) return (uint8_t)((r < 0 ? 0 : r > 255 ? 255 : r) - 128);
  return (uint8_t)(int8_t)(r < -128 ? -128 : r > 127 ? 127 : r);
}

// The output bytes the job writes (byte address -> value), from the DDR image
// through `rd8`.
template <class Mem>
std::map<uint64_t, uint8_t> vo8_reference(Mem& mem, const Vo8Job& t) {
  std::map<uint64_t, uint8_t> out;
  if (t.size == 0 || t.outer == 0) return out;
  const uint64_t nw = ((uint64_t)t.size + 15) / 16;
  const uint32_t c_inc = t.a_inc + t.b_inc;
  if (vo8_table(t.fmt)) {
    int32_t T[2][256];
    for (int i = 0; i < 512; i++) {
      uint32_t v = 0;
      for (int k = 0; k < 4; k++) v |= (uint32_t)mem.rd8(t.tab + 4 * i + k) << (8 * k);
      T[i / 256][i % 256] = (int32_t)v;
    }
    for (uint64_t o = 0; o < t.outer; o++) {
      const uint64_t ba = t.a + 16 * (o * (t.a_inc / 8)), bc = t.c + 16 * (o * (c_inc / 16));
      for (uint64_t i = 0; i < 16 * nw; i++)
        out[bc + i] = (i < t.size) ? vo8_act_elem(T, t.split, (int16_t)mem.rd16(ba + 2 * i)) : 0;
    }
    return out;
  }
  for (uint64_t o = 0; o < t.outer; o++) {
    const uint64_t ba = t.a + 16 * (o * (t.a_inc / 16)), bb = t.b + 16 * (o * (t.b_inc / 16));
    const uint64_t bc = t.c + 16 * (o * (c_inc / 16));
    for (uint64_t i = 0; i < 16 * nw; i++)
      out[bc + i] = (i < t.size)
          ? vo8_elem(t, mem.rd8(ba + i), vo8_binary(t.op) ? mem.rd8(bb + i) : 0) : 0;
  }
  return out;
}
