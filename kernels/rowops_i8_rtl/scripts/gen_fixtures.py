#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Writes RowOpsKernel8's int8 fixtures from the Python specification
(inference-scheduler/src/rowops_spec.py; doc/plans/INT8_PLAN.md §10.10):
hw/test_data/rowops_i8_test_data/manifest.txt + test_NN_{a,b,p,c}.hex, in the
RTL RowOpsKernel's fixture format (kernels/rowops_rtl/scripts/gen_fixtures.py,
whose case and file code this reuses).  The testbench runs them beside that
kernel's own fixtures, against the RTL and against its C++ oracle.

    python3 scripts/gen_fixtures.py [--out DIR] [--check]

The C kind K_I8 (3): a stream op's or ROPE's result saturated again to
[-127, 127] (rowops_spec.sat8) and written 16 bytes a word; TRANSPOSE with
A = C = K_I8 moves bytes.  Every expected value here is the spec's int16 / int32
result through sat8; the stream cases assert that equals the spec's formula.
"""
import argparse
import importlib.util
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(REPO, "hw", "test_data", "rowops_i8_test_data")
_g = importlib.util.spec_from_file_location(
    "rowops_gen16", os.path.join(REPO, "kernels", "rowops_rtl", "scripts", "gen_fixtures.py"))
g16 = importlib.util.module_from_spec(_g)
_g.loader.exec_module(g16)
rs = g16.rs                                  # inference-scheduler/src/rowops_spec.py

OP, I16, I32 = g16.OP, g16.I16, g16.I32
I8 = rs.K_I8
assert I8 == 3


# the int16 generator's element packing, with the int8 kind (its Case.images calls these)
def kbytes(k):
    return 1 if k == I8 else 2 if k == I16 else 4


def pack(vals, kind):
    fmt = {I8: "<b", I16: "<h", I32: "<i"}.get(kind, "<I")
    return b"".join(struct.pack(fmt, int(v)) for v in vals)


g16.kbytes, g16.pack = kbytes, pack
Case, opword, round16, strides_for = g16.Case, g16.opword, g16.round16, g16.strides_for


def sat8_rows(rows):
    return {k: [int(v) for v in rs.sat8(np.asarray(vals, np.int64))] for k, vals in rows.items()}


def stream8(op, n, c1, c2, ak, bk, params, bq_sh, rng, b_en, relu=False, win=(0, 0xFFFFFFFF), vals_a=None):
    """COPY / ADDX rows to int8: the int16 generator's formula with int32 saturation, then
    sat8 (saturations nest; ReLU commutes)."""
    a, b, o32 = g16.stream_rows(op, n, c1, c2, ak, bk, I32, params, bq_sh, rng, b_en, relu=relu, win=win,
                                vals_a=vals_a)
    o = sat8_rows(o32)
    for key, vals in a.items():                              # the spec's formula, row by row
        i1 = key[1]
        x = np.asarray(vals, np.int64) * (0 if (i1 < win[0] or i1 >= win[1]) else 1)
        y = np.asarray(b[key], np.int64) if b_en else np.zeros(n, np.int64)
        prm = [params[0] if len(params) == 1 else params[c] for c in range(n)]
        s = (x << np.array([p[2] for p in prm])) + ((y << np.array([p[3] for p in prm])) if b_en else 0) \
            + (np.array([p[1] for p in prm], np.int64) << bq_sh)
        v = rs.rne_shr_vec(s, np.array([p[4] for p in prm], np.int64))
        if relu:
            v = np.maximum(v, 0)
        assert (rs.sat8(v) == np.asarray(o[key])).all()
    return a, b, o


class XposeCase8(Case):
    """TRANSPOSE on bytes: rows of L int8 at a + tile + r * b_s1, granule d (R bytes) at
    c + tile + d * b_s2; a contiguous run (b_s2 == R) written as whole words."""

    def images(self):
        a_s1, a_s2, b_s1, b_s2, c_s1, c_s2 = self.strides
        R, tiles = self.xpose
        L, c1, c2 = self.n, self.c1, self.c2
        a_img = bytearray((c2 - 1) * a_s2 + (c1 - 1) * a_s1 + (R - 1) * b_s1 + round16(L))
        c_img = bytearray([g16.POISON] * round16((c2 - 1) * c_s2 + (c1 - 1) * c_s1 + (L - 1) * b_s2 + R))
        for (i2, i1), rows in tiles.items():
            for r, vals in enumerate(rows):
                off = i2 * a_s2 + i1 * a_s1 + r * b_s1
                a_img[off: off + L] = pack(vals, I8)
            for d in range(L):
                off = i2 * c_s2 + i1 * c_s1 + d * b_s2
                c_img[off: off + R] = pack([rows[r][d] for r in range(R)], I8)
            if b_s2 == R:                                         # one run: zero tail bytes
                off = i2 * c_s2 + i1 * c_s1 + R * L
                c_img[off: off + round16(R * L) - R * L] = bytes(round16(R * L) - R * L)
        return bytes(a_img), b"", b"", bytes(c_img)


def build_cases():
    rng = np.random.default_rng(2026_11_25)
    cases = []
    add = cases.append

    # ---- COPY / ADDX to int8
    # 1. the V cache (INT8_PLAN §10.9): v (int16) -> int8 per KV head, 3 heads of HD 64, ties
    #    (x = 2^(sh-1) (2k + 1)) and saturation in the first row
    HD, KV, T = 64, 3, 5
    n = HD * KV
    sh = np.repeat(np.array([8, 9, 7]), HD)
    prm = [(0, 0, 0, 0, int(sh[c])) for c in range(n)]
    x = rng.integers(-32768, 32768, (T, n))
    x[0, :8] = [128, 384, -128, -384, 32767, -32768, 32640, -32640]   # ties at sh 8, saturation
    vals_a = {(0, t): [int(v) for v in x[t]] for t in range(T)}
    a, b, o = stream8(OP["COPY"], n, T, 1, I16, I16, prm, 0, rng, False, vals_a=vals_a)
    add(Case("copy_vcache_i8_hd64_kv3", opword(OP["COPY"], ck=I8), n, T, 1, strides_for(n, T, I16, I16, I8),
             a, b, prm, o, (I16, I16, I8)))
    # 2. a tail (13), three rows, shift + bias, RELU, broadcast parameters
    n, c1 = 13, 3
    prm = [(0, -300, 3, 0, 13)]
    a, b, o = stream8(OP["COPY"], n, c1, 1, I16, I16, prm, 4, rng, False, relu=True)
    add(Case("copy_tail13_relu_i8", opword(OP["COPY"], ck=I8, bcast=True, relu=True), n, c1, 1,
             strides_for(n, c1, I16, I16, I8), a, b, prm, o, (I16, I16, I8), bq_sh=4))
    # 3. int32 -> int8, per-column shifts and biases, two blocks, rows of 21 (a tail word)
    n, c1, c2 = 21, 2, 2
    prm = [(0, int(rng.integers(-1000, 1000)), int(rng.integers(0, 4)), 0, int(rng.integers(20, 28)))
           for _ in range(n)]
    a, b, o = stream8(OP["COPY"], n, c1, c2, I32, I16, prm, 2, rng, False)
    add(Case("copy_i32_to_i8_blocks", opword(OP["COPY"], ak=I32, ck=I8), n, c1, c2,
             strides_for(n, c1, I32, I16, I8), a, b, prm, o, (I32, I16, I8), bq_sh=2))
    # 4. ADDX int16 + int16 -> int8 with a window (rows outside it read A as zero)
    n, c1 = 40, 6
    prm = [(0, int(rng.integers(-2000, 2000)), int(rng.integers(0, 3)), int(rng.integers(0, 3)),
            int(rng.integers(9, 13))) for _ in range(n)]
    a, b, o = stream8(OP["ADDX"], n, c1, 1, I16, I16, prm, 3, rng, True, win=(1, 5))
    add(Case("addx_i16_to_i8_window", opword(OP["ADDX"], ck=I8, b_en=True), n, c1, 1,
             strides_for(n, c1, I16, I16, I8), a, b, prm, o, (I16, I16, I8), bq_sh=3, win=(1, 5)))
    # 5. one word exactly (16) and one byte (1)
    for n in (16, 1):
        prm = [(0, 0, 0, 0, 8)]
        a, b, o = stream8(OP["COPY"], n, 2, 1, I16, I16, prm, 0, rng, False)
        add(Case(f"copy_i8_n{n}", opword(OP["COPY"], ck=I8, bcast=True), n, 2, 1, strides_for(n, 2, I16, I16, I8),
                 a, b, prm, o, (I16, I16, I8)))

    # ---- MULACT / GATE to int8: the spec's int16 result through sat8
    n, c1 = 48, 3
    f_g, f_u = rng.integers(9, 15, n), rng.integers(8, 15, n)
    f_o = rng.integers(0, 5, n)                                   # int8: ~8 bits coarser than int16's
    prm = [(0, 0, int(14 - f_g[c]), 0, int(20 + f_u[c] - f_o[c])) for c in range(n)]
    g = rng.integers(-32768, 32768, (c1, n))
    u = rng.integers(-32768, 32768, (c1, n))
    out = {(0, i): [int(v) for v in rs.sat8(rs.silu_mul(g[i:i + 1], f_g, u[i:i + 1], f_u, f_o)[0])]
           for i in range(c1)}
    add(Case("mulact_i8_48x3", opword(OP["MULACT"], ck=I8, b_en=True), n, c1, 1, strides_for(n, c1, I16, I16, I8),
             {(0, i): [int(v) for v in g[i]] for i in range(c1)}, {(0, i): [int(v) for v in u[i]] for i in range(c1)},
             prm, out, (I16, I16, I8)))
    n, c1 = 100, 2
    f_in, f_out = rng.integers(9, 13, n), rng.integers(5, 8, n)   # |tanh sigma| < 1: up to 2^7
    prm = [(0, 0, *rs.gate_shifts(int(f_in[c]), int(f_out[c]))) for c in range(n)]
    sh = np.array(prm, np.int64)
    a = rng.integers(-32768, 32768, (c1, n))
    b = rng.integers(-32768, 32768, (c1, n))
    out = {(0, i): [int(v) for v in rs.sat8(rs.gate_op(a[i], b[i], sh[:, 2], sh[:, 3], sh[:, 4]))] for i in range(c1)}
    add(Case("gate_i8_percol_100x2", opword(OP["GATE"], ck=I8, b_en=True), n, c1, 1, strides_for(n, c1, I16, I16, I8),
             {(0, i): [int(v) for v in a[i]] for i in range(c1)}, {(0, i): [int(v) for v in b[i]] for i in range(c1)},
             prm, out, (I16, I16, I8)))

    # ---- ROPE to int8: q / k at the int8 caches' exponents (INT8_PLAN §10.9)
    def rope8(label, HD, H, T, f_out, bcast=False):
        n = HD * H
        inv = (1.0 / (10000.0 ** (np.arange(HD // 2) * 2 / HD))).astype(np.float32)
        ang = (np.arange(T, dtype=np.float32)[:, None] * inv[None, :]).astype(np.float32)
        cos = np.concatenate([np.cos(ang.astype(np.float64)).astype(np.float32)] * 2, 1).astype(np.float64)
        sin = np.concatenate([np.sin(ang.astype(np.float64)).astype(np.float32)] * 2, 1).astype(np.float64)
        c_raw, s_raw = rs.rope_tables_raw(cos, sin)
        f_x = np.full((H, HD), 12) if bcast else rng.integers(10, 15, (H, HD))
        half = HD // 2
        f_rot = np.concatenate([f_x[:, half:], f_x[:, :half]], 1)
        fp = np.maximum(f_x, f_rot)
        prm = [(0, 0, int(fp[h, d] - f_x[h, d]), int(fp[h, d] - f_rot[h, d]), int(fp[h, d] + 23 - f_out[h]))
               for h in range(H) for d in range(HD)]
        if bcast:
            prm = prm[:1]
        x_raw = np.clip(np.rint(rng.standard_normal((T, H, HD)) * 6.0 * 2.0 ** f_x[None]), -32768, 32767)
        x_raw = x_raw.astype(np.int64)
        y = rs.sat8(rs.rope(x_raw, f_x, c_raw, s_raw, f_out))
        a_rows = {(0, t): [int(v) for v in x_raw[t].reshape(-1)] for t in range(T)}
        b_rows = {(0, t): [int(v) for v in c_raw[t]] + [int(v) for v in s_raw[t]] for t in range(T)}
        out = {(0, t): [int(v) for v in y[t].reshape(-1)] for t in range(T)}
        return Case(label, opword(OP["ROPE"], bk=I32, ck=I8, b_en=True, bcast=bcast), n, T, 1,
                    strides_for(n, T, I16, I32, I8, b_row=8 * HD), a_rows, b_rows, prm, out, (I16, I32, I8), aux=HD)
    add(rope8("rope_q_i8_hd64_h9_t5", 64, 9, 5, rng.integers(2, 5, 9)))      # SmolLM2-135M's q
    add(rope8("rope_k_i8_hd128_h2_t3", 128, 2, 3, np.array([3, 4])))
    add(rope8("rope_i8_hd16_bcast_t4", 16, 3, 4, np.array([3, 3, 3]), bcast=True))

    # ---- TRANSPOSE on bytes: the int8 K image (R = 8 keys a tile, granules of 8 bytes) and
    #      the geometry's edges
    def xpose8(label, R, L, c1, c2, gran_stride, tile_stride=None, row_pad=16):
        tiles = {(i2, i1): [[int(v) for v in rng.integers(-128, 128, L)] for _ in range(R)]
                 for i2 in range(c2) for i1 in range(c1)}
        b_s1 = round16(L) + row_pad
        a_s1 = b_s1 * R + 16
        a_s2 = a_s1 * c1 + 32
        c_s1 = tile_stride if tile_stride is not None else round16(gran_stride * (L - 1) + R) + 16
        c_s2 = c_s1 * c1 + 16
        return XposeCase8(label, opword(OP["XPOSE"], ak=I8, ck=I8), L, c1, c2,
                          (a_s1, a_s2, b_s1, gran_stride, c_s1, c_s2), {}, {}, [], {}, (I8, I16, I8),
                          aux=R, xpose=(R, tiles))
    add(xpose8("xpose8_kimage_r8_L64", 8, 64, 3, 2, 8))                     # contiguous: 4 words a granule pair
    add(xpose8("xpose8_r8_scattered_L64", 8, 64, 2, 1, 3 * 16, tile_stride=8))   # granules 48 B apart
    add(xpose8("xpose8_r1_straddle_L37", 1, 37, 2, 1, 15))                  # one byte, odd strides
    add(xpose8("xpose8_r5_straddle_L50", 5, 50, 1, 2, 13))                  # 5 bytes across word edges
    add(xpose8("xpose8_r3_contig_L37", 3, 37, 2, 1, 3))                     # a contiguous run with a tail
    add(xpose8("xpose8_r7_contig_L16", 7, 16, 2, 1, 7))                     # one-word rows (the load's wait)
    add(xpose8("xpose8_r4_L1024", 4, 1024, 1, 1, 4))                        # the longest row
    add(xpose8("xpose8_r2_L1", 2, 1, 3, 1, 2))                              # one byte a row
    return cases


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true", help="exit 1 if the files on disk differ")
    args = ap.parse_args()
    cases = build_cases()
    files = {}
    lines = ["# RowOpsKernel8 int8 fixtures (kernels/rowops_i8_rtl/scripts/gen_fixtures.py): idx op n c1 c2 "
             "a_s1 a_s2 b_s1 b_s2 c_s1 c_s2 eps aux bq_sh win_lo win_hi label"]
    for i, c in enumerate(cases):
        a, b, p, cimg = c.images()
        files[f"test_{i:02d}_a.hex"] = g16.hexlines(a)
        files[f"test_{i:02d}_b.hex"] = g16.hexlines(b)
        files[f"test_{i:02d}_p.hex"] = g16.hexlines(p)
        files[f"test_{i:02d}_c.hex"] = g16.hexlines(cimg)
        s = c.strides
        lines.append(f"{i} {c.op} {c.n} {c.c1} {c.c2} {s[0]} {s[1]} {s[2]} {s[3]} {s[4]} {s[5]} {c.eps} {c.aux} "
                     f"{c.bq_sh} {c.win[0]} {c.win[1]} {c.label}")
    files["manifest.txt"] = "\n".join(lines) + "\n"
    if args.check:
        bad = [f for f, t in files.items()
               if not os.path.exists(os.path.join(args.out, f)) or open(os.path.join(args.out, f)).read() != t]
        extra = [f for f in os.listdir(args.out) if f not in files] if os.path.isdir(args.out) else []
        if bad or extra:
            print(f"{args.out}: {len(bad)} files differ {bad[:4]}, extra {extra[:4]} "
                  f"(run {os.path.relpath(__file__, REPO)})", file=sys.stderr)
            return 1
        print(f"{args.out}: {len(cases)} int8 cases up to date")
        return 0
    os.makedirs(args.out, exist_ok=True)
    for f in os.listdir(args.out):
        if f.startswith("test_") and f.endswith(".hex"):
            os.remove(os.path.join(args.out, f))
    for f, t in files.items():
        open(os.path.join(args.out, f), "w").write(t)
    print(f"{args.out}: {len(cases)} int8 cases, {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
