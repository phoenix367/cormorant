#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Writes MatmulKernel8's RTL fixtures from the Python specification
(inference-scheduler/src/int8_spec.py; doc/plans/INT8_PLAN.md §10.1):
hw/test_data/matmul_i8_test_data/manifest.txt + test_NN_{a,d,b,p,c}.hex — the
DDR images of a job's regions (A, the δ plane of a blocked A, B in its layout,
the column parameters) and C as int8_spec.matmul / matmul_w8a16 / requant
compute it.  The testbench runs them against the RTL and against its own C++
oracle (tb/verilator/m8_ref.h), so the oracle is checked against the
specification by the same files.

    python3 scripts/gen_fixtures.py [--out DIR] [--check]

Formats: 16 bytes a line as 32 hex digits, byte 0 first (the last line of a
region may be short).  Manifest, one line per case:
  idx n k m batch as bs cs ds ps packed kw fmt nc label
(strides: as / cs in A / C elements, bs / ds in bytes, ps in 8-byte records;
fmt b1:0 A 0 int8 / 1 int8 blocked / 2 int16, b2 C int16; nc: C's bytes).

Most cases are layers as the studies build them — float weights through
encode_weights, activations through block_round_float, the output exponent
from the result's range, shift = g - f_out — and a few are raw integers that
aim at the corners: every shift 0..39, rounding ties, saturation.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(REPO, "hw", "test_data", "matmul_i8_test_data")
SPEC = os.path.join(REPO, "inference-scheduler", "src", "int8_spec.py")
_spec = importlib.util.spec_from_file_location("int8_spec", SPEC)
s8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s8)

AF_I8, AF_I8B, AF_I16 = 0, 1, 2


# ------------------------------------------------------------------ layouts
def b_index(k, m, kk, p, packed, kw):
    """byte index of B[kk][p] in its layout (m8_ref.h m8_b_index)."""
    if kw >= 1:
        if kw == 1:
            return kk * m + p
        c = (kk // (16 * kw)) * 16 + kk % 16
        j = (kk // 16) % kw
        return (c * m + p) * kw + j
    if packed:
        return ((p // 64) * k + kk) * 64 + p % 64
    return kk * m + p


def b_bytes(k, m, packed, kw):
    if kw == 0 and packed:
        return k * ((m + 63) // 64 * 64)
    return k * m


def b_image(wq, packed, kw):
    k, m = wq.shape
    img = np.zeros(b_bytes(k, m, packed, kw), dtype=np.uint8)
    kk, p = np.meshgrid(np.arange(k), np.arange(m), indexing="ij")
    img[b_index(k, m, kk, p, packed, kw)] = (wq.astype(np.int64) & 0xFF).astype(np.uint8)
    return img


def records(bias, shift):
    """the column parameters: 8 bytes a column, {int32 bias, uint8 shift, 0, 0, 0}."""
    bias = np.asarray(bias, dtype=np.int64)
    shift = np.asarray(shift, dtype=np.int64)
    if np.any((shift < 0) | (shift > 39)):
        raise ValueError(f"shift out of [0, 39]: {shift.min()}..{shift.max()}")
    if np.any((bias < -2 ** 31) | (bias >= 2 ** 31)):
        raise ValueError("bias beyond int32")
    out = np.zeros((len(bias), 8), dtype=np.uint8)
    b32 = (bias & 0xFFFFFFFF).astype(np.uint64)
    for j in range(4):
        out[:, j] = (b32 >> np.uint64(8 * j)) & np.uint64(0xFF)
    out[:, 4] = shift.astype(np.uint8)
    return out.reshape(-1)


# ------------------------------------------------------------------ one slice
class Slice:
    """one batch slice: A (q, d or x16), B (wq), the column parameters, C."""


def slice_from_floats(rng, n, k, m, afmt, c16, unsigned=False, bias=True, scale=1.0):
    """a layer as the studies build it."""
    s = Slice()
    w = rng.standard_normal((k, m)) * (0.4 / np.sqrt(k)) * rng.uniform(0.3, 3.0, size=m)
    s.wq, f_w = s8.encode_weights(w, axis=1)
    x = rng.standard_normal((n, k)) * scale * np.exp(rng.standard_normal((n, k)) * 0.8)
    if unsigned:
        x = np.abs(x)
    amax = float(np.abs(x).max())
    lo, hi = (-32768, 32767) if c16 else (-128, 127)
    if afmt == AF_I16:
        f_x = s8.base_exponent(amax) + 8                   # int16 at 8 bits finer
        s.x = np.clip(s8.rne_float(x * 2.0 ** f_x), -32768, 32767)
        acc0, g = s8.matmul_w8a16(s.x, f_x, s.wq, f_w, clamp=True)
        xv = s.x * 2.0 ** -f_x
    elif afmt == AF_I8B:
        f_x = s8.base_exponent(amax)
        s.x, s.d = s8.block_round_float(x, f_x)
        acc0, g = s8.matmul(s.x, f_x, s.d, s.wq, f_w)
        xv = s8.block_value(s.x, f_x, s.d)
    else:
        f_x = s8.base_exponent(amax)
        if unsigned:                                        # u in [0, 255] stored as u - 128
            f_x += 1
            u = np.clip(s8.rne_float(x * 2.0 ** f_x), 0, 255)
            s.x = s8.to_offset(u)
        else:
            s.x = np.clip(s8.rne_float(x * 2.0 ** f_x), -128, 127)
        acc0, g = s8.matmul(s.x, f_x, 0, s.wq, f_w)
        xv = (s.x + (128 if unsigned else 0)) * 2.0 ** -f_x
    s.bias = np.zeros(m, dtype=np.int64)
    if unsigned:
        s.bias = s.bias + s8.offset_bias(s.wq, axis=0)
    if bias:
        bf = rng.standard_normal(m) * 0.3
        s.bias = s.bias + s8.bias_raw(bf, g)
    acc = s8.wrap(acc0 + s.bias)
    y = xv @ (s.wq * 2.0 ** -np.asarray(f_w, dtype=np.float64)) + (s.bias - (s8.offset_bias(s.wq, axis=0) if unsigned else 0)) * 2.0 ** -np.asarray(g, dtype=np.float64)
    ymax = float(np.abs(y).max())
    f_out = s8.base_exponent(ymax) + (8 if c16 else 0)
    s.shift = np.asarray(g, dtype=np.int64) - f_out
    if s.shift.min() < 0:                                  # a coarser output grid instead
        f_out += int(s.shift.min())
        s.shift = np.asarray(g, dtype=np.int64) - f_out
    s.c = s8.requant(acc, g, f_out, lo, hi)
    s.afmt, s.c16 = afmt, c16
    return s


def slice_raw(rng, n, k, m, afmt, c16, shifts=None, ties=False):
    """integers aimed at the corners: the shifts given (or random), ties, saturation."""
    s = Slice()
    s.afmt, s.c16 = afmt, c16
    s.wq = rng.integers(-127, 128, size=(k, m))
    if afmt == AF_I16:
        s.x = rng.integers(-32768, 32768, size=(n, k))
        acc0, _ = s8.matmul_w8a16(s.x, 0, s.wq, np.zeros(m, dtype=np.int64), clamp=True)
    else:
        s.x = rng.integers(-128, 128, size=(n, k))
        if ties:
            s.x = rng.integers(-2, 3, size=(n, k))
        if afmt == AF_I8B:
            s.d = rng.integers(0, 8, size=(n, k // 32))
            acc0, _ = s8.matmul(s.x, 0, s.d, s.wq, np.zeros(m, dtype=np.int64))
        else:
            acc0, _ = s8.matmul(s.x, 0, 0, s.wq, np.zeros(m, dtype=np.int64))
    s.shift = np.asarray(shifts if shifts is not None else rng.integers(0, 40, size=m), dtype=np.int64)
    s.bias = rng.integers(-2 ** 31, 2 ** 31, size=m) if not ties else rng.integers(-3, 4, size=m)
    acc = s8.wrap(acc0 + s.bias)
    lo, hi = (-32768, 32767) if c16 else (-128, 127)
    s.c = np.clip(s8.rne_shr(acc, s.shift[None, :]), lo, hi)
    return s


# ------------------------------------------------------------------ cases
def build(rng):
    cases = []

    def add(label, n, k, m, afmt, c16, packed=0, kw=0, batch=1, bcast=(False, False, False),
            raw=None, **kw_):
        bc_a, bc_b, bc_p = bcast
        sl = []
        for bi in range(batch):
            if raw is not None:
                s = slice_raw(rng, n, k, m, afmt, c16, **raw)
            else:
                s = slice_from_floats(rng, n, k, m, afmt, c16, **kw_)
            if bi > 0:      # broadcast operands are the first slice's
                if bc_a:
                    s.x, s.d = sl[0].x, getattr(sl[0], "d", None)
                if bc_b:
                    s.wq = sl[0].wq
                if bc_p:
                    s.bias, s.shift = sl[0].bias, sl[0].shift
                # recompute C with the shared operands
                if afmt == AF_I16:
                    acc0, _ = s8.matmul_w8a16(s.x, 0, s.wq, np.zeros(m, dtype=np.int64), clamp=True)
                elif afmt == AF_I8B:
                    acc0, _ = s8.matmul(s.x, 0, s.d, s.wq, np.zeros(m, dtype=np.int64))
                else:
                    acc0, _ = s8.matmul(s.x, 0, 0, s.wq, np.zeros(m, dtype=np.int64))
                lo, hi = (-32768, 32767) if c16 else (-128, 127)
                s.c = np.clip(s8.rne_shr(s8.wrap(acc0 + s.bias), s.shift[None, :]), lo, hi)
            sl.append(s)
        cases.append(dict(label=label, n=n, k=k, m=m, batch=batch, packed=packed, kw=kw,
                          fmt=afmt | (4 if c16 else 0), bcast=bcast, slices=sl))

    # the decode GEMVs: blocked int8 A, the ConvKernel image, int16 out (a row op reads it)
    add("gemv_i8b_kw1_k576", 1, 576, 96, AF_I8B, True, kw=1)
    add("gemv_i8b_kw4_k576_split", 1, 576, 48, AF_I8B, True, kw=4)
    add("gemv_i8b_kw8_k256", 1, 256, 32, AF_I8B, True, kw=8)
    add("gemv_i8b_kw2_k128_m40", 1, 128, 40, AF_I8B, True, kw=2)
    add("gemv_i8b_kw4_chunked", 1, 128, 320, AF_I8B, False, kw=4)
    add("gemv_i8b_k4096", 1, 4096, 32, AF_I8B, True, kw=1)
    add("gemv4_i8b_kw1", 4, 192, 64, AF_I8B, True, kw=1)
    # the W8A16 LM head
    add("gemv_w8a16_k960", 1, 960, 64, AF_I16, True, kw=1, bias=False)
    add("gemv_w8a16_kw4", 1, 256, 48, AF_I16, False, kw=4)
    # static int8 A, row-major / packed B, int8 out
    add("rm_i8_n5_k100_m70", 5, 100, 70, AF_I8, False)
    add("rm_i8_unsigned", 6, 64, 50, AF_I8, False, unsigned=True)
    add("rm_i8b_n4_k32_m1", 4, 32, 1, AF_I8B, False)
    add("rm_i8b_m1100", 2, 64, 1100, AF_I8B, False)
    add("pk_i8b_n9_k64_m130", 9, 64, 130, AF_I8B, False, packed=1)
    add("pk_i8_k144_split", 7, 144, 70, AF_I8, True, packed=1)
    add("pk_i16_n3_k48_m200", 3, 48, 200, AF_I16, True, packed=1)
    # batches: per-slice operands, broadcast B and parameters, broadcast A
    add("batch3_rm_i8b", 3, 96, 40, AF_I8B, True, batch=3)
    add("batch2_bcast_bp", 5, 64, 24, AF_I8, False, batch=2, bcast=(False, True, True))
    add("batch2_bcast_a", 3, 64, 33, AF_I8B, False, batch=2, bcast=(True, False, False))
    # raw corners: every shift, ties, saturation, full-range bias
    add("raw_shifts_i8", 3, 64, 40, AF_I8, False, raw=dict(shifts=np.arange(40)))
    add("raw_shifts_i16", 2, 96, 40, AF_I8B, True, raw=dict(shifts=np.arange(40)))
    add("raw_w8a16_shifts", 2, 48, 40, AF_I16, True, raw=dict(shifts=np.arange(40)))
    add("raw_ties", 4, 32, 64, AF_I8, True, raw=dict(shifts=np.arange(64) % 9, ties=True))
    add("raw_ties_blocked", 4, 64, 48, AF_I8B, False, raw=dict(shifts=np.arange(48) % 12, ties=True))
    return cases


# ------------------------------------------------------------------ files
def hexlines(b):
    b = np.asarray(b, dtype=np.uint8).reshape(-1)
    return "".join(bytes(b[i:i + 16]).hex() + "\n" for i in range(0, len(b), 16))


def emit(cases, out):
    os.makedirs(out, exist_ok=True)
    man = ["# idx n k m batch as bs cs ds ps packed kw fmt nc label (scripts/gen_fixtures.py)"]
    files = {}
    for idx, c in enumerate(cases):
        n, k, m, batch = c["n"], c["k"], c["m"], c["batch"]
        afmt, c16 = c["fmt"] & 3, bool(c["fmt"] & 4)
        bc_a, bc_b, bc_p = c["bcast"]
        ab, cb = (2 if afmt == AF_I16 else 1), (2 if c16 else 1)
        sl = c["slices"]
        as_ = 0 if (bc_a and batch > 1) else n * k
        ds = 0 if (bc_a and batch > 1) else n * (k // 32)
        bsl = b_bytes(k, m, c["packed"], c["kw"])
        bs = 0 if (bc_b and batch > 1) else bsl
        ps = 0 if (bc_p and batch > 1) else m
        cs = n * m
        na = batch if as_ else 1
        nb = batch if bs else 1
        np_ = batch if ps else 1
        a = np.concatenate([
            (sl[i].x.astype(np.int64).reshape(-1) & (0xFFFF if ab == 2 else 0xFF)).astype(
                np.uint16 if ab == 2 else np.uint8).view(np.uint8) for i in range(na)])
        b = np.concatenate([b_image(sl[i].wq, c["packed"], c["kw"]) for i in range(nb)])
        p = np.concatenate([records(sl[i].bias, sl[i].shift) for i in range(np_)])
        cc = np.concatenate([
            (sl[i].c.astype(np.int64).reshape(-1) & (0xFFFF if cb == 2 else 0xFF)).astype(
                np.uint16 if cb == 2 else np.uint8).view(np.uint8) for i in range(batch)])
        pre = f"test_{idx:02d}_"
        files[pre + "a.hex"] = hexlines(a)
        if afmt == AF_I8B:
            d = np.concatenate([sl[i].d.astype(np.uint8).reshape(-1) for i in range(na)])
            files[pre + "d.hex"] = hexlines(d)
        files[pre + "b.hex"] = hexlines(b)
        files[pre + "p.hex"] = hexlines(p)
        files[pre + "c.hex"] = hexlines(cc)
        man.append(f"{idx} {n} {k} {m} {batch} {as_} {bs} {cs} {ds} {ps} {c['packed']} {c['kw']} "
                   f"{c['fmt']} {len(cc)} {c['label']}")
    files["manifest.txt"] = "\n".join(man) + "\n"
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true",
                    help="compare with the files in --out instead of writing them")
    a = ap.parse_args(argv)
    files = emit(build(np.random.default_rng(2026_11_24)), a.out)
    if a.check:
        bad = [f for f, t in files.items()
               if not os.path.exists(os.path.join(a.out, f)) or open(os.path.join(a.out, f)).read() != t]
        if bad:
            sys.exit(f"{len(bad)} fixture files differ from the specification's: {', '.join(bad[:5])}")
        print(f"{len(files) - 1} fixture files match ({a.out})")
        return
    os.makedirs(a.out, exist_ok=True)
    for f, t in files.items():
        with open(os.path.join(a.out, f), "w") as fh:
            fh.write(t)
    print(f"{len(files) - 1} files, {sum(1 for f in files if f.endswith('c.hex'))} cases -> {a.out}")


if __name__ == "__main__":
    main()
