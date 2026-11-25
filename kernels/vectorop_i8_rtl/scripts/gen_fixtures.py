#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Writes VectorOPKernel8's int8 fixtures from the Python specification
(inference-scheduler/src/int8_spec.py ``vop8``, and ``act8`` for the table
mode; doc/plans/INT8_PLAN.md §10.4, §11.8):
hw/test_data/vecop_i8_test_data/manifest.txt + test_NN_{a,b,c}.hex — the DDR
images of a job's a and b regions (from their bases, the gaps between runs
random) and c as int8_spec computes it, [outer][size] (the job writes run o at
c + o * (a_inc + b_inc)).  The testbench runs them against the RTL and against
its own C++ oracle (tb/verilator/vo8_ref.h), so the oracle is checked against
the specification by the same files.

    python3 scripts/gen_fixtures.py [--out DIR] [--check]

Formats: 16 bytes a line as 32 hex digits, byte 0 first (a region's last line
may be short).  Manifest, one line per case:
  idx size op outer a_inc b_inc fmt shift clip_lo clip_hi label
(fmt b0 the int8 mode, b1 / b2 / b3 a / b / c offset uint8; shift b3:0 sa,
b11:8 sb, b20:16 so).  The table mode's cases (fmt 0x11: int16 a, the tables
of ``act8_table``) add the split as the line's last column and
test_NN_t.hex, the table image (``act8_image``, 2 KiB); their a.hex is the
int16 region's bytes, and they read no b.

Most cases are layers as the CNN study builds them (onnx_i8: the residual
adds, a fused Relu / Relu6, a channel scale, the bias of a broadcast): float
tensors rounded at their exponents, the shifts from ``vop8_shifts``, and every
result asserted equal to the exact value rounded half to even into the output's
format (the study's write_float); the raw ones take any shift, ties, a clamp
with lo > hi or past v's 25 bits, and the tails of short runs.  The table
mode's cases are the CNN study's activations (SiLU, GELU, sigmoid; signed and
unsigned outputs) on conv outputs at their exponents, every result asserted
equal to the study's function rounded once (``act8_reference``) and to the
kernel's search (``act8_search``): one over all 65 536 int16 inputs, rows with
a_inc / b_inc strides, a broadcast, tails of 1 and 15 elements, and ignored
registers set.
"""
import argparse
import importlib.util
import os
import sys
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(REPO, "hw", "test_data", "vecop_i8_test_data")
SPEC = os.path.join(REPO, "inference-scheduler", "src", "int8_spec.py")
_spec = importlib.util.spec_from_file_location("int8_spec", SPEC)
s8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s8)

ADD, SUB, MUL, RELU, RELU6 = 0, 1, 2, 4, 5


def round16(v):
    return (v + 15) // 16 * 16


def run_base(o, inc):
    """byte offset of run o (the kernel's walk: o * (inc / 16) words)"""
    return 16 * (o * (inc // 16))


def encode(rng, shape, f, unsigned, scale=1.0):
    """a float tensor rounded at exponent f: the stored bytes (int8, or u - 128)"""
    x = rng.standard_normal(shape) * scale
    if unsigned:
        x = np.abs(x)
        u = np.clip(s8.rne_float(x * 2.0 ** f), 0, 255)
        return (u - 128).astype(np.int64)
    return np.clip(s8.rne_float(x * 2.0 ** f), -128, 127).astype(np.int64)


def exact_check(c, A, B, fa, fb, fo):
    """the study's semantics: rne(exact value * 2^fo), saturated into c's format"""
    lo, hi = c["clip"]
    g = s8.vop8_grid(c["op"], fa, fb, fo)
    for i in np.ndindex(A.shape):
        a = Fraction(int(A[i])) * Fraction(2) ** -fa
        b = Fraction(int(B[i])) * Fraction(2) ** -fb if B is not None else Fraction(0)
        v = {ADD: a + b, SUB: a - b, MUL: a * b}.get(c["op"], a)
        sat = lambda x: min(max(x, -2 ** 24), 2 ** 24 - 1)    # the bounds at v's 25 bits
        v = min(max(v, Fraction(sat(lo)) * Fraction(2) ** -g), Fraction(sat(hi)) * Fraction(2) ** -g)
        x = v * Fraction(2) ** fo
        fl = x.numerator // x.denominator
        rem = x - fl
        r = fl + 1 if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2) else fl
        want = int(s8.vop8_store(r, c["oc"]))
        if want != int(c["y"][i]):
            raise AssertionError(f"{c['label']}: {i} spec {int(c['y'][i])} != exact {want}")


def build_case(rng, label, op, size, outer=1, a_inc=0, b_inc=0, fa=5, fb=5, fo=5,
               oa=False, ob=False, oc=False, clip=None, raw=None, scale_b=1.0):
    binary = op in (ADD, SUB, MUL)
    c = dict(label=label, op=op, size=size, outer=outer, a_inc=a_inc, b_inc=b_inc,
             oa=oa, ob=ob, oc=oc)
    if raw is not None:                                 # raw integers and registers
        sa, sb, so = raw
    else:
        sa, sb, so = s8.vop8_shifts(op, fa, fb, fo)
    g = s8.vop8_grid(op, fa, fb, fo)
    if clip == "relu":
        c["clip"] = (0, s8.I32_HI)
    elif clip == "relu6":
        c["clip"] = (0, 6 * 2 ** g)
    elif clip is None:
        c["clip"] = (s8.I32_LO, s8.I32_HI)
    else:
        c["clip"] = clip
    c["fmt"] = 1 | (2 if oa else 0) | (4 if ob else 0) | (8 if oc else 0)
    c["shift"] = sa | (sb << 8) | (so << 16)
    # the operands, [outer][size], and the regions' images
    if raw is not None:
        qa = rng.integers(-128, 128, size=(outer, size))
        qb = rng.integers(-128, 128, size=(outer, size))
    else:
        qa = encode(rng, (outer, size), fa, oa)
        qb = encode(rng, (outer, size), fb, ob, scale_b)
    if a_inc == 0:
        qa[:] = qa[0]
    if b_inc == 0:
        qb[:] = qb[0]

    def image(q, inc):
        n = (run_base(outer - 1, inc) if outer > 1 else 0) + round16(size)
        img = rng.integers(-128, 128, size=n)
        for o in range(outer):
            img[run_base(o, inc):run_base(o, inc) + size] = q[o]
        return img

    c["a"] = image(qa, a_inc)
    c["b"] = image(qb, b_inc) if binary else None
    A, B = s8.vop8_load(qa, oa), s8.vop8_load(qb, ob) if binary else None
    r = s8.vop8(op, A, B if binary else None, sa, sb, so, *c["clip"])
    c["y"] = s8.vop8_store(r, oc)
    if raw is None:
        exact_check(c, A, B, fa, fb, fo)
    return c


def build(rng):
    cs = []
    a = cs.append
    # residual adds (two grids a few bits apart), NCHW planes with a gap
    a(build_case(rng, "res_add_14x14x16", ADD, 196, 16, 208, 208, fa=5, fb=4, fo=4))
    a(build_case(rng, "res_add_relu_u8", ADD, 784, 4, 784, 784, fa=6, fb=5, fo=5, oa=True,
                 clip="relu", oc=True))
    a(build_case(rng, "add_relu6_u8", ADD, 300, 3, 304, 320, fa=4, fb=6, fo=5, clip="relu6", oc=True))
    a(build_case(rng, "sub_contig", SUB, 4096, 2, 4096, 4096, fa=3, fb=3, fo=2))
    # unary: Relu / Relu6 into an unsigned tensor, to a coarser / finer grid
    a(build_case(rng, "relu_to_u8", RELU, 1000, 1, fa=5, fo=4, clip="relu", oc=True))
    a(build_case(rng, "relu6_finer_grid", RELU6, 500, 2, 512, 0, fa=2, fo=5, clip="relu6", oc=True))
    a(build_case(rng, "pass_unsigned_in", RELU, 777, 1, fa=6, fo=6, oa=True))
    # a channel scale (SE block): MUL with b broadcast; a bias add with b broadcast
    a(build_case(rng, "mul_bcast_scale", MUL, 196, 8, 208, 0, fa=5, fb=7, fo=5, ob=True))
    a(build_case(rng, "mul_signed", MUL, 129, 3, 144, 144, fa=4, fb=4, fo=3))
    a(build_case(rng, "add_bcast_a", ADD, 100, 6, 0, 112, fa=7, fb=4, fo=5))
    # the replay bound: a broadcast b of 256 words
    a(build_case(rng, "add_bcast_replay_4096", ADD, 4096, 3, 4096, 0, fa=5, fb=5, fo=6))
    # raw registers: any shift, ties, saturation, lo > hi, short tails
    a(build_case(rng, "raw_so1_ties", ADD, 61, 1, raw=(0, 0, 1)))
    a(build_case(rng, "raw_so0_preshift", SUB, 45, 2, 48, 64, raw=(3, 0, 0)))
    a(build_case(rng, "raw_so31_max_shifts", ADD, 33, 1, raw=(15, 15, 31)))
    a(build_case(rng, "raw_so24_mul", MUL, 17, 1, raw=(0, 0, 24), oa=True, ob=True))
    a(build_case(rng, "raw_clip_past_25_bits", ADD, 40, 1, raw=(15, 15, 20), clip=(2 ** 28, 2 ** 29)))
    a(build_case(rng, "raw_mul_so13_u8", MUL, 200, 1, raw=(0, 0, 13), oa=True, ob=True, oc=True))
    a(build_case(rng, "raw_clip_lo_gt_hi", ADD, 50, 1, raw=(2, 1, 2), clip=(900, -300)))
    a(build_case(rng, "raw_clip_window", SUB, 90, 2, 96, 96, raw=(4, 3, 3), clip=(-1500, 2500)))
    a(build_case(rng, "raw_tail_1", ADD, 1, 5, 16, 32, raw=(1, 2, 2)))
    a(build_case(rng, "raw_tail_15_offsets", ADD, 15, 4, 32, 16, raw=(0, 5, 4), oa=True, oc=True))
    return cs


# ------------------------------------------------------------------ the table mode
TAB = 0x11                                      # fmt: the int8 mode + b4


def act_case(rng, label, fn, fi, fo, unsigned=False, size=1, outer=1, a_inc=0, b_inc=0, x=None,
             fmt=TAB, op=0, shift=0, clip=(s8.I32_LO, s8.I32_HI), split_is=None):
    """A table-mode job: int16 a at 2^-fi (run o at element 8 * o * (a_inc // 8)) through
    act8's tables for ``fn`` into int8 at 2^-fo (c at o * (a_inc + b_inc))."""
    split, T = s8.act8_table(fn, fi, fo, unsigned)
    if split_is is not None and split != split_is:
        raise AssertionError(f"{label}: split {split}, expected {split_is}")
    if x is None:                               # a conv's output: any int16, and a spread at 0
        u = rng.integers(-32768, 32768, size=(outer, size))
        n = np.clip(np.rint(rng.standard_normal((outer, size)) * 8000), -32768, 32767)
        x = np.where(rng.random((outer, size)) < 0.5, u, n)
    x = np.asarray(x, dtype=np.int64).reshape(outer, size).copy()
    if a_inc == 0:
        x[:] = x[0]
    base = lambda o: 8 * (o * (a_inc // 8))     # noqa: E731  (elements)
    img = rng.integers(-32768, 32768, size=(base(outer - 1) if outer > 1 else 0) + (size + 7) // 8 * 8)
    for o in range(outer):
        img[base(o):base(o) + size] = x[o]
    y = s8.act8(x, split, T)
    want = s8.act8_reference(fn, fi, fo, unsigned)[x + 32768] - 128
    if not (np.array_equal(y, want) and np.array_equal(s8.act8_search(x, split, T), y)):
        raise AssertionError(f"{label}: act8 disagrees with the study or the search")
    return dict(label=label, op=op, size=size, outer=outer, a_inc=a_inc, b_inc=b_inc,
                fmt=fmt, shift=shift, clip=clip, split=split,
                a=np.frombuffer(img.astype("<i2").tobytes(), np.uint8), b=None, y=y,
                t=np.frombuffer(s8.act8_image(split, T), np.uint8))


def build_act(rng):
    cs = []
    a = cs.append
    a(act_case(rng, "act_silu_11_4_all", "silu", 11, 4, size=65536, x=np.arange(-32768, 32768)))
    a(act_case(rng, "act_silu_14_7_rows", "silu", 14, 7, size=1000, outer=5, a_inc=1024, b_inc=16))
    a(act_case(rng, "act_gelu_u8_10_3", "gelu", 10, 3, unsigned=True, size=777, outer=3, a_inc=784))
    a(act_case(rng, "act_sigmoid_12_5", "sigmoid", 12, 5, size=4096, outer=2, a_inc=4096,
               split_is=-32768))
    a(act_case(rng, "act_silu_tail_1", "silu", 11, 4, size=1, outer=5, a_inc=16, b_inc=16))
    a(act_case(rng, "act_silu_tail_15", "silu", 11, 4, size=15, outer=4, a_inc=16))
    a(act_case(rng, "act_gelu_odd_words_24", "gelu", 12, 5, size=24, outer=3, a_inc=32, b_inc=16))
    a(act_case(rng, "act_silu_bcast_a", "silu", 12, 5, size=300, outer=4, a_inc=0, b_inc=304))
    a(act_case(rng, "act_silu_ignored_regs", "silu", 11, 4, size=200, fmt=0x1F, op=2,
               shift=0x0F0F0F, clip=(5, 3)))
    return cs


# ------------------------------------------------------------------ files
def hexlines(b):
    b = np.asarray(b, dtype=np.int64).astype(np.uint8).reshape(-1)
    return "".join(bytes(b[i:i + 16]).hex() + "\n" for i in range(0, len(b), 16))


def emit(cases):
    man = ["# idx size op outer a_inc b_inc fmt shift clip_lo clip_hi label (scripts/gen_fixtures.py)",
           "# the table mode (fmt 17 = 0x11, act8): ... label split; test_NN_t.hex the table image"]
    files = {}
    for idx, c in enumerate(cases):
        pre = f"test_{idx:02d}_"
        files[pre + "a.hex"] = hexlines(c["a"])
        if c["b"] is not None:
            files[pre + "b.hex"] = hexlines(c["b"])
        files[pre + "c.hex"] = hexlines(c["y"])
        if "t" in c:
            files[pre + "t.hex"] = hexlines(c["t"])
        man.append(" ".join(str(v) for v in (
            idx, c["size"], c["op"], c["outer"], c["a_inc"], c["b_inc"], c["fmt"], c["shift"],
            c["clip"][0], c["clip"][1], c["label"]) + ((c["split"],) if "t" in c else ())))
    files["manifest.txt"] = "\n".join(man) + "\n"
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true",
                    help="compare with the files in --out instead of writing them")
    a = ap.parse_args(argv)
    files = emit(build(np.random.default_rng(2026_11_24)) + build_act(np.random.default_rng(2026_11_25)))
    if a.check:
        bad = [f for f, t in files.items()
               if not os.path.exists(os.path.join(a.out, f)) or open(os.path.join(a.out, f)).read() != t]
        extra = [f for f in os.listdir(a.out) if f not in files] if os.path.isdir(a.out) else []
        if bad or extra:
            print(f"{a.out}: stale {bad[:5]} extra {extra[:5]} (run {os.path.relpath(__file__, REPO)})",
                  file=sys.stderr)
            return 1
        print(f"{len(files)} fixture files match ({a.out})")
        return 0
    os.makedirs(a.out, exist_ok=True)
    for f, t in files.items():
        with open(os.path.join(a.out, f), "w") as fh:
            fh.write(t)
    print(f"{len(files)} files, {sum(1 for f in files if f.endswith('_c.hex'))} cases -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
