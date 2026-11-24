#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Writes PoolingKernel8's int8 fixtures from the Python specification
(inference-scheduler/src/int8_spec.py ``pool8``; doc/plans/INT8_PLAN.md §10.8):
hw/test_data/pool_i8_test_data/manifest.txt + test_NN_{x,y}.hex — the stored
bytes of x [N][C][H][W] and of y [N][C][oh][ow] as int8_spec computes them.  The
testbench runs them against the RTL and against its own C++ oracle
(tb/verilator/pl8_ref.h), so the oracle is checked against the specification by
the same files.

    python3 scripts/gen_fixtures.py [--out DIR] [--check]

Formats: 16 bytes a line as 32 hex digits, byte 0 first (the last line may be
short).  Manifest, one line per case:
  idx n c h w oh ow ph pw sh sw pt pl dh dw type cip fmt shift label
(type 0 MAX, 1 AVG; fmt b0 the int8 mode, b1 / b2 x / y offset uint8; shift the
AVG's sh, the output's exponent minus the input's).

The layer cases are pools as the CNN study builds them (onnx_i8: MaxPool keeps
the exponent; AveragePool / GlobalAveragePool the exact mean rne into the
output's format), each result asserted equal to that float computation; the raw
ones take every shift, ties, saturation, padding and the W-tiles.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(REPO, "hw", "test_data", "pool_i8_test_data")
SPEC = os.path.join(REPO, "inference-scheduler", "src", "int8_spec.py")
_spec = importlib.util.spec_from_file_location("int8_spec", SPEC)
s8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s8)


def out_dim(n, p0, p1, k, d, s):
    return (n + p0 + p1 - (k - 1) * d - 1) // s + 1


def float_pool(v, c):
    """the study's float semantics on the loaded values v (q or u): max over the
    in-bounds taps, or their sum / d * 2^shift rounded half to even, saturated"""
    N, C, H, W = v.shape
    y = np.zeros((N, C, c["oh"], c["ow"]))
    for i in range(c["oh"]):
        for j in range(c["ow"]):
            vals = []
            for a in range(c["ph"]):
                for b in range(c["pw"]):
                    ih = i * c["sh"] - c["pt"] + a * c["dh"]
                    iw = j * c["sw"] - c["pl"] + b * c["dw"]
                    if 0 <= ih < H and 0 <= iw < W:
                        vals.append(v[:, :, ih, iw].astype(np.float64))
            if c["type"] == s8.POOL8_MAX:
                y[:, :, i, j] = np.max(vals, axis=0)
            else:
                d = c["ph"] * c["pw"] if c["cip"] else len(vals)
                y[:, :, i, j] = np.sum(vals, axis=0) / d * 2.0 ** c["shift"]
    lo, hi = (0, 255) if c["fmt"] & 4 else (-128, 127)
    return np.clip(s8.rne_float(y), lo, hi) - (128 if c["fmt"] & 4 else 0)


def case(rng, label, n, ch, h, w, k, s=1, p=0, d=1, type_=0, cip=0, xoff=False, yoff=False,
         shift=0, x=None, pb=None):
    kh, kw = (k, k) if isinstance(k, int) else k
    sh, sw = (s, s) if isinstance(s, int) else s
    pt, pl = (p, p) if isinstance(p, int) else p
    dh, dw = (d, d) if isinstance(d, int) else d
    pb_, pr = (pt, pl) if pb is None else pb
    c = dict(label=label, n=n, c=ch, h=h, w=w, ph=kh, pw=kw, sh=sh, sw=sw, pt=pt, pl=pl,
             dh=dh, dw=dw, type=type_, cip=cip, fmt=1 | (2 if xoff else 0) | (4 if yoff else 0),
             shift=shift)
    c["oh"] = out_dim(h, pt, pb_, kh, dh, sh)
    c["ow"] = out_dim(w, pl, pr, kw, dw, sw)
    if x is None:
        x = rng.integers(-128, 128, size=(n, ch, h, w))
    c["x"] = np.asarray(x, np.int64)
    c["y"] = s8.pool8(c["x"], kh, kw, sh, sw, pt, pl, c["oh"], c["ow"], dh, dw, type_, xoff, yoff,
                      shift, bool(cip))
    want = float_pool(s8.vop8_load(c["x"], xoff), c)
    assert np.array_equal(c["y"], want), label
    return c


def layer_input(rng, shape, unsigned, scale):
    """a post-conv activation at its exponent: the stored bytes"""
    v = rng.standard_normal(shape) * scale
    if unsigned:
        return np.clip(np.rint(np.maximum(v, 0)), 0, 255).astype(np.int64) - 128
    return np.clip(np.rint(v), -128, 127).astype(np.int64)


def build(rng):
    cs = []
    # layers as the CNN study builds them
    cs.append(case(rng, "resnet_stem_max3x3s2", 1, 16, 30, 30, 3, 2, 1, type_=0, xoff=True,
                   yoff=True, x=layer_input(rng, (1, 16, 30, 30), True, 60)))
    cs.append(case(rng, "yolo_sppf_max5x5s1", 1, 8, 12, 12, 5, 1, 2, type_=0,
                   x=layer_input(rng, (1, 8, 12, 12), False, 40)))
    cs.append(case(rng, "gap7x7_offset_finer", 1, 24, 7, 7, 7, type_=1, xoff=True, shift=2,
                   x=layer_input(rng, (1, 24, 7, 7), True, 30)))
    cs.append(case(rng, "gap7x7_signed_coarser", 2, 9, 7, 7, 7, type_=1, shift=-1,
                   x=layer_input(rng, (2, 9, 7, 7), False, 50)))
    cs.append(case(rng, "lenet_avg2x2s2", 1, 6, 28, 28, 2, 2, type_=1, xoff=True, yoff=True,
                   x=layer_input(rng, (1, 6, 28, 28), True, 80)))
    cs.append(case(rng, "avg3x3s1_pad_excl", 1, 10, 9, 11, 3, 1, 1, type_=1, cip=0, shift=1,
                   x=layer_input(rng, (1, 10, 9, 11), False, 30)))
    cs.append(case(rng, "avg3x3s2_pad_incl", 1, 8, 13, 13, 3, 2, 1, type_=1, cip=1, xoff=True,
                   x=layer_input(rng, (1, 8, 13, 13), True, 70)))
    # raw: every shift (the AVG's sums at their extremes and ties), saturation both ways
    for sh in range(-8, 9):
        x = rng.integers(-128, 128, size=(1, 8, 4, 6))
        if sh % 4 == 0:
            x[:, :, :2, :] = 127 if sh >= 0 else -128
        cs.append(case(rng, f"avg2x3_shift{sh}", 1, 8, 4, 6, (2, 3), (2, 3), type_=1,
                       xoff=bool(sh & 1), yoff=bool(sh & 2), shift=sh, x=x))
    cs.append(case(rng, "max_signed_to_offset", 1, 8, 5, 9, 2, 1, type_=0, yoff=True))
    cs.append(case(rng, "max_offset_to_signed", 1, 8, 5, 9, 2, 1, type_=0, xoff=True))
    # geometry: W-tiles (w > 64), dilation, channels past a tile, a batch, a one-column
    # output, a window past the right edge, odd byte alignments of every run
    cs.append(case(rng, "wide_max3x3s1_w150", 1, 3, 5, 150, 3, 1, 1, type_=0, xoff=True,
                   yoff=True))
    cs.append(case(rng, "wide_avg2x2s2_w133", 1, 5, 4, 133, 2, 2, type_=1, shift=1))
    cs.append(case(rng, "dilated_max3x3_d2", 1, 8, 11, 17, 3, 1, 2, 2, type_=0))
    cs.append(case(rng, "dilated_avg_d3x5", 1, 4, 12, 30, (2, 3), 1, (1, 4), (3, 5), type_=1,
                   cip=0, xoff=True, shift=-2))
    cs.append(case(rng, "batch3_c13_max", 3, 13, 6, 7, 3, 2, 1, type_=0, yoff=True, xoff=True))
    cs.append(case(rng, "c20_avg_w37", 1, 20, 5, 37, 3, 1, 1, type_=1, cip=1, shift=0))
    cs.append(case(rng, "one_col_7x7", 1, 8, 9, 7, 7, (1, 1), 0, type_=0))
    cs.append(case(rng, "right_edge_avg_s3", 1, 7, 10, 23, 4, 3, (0, 2), type_=1, xoff=True,
                   yoff=True, shift=3, pb=(2, 3)))
    cs.append(case(rng, "odd_w_runs_max", 2, 9, 7, 19, 2, 1, (1, 1), type_=0, xoff=True))
    return cs


# ------------------------------------------------------------------ files
def hexlines(b):
    b = np.asarray(b, dtype=np.int64).astype(np.uint8).reshape(-1)
    return "".join(bytes(b[i:i + 16]).hex() + "\n" for i in range(0, len(b), 16))


def emit(cases):
    man = ["# idx n c h w oh ow ph pw sh sw pt pl dh dw type cip fmt shift label (scripts/gen_fixtures.py)"]
    files = {}
    for idx, c in enumerate(cases):
        pre = f"test_{idx:02d}_"
        files[pre + "x.hex"] = hexlines(c["x"])
        files[pre + "y.hex"] = hexlines(c["y"])
        fields = [c[k] for k in ("n", "c", "h", "w", "oh", "ow", "ph", "pw", "sh", "sw", "pt", "pl",
                                 "dh", "dw", "type", "cip", "fmt", "shift")]
        man.append(" ".join(str(v) for v in [idx] + fields + [c["label"]]))
    files["manifest.txt"] = "\n".join(man) + "\n"
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true",
                    help="compare with the files in --out instead of writing them")
    a = ap.parse_args(argv)
    files = emit(build(np.random.default_rng(2026_11_25)))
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
    print(f"{len(files)} files, {sum(1 for f in files if f.endswith('_y.hex'))} cases -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
