#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Writes ConvKernel8's RTL fixtures from the Python specification
(inference-scheduler/src/int8_spec.py; doc/plans/INT8_PLAN.md §10.3):
hw/test_data/conv_i8_test_data/manifest.txt + test_NN_{x,d,w,b,y}.hex — the DDR
images of a job's regions (x, the δ plane of a blocked x, the int8 weights in
their layout, the per-channel parameter records) and y as int8_spec computes it:
``matmul`` / ``matmul_w8a16`` over the im2col (blocks of 32 channels per tap),
``requant`` per output channel — or, for a y blocked along pixels (fmt b3),
``requant_blocked`` over each channel's pixels, its block shifts in dy.hex
([N][out_ch][pixels / 32]; the job writes block b of a plane at dy + e / 32), or for
a y blocked along channels (fmt b4) over each pixel's channels, dy.hex
[N][ceil(out_ch / 32)][H][W] (the job writes it so).  The testbench runs them against the RTL and
against its own C++ oracle (tb/verilator/cv8_ref.h), so the oracle is checked
against the specification by the same files.

    python3 scripts/gen_fixtures.py [--out DIR] [--check]

Formats: 16 bytes a line as 32 hex digits, byte 0 first (a region's last line
may be short).  Manifest, one line per case:
  idx batch in_ch in_h in_w out_ch out_h out_w kh kw sh sw dh dw pt pl fmt is_dw
      y_cs y_cn y_gs xpad label
(fmt b1:0 x 0 int8 / 1 int8 blocked / 2 int16, b2 y int16, b3 / b4 y blocked along pixels /
channels; xpad the widened
padding value; y.hex holds y dense NCHW, the job writes it with the y channel
pattern y_cs / y_cn / y_gs when they are set).

Most cases are layers as the studies build them — float weights through
encode_weights, the input through block_round_float (blocks of 32 channels
per pixel), the output exponent from the result's range, shift = g - f_out —
and one is raw integers: every shift 0..39, ties, saturation.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(REPO, "hw", "test_data", "conv_i8_test_data")
SPEC = os.path.join(REPO, "inference-scheduler", "src", "int8_spec.py")
_spec = importlib.util.spec_from_file_location("int8_spec", SPEC)
s8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s8)

XI8, XI8B, XI16 = 0, 1, 2
XPAD_OFFSET = -128 << 7                    # an offset (unsigned) tensor's padding, widened


def out_dim(n, p0, p1, k, d, s):
    v = n + p0 + p1 - (k - 1) * d - 1
    return 0 if v < 0 else v // s + 1


# ------------------------------------------------------------------ layouts
def w_image(wq, dwm, kh, kw):
    """the int8 weight image: [oc][ic_tiles][kh][kw][16], depthwise [oc][roundup(kh*kw, 16)]."""
    if dwm:
        oc = wq.shape[0]
        st = (kh * kw + 15) // 16 * 16
        img = np.zeros((oc, st), dtype=np.int64)
        img[:, :kh * kw] = wq.reshape(oc, kh * kw)
        return (img.reshape(-1) & 0xFF).astype(np.uint8)
    oc, ic = wq.shape[:2]
    nt = (ic + 15) // 16
    img = np.zeros((oc, nt * 16, kh, kw), dtype=np.int64)
    img[:, :ic] = wq
    img = img.reshape(oc, nt, 16, kh, kw).transpose(0, 1, 3, 4, 2)
    return (img.reshape(-1) & 0xFF).astype(np.uint8)


def records(bias, shift):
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


# ------------------------------------------------------------------ the convolution, by the spec
def im2col(a, kh, kw, sh, sw, dh, dw, pt, pl, oh, ow, pad):
    """a [N, C, H, W] -> [N, OH, OW, kh, kw, C] (taps outside the input: pad)."""
    n, c, h, w = a.shape
    out = np.full((n, oh, ow, kh, kw, c), pad, dtype=a.dtype)
    for khi in range(kh):
        for kwi in range(kw):
            ih = np.arange(oh) * sh - pt + khi * dh
            iw = np.arange(ow) * sw - pl + kwi * dw
            okh, okw = (ih >= 0) & (ih < h), (iw >= 0) & (iw < w)
            sub = a[:, :, ih[okh]][:, :, :, iw[okw]]                  # [N, C, oh', ow']
            blk = out[:, :, :, khi, kwi, :]
            blk[np.ix_(np.arange(n), np.nonzero(okh)[0], np.nonzero(okw)[0], np.arange(c))] = \
                sub.transpose(0, 2, 3, 1)
    return out


def conv_spec(c):
    """acc [N, OC, OH, OW] and g [OC] as int8_spec computes them."""
    n, ic, oc = c["n"], c["ic"], c["oc"]
    kh, kw, oh, ow = c["kh"], c["kw"], c["oh"], c["ow"]
    geo = (kh, kw, c["sh"], c["sw"], c["dh"], c["dw"], c["pt"], c["pl"], oh, ow)
    xf, fx, fw, wq = c["xfmt"], c["f_x"], c["f_w"], c["wq"]
    if c["dwm"]:
        # one channel at a time: the widened taps of channel m times its weights
        if xf == XI16:
            xs = c["x"].astype(np.int64)
            dmx = 0
        else:
            dl = np.zeros_like(c["x"]) if xf == XI8 else np.repeat(c["d"], 32, axis=1)[:, :ic]
            xs = c["x"].astype(np.int64) << (s8.DELTA_MAX - dl)
            dmx = s8.DELTA_MAX
        cols = im2col(xs, *geo, pad=c["xpad"])                             # [N, OH, OW, kh, kw, C]
        acc = np.einsum("nyxabc,cab->ncyx", cols, wq.reshape(oc, kh, kw))
        g = fx + dmx + np.asarray(fw, dtype=np.int64)
        return s8.wrap(acc + c["bias"][None, :, None, None]), g
    if xf == XI16:
        cols = im2col(c["x"].astype(np.int64), *geo, pad=0)
        k = cols.reshape(n * oh * ow, kh * kw * ic)
        wk = wq.transpose(2, 3, 1, 0).reshape(kh * kw * ic, oc)
        acc, g = s8.matmul_w8a16(k, fx, wk, fw, bias_acc=c["bias"])
    else:
        # K = (kh, kw, C padded to whole blocks): a block is 32 channels of one tap
        nb = (ic + 31) // 32
        cp = nb * 32
        xq = np.zeros((n, cp) + c["x"].shape[2:], dtype=np.int64)
        xq[:, :ic] = c["x"]
        pad_q = c["xpad"] >> s8.DELTA_MAX                                   # the stored value
        cols = im2col(xq, *geo, pad=pad_q)
        if xf == XI8B:
            dq = np.repeat(c["d"], 32, axis=1)                             # [N, cp, H, W]
            dcols = im2col(dq, *geo, pad=0)[..., ::32]                     # [N, OH, OW, kh, kw, nb]
            xd = dcols.reshape(n * oh * ow, kh * kw * nb)
        else:
            xd = 0
        wk = np.zeros((kh, kw, cp, oc), dtype=np.int64)
        wk[:, :, :ic] = wq.transpose(2, 3, 1, 0)
        acc, g = s8.matmul(cols.reshape(n * oh * ow, kh * kw * cp), fx, xd,
                           wk.reshape(kh * kw * cp, oc), fw, bias_acc=c["bias"])
    return acc.reshape(n, oh, ow, oc).transpose(0, 3, 1, 2), g


def build_case(rng, label, n=1, ic=16, h=8, w=8, oc=16, k=3, s=1, d=1, p=None, dwm=False,
               xfmt=XI8B, y16=False, unsigned=False, ypat=None, raw=False, yblk=False,
               ycblk=False):
    kh, kw = (k, k) if isinstance(k, int) else k
    sh, sw = (s, s) if isinstance(s, int) else s
    dh, dw = (d, d) if isinstance(d, int) else d
    if p is None:
        p = ((kh - 1) * dh // 2, (kw - 1) * dw // 2)
    pt, pl = (p, p) if isinstance(p, int) else p
    oh, ow = out_dim(h, pt, pt, kh, dh, sh), out_dim(w, pl, pl, kw, dw, sw)
    if dwm:
        ic = oc
    c = dict(label=label, n=n, ic=ic, h=h, w=w, oc=oc, kh=kh, kw=kw, sh=sh, sw=sw, dh=dh, dw=dw,
             pt=pt, pl=pl, oh=oh, ow=ow, dwm=int(dwm), xfmt=xfmt, y16=y16, xpad=0, ypat=ypat,
             yblk=yblk, ycblk=ycblk)
    lo, hi = (-32768, 32767) if y16 else (-128, 127)
    taps = kh * kw * (1 if dwm else ic)
    if raw:
        c["wq"] = rng.integers(-127, 128, size=(oc, 1 if dwm else ic, kh, kw))
        c["f_w"] = np.zeros(oc, dtype=np.int64)
        c["f_x"] = 0
        if xfmt == XI16:
            c["x"] = rng.integers(-32768, 32768, size=(n, ic, h, w))
        else:
            c["x"] = rng.integers(-128, 128, size=(n, ic, h, w))
            if xfmt == XI8B:
                c["d"] = rng.integers(0, 8, size=(n, (ic + 31) // 32, h, w))
        c["bias"] = rng.integers(-2 ** 31, 2 ** 31, size=oc)
        acc, g = conv_spec(c)
        shift = np.arange(oc) % 40
        c["shift"] = shift
        c["y"] = np.clip(s8.rne_shr(acc, shift[None, :, None, None]), lo, hi)
        return c
    wf = rng.standard_normal((oc, 1 if dwm else ic, kh, kw)) * (0.6 / np.sqrt(taps)) \
        * rng.uniform(0.3, 3.0, size=(oc, 1, 1, 1))
    c["wq"], c["f_w"] = s8.encode_weights(wf.reshape(oc, -1), axis=0)
    c["wq"] = c["wq"].reshape(wf.shape)
    xf = rng.standard_normal((n, ic, h, w)) * np.exp(rng.standard_normal((n, ic, 1, 1)) * 0.7)
    if unsigned:
        xf = np.abs(xf)
    amax = float(np.abs(xf).max())
    off = np.zeros(oc, dtype=np.int64)
    if xfmt == XI16:
        c["f_x"] = s8.base_exponent(amax) + 8
        c["x"] = np.clip(s8.rne_float(xf * 2.0 ** c["f_x"]), -32768, 32767)
        xv = c["x"] * 2.0 ** -c["f_x"]
    elif xfmt == XI8B:
        c["f_x"] = s8.base_exponent(amax)
        nb = (ic + 31) // 32
        xp = np.zeros((n, nb * 32, h, w))
        xp[:, :ic] = xf
        q, dd = s8.block_round_float(xp.transpose(0, 2, 3, 1), c["f_x"])   # blocks along channels
        c["x"] = q.transpose(0, 3, 1, 2)[:, :ic]
        c["d"] = dd.transpose(0, 3, 1, 2)                                  # [N, nb, H, W]
        xv = s8.block_value(q, c["f_x"], dd).transpose(0, 3, 1, 2)[:, :ic]
    else:
        c["f_x"] = s8.base_exponent(amax)
        if unsigned:                                    # u in [0, 255] stored as u - 128
            c["f_x"] += 1
            u = np.clip(s8.rne_float(xf * 2.0 ** c["f_x"]), 0, 255)
            c["x"] = s8.to_offset(u)
            c["xpad"] = XPAD_OFFSET
            off = (s8.U8_OFFSET * c["wq"].reshape(oc, -1).sum(axis=1)) << s8.DELTA_MAX
            xv = u * 2.0 ** -c["f_x"]
        else:
            c["x"] = np.clip(s8.rne_float(xf * 2.0 ** c["f_x"]), -128, 127)
            xv = c["x"] * 2.0 ** -c["f_x"]
    # the float output, for the output exponent; a float bias at the accumulator's grid
    g0 = c["f_x"] + (0 if xfmt == XI16 else s8.DELTA_MAX) + np.asarray(c["f_w"], dtype=np.int64)
    bf = rng.standard_normal(oc) * 0.2
    c["bias"] = s8.bias_raw(bf, g0) + off
    c["shift"] = np.zeros(oc, dtype=np.int64)
    acc, g = conv_spec(c)
    yf = np.abs(acc * 2.0 ** -np.asarray(g, dtype=np.float64)[None, :, None, None]).max()
    f_out = s8.base_exponent(float(yf)) + (8 if y16 else 0)
    shift = np.asarray(g, dtype=np.int64) - f_out
    if shift.min() < 0:
        f_out += int(shift.min())
        shift = np.asarray(g, dtype=np.int64) - f_out
    c["shift"] = shift
    if ycblk:                                  # blocks of 32 channels per pixel
        if shift.min() < 8:
            raise ValueError(f"{label}: a blocked y needs shifts >= 8")
        nb = (oc + 31) // 32                   # a short last block: zero accumulators fit at any d
        ap = np.zeros((n, nb * 32, oh, ow), dtype=np.int64)
        ap[:, :oc] = acc
        gp = np.full(nb * 32, f_out + 8, dtype=np.int64)
        gp[:oc] = g
        q, dd = s8.requant_blocked(ap.transpose(0, 2, 3, 1), gp, f_out)
        c["y"] = q.transpose(0, 3, 1, 2)[:, :oc]
        c["dy"] = dd.transpose(0, 3, 1, 2)     # [N, nb, H, W]
        return c
    if yblk:                                   # blocks of 32 pixels per channel
        if (oh * ow) % 32 or shift.min() < 8:
            raise ValueError(f"{label}: a blocked y needs whole blocks and shifts >= 8")
        q, dd = s8.requant_blocked(acc.reshape(n, oc, oh * ow), np.asarray(g)[None, :, None], f_out)
        c["y"], c["dy"] = q.reshape(n, oc, oh, ow), dd
        return c
    c["y"] = s8.requant(acc, np.asarray(g)[None, :, None, None], f_out, lo, hi)
    return c


def build(rng):
    cs = []
    a = cs.append
    a(build_case(rng, "3x3_i8b_16_16", ic=16, oc=16, h=8, w=8))
    a(build_case(rng, "3x3_i16x_stem_3_32", ic=3, oc=32, h=12, w=12, xfmt=XI16))
    a(build_case(rng, "1x1_i8_64_32_y16", ic=64, oc=32, h=7, w=7, k=1, xfmt=XI8, y16=True))
    a(build_case(rng, "3x3s2_i8b_24_40", ic=24, oc=40, h=9, w=11, s=2))
    a(build_case(rng, "dw3x3_i8_40", oc=40, h=10, w=9, dwm=True, xfmt=XI8))
    a(build_case(rng, "dw5x5s2_i8b_20", oc=20, h=11, w=13, k=5, s=2, dwm=True))
    a(build_case(rng, "7x7s2_i16x_stem_3_16", ic=3, oc=16, h=20, w=18, k=7, s=2, xfmt=XI16))
    a(build_case(rng, "3x3_i8_unsigned_pad", ic=16, oc=16, h=7, w=7, xfmt=XI8, unsigned=True))
    a(build_case(rng, "3x3d2_i8b_y16", ic=16, oc=16, h=10, w=10, d=2, y16=True))
    a(build_case(rng, "mm_on_conv_1x4", ic=8, oc=48, h=3, w=32, k=(1, 4), s=(1, 4), p=0, xfmt=XI8,
                 y16=True))
    a(build_case(rng, "batch2_3x3_i8b", n=2, ic=20, oc=24, h=6, w=6))
    a(build_case(rng, "wide_owtiles_i8b", ic=16, oc=16, h=5, w=100))
    a(build_case(rng, "mgroups_1x1_16_80", ic=16, oc=80, h=4, w=5, k=1))
    a(build_case(rng, "dw7x7_i8b_n_pos49", oc=16, h=9, w=9, k=7, dwm=True))
    a(build_case(rng, "1x1_i8b_70_33", ic=70, oc=33, h=3, w=6, k=1))
    a(build_case(rng, "ypat_1x1_y16", ic=16, oc=32, h=1, w=20, k=1, xfmt=XI8, y16=True,
                 ypat=(64, 16, 24)))
    # blocked y along pixels: the attention's P.V (a MatMul on ConvKernel, the
    # probabilities blocked along the keys), merged into [T][H*HD] by the y pattern
    a(build_case(rng, "pv_mm_on_conv_yblk", ic=16, oc=32, h=1, w=256, k=(1, 4), s=(1, 4), p=0,
                 yblk=True))
    a(build_case(rng, "pv_merge_ypat_yblk", ic=16, oc=32, h=1, w=256, k=(1, 4), s=(1, 4), p=0,
                 yblk=True, ypat=(128, 16, 64)))
    a(build_case(rng, "3x3_i8b_yblk_w32", ic=24, oc=20, h=3, w=32, yblk=True))
    a(build_case(rng, "1x1_i8_yblk_two_segments", ic=16, oc=17, h=10, w=32, k=1, xfmt=XI8, yblk=True))
    a(build_case(rng, "raw_shifts_i8", ic=16, oc=40, h=3, w=5, k=1, xfmt=XI8, raw=True))
    a(build_case(rng, "raw_shifts_i8b_y16", ic=40, oc=40, h=2, w=3, k=3, y16=True, raw=True))
    a(build_case(rng, "raw_shifts_i16x", ic=8, oc=40, h=3, w=4, k=1, xfmt=XI16, y16=True, raw=True))
    # blocked y along channels (a CNN conv that only convs read): pairs of
    # m-tiles, a lone last tile and a short last block, depthwise, segments
    a(build_case(rng, "3x3_i8b_ycblk_32_64", ic=32, oc=64, h=8, w=8, ycblk=True))
    a(build_case(rng, "1x1_i8b_ycblk_40_short_block", ic=24, oc=40, h=5, w=7, k=1, ycblk=True))
    a(build_case(rng, "dw3x3_i8b_ycblk_48", oc=48, h=10, w=9, dwm=True, ycblk=True))
    a(build_case(rng, "3x3_i8_ycblk_24_segments", ic=16, oc=24, h=20, w=24, xfmt=XI8, ycblk=True))
    a(build_case(rng, "batch2_3x3s2_i8b_ycblk_36", n=2, ic=20, oc=36, h=9, w=9, s=2, ycblk=True))
    return cs


# ------------------------------------------------------------------ files
def hexlines(b):
    b = np.asarray(b, dtype=np.uint8).reshape(-1)
    return "".join(bytes(b[i:i + 16]).hex() + "\n" for i in range(0, len(b), 16))


def emit(cases):
    man = ["# idx batch in_ch in_h in_w out_ch out_h out_w kh kw sh sw dh dw pt pl fmt is_dw "
           "y_cs y_cn y_gs xpad label (scripts/gen_fixtures.py)"]
    files = {}
    for idx, c in enumerate(cases):
        fmt = c["xfmt"] | (4 if c["y16"] else 0) | (8 if c["yblk"] else 0) | (16 if c["ycblk"] else 0)
        xb, yb = (2 if c["xfmt"] == XI16 else 1), (2 if c["y16"] else 1)
        x = (c["x"].astype(np.int64).reshape(-1) & (0xFFFF if xb == 2 else 0xFF)).astype(
            np.uint16 if xb == 2 else np.uint8).view(np.uint8)
        pre = f"test_{idx:02d}_"
        files[pre + "x.hex"] = hexlines(x)
        if c["xfmt"] == XI8B:
            files[pre + "d.hex"] = hexlines(c["d"].astype(np.uint8).reshape(-1))
        files[pre + "w.hex"] = hexlines(w_image(c["wq"], c["dwm"], c["kh"], c["kw"]))
        files[pre + "b.hex"] = hexlines(records(c["bias"], c["shift"]))
        # y: dense NCHW (the job writes it with its y channel pattern)
        yv = c["y"].astype(np.int64).reshape(-1)
        ycs, ycn, ygs = c["ypat"] or (0, 0, 0)
        yby = (yv & (0xFFFF if yb == 2 else 0xFF)).astype(np.uint16 if yb == 2 else np.uint8).view(np.uint8)
        files[pre + "y.hex"] = hexlines(yby)
        if c["yblk"] or c["ycblk"]:
            files[pre + "dy.hex"] = hexlines(c["dy"].astype(np.uint8).reshape(-1))
        man.append(" ".join(str(v) for v in (
            idx, c["n"], c["ic"], c["h"], c["w"], c["oc"], c["oh"], c["ow"], c["kh"], c["kw"],
            c["sh"], c["sw"], c["dh"], c["dw"], c["pt"], c["pl"], fmt, c["dwm"], ycs, ycn, ygs,
            c["xpad"], c["label"])))
    files["manifest.txt"] = "\n".join(man) + "\n"
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true",
                    help="compare with the files in --out instead of writing them")
    a = ap.parse_args(argv)
    files = emit(build(np.random.default_rng(2026_11_24)))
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
    print(f"{len(files) - 1} files, {sum(1 for f in files if f.endswith('_y.hex'))} cases -> {a.out}")


if __name__ == "__main__":
    main()
