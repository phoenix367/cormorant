#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Writes ConvKernel8's RTL fixtures from the Python specification
(inference-scheduler/src/int8_spec.py; doc/plans/INT8_PLAN.md §10.3):
hw/test_data/conv_i8_test_data/manifest.txt + test_NN_{x,d,w,b,y}.hex — the DDR
images of a job's regions (x, the δ plane of a blocked x, the int8 weights in
their layout — or int16 weights, fmt b5, INT8_PLAN §11.5 — the per-channel parameter
records) and y as int8_spec computes it:
``matmul`` / ``matmul_w8a16`` over the im2col (blocks of 32 channels per tap; int16
weights read as ``w16_operand``),
``requant`` per output channel (blocked int8 weights, fmt b6, INT8_PLAN §11.11:
``matmul_wblk``, their δ plane in wd.hex [out_ch][wblk_blocks]) — or, for a y blocked
along pixels (fmt b3),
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
channels, b5 conv weights int16, b6 conv weights int8 blocked; xpad the widened
padding value; y.hex holds y dense NCHW, the job writes it with the y channel
pattern y_cs / y_cn / y_gs when they are set).

Most cases are layers as the studies build them — float weights through
encode_weights, the input through block_round_float (blocks of 32 channels
per pixel), the output exponent from the result's range, shift = g - f_out —
and one is raw integers: every shift 0..39, ties, saturation.  The int16-weight
cases (P4: an LLM linear in swapped roles, the activation the conv weight at one
exponent) plant the operand rule's corners among the weights (saturation, a low
byte 0x80).  The blocked-weight cases (P4 with an int8 A: the activation blocked along K
the conv weight) are built as P4 builds them (``build_p4a8``: the LLM weight's image as x,
blocked by feature, one record shift S + 7) and checked in the generator against
``matmul_ablk``, the linear's own arithmetic; the others are convs whose weight rows are
blocked (block_round_float along the layout's rows), plus raw ones at the shifts' extremes.
The int16 weights rounded on load (fmt b5 + b6, INT8_PLAN §11.11 step 3: ``w16blk_round``
per block of two layout words, no δ plane) are P4 with an int16 A (``build_p4w16b``, one
record shift S - 1, checked against ``matmul_w16blk``) and raw convs (``build_wbr_raw``:
per-block magnitudes, the rule's thresholds, ties and -32768 planted, padded lanes).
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
# int16 conv weights: the operand rule's corners (int8_spec.w16_operand: saturation to
# ±32 639, a low byte 0x80 read one higher)
W16_CORNERS = np.array([-32768, -32767, -32641, -32640, -32639, -32638, -32513,
                        32767, 32766, 32641, 32640, 32639, 32638, 32513,
                        -384, -128, 128, 384, 0x7F80, -0x7F80, 0x4080, -0x4080, 0, 1, -1])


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


def w_image16(wq, kh, kw):
    """the int16 weight image (fmt b5): the standard layout [oc][ic_tiles][kh][kw][16] of
    2-byte little-endian elements — two 16-byte words a position, lanes 0-7 then 8-15."""
    oc, ic = wq.shape[:2]
    nt = (ic + 15) // 16
    img = np.zeros((oc, nt * 16, kh, kw), dtype=np.int64)
    img[:, :ic] = wq
    img = img.reshape(oc, nt, 16, kh, kw).transpose(0, 1, 3, 4, 2)
    return (img.reshape(-1) & 0xFFFF).astype("<u2").view(np.uint8)


def plant_corners(rng, wq, frac):
    """a fraction of the int16 weights replaced by the operand rule's corners and values
    with a low byte 0x80."""
    w = wq.copy().reshape(-1)
    k = max(len(W16_CORNERS), int(frac * w.size))
    pos = rng.choice(w.size, size=min(k, w.size), replace=False)
    vals = rng.choice(W16_CORNERS, size=len(pos))
    half = rng.integers(0, 2, size=len(pos)) == 1             # half of them: any byte, then 0x80
    vals[half] = (rng.integers(-128, 128, size=int(half.sum())) << 8) | 0x80
    vals[:len(W16_CORNERS)] = W16_CORNERS                       # every corner at least once
    w[pos] = vals
    return w.reshape(wq.shape)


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
        if c.get("w16"):
            # int16 conv weights as the kernel reads them; matmul stays exact in float64
            # (every partial sum below K * 2^14 * 2^15 < 2^53)
            assert kh * kw * cp < 1 << 24
            wk = s8.w16_operand(wk)
        if c.get("wblk"):
            # blocked int8 weights: each weight's block shift from its channel's δ row
            # (wblk_block_index: the layout's words in pairs); padded channels 0
            bi = s8.wblk_block_index(ic, kh, kw)                           # [ic, kh, kw]
            wdk = np.zeros((kh, kw, cp, oc), dtype=np.int64)
            wdk[:, :, :ic] = np.asarray(c["wd"], dtype=np.int64)[:, bi].transpose(2, 3, 1, 0)
            acc, g = s8.matmul_wblk(cols.reshape(n * oh * ow, kh * kw * cp), fx, xd,
                                    wk.reshape(kh * kw * cp, oc), fw, wdk.reshape(kh * kw * cp, oc),
                                    bias_acc=c["bias"])
            return acc.reshape(n, oh, ow, oc).transpose(0, 3, 1, 2), g
        acc, g = s8.matmul(cols.reshape(n * oh * ow, kh * kw * cp), fx, xd,
                           wk.reshape(kh * kw * cp, oc), fw, bias_acc=c["bias"])
    return acc.reshape(n, oh, ow, oc).transpose(0, 3, 1, 2), g


def build_case(rng, label, n=1, ic=16, h=8, w=8, oc=16, k=3, s=1, d=1, p=None, dwm=False,
               xfmt=XI8B, y16=False, unsigned=False, ypat=None, raw=False, yblk=False,
               ycblk=False, w16=False, corners=0.03, xpad=None, ow=None, wblk=False, extremes=False):
    kh, kw = (k, k) if isinstance(k, int) else k
    sh, sw = (s, s) if isinstance(s, int) else s
    dh, dw = (d, d) if isinstance(d, int) else d
    if p is None:
        p = ((kh - 1) * dh // 2, (kw - 1) * dw // 2)
    pt, pl = (p, p) if isinstance(p, int) else p
    oh, owd = out_dim(h, pt, pt, kh, dh, sh), out_dim(w, pl, pl, kw, dw, sw)
    if ow is None:
        ow = owd
    elif not 1 <= ow <= owd:                   # fewer output columns than the input row holds
        raise ValueError(f"{label}: out_w {ow} beyond {owd}")
    if dwm:
        ic = oc
    c = dict(label=label, n=n, ic=ic, h=h, w=w, oc=oc, kh=kh, kw=kw, sh=sh, sw=sw, dh=dh, dw=dw,
             pt=pt, pl=pl, oh=oh, ow=ow, dwm=int(dwm), xfmt=xfmt, y16=y16, xpad=0, ypat=ypat,
             yblk=yblk, ycblk=ycblk, w16=w16, wblk=wblk)
    if w16 and (dwm or xfmt == XI16 or kh * kw > 32 or unsigned):
        # (an offset x's 128 * sum(w) * 2^7 would not fit the int32 bias)
        raise ValueError(f"{label}: int16 weights need a signed int8 x, a standard conv, kh * kw <= 32")
    if wblk and (dwm or w16 or xfmt == XI16 or kh * kw > 16 or unsigned):
        # (an offset x's 128 * sum(w') * 2^7 would not fit the int32 bias)
        raise ValueError(f"{label}: blocked weights need int8 ones, a signed int8 x, a standard conv, "
                         f"kh * kw <= 16")
    if wblk:
        nbw = s8.wblk_blocks(ic, kh, kw)
    if xpad is not None:                       # an int8 x's padding byte, widened (raw cases)
        c["xpad"] = int(xpad)
    lo, hi = (-32768, 32767) if y16 else (-128, 127)
    taps = kh * kw * (1 if dwm else ic)
    if raw and w16:                            # full-range int16 weights, the corners planted
        c["wq"] = plant_corners(rng, rng.integers(-32768, 32768, size=(oc, ic, kh, kw)), corners)
    elif raw and wblk:                         # [-128, 127], -128 read as -127
        c["wq"] = rng.integers(-128, 128, size=(oc, ic, kh, kw))
        c["wd"] = rng.integers(0, 8, size=(oc, nbw))
        if extremes:                           # the combined shift's ends: codes 0, 7 and 14
            c["wq"] = rng.choice(np.array([-128, -127, 127, -126, 126, 0, 1, -1]), size=c["wq"].shape)
            c["wd"] = 7 * rng.integers(0, 2, size=(oc, nbw))
    elif raw:
        c["wq"] = rng.integers(-127, 128, size=(oc, 1 if dwm else ic, kh, kw))
    if raw:
        c["f_w"] = np.zeros(oc, dtype=np.int64)
        c["f_x"] = 0
        if xfmt == XI16:
            c["x"] = rng.integers(-32768, 32768, size=(n, ic, h, w))
        else:
            c["x"] = rng.integers(-128, 128, size=(n, ic, h, w))
            if extremes:
                c["x"] = rng.choice(np.array([-128, 127, -127, 0]), size=c["x"].shape)
            if xfmt == XI8B:
                c["d"] = rng.integers(0, 8, size=(n, (ic + 31) // 32, h, w))
                if extremes:
                    c["d"] = 7 * rng.integers(0, 2, size=c["d"].shape)
        c["bias"] = rng.integers(-2 ** 31, 2 ** 31, size=oc)
        acc, g = conv_spec(c)
        shift = np.arange(oc) % 40
        c["shift"] = shift
        c["y"] = np.clip(s8.rne_shr(acc, shift[None, :, None, None]), lo, hi)
        return c
    wf = rng.standard_normal((oc, 1 if dwm else ic, kh, kw)) * (0.6 / np.sqrt(taps)) \
        * rng.uniform(0.3, 3.0, size=(oc, 1, 1, 1))
    if w16:
        # P4's conv weight: an int16 activation at one exponent (the producers' e16), the
        # corners planted
        fw0 = s8.base_exponent(float(np.abs(wf).max())) + 8
        c["wq"] = plant_corners(rng, np.clip(s8.rne_float(wf * 2.0 ** fw0), -32768, 32767), corners)
        c["f_w"] = np.full(oc, fw0, dtype=np.int64)
    elif wblk:
        # an output channel's row in the layout ([ic_tiles][kh][kw][16], zero lanes past
        # ic) blocked by 32 bytes at the channel's base exponent: block_round_float
        nt = (ic + 15) // 16
        row = np.zeros((oc, nt * 16, kh, kw))
        row[:, :ic] = wf
        row = row.reshape(oc, nt, 16, kh, kw).transpose(0, 1, 3, 4, 2).reshape(oc, -1)
        row = np.concatenate([row, np.zeros((oc, nbw * 32 - row.shape[1]))], axis=1)
        c["f_w"] = np.array([s8.base_exponent(float(np.abs(r).max())) for r in row], dtype=np.int64)
        q, dd = s8.block_round_float(row * np.exp2(c["f_w"] - c["f_w"].max())[:, None], int(c["f_w"].max()))
        q = q[:, :nt * 16 * kh * kw].reshape(oc, nt, kh, kw, 16).transpose(0, 1, 4, 2, 3)
        c["wq"] = q.reshape(oc, nt * 16, kh, kw)[:, :ic]
        c["wd"] = dd                                                    # [oc, nbw]
    else:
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
    g0 = c["f_x"] + (0 if xfmt == XI16 else s8.DELTA_MAX) + np.asarray(c["f_w"], dtype=np.int64) + \
        (s8.DELTA_MAX if wblk else 0)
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


def build_p4a8(rng, label, K, N, M, kw, out_w=32, y16=True, plant=0.01):
    """P4 with an int8 A (fmt b6, INT8_PLAN §11.11): C[N][M] = A[N][K] B[K][M] as
    matmul_conv8 maps it onto ConvKernel8 — A (a normed activation, blocked along K:
    block_round_float, a few -128 planted) the conv weights, its δ plane [N][ceil(K / 32)];
    x the image of B (an LLM weight, int8 per column: encode_weights) of kernel width kw,
    blocked by feature (δ_j = 7 - (S - sh_j)); one record shift S + 7.  The kernel's
    arithmetic (conv_spec: matmul_wblk) is checked here against the linear's own
    (matmul_ablk at each column's exponent)."""
    if K % (16 * kw) or M % out_w:
        raise ValueError(f"{label}: K % (16 kw) and M % out_w must be 0")
    ic, oh = K // kw, M // out_w
    nb = -(-K // 32)
    bf = rng.standard_normal((K, M)) / np.sqrt(K) * rng.uniform(0.3, 3.0, size=(1, M))
    bq, fw = s8.encode_weights(bf, axis=1)                              # [K, M], f_w [M]
    af = rng.standard_normal((N, K)) * np.exp(rng.standard_normal((N, 1)) * 0.5)
    af[rng.random((N, K)) < 0.01] *= 12.0                               # outliers: blocks at d = 0
    fa = s8.base_exponent(float(np.abs(af).max()))
    ap = np.zeros((N, nb * 32))
    ap[:, :K] = af
    aq, ad = s8.block_round_float(ap, fa)                               # blocks of 32 along K
    aq = aq[:, :K]
    pos = rng.random((N, K)) < plant                                    # -128: read as -127
    aq[pos] = -128
    # the output exponents: the float result's, a spread of the shifts within 7 (coarser
    # outputs where needed, as the scheduler's plan requires)
    cf = (aq * np.exp2(-(fa + np.repeat(ad, 32, axis=1)[:, :K]))) @ (bq * np.exp2(-fw)[None, :])
    fo = np.array([s8.base_exponent(float(v)) for v in np.abs(cf).max(axis=0)]) + (8 if y16 else 0)
    sh = fa + fw - fo
    S = int(sh.max())
    sh = np.maximum(sh, S - 7)
    fo = fa + fw - sh
    delta = 7 - (S - sh)                                                # x's δ per feature
    if not 0 <= S + 7 <= 39:
        raise ValueError(f"{label}: the record shift {S + 7} is out of range")
    # x: x[c][r][jl kw + t] = B[k][j], k = (c // 16) 16 kw + 16 t + c % 16, j = r out_w + jl
    c_ = np.arange(ic)[:, None]
    t_ = np.arange(kw)[None, :]
    kk = (c_ // 16) * 16 * kw + 16 * t_ + c_ % 16                       # [ic, kw]
    xb = bq[kk]                                                         # [ic, kw, M]
    x = xb.reshape(ic, kw, oh, out_w).transpose(0, 2, 3, 1).reshape(1, ic, oh, out_w * kw)
    dpix = np.repeat(delta.reshape(oh, out_w), kw, axis=1)              # [oh, in_w]
    d = np.broadcast_to(dpix, (1, (ic + 31) // 32, oh, out_w * kw)).copy()
    c = dict(label=label, n=1, ic=ic, h=oh, w=out_w * kw, oc=N, kh=1, kw=kw, sh=1, sw=kw, dh=1, dw=1,
             pt=0, pl=0, oh=oh, ow=out_w, dwm=0, xfmt=XI8B, y16=y16, xpad=0, ypat=None, yblk=False,
             ycblk=False, w16=False, wblk=True)
    c["x"], c["d"], c["f_x"] = x, d, 0
    c["wq"] = aq[:, kk][:, :, None, :]                                  # [N, ic, 1, kw]: A's layout
    c["wd"], c["f_w"] = ad, np.zeros(N, dtype=np.int64)
    c["bias"] = np.zeros(N, dtype=np.int64)
    c["shift"] = np.full(N, S + 7, dtype=np.int64)
    lo, hi = (-32768, 32767) if y16 else (-128, 127)
    acc, _g = conv_spec(c)                                              # [1, N, oh, out_w]
    c["y"] = np.clip(s8.rne_shr(acc, S + 7), lo, hi)
    acc2, g2 = s8.matmul_ablk(aq, fa, ad, bq, fw)                       # [N, M] at g2 [M]
    y2 = s8.requant(acc2, g2[None, :], fo[None, :], lo, hi)
    if not np.array_equal(c["y"].reshape(N, M), y2):
        raise AssertionError(f"{label}: the kernel's arithmetic differs from matmul_ablk")
    if (s8.ablk_acc_bound(bq, delta) >= 1 << (s8.ACC_BITS - 1)).any():
        raise AssertionError(f"{label}: the accumulator may wrap")
    return c


def wbr_round(c, w16):
    """A conv's int16 weights [oc, ic, kh, kw] rounded on load as the kernel rounds them
    (int8_spec.w16blk_round over each channel's layout row, zero lanes past ic, blocks of
    two words): c["wq"] (int8, [-127, 127]) and c["wd"] (each block's d), the wblk path of
    conv_spec; c["w16v"] the stored int16 values."""
    oc, ic, kh, kw = w16.shape
    nt = (ic + 15) // 16
    row = np.zeros((oc, nt * 16, kh, kw), dtype=np.int64)
    row[:, :ic] = w16
    row = row.reshape(oc, nt, 16, kh, kw).transpose(0, 1, 3, 4, 2).reshape(oc, -1)
    q, d = s8.w16blk_round(row)
    q = q.reshape(oc, nt, kh, kw, 16).transpose(0, 1, 4, 2, 3).reshape(oc, nt * 16, kh, kw)[:, :ic]
    if d.shape[1] != s8.wblk_blocks(ic, kh, kw):
        raise AssertionError("w16blk_round's blocks differ from the layout's")
    c["w16v"], c["wq"], c["wd"] = w16, q, d


def wbr_values(rng, shape, frac=0.08):
    """int16 values for rounding on load: rows at assorted magnitudes (a right shift of
    0..15 per 32 of the last axis), a fraction at the rule's corners: each shift's threshold
    and one past it, -32768, ties at each shift."""
    v = rng.integers(-32768, 32768, size=shape) >> rng.integers(0, 16, size=shape[:-1] + (-(-shape[-1] // 32),)) \
        .repeat(32, axis=-1)[..., :shape[-1]]
    th = [255 * (1 << (7 - d)) - 1 for d in range(8)]
    corners = np.array(th + [-t for t in th] + [min(t + 1, 32767) for t in th] + [-32768, 32767] +
                       [((2 * j + 1) << (7 - d)) * sg for d in range(1, 8) for j in (3, 60) for sg in (1, -1)])
    flat = v.reshape(-1)
    pos = rng.choice(flat.size, size=max(1, int(frac * flat.size)), replace=False)
    flat[pos] = rng.choice(corners, size=pos.size)
    return flat.reshape(shape)


def build_wbr_raw(rng, label, n=1, ic=16, h=6, w=6, oc=16, k=3, s=1, p=None, xfmt=XI8B, y16=False):
    """A raw conv (every shift 0..39) with int16 weights rounded on load (fmt b5 + b6)."""
    c = build_case(rng, label, n=n, ic=ic, h=h, w=w, oc=oc, k=k, s=s, p=p, xfmt=xfmt, y16=y16, raw=True)
    wbr_round(c, wbr_values(rng, (c["oc"], c["ic"], c["kh"], c["kw"])))
    c["wbr"] = c["wblk"] = True
    if c["kh"] * c["kw"] > 16 or xfmt == XI16:
        raise ValueError(f"{label}: rounding on load needs an int8 x and kh * kw <= 16")
    lo, hi = (-32768, 32767) if y16 else (-128, 127)
    acc, _g = conv_spec(c)
    c["y"] = np.clip(s8.rne_shr(acc, c["shift"][None, :, None, None]), lo, hi)
    return c


def build_p4w16b(rng, label, K, N, M, kw, out_w=32, y16=True):
    """P4 with an int16 A rounded on load (fmt b5 + b6, INT8_PLAN §11.11 step 3): as
    build_p4a8, but A is an int16 activation at one exponent e (the corners planted) in the
    int16 layout; the kernel rounds each block of 32 along K (w16blk_round) and multiplies
    at the base e - 8, so the record shift is S - 1 (S = max_j e + f_w - f_out).  Checked
    against the linear's own arithmetic, matmul_w16blk at each column's exponent."""
    if K % (16 * kw) or M % out_w:
        raise ValueError(f"{label}: K % (16 kw) and M % out_w must be 0")
    ic, oh = K // kw, M // out_w
    bf = rng.standard_normal((K, M)) / np.sqrt(K) * rng.uniform(0.3, 3.0, size=(1, M))
    bq, fw = s8.encode_weights(bf, axis=1)
    af = rng.standard_normal((N, K)) * np.exp(rng.standard_normal((N, 1)) * 0.5)
    af[rng.random((N, K)) < 0.01] *= 12.0
    e = s8.base_exponent(float(np.abs(af).max())) + 8
    a16 = np.clip(s8.rne_float(af * 2.0 ** e), -32768, 32767).astype(np.int64)
    pl = rng.random((N, K)) < 0.03
    a16[pl] = wbr_values(rng, (int(pl.sum()),), frac=1.0)
    cf = (a16 * 2.0 ** -e) @ (bq * np.exp2(-fw)[None, :])
    fo = np.array([s8.base_exponent(float(v)) for v in np.abs(cf).max(axis=0)]) + (8 if y16 else 0)
    sh = e + fw - fo
    S = int(sh.max())
    sh = np.maximum(sh, S - 7)
    fo = e + fw - sh
    delta = 7 - (S - sh)
    if not 1 <= S <= 40:
        raise ValueError(f"{label}: the record shift {S - 1} is out of range")
    c_ = np.arange(ic)[:, None]
    t_ = np.arange(kw)[None, :]
    kk = (c_ // 16) * 16 * kw + 16 * t_ + c_ % 16                       # [ic, kw]
    x = bq[kk].reshape(ic, kw, oh, out_w).transpose(0, 2, 3, 1).reshape(1, ic, oh, out_w * kw)
    dpix = np.repeat(delta.reshape(oh, out_w), kw, axis=1)
    d = np.broadcast_to(dpix, (1, (ic + 31) // 32, oh, out_w * kw)).copy()
    c = dict(label=label, n=1, ic=ic, h=oh, w=out_w * kw, oc=N, kh=1, kw=kw, sh=1, sw=kw, dh=1, dw=1,
             pt=0, pl=0, oh=oh, ow=out_w, dwm=0, xfmt=XI8B, y16=y16, xpad=0, ypat=None, yblk=False,
             ycblk=False, w16=False, wblk=True, wbr=True)
    c["x"], c["d"], c["f_x"] = x, d, 0
    wbr_round(c, a16[:, kk][:, :, None, :])                             # [N, ic, 1, kw]: A's layout
    c["f_w"] = np.zeros(N, dtype=np.int64)
    c["bias"] = np.zeros(N, dtype=np.int64)
    c["shift"] = np.full(N, S - 1, dtype=np.int64)
    lo, hi = (-32768, 32767) if y16 else (-128, 127)
    acc, _g = conv_spec(c)
    c["y"] = np.clip(s8.rne_shr(acc, S - 1), lo, hi)
    acc2, g2 = s8.matmul_w16blk(a16, e, bq, fw)
    y2 = s8.requant(acc2, g2[None, :], fo[None, :], lo, hi)
    if not np.array_equal(c["y"].reshape(N, M), y2):
        raise AssertionError(f"{label}: the kernel's arithmetic differs from matmul_w16blk")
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
    # int16 conv weights (fmt b5, INT8_PLAN §11.5, P4): LLM linears in swapped roles —
    # the activation [T][K] the conv weight (out_ch = tokens), the LLM weight's image x
    # (in_ch = K / kw, a 1 x kw kernel at stride (1, kw)) — then a 3 x 3 conv with
    # padding, the longest window (30 taps) and raw integers (one with a padding value)
    a(build_case(rng, "p4_1x4_i8b_w16_y16_576", ic=144, oc=48, h=2, w=4 * 64, k=(1, 4), s=(1, 4),
                 p=0, y16=True, w16=True))
    a(build_case(rng, "p4_1x2_i8_w16_y8_128", ic=64, oc=16, h=3, w=2 * 96, k=(1, 2), s=(1, 2), p=0,
                 xfmt=XI8, w16=True))
    a(build_case(rng, "p4_1x1_i8b_w16_y8_96", ic=96, oc=64, h=4, w=80, k=1, p=0, w16=True))
    a(build_case(rng, "p4_1x4_i8_w16_y16_mgroups", ic=80, oc=72, h=2, w=4 * 48, k=(1, 4), s=(1, 4),
                 p=0, xfmt=XI8, y16=True, w16=True))
    a(build_case(rng, "p4_1x4_i8b_w16_yblk", ic=64, oc=24, h=2, w=4 * 64, k=(1, 4), s=(1, 4), p=0,
                 yblk=True, w16=True))
    a(build_case(rng, "3x3_i8b_w16_pad_40_20", ic=40, oc=20, h=9, w=10, w16=True))
    a(build_case(rng, "raw_3x3_i8b_w16_xpad", ic=20, oc=40, h=6, w=7, raw=True, w16=True,
                 xpad=-37 << 7))
    a(build_case(rng, "5x6_i8b_w16_n_pos30", ic=24, oc=20, h=9, w=10, k=(5, 6), y16=True, w16=True))
    a(build_case(rng, "raw_shifts_i8b_w16_y16", ic=40, oc=40, h=2, w=6, k=(1, 2), s=(1, 2), p=0,
                 y16=True, raw=True, w16=True, corners=0.1))
    a(build_case(rng, "raw_shifts_i8_w16", ic=32, oc=40, h=3, w=4, k=1, xfmt=XI8, raw=True, w16=True,
                 corners=0.1))
    # GEMVs in P4's roles (the decode linears, the LM head, P.V in decode): one to eight
    # output channels, 1 x kw at stride (1, kw), rows of whole words — the x stream
    # past the line buffer, int16 weights with their planes paired — M (= the output
    # plane) not a multiple of 32, a short last tile channel, a short last ow-tile, an
    # odd output row, varied δ (blocked x), the y modes
    a(build_case(rng, "gv_1x4_i8b_w16_y16_oc1_m120", ic=48, oc=1, h=3, w=4 * 40, k=(1, 4), s=(1, 4),
                 p=0, y16=True, w16=True))
    a(build_case(rng, "gv_1x4_i8_w16_y16_oc2_flat256", ic=64, oc=2, h=2, w=4 * 64, k=(1, 4), s=(1, 4),
                 p=0, xfmt=XI8, y16=True, w16=True))
    a(build_case(rng, "gv_1x2_i8b_w16_y8_oc4_ic40", ic=40, oc=4, h=5, w=2 * 24, k=(1, 2), s=(1, 2), p=0,
                 w16=True))
    a(build_case(rng, "gv_1x1_i8b_w16_y16_oc8", ic=32, oc=8, h=4, w=48, k=1, p=0, y16=True, w16=True))
    a(build_case(rng, "gv_1x4_i8b_w8_y16_oc1_m144", ic=48, oc=1, h=4, w=4 * 36, k=(1, 4), s=(1, 4), p=0,
                 y16=True))
    a(build_case(rng, "gv_1x4_i8_w8_y8_oc3", ic=32, oc=3, h=3, w=4 * 32, k=(1, 4), s=(1, 4), p=0,
                 xfmt=XI8))
    a(build_case(rng, "gv_1x4_i8b_w16_y16_oc4_owtiles", ic=16, oc=4, h=2, w=4 * 100, k=(1, 4),
                 s=(1, 4), p=0, y16=True, w16=True))
    a(build_case(rng, "gv_1x4_i8b_w16_y16_oc5_odd_row", ic=24, oc=5, h=3, w=48, k=(1, 4), s=(1, 4), p=0,
                 y16=True, w16=True, ow=11))
    a(build_case(rng, "gv_batch2_1x2_i8b_w16_y16_oc2", n=2, ic=32, oc=2, h=2, w=2 * 40, k=(1, 2),
                 s=(1, 2), p=0, y16=True, w16=True))
    a(build_case(rng, "gv_pv_1x1_i8_w16_y16_oc3_ypat", ic=64, oc=3, h=2, w=32, k=1, p=0, xfmt=XI8,
                 y16=True, w16=True, ypat=(80, 0, 0)))
    a(build_case(rng, "gv_1x2_i8b_w16_yblk_oc2", ic=32, oc=2, h=2, w=2 * 32, k=(1, 2), s=(1, 2), p=0,
                 yblk=True, w16=True))
    a(build_case(rng, "gv_1x4_i8b_w16_ycblk_oc8", ic=32, oc=8, h=2, w=4 * 24, k=(1, 4), s=(1, 4), p=0,
                 ycblk=True, w16=True))
    a(build_case(rng, "gv_raw_1x4_i8b_w16_y16_oc6", ic=40, oc=6, h=2, w=4 * 16, k=(1, 4), s=(1, 4), p=0,
                 y16=True, raw=True, w16=True, corners=0.1))
    a(build_case(rng, "gv_1x4_i8b_w8_y16_oc24_mtiles2", ic=32, oc=24, h=2, w=4 * 32, k=(1, 4),
                 s=(1, 4), p=0, y16=True))
    a(build_case(rng, "gv_1x4_i8_w16_y16_oc12_unpaired", ic=32, oc=12, h=2, w=4 * 32, k=(1, 4),
                 s=(1, 4), p=0, xfmt=XI8, y16=True, w16=True))
    # 32 input lanes (§11.10 step 2): a sweep takes a lane tile of two of the layout's
    # tiles — in_ch not a multiple of 32, a 16-channel (or shorter) last lane tile, an odd
    # tile count, a batch, the y pattern, an int16 x's two sweeps per lane tile, m-groups,
    # int16 weights paired and not, and GEMVs on the x stream with 33 runs a piece
    a(build_case(rng, "lt_3x3_i8b_48_32", ic=48, oc=32, h=8, w=8))
    a(build_case(rng, "lt_3x3_i8_unsigned_80_24_tiles5", ic=80, oc=24, h=7, w=9, xfmt=XI8,
                 unsigned=True))
    a(build_case(rng, "lt_1x1_i8b_96_40", ic=96, oc=40, h=5, w=6, k=1))
    a(build_case(rng, "lt_3x3s2_i8b_33_20", ic=33, oc=20, h=9, w=11, s=2))
    a(build_case(rng, "lt_batch2_3x3_i8b_56_20", n=2, ic=56, oc=20, h=6, w=7))
    a(build_case(rng, "lt_ypat_1x1_i8_y16_72", ic=72, oc=32, h=1, w=20, k=1, xfmt=XI8, y16=True,
                 ypat=(64, 16, 24)))
    a(build_case(rng, "lt_3x3_i16x_40_16", ic=40, oc=16, h=8, w=8, xfmt=XI16))
    a(build_case(rng, "lt_3x3_i8b_ycblk_40_48", ic=40, oc=48, h=6, w=6, ycblk=True))
    a(build_case(rng, "lt_mgroups_1x1_i8b_40_80", ic=40, oc=80, h=3, w=5, k=1))
    a(build_case(rng, "lt_3x3_i8b_w16_48_20", ic=48, oc=20, h=7, w=8, w16=True))
    a(build_case(rng, "lt_5x5_i8b_w16_y16_36_8_paired", ic=36, oc=8, h=8, w=9, k=5, y16=True, w16=True))
    a(build_case(rng, "lt_raw_shifts_i8b_48", ic=48, oc=40, h=3, w=4, k=1, raw=True))
    a(build_case(rng, "lt_gv_1x4_i8b_w16_y16_oc3_ic80", ic=80, oc=3, h=3, w=4 * 40, k=(1, 4), s=(1, 4),
                 p=0, y16=True, w16=True))
    a(build_case(rng, "lt_gv_1x2_i8b_w16_yblk_oc4_ic64", ic=64, oc=4, h=2, w=2 * 32, k=(1, 2),
                 s=(1, 2), p=0, yblk=True, w16=True))
    a(build_case(rng, "lt_gv_1x4_i8_w8_y16_oc1_ic100_owtiles", ic=100, oc=1, h=2, w=4 * 80, k=(1, 4),
                 s=(1, 4), p=0, xfmt=XI8, y16=True))
    # blocked int8 conv weights (fmt b6, INT8_PLAN §11.11): P4's linears with an int8 A
    # blocked along K (kw 2 and 4, the x stream with two m-tiles, m-groups, a short last
    # block at kw 1, a lone last lane tile and a short last m-tile), convs with blocked
    # weight rows (padding, a blocked x, stride 2, the longest window of 16 taps, a
    # batch), and raw integers: every shift, and the combined shift's extremes (codes 0
    # and 14 with the operands at their ends, -128 among the weights)
    a(build_p4a8(rng, "wb_p4_1x2_k576_n48_m128_y16", K=576, N=48, M=128, kw=2))
    a(build_p4a8(rng, "wb_p4_1x4_k384_n20_m96_y16_xs", K=384, N=20, M=96, kw=4))
    a(build_p4a8(rng, "wb_p4_1x1_k48_n16_m64_y8_short_block", K=48, N=16, M=64, kw=1, y16=False))
    a(build_p4a8(rng, "wb_p4_1x4_k256_n80_m64_y16_mgroups", K=256, N=80, M=64, kw=4))
    a(build_p4a8(rng, "wb_p4_1x2_k160_n37_m96_y16_tails", K=160, N=37, M=96, kw=2))
    a(build_case(rng, "wb_3x3_i8_pad_40_20", ic=40, oc=20, h=8, w=9, xfmt=XI8, wblk=True))
    a(build_case(rng, "wb_3x3s2_i8b_48_24_y16", ic=48, oc=24, h=9, w=11, s=2, y16=True, wblk=True))
    a(build_case(rng, "wb_4x4_i8b_20_16_n_pos16", ic=20, oc=16, h=8, w=9, k=4, p=(1, 2), wblk=True))
    a(build_case(rng, "wb_batch2_1x1_i8b_72_24", n=2, ic=72, oc=24, h=4, w=6, k=1, wblk=True))
    a(build_case(rng, "wb_raw_shifts_1x2_i8b_y16", ic=64, oc=40, h=2, w=8, k=(1, 2), s=(1, 2), p=0,
                 y16=True, raw=True, wblk=True))
    a(build_case(rng, "wb_raw_extremes_3x3_i8b", ic=48, oc=40, h=4, w=5, raw=True, wblk=True,
                 extremes=True))
    a(build_case(rng, "wb_raw_extremes_1x1_i8_y16", ic=96, oc=24, h=3, w=4, k=1, xfmt=XI8, y16=True,
                 raw=True, wblk=True, extremes=True))
    # int16 conv weights rounded on load (fmt b5 + b6, INT8_PLAN §11.11 step 3): P4 with an
    # int16 A (kw 2 at Moonshine-base's K, kw 1 with a lone last word, kw 4, m-groups, an
    # int8 y) and raw convs (padded lanes, a blocked or plain x)
    a(build_p4w16b(rng, "wr_p4_1x2_k416_n48_m128_y16", K=416, N=48, M=128, kw=2))
    a(build_p4w16b(rng, "wr_p4_1x1_k80_n24_m64_y16_lone_word", K=80, N=24, M=64, kw=1))
    a(build_p4w16b(rng, "wr_p4_1x4_k256_n40_m64_y8", K=256, N=40, M=64, kw=4, y16=False))
    a(build_p4w16b(rng, "wr_p4_1x2_k288_n80_m96_y16_mgroups", K=288, N=80, M=96, kw=2))
    a(build_wbr_raw(rng, "wr_raw_3x3_i8b_40_20", ic=40, oc=20, h=6, w=7))
    a(build_wbr_raw(rng, "wr_raw_1x1_i8_y16_96_24", ic=96, oc=24, h=3, w=4, k=1, xfmt=XI8, y16=True))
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
        fmt = c["xfmt"] | (4 if c["y16"] else 0) | (8 if c["yblk"] else 0) | (16 if c["ycblk"] else 0) | \
            (32 if c["w16"] or c.get("wbr") else 0) | (64 if c.get("wblk") else 0)
        xb, yb = (2 if c["xfmt"] == XI16 else 1), (2 if c["y16"] else 1)
        x = (c["x"].astype(np.int64).reshape(-1) & (0xFFFF if xb == 2 else 0xFF)).astype(
            np.uint16 if xb == 2 else np.uint8).view(np.uint8)
        pre = f"test_{idx:02d}_"
        files[pre + "x.hex"] = hexlines(x)
        if c["xfmt"] == XI8B:
            files[pre + "d.hex"] = hexlines(c["d"].astype(np.uint8).reshape(-1))
        files[pre + "w.hex"] = hexlines(w_image16(c["w16v"], c["kh"], c["kw"]) if c.get("wbr")
                                        else w_image16(c["wq"], c["kh"], c["kw"]) if c["w16"]
                                        else w_image(c["wq"], c["dwm"], c["kh"], c["kw"]))
        files[pre + "b.hex"] = hexlines(records(c["bias"], c["shift"]))
        # y: dense NCHW (the job writes it with its y channel pattern)
        yv = c["y"].astype(np.int64).reshape(-1)
        ycs, ycn, ygs = c["ypat"] or (0, 0, 0)
        yby = (yv & (0xFFFF if yb == 2 else 0xFF)).astype(np.uint16 if yb == 2 else np.uint8).view(np.uint8)
        files[pre + "y.hex"] = hexlines(yby)
        if c["yblk"] or c["ycblk"]:
            files[pre + "dy.hex"] = hexlines(c["dy"].astype(np.uint8).reshape(-1))
        if c.get("wblk") and not c.get("wbr"):   # the weights' δ plane [out_ch][wblk_blocks]
            files[pre + "wd.hex"] = hexlines(np.asarray(c["wd"]).astype(np.uint8).reshape(-1))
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
