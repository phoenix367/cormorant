# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Convolutions on ConvKernel8, the 8-bit platform's ConvKernel
(platforms/kv260_i8.json; doc/plans/INT8_PLAN.md §10.3 – §10.6, §11.3 step 2.2;
the contract doc/kernels/CONV_I8_RTL_KERNEL.md).

    x   int16 at ONE exponent e (W8A16: two sweeps per channel tile in the kernel),
        or int8 static at e (``dma: "i8"``: x' = x 2^7)
    w   int8 in [-127, 127] at a power-of-two exponent per output channel
        (int8_spec.encode_weights, axis 0)
    acc = bias + sum_taps x' w           exact, wrapping at 40 bits; a tap outside
                                         the input reads xpad = 0; the grid
                                         g_m = e + f_w[m] (+ 7 for an int8 x)
    y   = sat(rne(acc / 2^s_m))          s_m = g_m - f_out[m], 0 <= s_m <= 39; int16,
                                         or int8 in [-128, 127] (``dma: "i8"``)

The bias is the conv's own, rounded to the accumulator's grid 2^-(e + f_w[m])
(int8_spec.bias_raw).  The kernel reads it, with the shift, from 8-byte records
{int32 bias, u8 shift} (the node's third input, in place of the bias tensor).

Unsigned int8 tensors (``u8``: u in [0, 255] stored as u - 128, INT8_PLAN §11.7):
  * an unsigned x: the record's bias adds 128 * sum w * 2^7 (int8_spec.offset_bias)
    and a tap outside the input reads xpad = -128 * 2^7 (u = 0);
  * an unsigned y: the bias subtracts 128 * 2^s, so the int8 saturation is the
    unsigned output's [0, 255] — exactly the study's requant into [0, 255]; the
    weights' exponents are capped so that s <= 23 (int8_spec.u8_weight_cap: the
    study encodes them so too);
  * a fused Relu (src/fuse8.py, ``act8``) needs an unsigned y, whose saturation at 0
    is the Relu; a fused Relu6 also needs 6 * 2^f_out >= 255 (the saturation reaches
    6 first) — ConvKernel8 has no activation of its own.
The weights are written in ConvKernel8's layout — [M][ceil(C/16)][kh][kw][16],
depthwise [M][roundup(kh kw, 16)] — as int8 bytes through the int16 weight-image
path (``matmul8.bytes_as_data``); the logical ``data`` becomes wq * 2^-f_w.

Not yet: a blocked int8 x or y (the δ planes), depthwise channel slices.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from . import int8_spec as _s8
from . import platform_config
from .matmul8 import bytes_as_data, records
from .nodes import SchedulerError
from .tensor import TensorInfo

FMT_X8 = 0                      # fmt b1:0: x int8 static
FMT_X16 = 2                     # fmt b1:0: x int16
FMT_Y16 = 4                     # fmt b2:   y int16 (else int8)
SHIFT_MAX = 39


class Conv8Error(SchedulerError):
    pass


def enabled() -> bool:
    return platform_config.is_i8()


def w_image(wq: np.ndarray, depthwise: bool) -> bytes:
    """The int8 weights [M][C][kh][kw] in ConvKernel8's layout (cv8_ref.h
    cv8_w_index): [M][ceil(C/16)][kh][kw][16], depthwise [M][roundup(kh kw, 16)]."""
    wq = np.asarray(wq, np.int64)
    m, c, kh, kw = wq.shape
    if depthwise:
        st = -(-(kh * kw) // 16) * 16
        img = np.zeros((m, st), np.int64)
        img[:, :kh * kw] = wq.reshape(m, kh * kw)
    else:
        nt = -(-c // 16)
        img = np.zeros((m, nt * 16, kh, kw), np.int64)
        img[:, :c] = wq
        img = img.reshape(m, nt, 16, kh, kw).transpose(0, 1, 3, 4, 2)
    return img.reshape(-1).astype(np.int8).tobytes()


def _label(sn) -> str:
    return sn.onnx_node.name or sn.output.onnx_name


def _channel_exps(t, n: int, name: str, what: str):
    """A conv tensor's exponent per channel (axis 1): its chexp, or its scalar exp
    broadcast; None when it has neither."""
    if t.chexp is not None:
        e = np.asarray(t.chexp, np.int64).reshape(-1)
    elif t.exp is None:
        return None
    elif np.ndim(t.exp) == 0:
        e = np.full(n, int(t.exp), np.int64)
    else:
        raise Conv8Error(f"Conv '{name}': {what} '{t.onnx_name}': exponents per channel go in chexp")
    if e.size != n:
        raise Conv8Error(f"Conv '{name}': {what} exponents {e.size} for {n} channels")
    return e


def finalize(nodes, tensors: dict) -> Dict[str, int]:
    """Make every Conv a ConvKernel8 call: the int8 weights (once per tensor), the
    node's records tensor (inputs[2]), fmt.  Returns {weight name: 0}."""
    from .nodes import ConvNode
    done: Dict[str, tuple] = {}
    raw: Dict[str, np.ndarray] = {}
    for sn in nodes:
        if not isinstance(sn, ConvNode):
            continue
        x, w, y = sn.inputs[0], sn.inputs[1], sn.output
        name = _label(sn)
        if sn.sliced:
            raise Conv8Error(f"Conv '{name}': depthwise channel slices are not supported on "
                             f"ConvKernel8 yet")
        if w.data is None:
            raise Conv8Error(f"Conv '{name}': the weights must be a constant")
        for t, what in ((x, "x"), (y, "y")):
            if t.dma not in (None, "i8") or t.is_host:
                raise Conv8Error(f"Conv '{name}': {what} '{t.onnx_name}' must be an int16 or int8 "
                                 f"DMA tensor")
        ex = _channel_exps(x, sn.in_ch, name, "x")
        if ex is None or (ex != ex[0]).any():
            raise Conv8Error(f"Conv '{name}': x '{x.onnx_name}' needs one exponent (axi.numeric exp)")
        e = int(ex[0])
        fo = _channel_exps(y, sn.out_ch, name, "y")
        if fo is None:
            fo = np.full(sn.out_ch, 8, np.int64)
        x8 = x.dma == "i8"
        xu, yu = x8 and x.u8, y.dma == "i8" and y.u8
        # an unsigned y: f_w capped so the record bias holds -128 * 2^s (int8_spec.u8_weight_cap)
        cap = _s8.u8_weight_cap(e + (7 if x8 else 0), fo) if yu else None
        shape = (sn.out_ch, 1 if sn.is_depthwise else sn.in_ch, sn.kh, sn.kw)
        if w.onnx_name in done:
            wq, fw = done[w.onnx_name]
            if not np.array_equal(fw, _s8.encode_weights(raw[w.onnx_name], axis=0, f_max=cap)[1]):
                raise Conv8Error(f"Conv '{name}': weight '{w.onnx_name}' is shared with a Conv whose "
                                 f"unsigned output caps its exponents otherwise")
        else:
            raw[w.onnx_name] = np.asarray(w.data, np.float64).reshape(shape)
            wq, fw = _s8.encode_weights(raw[w.onnx_name], axis=0, f_max=cap)
            wq = np.asarray(wq, np.int64)
            fw = np.asarray(fw, np.int64)
            w.data = (wq * np.power(2.0, -fw)[:, None, None, None]).astype(np.float32).reshape(w.shape)
            w.packed_data = bytes_as_data(w_image(wq, sn.is_depthwise))
            w.packed_note = ("ConvKernel8 int8 weights "
                             + (f"[{sn.out_ch}][roundup({sn.kh}*{sn.kw},16)]" if sn.is_depthwise else
                                f"[{sn.out_ch}][ceil({sn.in_ch}/16)][{sn.kh}][{sn.kw}][16]"))
            w.wexp8 = fw
            done[w.onnx_name] = (wq, fw)
        g = e + (7 if x8 else 0) + fw
        sh = g - fo
        if sh.min() < 0 or sh.max() > SHIFT_MAX:
            raise Conv8Error(f"Conv '{name}': the output shift e + f_w - f_out spans "
                             f"[{int(sh.min())}, {int(sh.max())}], outside [0, {SHIFT_MAX}]")
        act = getattr(sn, "act8", None)
        if act is not None and not yu:
            raise Conv8Error(f"Conv '{name}': a fused {act} needs an unsigned int8 output (u8): "
                             f"ConvKernel8 has no activation, the saturation at 0 is the Relu")
        if act == "relu6" and (6.0 * np.power(2.0, fo) < 255).any():
            raise Conv8Error(f"Conv '{name}': a fused Relu6 needs 6 * 2^f_out >= 255 (f_out "
                             f"{int(fo.min())}): the saturation must reach 6 first")
        if sn.has_bias:
            b = np.asarray(sn.inputs[2].data, np.float64).reshape(-1)[:sn.out_ch]
            bias = _s8.bias_raw(b, g).astype(np.int64)
        else:
            bias = np.zeros(sn.out_ch, np.int64)
        if xu:                       # u = q + 128: the 128 * sum w * 2^7 the stored bytes miss
            bias = bias + ((_s8.U8_OFFSET * wq.reshape(sn.out_ch, -1).sum(axis=1)) << _s8.DELTA_MAX)
        if yu:                       # rne(acc / 2^s) - 128: the int8 saturation is [0, 255]
            bias = bias - (np.int64(_s8.U8_OFFSET) << sh)
        if (np.abs(bias) >= 2 ** 31).any():
            raise Conv8Error(f"Conv '{name}': a channel record's bias beyond int32 (the conv's bias "
                             f"at the accumulator's grid, with the unsigned operands' offsets)")
        p = TensorInfo(onnx_name=f"{y.onnx_name}__cv8_p", shape=[sn.out_ch * 4], dtype="float32",
                       data=bytes_as_data(records(bias, sh)))
        tensors[p.onnx_name] = p
        sn.inputs = [x, w, p]
        sn.has_bias = False
        sn.k8 = True
        sn.fmt8 = (FMT_X8 if x8 else FMT_X16) | (0 if y.dma == "i8" else FMT_Y16)
        sn.cv8_x8 = x8
        sn.cv8_xu, sn.cv8_yu = xu, yu
        sn.cv8_xpad = -(_s8.U8_OFFSET << _s8.DELTA_MAX) if xu else 0
        sn.u8_ok = True
        sn.cv8_shift = sh
        sn.cv8_bias = bias
        sn.cv8_xexp = e
    return {k: 0 for k in done}


def _im2col(a: np.ndarray, sn, pad: int) -> np.ndarray:
    """a [N, C, H, W] -> [N, OH, OW, kh, kw, C]; taps outside the input: pad."""
    n, c, h, w = a.shape
    out = np.full((n, sn.out_h, sn.out_w, sn.kh, sn.kw, c), pad, dtype=a.dtype)
    for khi in range(sn.kh):
        for kwi in range(sn.kw):
            ih = np.arange(sn.out_h) * sn.stride_h - sn.pad_top + khi * sn.dilation_h
            iw = np.arange(sn.out_w) * sn.stride_w - sn.pad_left + kwi * sn.dilation_w
            okh, okw = (ih >= 0) & (ih < h), (iw >= 0) & (iw < w)
            sub = a[:, :, ih[okh]][:, :, :, iw[okw]]
            blk = out[:, :, :, khi, kwi, :]
            blk[np.ix_(np.arange(n), np.nonzero(okh)[0], np.nonzero(okw)[0], np.arange(c))] = \
                sub.transpose(0, 2, 3, 1)
    return out


def simulate(sn, x: np.ndarray) -> np.ndarray:
    """The kernel's y values for x values (float64, on x's grid), as int8_spec
    computes them (the ConvKernel8 fixtures' conv_spec): an int16 x as it is, an
    int8 x times 2^7; y int16 or int8."""
    w = sn.inputs[1]
    fw = np.asarray(w.wexp8, np.int64)
    m = sn.out_ch
    cw = 1 if sn.is_depthwise else sn.in_ch
    wq = np.rint(np.asarray(w.data, np.float64).reshape(m, cw, sn.kh, sn.kw)
                 * np.power(2.0, fw)[:, None, None, None]).astype(np.int64)
    e = int(sn.cv8_xexp)
    xr = np.asarray(x, np.float64).reshape(sn.batch, sn.in_ch, sn.in_h, sn.in_w) * 2.0 ** e
    if not np.array_equal(xr, np.rint(xr)):
        raise ValueError(f"Conv '{_label(sn)}': x is not on its 2^-{e} grid")
    x8 = getattr(sn, "cv8_x8", False)
    q = xr.astype(np.int64) - (_s8.U8_OFFSET if getattr(sn, "cv8_xu", False) else 0)    # the stored bytes
    xs = q << (_s8.DELTA_MAX if x8 else 0)
    cols = _im2col(xs, sn, int(getattr(sn, "cv8_xpad", 0)))         # [N, OH, OW, kh, kw, C]
    if sn.is_depthwise:
        acc = np.einsum("nyxabc,cab->ncyx", cols, wq.reshape(m, sn.kh, sn.kw))
    else:
        k = cols.reshape(-1, sn.kh * sn.kw * sn.in_ch)
        wk = wq.transpose(2, 3, 1, 0).reshape(sn.kh * sn.kw * sn.in_ch, m)
        acc = (k @ wk).reshape(sn.batch, sn.out_h, sn.out_w, m).transpose(0, 3, 1, 2)
    acc = _s8.wrap(acc + np.asarray(sn.cv8_bias, np.int64)[None, :, None, None])
    sh = np.asarray(sn.cv8_shift, np.int64)[None, :, None, None]
    lo, hi = (-128, 127) if sn.output.dma == "i8" else (-32768, 32767)
    r = np.clip(_s8.rne_shr(acc, np.broadcast_to(sh, acc.shape)), lo, hi)
    if getattr(sn, "cv8_yu", False):
        r = r + _s8.U8_OFFSET                                        # the unsigned value
    fo = (e + (_s8.DELTA_MAX if x8 else 0) + fw - np.asarray(sn.cv8_shift, np.int64))[None, :, None, None]
    return r / np.power(2.0, fo)


__all__ = ("enabled", "finalize", "simulate", "w_image", "Conv8Error", "FMT_X8", "FMT_X16", "FMT_Y16")
