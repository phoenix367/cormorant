# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""MatMuls on MatmulKernel8, the 8-bit platform's MatmulKernel
(platforms/kv260_i8.json; doc/plans/INT8_PLAN.md §10.1, §10.9 P1, §11.3 step 2.1;
the contract doc/kernels/MATMUL_I8_RTL_KERNEL.md).

Every MatMul with a constant B runs there:

    A   int16 at ONE exponent e (W8A16: the producer's int16, saturated at
        int8_spec.W16_HI = 32 639, §10.9 / §11.5), or int8 static at e (``dma: "i8"``:
        x' = x 2^7)
    B   int8 in [-127, 127] at a power-of-two exponent per output column
        (int8_spec.encode_weights: the least squared error of three candidates)
    acc = sum_k A'[k] B[k][j]            exact, wrapping at 40 bits; the grid
                                         g_j = e + f_w[j] (+ 7 for an int8 A)
    C   = sat(rne(acc / 2^s_j))          s_j = g_j - f_out[j], 0 <= s_j <= 39; int16,
                                         or int8 in [-128, 127] (``dma: "i8"``)

The kernel reads its column parameters as 8-byte records {int32 bias, u8 shift}:
the bias seeds the accumulator — 0, or a Gemm's bias row folded into the MatMul
(src/fuse8.py, ``mm8_bias``) at the accumulator's grid (int8_spec.bias_raw).  An
unsigned int8 A (``u8``, stored u - 128) adds 128 * sum_k B * 2^7 to it, an unsigned
int8 C subtracts 128 * 2^s (the int8 saturation is then C's [0, 255]).  The constant B is written as int8 bytes
in the layout the node reads (row-major, tiles of 64 columns, or the ConvKernel
image of the GEMV's kernel width); the bytes reach the weight image as int16
words carried in float32 values whose Q8.8 encoding is those words
(``rowops_nodes.raw_as_data``'s trick), so the ROM / .dat / DMA paths are the
int16 ones.  The logical ``data`` becomes the exact weights wq * 2^-f_w, which
the simulator reads.

Not yet: a blocked int8 A (its δ plane), constant Bs with batch dimensions.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from . import platform_config
from . import int8_spec as _s8
from .nodes import SchedulerError
from .tensor import TensorInfo

TILE = 64                       # MatmulKernel8's packed tiles (columns)
FMT_A8 = 0                      # fmt b1:0: A int8 static
FMT_A16 = 2                     # fmt b1:0: A int16
FMT_C16 = 4                     # fmt b2:   C int16 (else int8)
SHIFT_MAX = 39                  # a larger shift rounds every 40-bit value to 0
REC_BYTES = 8                   # {int32 bias, u8 shift, 0, 0, 0}


class Matmul8Error(SchedulerError):
    pass


def enabled() -> bool:
    """The platform carries MatmulKernel8 (``platform_config.is_i8()``)."""
    return platform_config.is_i8()


def bytes_as_data(img: bytes) -> np.ndarray:
    """A byte image as the float32 values whose Q8.8 encoding is its
    little-endian int16 words (padded with a zero byte to an even length)."""
    b = bytes(img) + (b"\0" if len(img) % 2 else b"")
    return (np.frombuffer(b, "<i2").astype(np.float64) / 256.0).astype(np.float32)


def b_index(kk: np.ndarray, j: np.ndarray, k: int, m: int, packed: bool, kw: int) -> np.ndarray:
    """Byte offset of B[kk][j] in the layout MatmulKernel8 reads (m8_ref.h m8_b_index):
    the image of kernel width kw (kw >= 1; 1 = row-major), tiles of 64 columns, or
    row-major."""
    if kw >= 1:
        if kw == 1:
            return kk * m + j
        c = (kk // (16 * kw)) * 16 + kk % 16
        return (c * m + j) * kw + (kk // 16) % kw
    if packed:
        return ((j // TILE) * k + kk) * TILE + j % TILE
    return kk * m + j


def b_image(wq: np.ndarray, packed: bool, kw: int) -> bytes:
    """The int8 weights [k][m] as the kernel's B bytes."""
    k, m = wq.shape
    size = k * (-(-m // TILE) * TILE) if (kw == 0 and packed) else k * m
    out = np.zeros(size, np.int8)
    kk, j = np.meshgrid(np.arange(k, dtype=np.int64), np.arange(m, dtype=np.int64), indexing="ij")
    out[b_index(kk, j, k, m, packed, kw)] = wq.astype(np.int8)
    return out.tobytes()


def records(bias: np.ndarray, shift: np.ndarray) -> bytes:
    """Per output column 8 bytes {int32 bias (LE), u8 shift, 0, 0, 0}."""
    bias = np.asarray(bias, np.int64)
    shift = np.asarray(shift, np.int64)
    rec = np.zeros((bias.size, REC_BYTES), np.uint8)
    rec[:, 0:4] = (bias & 0xFFFFFFFF).astype("<u4").view(np.uint8).reshape(-1, 4)
    rec[:, 4] = shift
    return rec.tobytes()


def _a_exp(sn) -> int:
    a = sn.inputs[0]
    e = a.exp_channels(8)
    if a.exp is None or (e != e[0]).any():
        raise Matmul8Error(f"MatMul '{sn.onnx_node.name}': A '{a.onnx_name}' needs one "
                           f"exponent (axi.numeric exp), got {None if a.exp is None else sorted(set(e.tolist()))}")
    if a.dma not in (None, "i8") or a.is_host:
        raise Matmul8Error(f"MatMul '{sn.onnx_node.name}': A '{a.onnx_name}' must be an int16 or int8 "
                           f"DMA tensor")
    return int(e[0])


def encode_b(b, k: int, m: int, layout: tuple, name: str, f_max=None):
    """A constant B's int8 weights (int8_spec.encode_weights, per output column) in the
    layout ``(packed, kw)`` the kernel reads: sets b.packed_data (the image), b.wexp8 and
    the exact b.data once; a second reader must read the same layout.  Returns (wq, fw).
    Shared with the MatMuls on ConvKernel8 (src/matmul_conv8.py), whose x is this image."""
    if getattr(b, "mm8_layout", None) is not None:
        if b.mm8_layout != layout:
            raise Matmul8Error(f"weight '{b.onnx_name}' read in two layouts {b.mm8_layout} / {layout} "
                               f"(MatMul '{name}')")
        fw = np.asarray(b.wexp8, np.int64)
        if getattr(b, "mm8_fmax", None) is not None or f_max is not None:
            if not (np.array_equal(np.broadcast_to(getattr(b, "mm8_fmax", fw), fw.shape),
                                   np.broadcast_to(f_max if f_max is not None else fw, fw.shape))):
                raise Matmul8Error(f"weight '{b.onnx_name}' read by MatMuls whose unsigned outputs cap "
                                   f"its exponents otherwise (MatMul '{name}')")
        wq = np.rint(np.asarray(b.data, np.float64).reshape(k, m) * np.power(2.0, fw)[None, :]).astype(np.int64)
        return wq, fw
    wq, fw = _s8.encode_weights(np.asarray(b.data, np.float64).reshape(k, m), axis=1, f_max=f_max)
    wq = np.asarray(wq, np.int64)
    fw = np.asarray(fw, np.int64)
    b.mm8_fmax = None if f_max is None else np.broadcast_to(np.asarray(f_max, np.int64), fw.shape).copy()
    b.data = (wq * np.power(2.0, -fw)[None, :]).astype(np.float32).reshape(b.shape)
    b.packed_data = bytes_as_data(b_image(wq, *layout))
    b.packed_note = (f"MatmulKernel8 int8 B [{k}][{m}], "
                     + (f"image kw={layout[1]}" if layout[1] else
                        "tiles of 64 columns" if layout[0] else "row-major"))
    b.wexp8 = fw
    b.mm8_layout = layout
    return wq, fw


def finalize(nodes, tensors: dict) -> Dict[str, int]:
    """Make every MatMul a MatmulKernel8 call: the int8 weights (once per B), the
    node's column-parameter tensor (inputs[2]), fmt.  Runs after the GEMV / packing
    choices.  Returns {weight name: weights clipped to [-127, 127]}: always 0 (the
    encoder picks each column's exponent to fit)."""
    from .nodes import MatmulNode
    done: Dict[str, int] = {}
    for sn in nodes:
        if not isinstance(sn, MatmulNode):
            continue
        a, b, c = sn.inputs[0], sn.inputs[1], sn.output
        name = sn.onnx_node.name or c.onnx_name
        if b.data is None:
            raise Matmul8Error(f"MatMul '{name}': B '{b.onnx_name}' must be a constant "
                               f"(MatmulKernel8's weights are int8)")
        if b.data.size != sn.k * sn.m:
            raise Matmul8Error(f"MatMul '{name}': a constant B with batch dimensions "
                               f"{list(b.shape)} is not supported yet")
        if c.dma not in (None, "i8") or c.is_host:
            raise Matmul8Error(f"MatMul '{name}': C '{c.onnx_name}' must be an int16 or int8 DMA tensor")
        e = _a_exp(sn)
        fo = c.exp_channels(8).astype(np.int64)
        if fo.size != sn.m:
            raise Matmul8Error(f"MatMul '{name}': C exponents {fo.size} for {sn.m} columns")
        a8 = a.dma == "i8"
        au, cu = a8 and a.u8, c.dma == "i8" and c.u8
        # an unsigned C: f_w capped so the record bias holds -128 * 2^s (int8_spec.u8_weight_cap)
        cap = _s8.u8_weight_cap(e + (7 if a8 else 0), fo) if cu else None
        wq, fw = encode_b(b, sn.k, sn.m, (bool(sn.b_packed), int(sn.gemv_kw)), name, f_max=cap)
        done[b.onnx_name] = 0
        g = e + (7 if a8 else 0) + fw
        sh = g - fo
        if sh.min() < 0 or sh.max() > SHIFT_MAX:
            raise Matmul8Error(f"MatMul '{name}': the output shift e + f_w - f_out spans "
                               f"[{int(sh.min())}, {int(sh.max())}], outside [0, {SHIFT_MAX}]")
        mb = getattr(sn, "mm8_bias", None)
        bias = (_s8.bias_raw(mb, g).astype(np.int64) if mb is not None else np.zeros(sn.m, np.int64))
        if au:                       # u = q + 128: the 128 * sum_k w * 2^7 the stored bytes miss
            bias = bias + ((_s8.U8_OFFSET * wq.sum(axis=0)) << _s8.DELTA_MAX)
        if cu:                       # rne(acc / 2^s) - 128: the int8 saturation is [0, 255]
            bias = bias - (np.int64(_s8.U8_OFFSET) << sh)
        if (np.abs(bias) >= 2 ** 31).any():
            raise Matmul8Error(f"MatMul '{name}': a column record's bias beyond int32 (the bias at "
                               f"the accumulator's grid, with the unsigned operands' offsets)")
        p = TensorInfo(onnx_name=f"{c.onnx_name}__mm8_p", shape=[sn.m * REC_BYTES // 2], dtype="float32",
                       data=bytes_as_data(records(bias, sh)))
        tensors[p.onnx_name] = p
        sn.inputs = [a, b, p]
        sn.k8 = True
        sn.fmt8 = (FMT_A8 if a8 else FMT_A16) | (0 if c.dma == "i8" else FMT_C16)
        sn.mm8_a8 = a8
        sn.mm8_au, sn.mm8_cu = au, cu
        sn.mm8_bias_raw = bias
        sn.u8_ok = True
        sn.mm8_shift = sh
        sn.mm8_aexp = e
    return {k: 0 for k in done}


def simulate(sn, a: np.ndarray) -> np.ndarray:
    """The kernel's C values for A values ``a`` (float64, on A's exponent grid):
    x = A * 2^e exactly (an int16 A saturated at int8_spec.W16_HI), acc = x' @ wq wrapped at
    40 bits (int8_spec.matmul_w8a16,
    or int8_spec.matmul for an int8 A), C = sat(rne(acc / 2^s)) * 2^-f_out
    (int8_spec.requant: int16, or int8 in [-128, 127])."""
    s8 = _s8
    b = sn.inputs[1]
    fw = np.asarray(b.wexp8, np.int64)
    wq = np.rint(np.asarray(b.data, np.float64).reshape(sn.k, sn.m) * np.power(2.0, fw)[None, :])
    e = int(sn.mm8_aexp)
    x = np.asarray(a, np.float64) * 2.0 ** e
    if not np.array_equal(x, np.rint(x)):
        raise ValueError(f"MatMul '{sn.onnx_node.name}': A is not on its 2^-{e} grid")
    bias = np.asarray(getattr(sn, "mm8_bias_raw", np.zeros(sn.m, np.int64)), np.int64)
    if getattr(sn, "mm8_a8", False):
        q = x.astype(np.int64).reshape(-1, sn.k) - (s8.U8_OFFSET if getattr(sn, "mm8_au", False) else 0)
        acc, g = s8.matmul(q, e, 0, wq.astype(np.int64), fw, bias_acc=bias)
    else:
        acc, g = s8.matmul_w8a16(x.astype(np.int64).reshape(-1, sn.k), e, wq.astype(np.int64), fw,
                                 bias_acc=bias, clamp=True)
    fo = sn.output.exp_channels(8).astype(np.int64)
    lo, hi = (-128, 127) if sn.output.dma == "i8" else (-32768, 32767)
    r = s8.requant(acc, g[None, :], fo[None, :], lo, hi)
    if getattr(sn, "mm8_cu", False):
        r = r + s8.U8_OFFSET                                         # the unsigned value
    return (r / np.power(2.0, fo)[None, :]).reshape(x.shape[:-1] + (sn.m,))


__all__ = ("enabled", "finalize", "encode_b", "simulate", "b_image", "b_index", "records", "bytes_as_data",
           "Matmul8Error", "TILE", "FMT_A8", "FMT_A16", "FMT_C16")
