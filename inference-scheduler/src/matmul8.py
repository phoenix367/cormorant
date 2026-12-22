# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""The 8-bit platform's MatMuls: their int8 weight images and column records, shared by
the nodes that run them on ConvKernel8 (platforms/kv260_i8.json; doc/plans/INT8_PLAN.md
§11.9: no MatmulKernel8 in the 8-bit design).

* A linear with constant weights and an int16 input runs in P4's swapped roles
  (src/matmul_conv8.py): x is the weights' kw image (``encode_b``, ``b_image``), the conv
  weights the input rows (W8A16).
* A CNN's one-row int8 Gemm is a 1 x kw Conv (src/fuse8.py ``gemm_convs``).
* The attention's q.K^T and P.V are ConvKernel8 calls (src/attn8.py).

Any other MatMul is refused (``refuse``).  The records are ConvKernel8's: 8 bytes per
output channel {int32 bias, u8 shift} (``records``).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from . import platform_config, weight_store
from . import int8_spec as _s8
from .nodes import SchedulerError

TILE = 64                       # MatmulKernel8's packed tiles (columns; b_index's packed layout)
BLOCK_ELEMS = 1 << 20           # the weight conversions' block (elements): no whole-weight temporaries
REC_BYTES = 8                   # {int32 bias, u8 shift, 0, 0, 0}


class Matmul8Error(SchedulerError):
    pass


def enabled() -> bool:
    """The 8-bit platform (``platform_config.is_i8()``): every MatMul on ConvKernel8."""
    return platform_config.is_i8()


def bytes_as_data(img) -> np.ndarray:
    """A byte image (bytes or an int8 / uint8 array) as the float32 values whose Q8.8
    encoding is its little-endian int16 words (padded with a zero byte to an even length).
    Converted in blocks of BLOCK_ELEMS words."""
    raw = np.frombuffer(img, np.uint8) if isinstance(img, (bytes, bytearray, memoryview)) \
        else np.ascontiguousarray(img).reshape(-1).view(np.uint8)
    if raw.size % 2:
        raw = np.concatenate([raw, np.zeros(1, np.uint8)])
    words = raw.view("<i2")
    out = np.empty(words.size, np.float32)
    for i in range(0, words.size, BLOCK_ELEMS):
        out[i:i + BLOCK_ELEMS] = (words[i:i + BLOCK_ELEMS].astype(np.float64) / 256.0).astype(np.float32)
    return out


def b_index(kk: np.ndarray, j: np.ndarray, k: int, m: int, packed: bool, kw: int,
            mc: int = 0) -> np.ndarray:
    """Byte offset of B[kk][j] in the int8 weight images: the image of kernel width kw
    (kw >= 1; 1 = row-major; P4's x, src/matmul_conv8.py), tiles of 64 columns (MatmulKernel8's
    packed B, kernels/matmul_i8_rtl), or row-major.  ``mc`` (kw >= 1, a divisor of m): the
    image of every chunk of mc columns after the other, each the kw image of its columns
    (P4's column chunks, ``matmul_conv8.col_chunks``)."""
    if kw >= 1:
        if mc and mc != m:
            g, jl = j // mc, j % mc
            return g * (k * mc) + b_index(kk, jl, k, mc, packed, kw)
        if kw == 1:
            return kk * m + j
        c = (kk // (16 * kw)) * 16 + kk % 16
        return (c * m + j) * kw + (kk // 16) % kw
    if packed:
        return ((j // TILE) * k + kk) * TILE + j % TILE
    return kk * m + j


def b_image_array(wq: np.ndarray, packed: bool, kw: int, mc: int = 0) -> np.ndarray:
    """The int8 weights [k][m] as the image (int8; ``mc``: b_index's column chunks),
    scattered a block of rows at a time."""
    k, m = wq.shape
    size = k * (-(-m // TILE) * TILE) if (kw == 0 and packed) else k * m
    out = np.zeros(size, np.int8)
    j = np.arange(m, dtype=np.int64)[None, :]
    rows = max(1, BLOCK_ELEMS // max(m, 1))
    for r0 in range(0, k, rows):
        kk = np.arange(r0, min(k, r0 + rows), dtype=np.int64)[:, None]
        out[b_index(kk, j, k, m, packed, kw, mc)] = wq[r0:r0 + rows].astype(np.int8)
    return out


def b_image(wq: np.ndarray, packed: bool, kw: int, mc: int = 0) -> bytes:
    """The int8 weights [k][m] as the image's bytes (``mc``: b_index's column chunks)."""
    return b_image_array(wq, packed, kw, mc).tobytes()


def encode_columns(data, k: int, m: int, f_max=None) -> "tuple[np.ndarray, np.ndarray]":
    """int8_spec.encode_weights of the constant B [k][m] per output column (axis 1),
    a block of columns at a time (each column's encoding is its own: the same values as
    one call on the whole weight): (q int8 [k][m], f_w int64 [m])."""
    w = np.asarray(data).reshape(k, m)
    fm = None if f_max is None else np.broadcast_to(np.asarray(f_max, np.int64), (m,))
    q = np.empty((k, m), np.int8)
    f = np.empty(m, np.int64)
    cols = max(1, BLOCK_ELEMS // max(k, 1))
    for j0 in range(0, m, cols):
        j1 = min(m, j0 + cols)
        qb, fb = _s8.encode_weights(w[:, j0:j1].astype(np.float64), axis=1,
                                    f_max=None if fm is None else fm[j0:j1])
        q[:, j0:j1] = qb
        f[j0:j1] = fb
    return q, f


def column_nonzero(data, k: int, m: int) -> np.ndarray:
    """Per column of [k][m]: any weight != 0, a block of rows at a time (values or the
    int8 weights alike)."""
    w = np.asarray(data).reshape(k, m)
    nz = np.zeros(m, bool)
    rows = max(1, BLOCK_ELEMS // max(m, 1))
    for r0 in range(0, k, rows):
        nz |= (w[r0:r0 + rows] != 0).any(axis=0)
    return nz


def weight_q(b, k: int, m: int, j0: int = 0, j1: Optional[int] = None) -> np.ndarray:
    """The int8 weights of B's columns j0:j1 ([k][j1 - j0], int64), after encode_b: ``data``
    itself where it holds them (int8, with a weight store), else rint(data * 2^wexp8)."""
    j1 = m if j1 is None else j1
    data = np.asarray(b.data).reshape(k, m)
    if data.dtype == np.int8:
        return data[:, j0:j1].astype(np.int64)
    fw = np.asarray(b.wexp8, np.int64)
    return np.rint(data[:, j0:j1].astype(np.float64)
                   * np.power(2.0, fw[j0:j1])[None, :]).astype(np.int64)


def records(bias: np.ndarray, shift: np.ndarray) -> bytes:
    """Per output column 8 bytes {int32 bias (LE), u8 shift, 0, 0, 0}."""
    bias = np.asarray(bias, np.int64)
    shift = np.asarray(shift, np.int64)
    rec = np.zeros((bias.size, REC_BYTES), np.uint8)
    rec[:, 0:4] = (bias & 0xFFFFFFFF).astype("<u4").view(np.uint8).reshape(-1, 4)
    rec[:, 4] = shift
    return rec.tobytes()


def encode_b(b, k: int, m: int, layout: tuple, name: str, f_max=None):
    """A constant B's int8 weights (int8_spec.encode_weights, per output column) in the
    layout ``(packed, kw)`` or ``(packed, kw, mc)`` (b_index's column chunks): sets
    b.packed_data (the image), b.wexp8 and the exact b.data once — with a weight store
    b.data holds the int8 weights themselves instead (1 byte an element, not 4; the
    exact value is wq * 2^-wexp8, ``TensorInfo.values``, ``weight_q``); a second reader
    must read the same layout.  Returns (wq, fw).  The MatMuls on
    ConvKernel8 (src/matmul_conv8.py) read the kw image as x."""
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
        data = np.asarray(b.data).reshape(k, m)
        if data.dtype == np.int8:                     # the int8 weights themselves
            return np.array(data), fw
        wq = np.empty((k, m), np.int8)
        rows = max(1, BLOCK_ELEMS // max(m, 1))
        scale = np.power(2.0, fw)[None, :]
        for r0 in range(0, k, rows):
            wq[r0:r0 + rows] = np.rint(data[r0:r0 + rows].astype(np.float64) * scale)
        return wq, fw
    wq, fw = encode_columns(b.data, k, m, f_max)
    b.mm8_fmax = None if f_max is None else np.broadcast_to(np.asarray(f_max, np.int64), fw.shape).copy()
    if weight_store.current() is not None:
        b.wexp8 = fw                                  # (before data: values() reads both)
        b.data = wq.reshape(b.shape)
    else:
        exact = np.empty((k, m), np.float32)
        rows = max(1, BLOCK_ELEMS // max(m, 1))
        scale = np.power(2.0, -fw)[None, :]
        for r0 in range(0, k, rows):
            exact[r0:r0 + rows] = (wq[r0:r0 + rows].astype(np.int64) * scale).astype(np.float32)
        b.data = exact.reshape(b.shape)
        del exact
    b.packed_data = bytes_as_data(b_image_array(wq, *layout))
    b.packed_note = (f"int8 weights [{k}][{m}], "
                     + (f"image kw={layout[1]}" + (f", chunks of {layout[2]} columns" if len(layout) > 2 else "")
                        if layout[1] else
                        "tiles of 64 columns" if layout[0] else "row-major"))
    b.wexp8 = fw
    b.mm8_layout = layout
    return wq, fw


def refuse(nodes) -> None:
    """The 8-bit platform has no MatmulKernel8: a MatMul still a MatmulNode here (not one of
    the lowered kinds above) is refused, with what kept it off ConvKernel8."""
    from .matmul_conv8 import _one_exp, plan
    from .nodes import MatmulNode
    for sn in nodes:
        if type(sn) is not MatmulNode:
            continue
        a, b = sn.inputs[0], sn.inputs[1]
        name = sn.onnx_node.name or sn.output.onnx_name
        why = ("B is not a constant" if b.data is None else
               "A is not an int16 tensor at one exponent" if (a.dma is not None or _one_exp(a) is None) else
               "a batch, or P4's bounds / shift spread (src/matmul_conv8.py plan)" if plan(sn) is None
               else "unknown")
        raise Matmul8Error(f"MatMul '{name}' [{sn.n}][{sn.k}]x[{sn.k}][{sn.m}]: the 8-bit platform has no "
                           f"MatmulKernel8 (INT8_PLAN §11.9) and ConvKernel8 cannot take it: {why}")


__all__ = ("enabled", "encode_b", "b_image", "b_index", "records", "bytes_as_data", "refuse",
           "Matmul8Error", "TILE", "REC_BYTES")
