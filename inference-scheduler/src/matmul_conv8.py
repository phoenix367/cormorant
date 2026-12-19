# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""MatMuls on ConvKernel8 with int16 conv weights — P4 (doc/plans/INT8_PLAN.md §10.9,
§11.5): the 8-bit platform's prefill linears in the int16 design's swapped roles.

For ``C[N][M] = A[N][K] · B[K][M]`` with an int16 A at one exponent e (W8A16) and a
constant B, one ConvKernel8 call (``nodes.MatmulConvNode`` with ``k8``):

    conv weights  A, int16, row-major — the layout [N][K/(16 kw)][1][kw][16] when
                  K % (16 kw) == 0; read as int8_spec.w16_operand, in two planes
    x             B's int8 weights (int8_spec.encode_weights per output column, f_w) in
                  the kw image — the same bytes as the decode GEMV's (matmul8.encode_b),
                  BLOCKED: pixel (feature) j's δ_j = 7 - (S - sh_j)
    records       per output channel (token): {0, S}, S = max_j sh_j
    y             C int16 row-major [N][M] at the output's exponents f_out[j]

A one-row MatMul whose image planes (M·kw bytes a channel) are a multiple of 32 KB runs as
column chunks (``col_chunks``): the 16 channels a beat reads would sit in one or two DRAM
banks (the LM head: 576 → 49 152 at 12.2 ms, 4 chunks of 12 288 columns ~4 ms on the board,
INT8_PLAN §11.10).  The image is then chunk after chunk, each the kw image of its columns;
one call a chunk, at its x and y offsets, with its own δ plane.

with sh_j = e + f_w[j] - f_out[j].  The kernel's rne(sum A' w 2^(7 - δ_j) / 2^S) is the
W8A16 rne(sum A' w / 2^sh_j) exactly (``simulate``: int8_spec.matmul_w8a16 with the operand
rule); the features' shifts must lie within 7 of each other — an all-zero weight column
aside where they do not (``shift_window``: a padded head's, Moonshine's; its sums are 0 at
any δ).  Every MatMul with constant
weights and an int16 input takes this path on the 8-bit platform, which has no MatmulKernel8
(INT8_PLAN §11.9: decode's one-row GEMVs and the LM head too); one it cannot take is refused
(matmul8.refuse).

Enabled where the platform's ConvKernel8 has the int16-weight mode
(``kernels.conv.w16``: the 8-bit bitstreams from 9bba6431cc33 on; ``AXI_CONV_W16=0`` /
``1`` overrides).
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from . import int8_spec as _s8
from . import platform_config
from .matmul8 import encode_b, records

KWS = (4, 2, 1)                 # the kernel widths, preferred first (Verilator: 1 x 4 ~2x 1 x 1)
MIN_ROWS = 1                    # every row count: no MatmulKernel8 on the 8-bit platform (INT8_PLAN §11.9)
MAX_IN_CH, MAX_OUT_CH = 1024, 1280      # ConvKernel8's bounds (kernels.conv)
LANE_TILE = 32                  # the input channels a sweep takes (CONV_I8_RTL_KERNEL.md §32 input lanes)
SHIFT_MAX = 39
BANK_PERIOD = 32 * 1024         # plane strides at a multiple of this share DRAM banks (INT8_PLAN §11.10)
FMT_X_BLOCKED = 1               # fmt b1:0: x int8 blocked (the δ plane)
FMT_Y16 = 4                     # fmt b2: y int16
FMT_W16 = 32                    # fmt b5: conv weights int16 (P4)


def enabled() -> bool:
    if not platform_config.is_i8():
        return False
    env = os.environ.get("AXI_CONV_W16")
    if env is not None:
        return env == "1"
    return platform_config.kernel_flag("conv", "w16", False)


def kw_for(k: int) -> Optional[int]:
    """The image's kernel width for K: of KWS with K % (16 kw) == 0 and K / kw within
    ConvKernel8's in_ch bound, the first whose K / kw is whole lane tiles (LANE_TILE: a
    sweep takes 32 input channels, so 144 channels would leave half a tile idle — K = 576
    takes kw 2), else the first (None: none fits)."""
    fits = [kw for kw in KWS if k % (16 * kw) == 0 and k // kw <= MAX_IN_CH]
    for kw in fits:
        if (k // kw) % LANE_TILE == 0:
            return kw
    return fits[0] if fits else None


def _one_exp(t) -> Optional[int]:
    e = np.asarray(t.exp_channels(8), np.int64)
    return int(e[0]) if t.exp is not None and (e == e[0]).all() else None


def _out_w(m: int) -> int:
    """The output plane's width: 32 pixels (the measured geometry) or the largest
    divisor of M up to it."""
    for d in range(min(32, m), 0, -1):
        if m % d == 0:
            return d
    return 1


def col_chunks(n: int, m: int, kw: int, ow: int) -> int:
    """The column chunks of a P4 MatMul: 1, or for one row with M·kw a multiple of
    BANK_PERIOD the fewest chunks whose planes are not (each a multiple of out_w columns)."""
    if n != 1 or (m * kw) % BANK_PERIOD:
        return 1
    for c in range(2, m // ow + 1):
        mc = m // c
        if m % c == 0 and mc % ow == 0 and (mc * kw) % BANK_PERIOD:
            return c
    return 1


def shift_window(sh: np.ndarray, live: np.ndarray) -> Optional[int]:
    """The records' shift S of features with shifts ``sh``: max sh when every feature lies within
    [S - 7, S] and [0, SHIFT_MAX]; else, an all-zero weight column (``live`` False: a padded
    head's, whose sums are 0 at any δ) aside, the live features' max (their δ in range, the
    others' clipped into it); None when the live ones do not fit either."""
    sh = np.asarray(sh, np.int64)
    for cols in (np.ones(sh.size, bool), np.asarray(live, bool)):
        if not cols.any():
            continue
        s = sh[cols]
        if int(s.max()) - int(s.min()) <= 7 and int(s.min()) >= 0 and int(s.max()) <= SHIFT_MAX:
            return int(s.max())
    return None


def plan(sn, kw_hint: Optional[Dict[str, int]] = None):
    """(kw, sh) of MatmulNode ``sn`` on ConvKernel8, or None where P4 does not apply:
    an int16 A at one exponent, a constant [K][M] B, an int16 C, >= MIN_ROWS rows, no
    batch, a kernel width (the hint's, else kw_for), the bounds, the shifts' spread
    <= 7."""
    a, b, c = sn.inputs[0], sn.inputs[1], sn.output
    if (sn.n < MIN_ROWS or sn.batch != 1 or sn.outer_count != 1 or b.data is None
            or b.data.size != sn.k * sn.m or a.dma is not None or a.is_host or c.dma is not None
            or c.is_host or sn.n > MAX_OUT_CH):
        return None
    e = _one_exp(a)
    if e is None:
        return None
    kw = (kw_hint or {}).get(b.onnx_name)
    if kw not in KWS or sn.k % (16 * kw) or sn.k // kw > MAX_IN_CH:
        kw = kw_for(sn.k)
    if kw is None:
        return None
    from . import int8_spec as s8
    fw = getattr(b, "wexp8", None)
    wd = np.asarray(b.data, np.float64).reshape(sn.k, sn.m)
    if fw is None:
        _wq, fw = s8.encode_weights(wd, axis=1)
    fo = c.exp_channels(8).astype(np.int64)
    if fo.size != sn.m:
        return None
    sh = e + np.asarray(fw, np.int64) - fo
    if shift_window(sh, np.abs(wd).max(axis=0) > 0) is None:
        return None
    return kw, sh


def lower(nodes: list, kw_hint: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    """Replace the MatmulNodes P4 applies to with MatmulConvNodes (``k8``); returns
    {"lowered", "kept"}."""
    from .nodes import MatmulConvNode, MatmulNode
    stats = {"lowered": 0, "kept": 0}
    for i, sn in enumerate(nodes):
        if type(sn) is not MatmulNode:
            continue
        p = plan(sn, kw_hint)
        if p is None:
            stats["kept"] += 1
            continue
        kw, _sh = p
        ow = _out_w(sn.m)
        nc = col_chunks(sn.n, sn.m, kw, ow)
        cn = MatmulConvNode(onnx_node=sn.onnx_node, inputs=list(sn.inputs), output=sn.output, index=sn.index,
                            align_elems=sn.align_elems, n=sn.n, k=sn.k, m=sn.m, batch=1,
                            kw=kw, out_h=sn.m // nc // ow, out_w=ow, conv_n=sn.n, conv_batch=1, calls=nc,
                            b_relayout=False, k8=True)
        nodes[i] = cn
        stats["lowered"] += 1
    return stats


def finalize(nodes: list, tensors: dict) -> int:
    """The P4 nodes' operands: B's int8 image (shared with the GEMV: matmul8.encode_b;
    column chunks: chunk after chunk), the records, a δ plane per call, fmt.  Returns their
    count."""
    from .nodes import MatmulConvNode, SchedulerError
    from .tensor import TensorInfo
    from .matmul8 import bytes_as_data
    n = 0
    for sn in nodes:
        if not (isinstance(sn, MatmulConvNode) and getattr(sn, "k8", False)):
            continue
        a, b, c = sn.inputs[0], sn.inputs[1], sn.output
        name = sn.onnx_node.name or c.onnx_name
        mc = sn.m // sn.calls
        _wq, fw = encode_b(b, sn.k, sn.m, (False, sn.kw) if sn.calls == 1 else (False, sn.kw, mc), name)
        e = _one_exp(a)
        sh = e + fw - c.exp_channels(8).astype(np.int64)
        S = shift_window(sh, np.abs(_wq).max(axis=0) > 0)
        if S is None:
            raise SchedulerError(f"MatMul '{name}': the shifts {int(sh.min())} .. {int(sh.max())} after encoding: "
                                 f"a spread > 7 or outside [0, {SHIFT_MAX}]")
        delta = np.clip(7 - (S - sh), 0, 7).astype(np.uint8)    # per feature (output pixel)
        cin = sn.k // sn.kw
        q = np.arange(sn.in_h * sn.in_w)                               # one call's x (a chunk)
        feat = (q // sn.in_w) * sn.out_w + (q % sn.in_w) // sn.kw     # x pixel -> its feature
        rec = TensorInfo(onnx_name=f"{c.onnx_name}__p4_p", shape=[sn.conv_n * 4], dtype="float32",
                         data=bytes_as_data(records(np.zeros(sn.conv_n, np.int64), np.full(sn.conv_n, S))))
        tensors[rec.onnx_name] = rec
        dpls = []
        for g in range(sn.calls):
            plane = np.tile(delta[g * mc + feat], -(-cin // 32))        # [ceil(C/32)][in_h][in_w]
            dpl = TensorInfo(onnx_name=f"{c.onnx_name}__p4_d" + (str(g) if sn.calls > 1 else ""),
                             shape=[(plane.size + 1) // 2], dtype="float32", data=bytes_as_data(plane.tobytes()))
            tensors[dpl.onnx_name] = dpl
            dpls.append(dpl)
        sn.inputs = [a, b, rec] + dpls
        sn.mm8_aexp = e
        sn.p4_shift = S
        sn.p4_delta = delta
        sn.fmt8 = FMT_X_BLOCKED | FMT_Y16 | FMT_W16
        n += 1
    return n


def emit_call(sn) -> str:
    """run_conv8_at(): x = B's image, the conv weights = A, the δ plane, fmt; a call per
    column chunk (one row: y's chunk at its column), each after the previous one."""
    a, b, rec = sn.inputs[:3]
    mc = sn.m // sn.calls
    out = []
    for g, dpl in enumerate(sn.inputs[3:3 + sn.calls]):
        if g:
            out.append("    kernel_wait(KERNEL_CONV);   /* the next column chunk */")
        out.append(f"    run_conv8_at({b.c_name}, {g * sn.k * mc}u, {a.c_name}, 0u, {rec.c_name}, {sn.output.c_name},"
                   f" {g * mc * 2}u, {dpl.c_name},\n"
                   f"                 1u, {sn.in_ch}u, {sn.in_h}u, {sn.in_w}u, {sn.conv_n}u, {sn.out_h}u, {sn.out_w}u,\n"
                   f"                 1u, {sn.kw}u, 1u, {sn.kw}u, 1u, 1u, 0u, 0u, 0u, {sn.fmt8}u, 0u, 0u, 0u, 0u);")
    return "\n".join(out)


def simulate(sn, a: np.ndarray) -> np.ndarray:
    """The node's C values for A values ``a`` (float64, on A's 2^-e grid): the W8A16 sums
    of int8_spec.matmul_w8a16 (A read by the operand rule, w16_operand), rne + saturation
    to int16 per column at C's exponents — what the swapped-role conv computes exactly."""
    b = sn.inputs[1]
    fw = np.asarray(b.wexp8, np.int64)
    wq = np.rint(np.asarray(b.data, np.float64).reshape(sn.k, sn.m) * np.power(2.0, fw)[None, :])
    e = int(sn.mm8_aexp)
    x = np.asarray(a, np.float64) * 2.0 ** e
    if not np.array_equal(x, np.rint(x)):
        raise ValueError(f"MatMul '{sn.onnx_node.name}': A is not on its 2^-{e} grid")
    acc, g = _s8.matmul_w8a16(x.astype(np.int64).reshape(-1, sn.k), e, wq.astype(np.int64), fw, clamp=True)
    fo = sn.output.exp_channels(8).astype(np.int64)
    r = _s8.requant(acc, g[None, :], fo[None, :], -32768, 32767)
    return (r / np.power(2.0, fo)[None, :]).reshape(x.shape[:-1] + (sn.m,))


__all__ = ("enabled", "kw_for", "col_chunks", "plan", "lower", "finalize", "emit_call", "simulate", "KWS",
           "MIN_ROWS", "FMT_W16", "BANK_PERIOD")
