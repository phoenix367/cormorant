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

with sh_j = e + f_w[j] - f_out[j], MatmulKernel8's shift.  The kernel's
rne(sum A' w 2^(7 - δ_j) / 2^S) is the W8A16 rne(sum A' w / 2^sh_j) exactly, so the
node simulates as MatmulKernel8 does (matmul8.simulate); the features' shifts must
lie within 7 of each other (else the MatMul stays on MatmulKernel8).

Enabled where the platform's ConvKernel8 has the int16-weight mode
(``kernels.conv.w16``: the 8-bit bitstreams from 9bba6431cc33 on; ``AXI_CONV_W16=0`` /
``1`` overrides).
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from . import platform_config
from .matmul8 import encode_b, records

KWS = (4, 2, 1)                 # the kernel widths, preferred first (Verilator: 1 x 4 ~2x 1 x 1)
MIN_ROWS = 16                   # fewer rows stay on MatmulKernel8 (its GEMV)
MAX_IN_CH, MAX_OUT_CH = 1024, 1280      # ConvKernel8's bounds (kernels.conv)
SHIFT_MAX = 39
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
    """The image's kernel width for K: the first of KWS with K % (16 kw) == 0 and
    K / kw within ConvKernel8's in_ch bound (None: none fits)."""
    for kw in KWS:
        if k % (16 * kw) == 0 and k // kw <= MAX_IN_CH:
            return kw
    return None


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


def plan(sn, kw_hint: Optional[Dict[str, int]] = None):
    """(kw, sh) of MatmulNode ``sn`` on ConvKernel8, or None where P4 does not apply:
    an int16 A at one exponent, a constant [K][M] B, an int16 C, >= MIN_ROWS rows, no
    batch, a kernel width (the hint's, else kw_for), the bounds, the shifts' spread
    <= 7."""
    a, b, c = sn.inputs[0], sn.inputs[1], sn.output
    if (sn.n < MIN_ROWS or sn.batch != 1 or sn.outer_count != 1 or b.data is None
            or b.data.size != sn.k * sn.m or a.dma is not None or a.is_host or c.dma is not None
            or c.is_host or sn.n > MAX_OUT_CH or getattr(sn, "mm8_bias", None) is not None):
        return None                                      # (a folded bias: MatmulKernel8's records)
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
    if fw is None:
        _wq, fw = s8.encode_weights(np.asarray(b.data, np.float64).reshape(sn.k, sn.m), axis=1)
    fo = c.exp_channels(8).astype(np.int64)
    if fo.size != sn.m:
        return None
    sh = e + np.asarray(fw, np.int64) - fo
    if int(sh.max()) - int(sh.min()) > 7 or int(sh.min()) < 0 or int(sh.max()) > SHIFT_MAX:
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
        cn = MatmulConvNode(onnx_node=sn.onnx_node, inputs=list(sn.inputs), output=sn.output, index=sn.index,
                            align_elems=sn.align_elems, n=sn.n, k=sn.k, m=sn.m, batch=1,
                            kw=kw, out_h=sn.m // ow, out_w=ow, conv_n=sn.n, conv_batch=1, calls=1,
                            b_relayout=False, k8=True)
        nodes[i] = cn
        stats["lowered"] += 1
    return stats


def finalize(nodes: list, tensors: dict) -> int:
    """The P4 nodes' operands: B's int8 image (shared with the GEMV: matmul8.encode_b),
    the δ plane, the records, fmt.  Returns their count."""
    from .nodes import MatmulConvNode, SchedulerError
    from .tensor import TensorInfo
    from .matmul8 import bytes_as_data
    n = 0
    for sn in nodes:
        if not (isinstance(sn, MatmulConvNode) and getattr(sn, "k8", False)):
            continue
        a, b, c = sn.inputs[0], sn.inputs[1], sn.output
        name = sn.onnx_node.name or c.onnx_name
        _wq, fw = encode_b(b, sn.k, sn.m, (False, sn.kw), name)
        e = _one_exp(a)
        sh = e + fw - c.exp_channels(8).astype(np.int64)
        S = int(sh.max())
        if S - int(sh.min()) > 7:
            raise SchedulerError(f"MatMul '{name}': the shifts' spread {S - int(sh.min())} > 7 after encoding")
        delta = (7 - (S - sh)).astype(np.uint8)                 # per feature (output pixel)
        cin = sn.k // sn.kw
        q = np.arange(sn.in_h * sn.in_w)
        feat = (q // sn.in_w) * sn.out_w + (q % sn.in_w) // sn.kw     # x pixel -> its feature
        plane = np.tile(delta[feat], -(-cin // 32))                    # [ceil(C/32)][in_h][in_w]
        rec = TensorInfo(onnx_name=f"{c.onnx_name}__p4_p", shape=[sn.conv_n * 4], dtype="float32",
                         data=bytes_as_data(records(np.zeros(sn.conv_n, np.int64), np.full(sn.conv_n, S))))
        dpl = TensorInfo(onnx_name=f"{c.onnx_name}__p4_d", shape=[(plane.size + 1) // 2], dtype="float32",
                         data=bytes_as_data(plane.tobytes()))
        tensors[rec.onnx_name] = rec
        tensors[dpl.onnx_name] = dpl
        sn.inputs = [a, b, rec, dpl]
        sn.mm8_aexp = e
        sn.mm8_a8 = False
        sn.p4_shift = S
        sn.p4_delta = delta
        sn.fmt8 = FMT_X_BLOCKED | FMT_Y16 | FMT_W16
        n += 1
    return n


def emit_call(sn) -> str:
    """run_conv8_at(): x = B's image, the conv weights = A, the δ plane, fmt."""
    a, b, rec, dpl = sn.inputs[:4]
    return (f"    run_conv8_at({b.c_name}, 0u, {a.c_name}, 0u, {rec.c_name}, {sn.output.c_name}, 0u,"
            f" {dpl.c_name},\n"
            f"                 1u, {sn.in_ch}u, {sn.in_h}u, {sn.in_w}u, {sn.conv_n}u, {sn.out_h}u, {sn.out_w}u,\n"
            f"                 1u, {sn.kw}u, 1u, {sn.kw}u, 1u, 1u, 0u, 0u, 0u, {sn.fmt8}u, 0u);")


__all__ = ("enabled", "kw_for", "plan", "lower", "finalize", "emit_call", "KWS", "MIN_ROWS", "FMT_W16")
