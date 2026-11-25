# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""VectorOPKernel8's int8 mode on the 8-bit platform (platforms/kv260_i8.json;
doc/plans/INT8_PLAN.md §10.4, §11.3 step 2.3; the contract
doc/kernels/VECTOROP_I8_RTL_KERNEL.md).

An element-wise VectorOP node whose tensors are int8 (``dma: "i8"``, one exponent
each) runs in the int8 mode (fmt b0), as int8_spec.vop8 computes it:

    v = (A << sa) + (B << sb)  ADD,  (A << sa) - (B << sb)  SUB,  A * B  MUL,
        A << sa                Relu / Relu6 (unary)
    v = min(max(v, lo), hi)    Relu (and a fused Relu): lo = 0; Relu6: hi = 6 * 2^grid
    y = sat8(rne(v / 2^so))    (sa, sb, so) = int8_spec.vop8_shifts(op, fa, fb, fo)

The int8 mode ignores the act register, so a fused Relu / Relu6 becomes the clamp.
The node's int16 calls of the same kernel reset fmt to 0 (the Q8.8 mode).

Not yet: offset (unsigned) tensors, broadcasting (the int8 strides are multiples of
16 elements), the activation and softmax units on int8.
"""

from __future__ import annotations

import numpy as np

from . import int8_spec as _s8
from . import platform_config
from .nodes import (ACT_NONE, ACT_RELU, ACT_RELU6, OP_ADD, OP_MUL, OP_RELU, OP_RELU6, OP_SUB,
                    SchedulerError, ScheduledNode)

FMT_I8 = 1                      # fmt b0: the int8 mode (b1 / b2 / b3: a / b / c offset)
_BINARY = {OP_ADD: _s8.VOP8_ADD, OP_SUB: _s8.VOP8_SUB, OP_MUL: _s8.VOP8_MUL}


class Vectorop8Error(SchedulerError):
    pass


def enabled() -> bool:
    return platform_config.is_i8()


def is_int8(sn) -> bool:
    """An element-wise VectorOP node with an int8 tensor (the int8 mode's)."""
    return type(sn) is ScheduledNode and any(t.dma == "i8" for t in list(sn.inputs) + [sn.output])


def _exp(t, name: str) -> int:
    if t.exp is None or np.ndim(t.exp) != 0:
        raise Vectorop8Error(f"node '{name}': int8 tensor '{t.onnx_name}' needs one exponent (exp)")
    return int(np.asarray(t.exp))


def finalize(nodes) -> int:
    """Set every int8 element-wise node's int8-mode registers (k8, the fmt / shift /
    clip values).  Returns the count."""
    n = 0
    for sn in nodes:
        if not is_int8(sn):
            continue
        name = sn.onnx_node.name or sn.output.onnx_name
        ts = list(sn.inputs[:sn.arity]) + [sn.output]
        if any(t.dma != "i8" or t.is_host for t in ts):
            raise Vectorop8Error(f"node '{name}': the int8 mode reads and writes int8 tensors only")
        if sn.outer_count != 1 or any(t.numel != sn.output.numel for t in ts):
            raise Vectorop8Error(f"node '{name}': broadcasting in the int8 mode is not supported yet")
        if sn.op_code not in _BINARY and sn.op_code not in (OP_RELU, OP_RELU6):
            raise Vectorop8Error(f"node '{name}': op {sn.op_code} has no int8 mode (ADD, SUB, MUL, "
                                 f"Relu, Relu6)")
        if sn.act not in (ACT_NONE, ACT_RELU, ACT_RELU6):
            raise Vectorop8Error(f"node '{name}': activation {sn.act} has no int8 mode")
        fa = _exp(sn.inputs[0], name)
        fb = _exp(sn.inputs[1], name) if sn.arity == 2 else 0
        fo = _exp(sn.output, name)
        op8 = _BINARY.get(sn.op_code, sn.op_code)
        try:
            sa, sb, so = _s8.vop8_shifts(op8, fa, fb, fo)
        except ValueError as e:
            raise Vectorop8Error(f"node '{name}': {e}") from None
        grid = _s8.vop8_grid(op8, fa, fb, fo)
        relu = sn.op_code in (OP_RELU, OP_RELU6) or sn.act in (ACT_RELU, ACT_RELU6)
        relu6 = sn.op_code == OP_RELU6 or sn.act == ACT_RELU6
        lo = 0 if relu else _s8.I32_LO
        hi = _s8.I32_HI
        if relu6:
            if grid < -1:
                raise Vectorop8Error(f"node '{name}': Relu6's bound 6 * 2^{grid} is not an integer")
            hi = int(6 * 2 ** grid) if grid >= 0 else 3
        au, bu, cu = sn.inputs[0].u8, sn.arity == 2 and sn.inputs[1].u8, sn.output.u8
        sn.k8 = True
        sn.u8_ok = True                  # unsigned operands / output: the fmt offset bits
        sn.vop8_u = (au, bu, cu)
        sn.vop8_op = op8
        sn.vop8_fmt = FMT_I8 | (2 if au else 0) | (4 if bu else 0) | (8 if cu else 0)
        sn.vop8_shift = sa | (sb << 8) | (so << 16)
        sn.vop8_lo, sn.vop8_hi = lo, hi
        sn.vop8_exps = (fa, fb, fo)
        n += 1
    return n


def simulate(sn, a: np.ndarray, b) -> np.ndarray:
    """The int8 mode's output values for operand values a, b (on their grids; an unsigned
    operand's value is u 2^-f, the loaded integer u)."""
    fa, fb, fo = sn.vop8_exps
    cu = getattr(sn, "vop8_u", (False, False, False))[2]
    A = np.rint(np.asarray(a, np.float64) * 2.0 ** fa).astype(np.int64)
    B = np.rint(np.asarray(b, np.float64) * 2.0 ** fb).astype(np.int64) if b is not None else None
    sh = sn.vop8_shift
    r = _s8.vop8(sn.vop8_op, A, B, sh & 15, (sh >> 8) & 15, (sh >> 16) & 31, sn.vop8_lo, sn.vop8_hi)
    return (_s8.vop8_store(r, cu) + (_s8.U8_OFFSET if cu else 0)) / 2.0 ** fo


def emit_call(sn) -> str:
    """run_op8(): one contiguous int8 run."""
    b = sn.inputs[1].c_name if sn.arity == 2 else "NULL"
    return (f"    run_op8({sn.inputs[0].c_name}, {b}, {sn.output.c_name}, {sn.output.numel}u, {sn.vop8_op}u,"
            f" {sn.vop8_fmt}u, {sn.vop8_shift}u, {sn.vop8_lo}, {sn.vop8_hi});")


RUN_OP8_C = r"""/*
 * run_op8() — VectorOPKernel8's int8 mode (src/vectorop8.py): one contiguous run of
 * `size` int8 elements; fmt / shift / clip as the kernel's registers.  NON-BLOCKING,
 * as run_op().
 */
static void run_op8(inference_buf_t *a, inference_buf_t *b, inference_buf_t *c, unsigned size,
                    unsigned op, unsigned fmt, unsigned shift, int32_t clip_lo, int32_t clip_hi)
{
    XVectoropkernel8_Set_a(&@VOP@, inference_buf_phys(a));
    XVectoropkernel8_Set_b(&@VOP@, b ? inference_buf_phys(b) : (u64)0);
    XVectoropkernel8_Set_c(&@VOP@, inference_buf_phys(c));
    XVectoropkernel8_Set_size(&@VOP@, size);
    XVectoropkernel8_Set_op(&@VOP@, op);
    XVectoropkernel8_Set_outer(&@VOP@, 1u);
    XVectoropkernel8_Set_a_inc(&@VOP@, 0u);
    XVectoropkernel8_Set_b_inc(&@VOP@, 0u);
    XVectoropkernel8_Set_act(&@VOP@, 0u);
    XVectoropkernel8_Set_fmt(&@VOP@, fmt);
    XVectoropkernel8_Set_shift(&@VOP@, shift);
    XVectoropkernel8_Set_clip_lo(&@VOP@, (uint32_t)clip_lo);
    XVectoropkernel8_Set_clip_hi(&@VOP@, (uint32_t)clip_hi);
    XVectoropkernel8_Start(&@VOP@);
}
"""

__all__ = ("enabled", "is_int8", "finalize", "simulate", "emit_call", "RUN_OP8_C", "FMT_I8",
           "Vectorop8Error")
