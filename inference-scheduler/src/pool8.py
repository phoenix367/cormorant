# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""PoolingKernel8 on the 8-bit platform (platforms/kv260_i8.json;
doc/plans/INT8_PLAN.md §10.8, §11.3 step 2.4; the contract
doc/kernels/POOL_I8_RTL_KERNEL.md).

PoolingKernel8 keeps PoolingKernel's MAX and AVG on Q8.8 (no Lp), so an int16 pool
node is the int16 kernel's call under the 8-bit driver's names
(``kernels.rename_8bit``, fmt and shift reset to 0).  A pool node on int8 tensors
(``dma: "i8"``, one exponent each) runs in the int8 mode (fmt b0), as
int8_spec.pool8 computes it:

    MAX  the largest in-bounds tap; the output keeps the input's exponent
    AVG  rne(S * 2^sh / d): S the in-bounds taps' sum, d = pool_h pool_w with
         count_include_pad, else the in-bounds taps; sh = f_out - f_in, |sh| <= 8
    y    saturated to [-128, 127]

Not yet: offset (unsigned) tensors.
"""

from __future__ import annotations

import numpy as np

from . import int8_spec as _s8
from . import platform_config
from .nodes import POOL_AVG, POOL_MAX, PoolNode, SchedulerError

FMT_I8 = 1                      # fmt b0: the int8 mode (b1 / b2: x / y offset)


class Pool8Error(SchedulerError):
    pass


def enabled() -> bool:
    return platform_config.is_i8()


def is_int8(sn) -> bool:
    return isinstance(sn, PoolNode) and any(t.dma == "i8" for t in (sn.inputs[0], sn.output))


def _exp(t, name: str) -> int:
    if t.exp is None or np.ndim(t.exp) != 0:
        raise Pool8Error(f"pool '{name}': int8 tensor '{t.onnx_name}' needs one exponent (exp)")
    return int(np.asarray(t.exp))


def finalize(nodes) -> int:
    """Refuse Lp on the 8-bit platform; set every int8 pool node's int8-mode
    registers (k8, fmt, shift).  Returns the count of int8 nodes."""
    n = 0
    lp = platform_config.kernel_flag("pool", "lp", True)
    for sn in nodes:
        if not isinstance(sn, PoolNode):
            continue
        name = sn.onnx_node.name or sn.output.onnx_name
        if sn.pool_type not in (POOL_MAX, POOL_AVG) and not lp:
            raise Pool8Error(f"pool '{name}': the platform's PoolingKernel has no Lp "
                             f"(platforms/{platform_config.name()}.json kernels.pool.lp)")
        if not is_int8(sn):
            continue
        x, y = sn.inputs[0], sn.output
        if x.dma != "i8" or y.dma != "i8":
            raise Pool8Error(f"pool '{name}': the int8 mode reads and writes int8 tensors only")
        fi, fo = _exp(x, name), _exp(y, name)
        if sn.pool_type == POOL_MAX:
            if fo != fi:
                raise Pool8Error(f"pool '{name}': an int8 MaxPool keeps the input's exponent "
                                 f"({fi}, not {fo})")
            sh = 0
        else:
            sh = fo - fi
            if abs(sh) > _s8.POOL8_SH_MAX:
                raise Pool8Error(f"pool '{name}': the output's exponent minus the input's, {sh}, "
                                 f"is outside +-{_s8.POOL8_SH_MAX}")
        sn.k8 = True
        sn.u8_ok = True                  # unsigned x / y: the fmt offset bits
        sn.pool8_u = (x.u8, y.u8)
        sn.pool8_fmt = FMT_I8 | (2 if x.u8 else 0) | (4 if y.u8 else 0)
        sn.pool8_shift = sh
        n += 1
    return n


def simulate(sn, x: np.ndarray) -> np.ndarray:
    """The int8 mode's output values for input values x (on its grid)."""
    fi = int(np.asarray(sn.inputs[0].exp))
    xu, yu = getattr(sn, "pool8_u", (False, False))
    q = np.rint(np.asarray(x, np.float64) * 2.0 ** fi).astype(np.int64) - (_s8.U8_OFFSET if xu else 0)
    y = _s8.pool8(q, sn.pool_h, sn.pool_w, sn.stride_h, sn.stride_w, sn.pad_top, sn.pad_left,
                  sn.out_h, sn.out_w, sn.dil_h, sn.dil_w, sn.pool_type, xu, yu, sn.pool8_shift,
                  bool(sn.count_include_pad))
    y = np.asarray(y, np.int64) + (_s8.U8_OFFSET if yu else 0)       # the unsigned value
    return y.astype(np.float64) / 2.0 ** (fi + sn.pool8_shift)


def emit_call(sn) -> str:
    return (f"    run_pool8({sn.inputs[0].c_name}, {sn.output.c_name},\n"
            f"              {sn.batch}u, {sn.channels}u, {sn.in_h}u, {sn.in_w}u, {sn.out_h}u, {sn.out_w}u,\n"
            f"              {sn.pool_h}u, {sn.pool_w}u, {sn.stride_h}u, {sn.stride_w}u,\n"
            f"              {sn.pad_top}u, {sn.pad_left}u, {sn.dil_h}u, {sn.dil_w}u,\n"
            f"              {sn.pool_type}u, {sn.count_include_pad}u, {sn.pool8_fmt}u,"
            f" (uint32_t)({sn.pool8_shift}));")


_REGS = ("batch", "channels", "in_h", "in_w", "out_h", "out_w", "pool_h", "pool_w", "stride_h", "stride_w",
         "pad_top", "pad_left", "dil_h", "dil_w", "pool_type", "count_include_pad", "fmt", "shift")
RUN_POOL8_C = (
    "/*\n"
    " * run_pool8() — PoolingKernel8's int8 mode (src/pool8.py): fmt b0 the int8 mode,\n"
    " * shift the AVG's output exponent minus the input's.  NON-BLOCKING, as run_pool().\n"
    " */\n"
    "static void run_pool8(inference_buf_t *x, inference_buf_t *y,\n"
    "    unsigned batch, unsigned channels, unsigned in_h, unsigned in_w, unsigned out_h, unsigned out_w,\n"
    "    unsigned pool_h, unsigned pool_w, unsigned stride_h, unsigned stride_w,\n"
    "    unsigned pad_top, unsigned pad_left, unsigned dil_h, unsigned dil_w,\n"
    "    unsigned pool_type, unsigned count_include_pad, unsigned fmt, uint32_t shift)\n"
    "{\n"
    "    XPoolingkernel8_Set_x(&@POOL@, inference_buf_phys(x));\n"
    "    XPoolingkernel8_Set_y(&@POOL@, inference_buf_phys(y));\n"
    + "".join(f"    XPoolingkernel8_Set_{r}(&@POOL@, {r});\n" for r in _REGS)
    + "    XPoolingkernel8_Set_lp_order(&@POOL@, 0u);\n"
    "    XPoolingkernel8_Start(&@POOL@);\n"
    "}\n")

__all__ = ("enabled", "is_int8", "finalize", "simulate", "emit_call", "RUN_POOL8_C", "Pool8Error")
