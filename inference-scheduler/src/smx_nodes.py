# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
VectorOPKernel's softmax in the scheduler (doc/plans/SOFTMAX_PLAN.md §2.3).

The kernel's softmax unit (``kernels/vectorop_rtl/rtl/vo_smx.sv``; ops 10 / 11,
registers ``smx_cm`` / ``smx_cfg`` / ``smx_mask``) computes the integer
specification of ``vectorop_smx.py`` bit for bit — an approximation of the
exact softmax within one LSB of P.  Three node kinds issue it:

  * ``SoftmaxVopNode`` — an ONNX ``Softmax`` (BERT) on Q8.8 DMA tensors, the
    last axis of at most 2048 elements: one ``OP_SOFTMAX`` call over the rows
    (scores at 2^-8, logit scale 1, P at 2^-8).  Chosen by ``from_onnx`` where
    the platform has the unit (``_vectorop_hw_config.VECTOROP_SOFTMAX``), else
    the host op ``SoftmaxNode`` (double precision) as before.
  * ``VitAttnSoftmaxVopNode`` — a ``VitAttnSoftmax`` with the attribute
    ``vsmx = 1`` (the vision frontend's ``vsmx`` option, the study policy
    ``pow2+p12+vgelu+vsmx``): one ``OP_SOFTMAX_T`` call — the keys-major
    scores s [C][T] -> P [nc][C], every key valid; with ``query_major = 1``
    (the scores query-major, s [T][C]: src/vit.py's query_major) one
    ``OP_SOFTMAX`` call over the rows instead — the same integer softmax, the
    row mode's contiguous runs at twice the column mode's rate.
  * ``LlmAttnSoftmaxVopNode`` — a prefill ``LlmAttnSoftmax`` with ``vsmx = 1``
    (the Llama frontend's ``vsmx`` option, ``pow2+sink+p12+vsmx``): per head
    of the group one ``OP_SOFTMAX_T`` call over the runtime key count
    keys = roundup(pos + n, Q), query row t valid over keys
    j < min(keys, pos + 1 + t) (smx_mask valid0 = pos + 1, period = T) —
    the padded rows t >= n too (they only feed padded rows).
  * ``LlmAttnSoftmaxNarrowNode`` — an ``LlmAttnSoftmax`` with ``vsmx = 1``
    whose scores are 8 columns a key (attribute ``s_cols``; the 8-bit decode
    on a platform with ``kernels.vectorop.smx_narrow``, the BCU-1525): one
    call of the unit's narrow column mode per KV group — its G*T <= 8 query
    columns, each head's score exponent through its column's shift offset
    (doc/plans/CONV8_WIDE_PLAN.md §9).
  * ``TtsAttnSoftmaxVopNode`` — Piper's encoder ``TtsAttnSoftmax`` with
    ``vsmx = 1`` (``PiperEncoderFrontend(vsmx=True)``, SOFTMAX_PLAN §5): the
    host op ``TtsAttnRelAdd`` adds the relative-key band to the scores, then
    one ``OP_SOFTMAX_T`` call over the bucket, keys j < n valid (n at run time).

A node with ``vsmx = 1`` needs the unit: its numbers are the kernel's, and the
host has no copy of them (the frontends set it only where the platform has the
unit).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, List, Optional

import numpy as np

from . import _vectorop_hw_config
from . import kernels
from . import vectorop_smx as smx
from .host_nodes import HostContext, SoftmaxNode, _attrs, _label, _resolve
from .llm_nodes import KEY_QUANTUM, LlmKernelNode, _attr_ints, _i32, _require, attn_keys
from .nodes import SchedulerError

OP_SOFTMAX = 10              # row mode (VectorOP.h)
OP_SOFTMAX_T = 11            # column mode
COL_BLOCK = 16               # column mode: query columns per block (outer % 16 == 0)


def enabled() -> bool:
    """The platform's VectorOPKernel has the softmax unit (read at call time,
    so a test can patch ``_vectorop_hw_config.VECTOROP_SOFTMAX``)."""
    return _vectorop_hw_config.VECTOROP_SOFTMAX


def narrow_enabled() -> bool:
    """... and its narrow column mode (kernels.vectorop.smx_narrow; at call time)."""
    return _vectorop_hw_config.VECTOROP_SOFTMAX and _vectorop_hw_config.VECTOROP_SMX_NARROW


def cfg_reg(cs: int, fp: int) -> int:
    """smx_cfg: Cs [5:0], f_p [12:8]."""
    return (int(cs) & 63) | ((int(fp) & 31) << 8)


def mask_reg(valid0: int, period: int = 0) -> int:
    """smx_mask: valid0 [15:0], period [31:16]."""
    return (int(valid0) & 0xFFFF) | ((int(period) & 0xFFFF) << 16)


def regs(f_s: int, sigma: float, f_p: int):
    """(smx_cm, smx_cfg) of scores at 2^-f_s, logit scale ``sigma``, P at 2^-f_p."""
    cm, cs = smx.scale_regs(f_s, sigma)
    return cm, cfg_reg(cs, f_p)


def _unpack(cfg: int):
    return int(cfg) & 63, (int(cfg) >> 8) & 31


@dataclass
class SmxVopNode(LlmKernelNode):
    """A node of VectorOPKernel softmax calls (run_softmax: the registers of
    run_op plus smx_cm / smx_cfg / smx_mask; element offsets into a and c)."""

    kernel_name: ClassVar[str] = "VectorOPKernel"
    uses_softmax_unit: ClassVar[bool] = True

    onnx_node:   object
    inputs:      list
    output:      object
    index:       int = 0
    align_elems: int = 8
    F:           int = 8

    # Compatibility shims (read by the layout / header passes)
    outer_count:        int  = field(default=1,    init=False)
    chunk_size:         int  = field(default=0,    init=False)
    aligned_chunk_size: int  = field(default=0,    init=False)
    a_advances:         bool = field(default=True, init=False)
    b_advances:         bool = field(default=True, init=False)
    arity:              int  = field(default=1,    init=False)

    @staticmethod
    def call(a: str, a_off, c: str, c_off, size, op: int, outer, a_inc, b_inc, cm: int, cfg: int,
             mask, indent: str = "    ", ncol: int = 0) -> str:
        """A run_softmax() call; on a platform with the narrow mode every call also sets
        smx_ncol (``ncol``, 0: the mode off — the register keeps its value between calls)."""
        name = "VECTOROP_SOFTMAX_T" if op == OP_SOFTMAX_T else "VECTOROP_SOFTMAX"
        u = lambda v: f"{v}u" if isinstance(v, int) else str(v)   # noqa: E731
        nc = f", 0x{int(ncol):08X}u" if narrow_enabled() else ""
        return (f"{indent}run_softmax({a}, {u(a_off)}, {c}, {u(c_off)}, {u(size)}, {name}, "
                f"{u(outer)}, {u(a_inc)}, {u(b_inc)},\n"
                f"{indent}            {cm}u, 0x{cfg:04X}u, {u(mask)}{nc});")


# ------------------------------------------------------------------ #
# ONNX Softmax (row mode)                                              #
# ------------------------------------------------------------------ #

@dataclass
class SoftmaxVopNode(SmxVopNode):
    """ONNX Softmax on VectorOPKernel (row mode): ``rows`` rows of ``n``
    elements, Q8.8 in and out — scores at 2^-8 with logit scale 1, P at 2^-8,
    every element valid."""
    rows: int = 1
    n:    int = 1
    cm:   int = 0
    cfg:  int = 0

    def reference(self, ins, dtype):  # noqa: ARG002
        raw = np.rint(np.asarray(ins[0], np.float64).reshape(self.rows, self.n) * 2.0 ** self.F)
        cs, fp = _unpack(self.cfg)
        p = smx.softmax_raw(raw.astype(np.int64), self.n, self.cm, cs, fp)
        return (p / 2.0 ** fp).reshape(self.output.shape)

    def _strides(self, layouts: dict):
        """(a_inc, b_inc): the rows' strides in the input / output layouts —
        n where the buffer has no gaps (flat, or chunks without alignment
        padding), a chunked layout's stride where its chunks are the rows."""
        out = []
        for t in (self.inputs[0], self.output):
            lay = layouts.get(t.onnx_name) if layouts else None
            if lay is None or lay.n_chunks <= 1 or not lay.is_strided:
                out.append(self.n)
                continue
            if lay.chunk != self.n or lay.stride % self.align_elems:
                raise SchedulerError(
                    f"Softmax node '{_label(self.onnx_node)}': tensor '{t.onnx_name}' is laid "
                    f"out in chunks of {lay.chunk} at stride {lay.stride}, not rows of {self.n}")
            out.append(lay.stride)
        return tuple(out)

    def kernel_calls(self, layouts: dict) -> list:
        from .perf_calls import KernelCall
        a_inc, b_inc = self._strides(layouts)
        return [KernelCall.of("VectorOPKernel", op=OP_SOFTMAX, size=self.n, outer=self.rows,
                              a_inc=a_inc, b_inc=b_inc, act=0)]

    def describe(self) -> str:
        return (f"rows={self.rows} n={self.n} on VectorOPKernel's softmax unit (row mode; "
                f"Q8.8 in and out)")

    def emit_comment(self) -> str:
        return (f"    /* [{self.index}] Softmax({self.inputs[0].onnx_name}) -> {self.output.onnx_name}"
                f"  [{self.rows}][{self.n}] on VectorOPKernel's softmax unit (row mode) */")

    def emit_call(self, layouts: dict) -> str:
        a_inc, b_inc = self._strides(layouts)
        return self.call(self.inputs[0].c_name, 0, self.output.c_name, 0, self.n, OP_SOFTMAX,
                         self.rows, a_inc, b_inc, self.cm, self.cfg, mask_reg(self.n))


def softmax_ineligible(host: SoftmaxNode, tensors, dtype) -> Optional[str]:
    """Why the ONNX Softmax ``host`` cannot run on the unit, or None."""
    if not enabled():
        return ("the platform's VectorOPKernel has no softmax unit "
                "(platforms/<platform>.json kernels.vectorop.softmax, AXI_VECTOROP_SOFTMAX)")
    if getattr(dtype, "name", "") != "ap_fixed<16,8>":
        return f"the softmax unit reads ap_fixed<16,8>, not {getattr(dtype, 'name', dtype)}"
    for t in (host.inputs[0], host.output):
        if t.exp is not None or t.host is not None or t.is_state:
            return f"tensor '{t.onnx_name}' is not a plain Q8.8 DMA tensor"
    if host.n > smx.MAX_ROW:
        return f"rows of {host.n} elements (the unit buffers {smx.MAX_ROW})"
    if host.rows > 1 and host.n % host.align_elems:
        return f"rows of {host.n} elements are not 16-byte aligned"
    return None


def from_onnx_softmax(node, tensors, index: int, align_elems: int, ctx: HostContext, dtype):
    """The scheduled node of an ONNX Softmax: SoftmaxVopNode where the unit can
    run it, else the host SoftmaxNode."""
    host = SoftmaxNode.from_onnx_node(node, tensors, index, align_elems, ctx)
    if softmax_ineligible(host, tensors, dtype) is not None:
        return host
    cm, cfg = regs(ctx.frac_bits, 1.0, ctx.frac_bits)
    return SoftmaxVopNode(onnx_node=node, inputs=list(host.inputs), output=host.output,
                          index=index, align_elems=align_elems, F=ctx.frac_bits,
                          rows=host.rows, n=host.n, cm=cm, cfg=cfg)


# ------------------------------------------------------------------ #
# VitAttnSoftmax (column mode, static keys)                            #
# ------------------------------------------------------------------ #

@dataclass
class VitAttnSoftmaxVopNode(SmxVopNode):
    """VitAttnSoftmax on VectorOPKernel (column mode): s [C][T] raw scores at
    2^-f_s -> P [nc][C] raw at 2^-f_p, query columns c0 .. c0 + nc - 1,
    every key valid.  ``query_major``: s [T][C] (a row per query), the row
    mode over the rows c0 .. c0 + nc - 1 — the same P."""
    T:   int = 1
    C:   int = 16
    c0:  int = 0
    nc:  int = 0
    cm:  int = 0
    cfg: int = 0
    query_major: bool = False

    @classmethod
    def from_host(cls, host, node):
        """``host``: the VitAttnSoftmaxNode the attribute vsmx = 1 replaces."""
        T, C, c0, nc = host.T, host.C, host.c0, host.nc
        qm = int(_attrs(node).get("query_major", 0)) != 0
        _require(enabled(), node, "vsmx = 1 needs VectorOPKernel's softmax unit "
                                  "(kernels.vectorop.softmax, AXI_VECTOROP_SOFTMAX)")
        _require(C <= (smx.MAX_ROW if qm else smx.MAX_KEYS), node,
                 f"{C} keys (the unit takes {smx.MAX_ROW if qm else smx.MAX_KEYS})")
        if qm:
            _require(C % 8 == 0, node, f"query-major scores [{T}][{C}]: 16-byte aligned rows")
        else:
            _require(nc % COL_BLOCK == 0 and c0 % 8 == 0 and T % 8 == 0 and C % 8 == 0, node,
                     f"columns [{c0}, {nc}] of {T}, {C} keys: the unit takes blocks of "
                     f"{COL_BLOCK} columns at 16-byte aligned rows")
        cm, cfg = regs(host.fs, host.scale, host.fp)
        return cls(onnx_node=node, inputs=list(host.inputs), output=host.output, index=host.index,
                   align_elems=host.align_elems, F=host.F, T=T, C=C, c0=c0, nc=nc, cm=cm, cfg=cfg,
                   query_major=qm)

    def reference(self, ins, dtype):  # noqa: ARG002
        cs, fp = _unpack(self.cfg)
        s = np.asarray(ins[0], np.float64).astype(np.int64)
        if self.query_major:                                     # s [T][C]: the rows c0 ..
            return smx.softmax_raw(s[self.c0:self.c0 + self.nc], self.C, self.cm, cs, fp).astype(np.float64)
        s = s[:, self.c0:self.c0 + self.nc]                      # [C][nc]
        return smx.softmax_cols(s, self.C, self.cm, cs, fp).astype(np.float64)

    def kernel_calls(self, layouts: dict) -> list:  # noqa: ARG002
        from .perf_calls import KernelCall
        if self.query_major:
            return [KernelCall.of("VectorOPKernel", op=OP_SOFTMAX, size=self.C, outer=self.nc,
                                  a_inc=self.C, b_inc=self.C, act=0)]
        return [KernelCall.of("VectorOPKernel", op=OP_SOFTMAX_T, size=self.C, outer=self.nc,
                              a_inc=self.T, b_inc=self.C, act=0)]

    def describe(self) -> str:
        cols = f" (queries {self.c0}..{self.c0 + self.nc - 1})" if (self.c0, self.nc) != (0, self.T) else ""
        cs, fp = _unpack(self.cfg)
        mode = "row mode, query-major scores" if self.query_major else "column mode"
        return (f"{self.T} queries{cols} x {self.C} keys on VectorOPKernel's softmax unit "
                f"({mode}; Cm {self.cm} >> {cs}, P at 2^-{fp})")

    def emit_comment(self) -> str:
        shape, mode = ((f"[{self.T}][{self.C}]", "row mode") if self.query_major
                       else (f"[{self.C}][{self.T}]", "column mode"))
        return (f"    /* [{self.index}] VitAttnSoftmax({self.inputs[0].onnx_name}) -> "
                f"{self.output.onnx_name}  s {shape} -> P [{self.nc}][{self.C}] on "
                f"VectorOPKernel's softmax unit ({mode}) */")

    def emit_call(self, layouts: dict) -> str:  # noqa: ARG002
        if self.query_major:
            return self.call(self.inputs[0].c_name, self.c0 * self.C, self.output.c_name, 0, self.C,
                             OP_SOFTMAX, self.nc, self.C, self.C, self.cm, self.cfg, mask_reg(self.C))
        return self.call(self.inputs[0].c_name, self.c0, self.output.c_name, 0, self.C,
                         OP_SOFTMAX_T, self.nc, self.T, self.C, self.cm, self.cfg,
                         mask_reg(self.C))


# ------------------------------------------------------------------ #
# LlmAttnSoftmax, prefill (column mode, runtime keys, causal)          #
# ------------------------------------------------------------------ #

@dataclass
class LlmAttnSoftmaxVopNode(SmxVopNode):
    """The prefill LlmAttnSoftmax of KV group ``group`` on VectorOPKernel: per
    head h' < G one column-mode call over s_g [C][G*T] (columns h'*T .. +T) ->
    P_g rows h'*T .. +T at the runtime row stride keys = roundup(pos + n, Q);
    row t valid over keys j < min(keys, pos + 1 + t) — or, ``causal`` = 0, every
    row over j < min(keys, pos + n) (smx_mask valid0 = pos + n, period 0); with
    ``prefix_lm`` (causal = 2) every row over j < pos + n - 1 (at least 1).

    A cache of more rows than the unit's column mode takes (C > smx.MAX_KEYS:
    Qwen3's 4096 positions, doc/plans/CHAT_PLAN.md §33): at keys <= MAX_KEYS the
    calls as above, beyond them the same integer specification on the A53
    (``llm_smx_unit_cols``, SMX_UNIT_C) — the R5's batch flushed first, no Start,
    so the lane's next kernel_wait() returns at once (kernel_skip)."""
    # a runtime key count (as LlmAttnConvNode's): the timing / calibration price
    # its calls at keys_of(sn) keys, kernel_calls(layouts, keys=...)
    static: ClassVar[bool] = False

    T:     int = 1
    G:     int = 1
    C:     int = 16
    Q:     int = KEY_QUANTUM
    group: int = 0
    has_n: bool = True
    causal: bool = True
    prefix_lm: bool = False
    cm:    List[int] = field(default_factory=list)                 # [G]
    cfg:   List[int] = field(default_factory=list)                 # [G]

    @classmethod
    def from_host(cls, host, node):
        """``host``: the LlmAttnSoftmaxNode the attribute vsmx = 1 replaces."""
        _require(enabled(), node, "vsmx = 1 needs VectorOPKernel's softmax unit "
                                  "(kernels.vectorop.softmax, AXI_VECTOROP_SOFTMAX)")
        _require(host.T % COL_BLOCK == 0, node, f"{host.T} query rows: the unit takes blocks of "
                                                f"{COL_BLOCK}")
        _require(host.Q % 8 == 0 and host.C < 1 << 16, node, "key quantum / cache rows")
        cm, cfg = [], []
        for h in range(host.G):
            a, b = regs(int(host.fs[h]), host.scale, int(host.fp[h]))
            cm.append(a)
            cfg.append(b)
        return cls(onnx_node=node, inputs=list(host.inputs), output=host.output, index=host.index,
                   align_elems=host.align_elems, F=host.F, T=host.T, G=host.G, C=host.C, Q=host.Q,
                   group=host.group, has_n=host.has_n, causal=host.causal, prefix_lm=host.prefix_lm,
                   cm=cm, cfg=cfg)

    def reference(self, ins, dtype):  # noqa: ARG002
        T, G, C = self.T, self.G, self.C
        s = np.asarray(ins[0], np.float64).astype(np.int64)                # [C][G*T]
        pos = _i32(ins[1])
        n, keys = attn_keys(pos, _i32(ins[2]) if self.has_n else T, T, C, self.Q)
        valid = (smx.causal_valid(T, pos + 1, T, keys) if self.causal     # [T]
                 else np.full(T, max(min(keys, pos + n) - int(self.prefix_lm), 1), np.int64))
        P = np.zeros((G * T, C))
        for h in range(G):
            cs, fp = _unpack(self.cfg[h])
            P[h * T:(h + 1) * T, :keys] = smx.softmax_cols(s[:keys, h * T:(h + 1) * T], valid,
                                                           self.cm[h], cs, fp)
        return P

    @property
    def skips_start(self) -> bool:
        """Beyond the unit's keys the node runs on the A53 without a Start
        (CodeGenerator: kernel_skip / kernel_wait)."""
        return self.C > smx.MAX_KEYS

    def kernel_calls(self, layouts: dict, keys: int = None) -> list:  # noqa: ARG002
        """The G calls emit_call() issues at ``keys`` keys (default the most a
        call reads: C, at most the unit's MAX_KEYS); none beyond MAX_KEYS (the
        A53's)."""
        from .perf_calls import KernelCall
        keys = min(self.C, smx.MAX_KEYS) if keys is None else int(keys)
        if keys > smx.MAX_KEYS:
            return []
        return [KernelCall.of("VectorOPKernel", op=OP_SOFTMAX_T, size=keys, outer=self.T,
                              a_inc=self.G * self.T, b_inc=keys, act=0)] * self.G

    def describe(self) -> str:
        return (f"group {self.group}: {self.G} heads x {self.T} query rows on VectorOPKernel's "
                f"softmax unit (column mode; keys = roundup(pos + n, {self.Q}) at run time, "
                + ("causal: row t over keys <= pos + t)" if self.causal else
                   "every row over keys < pos + n - 1)" if self.prefix_lm else "every row over keys < pos + n)"))

    def emit_comment(self) -> str:
        return (f"    /* [{self.index}] LlmAttnSoftmax({self.inputs[0].onnx_name}) -> "
                f"{self.output.onnx_name}  group {self.group}: s [keys][{self.G * self.T}] -> "
                f"P [{self.G * self.T}][keys] on VectorOPKernel's softmax unit, {self.G} call(s); "
                f"keys = roundup(pos + n, {self.Q}), "
                + ("row t valid to pos + t */" if self.causal else
                   "every row valid to pos + n - 1 */" if self.prefix_lm else "every row valid to pos + n */"))

    def emit_call(self, layouts: dict) -> str:  # noqa: ARG002
        s, pos = self.inputs[0].c_name, self.inputs[1].c_name
        n = f"(unsigned){self.inputs[2].c_name}[0]" if self.has_n else f"{self.T}u"
        lines = ["    {",
                 f"        const unsigned _pos = (unsigned){pos}[0];",
                 f"        const unsigned _keys = llm_keys(_pos, {n}, {self.T}u, {self.C}u, {self.Q}u);",
                 (f"        const unsigned _mask = ((_pos + 1u) & 0xFFFFu) | ({self.T}u << 16);"
                  if self.causal else
                  "        const unsigned _valid = llm_keys_valid(_pos, " + n + f", {self.T}u, {self.C}u);\n"
                  "        const unsigned _mask = _valid > 1u ? _valid - 1u : 1u;"
                  if self.prefix_lm else
                  "        const unsigned _mask = llm_keys_valid(_pos, " + n + f", {self.T}u, {self.C}u);")]
        ind = "        "
        if self.skips_start:
            lines.append(f"        if (_keys <= {smx.MAX_KEYS}u) {{")
            ind = "            "
        for h in range(self.G):
            if h:
                lines.append(f"{ind}kernel_wait(KERNEL_VECTOROP);")
            lines.append(self.call(s, h * self.T, self.output.c_name, f"{h * self.T}u * _keys",
                                   "_keys", OP_SOFTMAX_T, self.T, self.G * self.T, "_keys",
                                   self.cm[h], self.cfg[h], "_mask", indent=ind))
        if self.skips_start:
            P = self.output.c_name
            lines += [
                "        } else {",
                f"            /* beyond the unit's {smx.MAX_KEYS} keys: its integer specification on the A53 —",
                "             * the scores after the R5's batch, no Start on the lane (kernel_skip) */",
                "            const int16_t *_s;",
                "            int16_t       *_p;",
                "            INFERENCE_RPU_FLUSH();",
                f"            inference_buf_sync_from_device({s});",
                f"            _s = (const int16_t *)inference_buf_ptr({s});",
                f"            _p = (int16_t *)inference_buf_ptr({P});"]
            for h in range(self.G):
                lines.append(f"            llm_smx_unit_cols(_s, {self.G * self.T}u, {h * self.T}u, {self.T}u, "
                             f"_keys, _mask, {self.cm[h]}u, 0x{self.cfg[h]:04X}u, _p + (size_t){h * self.T}u * _keys);")
            lines += [f"            inference_buf_sync_to_device({P});",
                      "            kernel_skip(KERNEL_VECTOROP);",
                      "        }"]
        lines.append("    }")
        return "\n".join(lines)


@dataclass
class LlmAttnSoftmaxNarrowNode(SmxVopNode):
    """The LlmAttnSoftmax of KV group ``group`` in one call of the unit's narrow
    column mode (the 8-bit decode on a platform with kernels.vectorop.smx_narrow,
    doc/plans/CONV8_WIDE_PLAN.md §9): the scores s_g [C][W] keys-major, W = 8
    columns a key (the q.K^T's y pattern), columns q = h' T + t < G*T valid ->
    P_g [G*T][keys] at the runtime row stride keys = roundup(pos + n, Q); column q
    at the shift of its head's score exponent (vectorop_smx.narrow_regs: Cs of
    the coarsest head, an offset per column), row t valid over keys j <
    min(keys, pos + 1 + t) — or ``causal`` 0 / 2 as LlmAttnSoftmaxVopNode.
    Beyond the unit's NARROW_KEYS keys the same specification on the A53 per
    head (llm_smx_unit_cols, no Start: kernel_skip)."""
    static: ClassVar[bool] = False

    T:     int = 1
    G:     int = 1
    C:     int = 16
    W:     int = 8                                                  # the scores' row length
    Q:     int = KEY_QUANTUM
    group: int = 0
    has_n: bool = True
    causal: bool = True
    prefix_lm: bool = False
    cm:    int = 0
    cfg:   int = 0                                                  # Cs (the coarsest head's) | f_p
    offs:  List[int] = field(default_factory=list)                  # [G*T]: the columns' Cs offsets

    @classmethod
    def from_host(cls, host, node, width: int):
        """``host``: the LlmAttnSoftmaxNode the attribute vsmx = 1 replaces; ``width``:
        the scores' row length (attribute s_cols)."""
        _require(narrow_enabled(), node, "s_cols: the softmax unit's narrow column mode "
                                         "(kernels.vectorop.smx_narrow, AXI_VECTOROP_SMX_NARROW)")
        M = host.G * host.T
        _require(M <= smx.NARROW_COLS and width == smx.NARROW_COLS, node,
                 f"{host.G} heads x {host.T} rows in rows of {width}: the narrow mode takes "
                 f"{smx.NARROW_COLS} columns a key")
        _require(host.Q % 8 == 0 and host.C < 1 << 16, node, "key quantum / cache rows")
        fp = {int(x) for x in host.fp}
        _require(len(fp) == 1, node, f"P exponents {sorted(fp)}: one per call")
        try:
            cm, cs, offs = smx.narrow_regs(np.repeat(np.asarray(host.fs, np.int64), host.T), host.scale)
        except ValueError as e:
            raise SchedulerError(f"{_label(node)}: {e}") from e
        return cls(onnx_node=node, inputs=list(host.inputs), output=host.output, index=host.index,
                   align_elems=host.align_elems, F=host.F, T=host.T, G=host.G, C=host.C, W=width, Q=host.Q,
                   group=host.group, has_n=host.has_n, causal=host.causal, prefix_lm=host.prefix_lm,
                   cm=cm, cfg=cfg_reg(cs, fp.pop()), offs=offs)

    @property
    def ncol(self) -> int:
        return smx.ncol_reg(self.offs)

    def _valid(self, pos: int, n: int, keys: int) -> np.ndarray:
        """[G*T]: each column's valid length (smx_mask)."""
        T = self.T
        v = (smx.causal_valid(T, pos + 1, T, keys) if self.causal
             else np.full(T, max(min(keys, pos + n) - int(self.prefix_lm), 1), np.int64))
        return np.tile(v, self.G)

    def reference(self, ins, dtype):  # noqa: ARG002
        T, M, C = self.T, self.G * self.T, self.C
        s = np.asarray(ins[0], np.float64).astype(np.int64)                # [C][W]
        pos = _i32(ins[1])
        n, keys = attn_keys(pos, _i32(ins[2]) if self.has_n else T, T, C, self.Q)
        cs, fp = _unpack(self.cfg)
        P = np.zeros((M, C))
        P[:, :keys] = smx.softmax_narrow(s[:keys], self._valid(pos, n, keys), self.cm, cs, fp, self.offs)
        return P

    @property
    def skips_start(self) -> bool:
        """Beyond the unit's keys the node runs on the A53 without a Start."""
        return self.C > smx.NARROW_KEYS

    def kernel_calls(self, layouts: dict, keys: int = None) -> list:  # noqa: ARG002
        """The call emit_call() issues at ``keys`` keys (default C, at most NARROW_KEYS);
        none beyond NARROW_KEYS (the A53's)."""
        from .perf_calls import KernelCall
        keys = min(self.C, smx.NARROW_KEYS) if keys is None else int(keys)
        if keys > smx.NARROW_KEYS:
            return []
        return [KernelCall.of("VectorOPKernel", op=OP_SOFTMAX_T, size=keys, outer=self.G * self.T,
                              a_inc=self.W, b_inc=keys, act=0)]

    def describe(self) -> str:
        return (f"group {self.group}: {self.G} heads x {self.T} query rows on VectorOPKernel's "
                f"softmax unit (narrow column mode, shift offsets {self.offs}; keys = roundup(pos + n, "
                f"{self.Q}) at run time)")

    def emit_comment(self) -> str:
        return (f"    /* [{self.index}] LlmAttnSoftmax({self.inputs[0].onnx_name}) -> "
                f"{self.output.onnx_name}  group {self.group}: s [keys][{self.W}] ({self.G * self.T} "
                f"columns) -> P [{self.G * self.T}][keys] in one call of VectorOPKernel's narrow "
                f"softmax (the columns' shift offsets {self.offs}); keys = roundup(pos + n, {self.Q}) */")

    def emit_call(self, layouts: dict) -> str:  # noqa: ARG002
        s, pos = self.inputs[0].c_name, self.inputs[1].c_name
        n = f"(unsigned){self.inputs[2].c_name}[0]" if self.has_n else f"{self.T}u"
        M = self.G * self.T
        lines = ["    {",
                 f"        const unsigned _pos = (unsigned){pos}[0];",
                 f"        const unsigned _keys = llm_keys(_pos, {n}, {self.T}u, {self.C}u, {self.Q}u);",
                 (f"        const unsigned _mask = ((_pos + 1u) & 0xFFFFu) | ({self.T}u << 16);"
                  if self.causal else
                  "        const unsigned _valid = llm_keys_valid(_pos, " + n + f", {self.T}u, {self.C}u);\n"
                  "        const unsigned _mask = _valid > 1u ? _valid - 1u : 1u;"
                  if self.prefix_lm else
                  "        const unsigned _mask = llm_keys_valid(_pos, " + n + f", {self.T}u, {self.C}u);")]
        ind = "        "
        if self.skips_start:
            lines.append(f"        if (_keys <= {smx.NARROW_KEYS}u) {{")
            ind = "            "
        elif self.causal and not self.has_n:   # the card's sequencer computes them from the position
            lines += [x for x in (kernels.seq_keys_calc("VectorOPKernel", r, "_pos", self.T, self.C, self.Q)
                                  for r in ("size", "b_inc")) if x]
            lines.append(kernels.seq_calc("VectorOPKernel", "smx_mask", "_pos", a=1))
            lines = [x for x in lines if x]
        lines.append(self.call(s, 0, self.output.c_name, 0, "_keys", OP_SOFTMAX_T, M, self.W, "_keys",
                               self.cm, self.cfg, "_mask", indent=ind, ncol=self.ncol))
        if self.skips_start:
            P = self.output.c_name
            cs, fp = _unpack(self.cfg)
            lines += [
                "        } else {",
                f"            /* beyond the unit's {smx.NARROW_KEYS} keys: its integer specification on the "
                "A53 (kernel_skip) */",
                "            const int16_t *_s;",
                "            int16_t       *_p;",
                "            INFERENCE_RPU_FLUSH();",
                f"            inference_buf_sync_from_device({s});",
                f"            _s = (const int16_t *)inference_buf_ptr({s});",
                f"            _p = (int16_t *)inference_buf_ptr({P});"]
            for h in range(self.G):
                cfg_h = cfg_reg(min(cs + self.offs[h * self.T], 63), fp)
                lines.append(f"            llm_smx_unit_cols(_s, {self.W}u, {h * self.T}u, {self.T}u, _keys, "
                             f"_mask, {self.cm}u, 0x{cfg_h:04X}u, _p + (size_t){h * self.T}u * _keys);")
            lines += [f"            inference_buf_sync_to_device({P});",
                      "            kernel_skip(KERNEL_VECTOROP);",
                      "        }"]
        lines.append("    }")
        return "\n".join(lines)


# ------------------------------------------------------------------ #
# TtsAttnSoftmax (Piper's encoder; column mode, n keys at run time)     #
# ------------------------------------------------------------------ #

@dataclass
class TtsAttnSoftmaxVopNode(SmxVopNode):
    """TtsAttnSoftmax with vsmx = 1 on VectorOPKernel (column mode): the
    logits l [C][T] (raw at 2^-f_s; TtsAttnRelAdd added the relative-key band)
    -> P [T][C] raw at 2^-f_p over the keys j < n of every query column
    (smx_mask valid0 = n at run time, at least 1; period 0).  The padded query
    columns t >= n feed only P.V's padded rows, which the merge never reads."""
    T:   int = 1
    C:   int = 16
    cm:  int = 0
    cfg: int = 0

    @classmethod
    def from_onnx_node(cls, node, tensors, index: int, align_elems: int, ctx: HostContext):
        lg = _resolve(tensors, node.input[0], node)
        n = _resolve(tensors, node.input[1], node)
        y = _resolve(tensors, node.output[0], node)
        a = _attrs(node)
        C, T = int(lg.shape[0]), int(lg.shape[1])
        _require(enabled(), node, "vsmx = 1 needs VectorOPKernel's softmax unit "
                                  "(kernels.vectorop.softmax, AXI_VECTOROP_SOFTMAX)")
        _require(C <= smx.MAX_KEYS, node, f"{C} keys (the unit takes {smx.MAX_KEYS})")
        _require(T % COL_BLOCK == 0 and C % 8 == 0, node,
                 f"{T} query columns, {C} keys: the unit takes blocks of {COL_BLOCK} columns at "
                 f"16-byte aligned rows")
        _require(list(y.shape) == [T, C], node, "P [T][C]")
        _require(n.host == "i32", node, "n: an int32 host tensor")
        cm, cfg = regs(_attr_ints(a, "s_exp", node, 1)[0], 1.0, _attr_ints(a, "p_exp", node, 1)[0])
        return cls(onnx_node=node, inputs=[lg, n], output=y, index=index, align_elems=align_elems,
                   F=ctx.frac_bits, T=T, C=C, cm=cm, cfg=cfg)

    def _valid(self, n: int) -> int:
        return min(max(int(n), 1), self.C)

    def reference(self, ins, dtype):  # noqa: ARG002
        lg = np.asarray(ins[0], np.float64).astype(np.int64).reshape(self.C, self.T)
        cs, fp = _unpack(self.cfg)
        return smx.softmax_cols(lg, self._valid(_i32(ins[1])), self.cm, cs, fp).astype(np.float64)

    def kernel_calls(self, layouts: dict) -> list:  # noqa: ARG002
        from .perf_calls import KernelCall
        return [KernelCall.of("VectorOPKernel", op=OP_SOFTMAX_T, size=self.C, outer=self.T,
                              a_inc=self.T, b_inc=self.C, act=0)]

    def describe(self) -> str:
        cs, fp = _unpack(self.cfg)
        return (f"{self.T} query columns x {self.C} keys (n valid at run time) on VectorOPKernel's "
                f"softmax unit (column mode; Cm {self.cm} >> {cs}, P at 2^-{fp})")

    def emit_comment(self) -> str:
        return (f"    /* [{self.index}] TtsAttnSoftmax({self.inputs[0].onnx_name}) -> "
                f"{self.output.onnx_name}  l [{self.C}][{self.T}] -> P [{self.T}][{self.C}] on "
                f"VectorOPKernel's softmax unit (column mode), keys j < n */")

    def emit_call(self, layouts: dict) -> str:  # noqa: ARG002
        n = self.inputs[1].c_name
        return "\n".join([
            "    {",
            f"        const int _n = {n}[0];",
            f"        const unsigned _mask = _n < 1 ? 1u : (_n > {self.C} ? {self.C}u : (unsigned)_n);",
            self.call(self.inputs[0].c_name, 0, self.output.c_name, 0, self.C, OP_SOFTMAX_T, self.T,
                      self.T, self.C, self.cm, self.cfg, "_mask", indent="        "),
            "    }"])


def vsmx_attr(node) -> bool:
    """The node asks for the softmax unit (attribute vsmx = 1)."""
    return int(_attrs(node).get("vsmx", 0)) != 0


# ------------------------------------------------------------------ #
# The unit's specification on the A53 (LlmAttnSoftmaxVopNode beyond     #
# MAX_KEYS keys)                                                        #
# ------------------------------------------------------------------ #

SMX_UNIT_C = r"""
/* ---- The attention softmax beyond VectorOPKernel's softmax unit, whose column mode
 * takes 1024 keys (src/smx_nodes.py LlmAttnSoftmaxVopNode): the unit's integer
 * specification (src/vectorop_smx.py softmax_cols) on the A53, bit for bit.  s
 * [keys][ld] raw int16 scores (keys-major); the T query columns c0 .. c0 + T - 1 ->
 * the rows P [T][keys]; query t over the keys j < min(keys, valid0 + (period ? t %
 * period : 0)) (the smx_mask fields), P_j = 0 beyond.  Work items are blocks of 32
 * query columns (one 64-byte line of a score row), split over the host threads; each
 * keeps its block query-major on its stack (X: 32 x (keys + 8) int16, 257 KiB at 4096
 * keys). */
#define LLM_SMXU_CB 32u
SMX_TAB_LITERAL
typedef struct {
    const int16_t *s;
    int16_t       *P;
    unsigned       ld, c0, T, keys, valid0, period, cm, cs, fp;
} llm_smxu_arg_t;

static void llm_smxu_range(void *arg, unsigned b, unsigned e)
{
    const llm_smxu_arg_t *a = (const llm_smxu_arg_t *)arg;
    const unsigned sh = 40u - a->fp, cm = a->cm, cs = a->cs, keys = a->keys, ld = a->ld;
    const unsigned kp = keys + 8u;                 /* X's row pitch: apart in the cache sets */
    const uint64_t half = 1ull << (sh - 1u);
    int16_t  X[(size_t)LLM_SMXU_CB * (keys + 8u)]; /* the block's scores, query-major */
    uint32_t E[keys];                              /* one query's e */
    unsigned blk;
    for (blk = b; blk < e; blk++) {
        const unsigned t0 = blk * LLM_SMXU_CB;
        const unsigned nt = a->T - t0 < LLM_SMXU_CB ? a->T - t0 : LLM_SMXU_CB;
        const int16_t *s0 = a->s + a->c0 + t0;
        unsigned i, j;
        /* the block's 64-byte piece of every score row, transposed: the passes below then
         * run along one query's keys (2.3x faster on the A53 than three passes over the
         * keys-major rows) */
        for (j = 0u; j < keys; j++) {
            const int16_t *r = s0 + (size_t)j * ld;
            __builtin_prefetch(r + 8u * ld);
            for (i = 0u; i < nt; i++)
                X[(size_t)i * kp + j] = r[i];
        }
        for (i = 0u; i < nt; i++) {
            const unsigned vi = a->valid0 + (a->period ? (t0 + i) % a->period : 0u);
            const unsigned v = vi < keys ? vi : keys;
            const int16_t *x = X + (size_t)i * kp;
            int16_t *Pi = a->P + (size_t)(t0 + i) * keys;
            int32_t m = INT32_MIN;
            uint64_t S = 0u, R;
            for (j = 0u; j < v; j++)
                m = x[j] > m ? x[j] : m;
            /* e = TAB[y & 4095] >> min(y >> 12, 63): 0 from y >> 12 = 32 on (TAB < 2^32) */
            for (j = 0u; j < v; j++) {
                const uint64_t y = ((uint64_t)(uint32_t)(m - x[j]) * cm) >> cs;
                const uint32_t ej = y < (32u << 12) ? llm_smxu_tab[y & 4095u] >> (unsigned)(y >> 12) : 0u;
                E[j] = ej;
                S += ej;
            }
            R = S ? (1ull << 40) / S : 0u;
            for (j = 0u; j < v; j++) {
                const uint64_t p = ((uint64_t)E[j] * R + half) >> sh;
                Pi[j] = (int16_t)(p > 32767u ? 32767u : p);
            }
            if (v < keys)
                memset(Pi + v, 0, (size_t)(keys - v) * sizeof(int16_t));
        }
    }
}

static void llm_smx_unit_cols(const int16_t *s, unsigned ld, unsigned c0, unsigned T, unsigned keys,
                              unsigned mask, unsigned cm, unsigned cfg, int16_t *P)
{
    llm_smxu_arg_t a;
    a.s = s; a.P = P; a.ld = ld; a.c0 = c0; a.T = T; a.keys = keys;
    a.valid0 = mask & 0xFFFFu; a.period = mask >> 16;
    a.cm = cm; a.cs = cfg & 63u; a.fp = (cfg >> 8) & 31u;
    host_parallel(llm_smxu_range, &a, (T + LLM_SMXU_CB - 1u) / LLM_SMXU_CB, 1u, 1u);
}
"""


def smx_unit_c_helpers() -> str:
    """SMX_UNIT_C with its exponential table (the host-ops section of a project with a
    node whose skips_start is true)."""
    t = [int(v) for v in smx.TAB]
    rows = ",\n".join("    " + ", ".join(f"{v}u" for v in t[i:i + 12]) for i in range(0, len(t), 12))
    return SMX_UNIT_C.replace("SMX_TAB_LITERAL",
                              f"static const uint32_t llm_smxu_tab[{len(t)}] = {{\n{rows}\n}};")


__all__ = ("OP_SOFTMAX", "OP_SOFTMAX_T", "COL_BLOCK", "enabled", "narrow_enabled", "cfg_reg", "mask_reg",
           "regs", "SmxVopNode", "SoftmaxVopNode", "VitAttnSoftmaxVopNode", "LlmAttnSoftmaxVopNode",
           "LlmAttnSoftmaxNarrowNode",
           "TtsAttnSoftmaxVopNode", "SMX_UNIT_C", "smx_unit_c_helpers",
           "softmax_ineligible", "from_onnx_softmax", "vsmx_attr")
