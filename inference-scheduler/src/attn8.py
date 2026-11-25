# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""The FPGA attention's kernel calls on the 8-bit platform (platforms/kv260_i8.json;
doc/plans/INT8_PLAN.md §11.4 step 3; the study's llm_study.Model.attn8_head with i8r1 +
i8p16).  src/llama.py ``i8`` gives LlmAttnScores / LlmAttnPV the attribute ``i8 = 1``;
the caches are int8 DMA states (``dma: "i8"``) at one exponent per KV head (k8 / vc8),
the q image int8 raw at q8 per head (RowOpsKernel8's ROPE, AttnPrepRoNode ``i8``).

    q.K^T  ConvKernel8 (LlmAttnScores8Node): weight = the group's K cache rows [keys][HD]
           (the ConvKernel8 layout of a 1 x 1 kernel), x = the group's q image, out_ch =
           keys; the score of head h at f_s[h] needs the shift sh_h = f_q8[h] + 7 + f_k8
           - f_s[h], one per pixel (head), where the kernel's is one per output channel
           (key).  So x is BLOCKED: the δ plane (a constant, one byte per 32 channels and
           pixel) holds δ_h = sh_h - S, the records the shift S = min_h sh_h, and
           rne(sum q k 2^(7 - δ_h) / 2^S) = rne(sum q k 2^7 / 2^sh_h): the study's score,
           exactly.  y int16 raw at f_s[h].
    P.V    MatmulKernel8 (LlmAttnPV8Node), W8A16: A = P [G*T][keys] int16 raw at 2^-p_exp
           (the softmax's, row stride keys), B = the group's V cache rows [keys][HD], int8
           row-major at the byte offset g C HD, C = o [G*T][HD] int8 raw at f_o (o_proj's
           int8 input, pv8): sat8(rne(sum P v / 2^(p_exp + f_v8 - f_o))).

Both key counts are runtime values (keys = llm_keys(pos, n, T, C, Q)), as
LlmAttnConvNode's."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, List, Tuple

import numpy as np

from . import int8_spec as _s8
from . import platform_config
from .llm_nodes import (KEY_QUANTUM, HostContext, LlmAttnConvNode, LlmKernelNode, _attr_ints, _heads_attrs,
                        _i32, _llm_inputs, _require, _resolve, attn_keys)
from .matmul8 import FMT_A16, SHIFT_MAX, bytes_as_data, records
from .tensor import TensorInfo

FMT_X_BLOCKED = 1             # ConvKernel8 fmt b1:0: x int8 blocked (the δ plane d)
FMT_Y16 = 4                   # ConvKernel8 fmt b2: y int16
CONV_SHIFT_MAX = 39


def _one_exp(t, lo: int, hi: int, node, what: str) -> int:
    """The single exponent of the channels [lo, hi) of ``t``."""
    e = np.asarray(t.exp_channels(8), np.int64).reshape(-1)[lo:hi]
    _require(e.size and (e == e[0]).all(), node, f"{what}: one exponent per KV head")
    return int(e[0])


def _const(tensors: dict, name: str, data: bytes) -> TensorInfo:
    t = TensorInfo(onnx_name=name, shape=[(len(data) + 1) // 2], dtype="float32", data=bytes_as_data(data))
    tensors[name] = t
    return t


@dataclass
class LlmAttnScores8Node(LlmAttnConvNode):
    """q.K^T of KV group ``group`` on ConvKernel8 (see the module docstring).
    inputs = [K cache, q image, pos, (n), records, δ plane]."""
    S:     int = 0                                                   # the records' shift
    delta: np.ndarray = field(default=None, repr=False)              # [G*T] δ per pixel
    fk8:   int = 0                                                   # the K cache's exponent (group)
    fmt8:  int = FMT_X_BLOCKED | FMT_Y16
    k8:    bool = True

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        _require(platform_config.is_i8(), node, "i8 = 1: the 8-bit platform's ConvKernel8 only")
        ins = _llm_inputs(node, tensors)
        _require(len(ins) == 4, node, "inputs: cache_k, qx, pos, n (may be empty: n = T)")
        kc, qx, pos, n = ins
        y = _resolve(tensors, node.output[0], node)
        a, H, KV, HD = _heads_attrs(node)
        G = H // KV
        g = int(a["group"])
        _require(0 <= g < KV, node, f"group {g} of {KV}")
        C = int(kc.shape[0])
        T = qx.numel // (KV * HD * G)
        Q = int(a.get("key_quantum", KEY_QUANTUM))
        _require(int(a.get("qk_kw", 1)) == 1, node, "i8: the q image at qk_kw = 1")
        _require(C % Q == 0 and Q % KEY_QUANTUM == 0, node, f"cache rows {C} % key_quantum {Q}")
        _require(kc.is_state and kc.dma == "i8" and kc.group_layout == (KV, HD) and kc.group_kw == 1, node,
                 "cache_k: an int8 DMA state stored group-major, rows not interleaved")
        _require(qx.dma == "i8" and not qx.is_host and list(qx.shape) == [KV, HD, G * T], node,
                 f"qx: an int8 DMA tensor [{KV}][{HD}][{G * T}]")
        _require(y.dma is None and not y.is_host and list(y.shape) == [C, G * T], node,
                 f"scores: an int16 DMA tensor [{C}][{G * T}]")
        for t, w in ((pos, "pos"), (n, "n")):
            _require(t is None or t.host == "i32", node, f"{w} must be an i32 host tensor")
        fq8 = np.asarray(_attr_ints(a, "q8_exp", node, G), np.int64)
        fs = np.asarray(_attr_ints(a, "s_exp", node, G), np.int64)
        fk8 = int(a["k8_exp"])
        _require(_one_exp(kc, g * HD, (g + 1) * HD, node, "cache_k") == fk8, node,
                 f"cache_k's exponent for group {g} is not k8_exp {fk8}")
        sh = fq8 + 7 + fk8 - fs
        S = int(sh.min())
        _require(0 <= S and int(sh.max()) <= CONV_SHIFT_MAX and int(sh.max()) - S <= 7, node,
                 f"the scores' shifts f_q8 + 7 + f_k8 - f_s {sorted(set(sh.tolist()))}: within [0, "
                 f"{CONV_SHIFT_MAX}], at most 7 apart in a group (the δ plane)")
        M = G * T
        from ._conv_hw_config import CONV_MAX_ACC_PERSIST_ENTRIES, CONV_MAX_IN_CH, CONV_MAX_OUT_CH
        _require(C <= CONV_MAX_OUT_CH and HD <= CONV_MAX_IN_CH, node, "beyond ConvKernel8's bounds")
        oh, ow, est = LlmAttnConvNode._plan("qk", T, G, HD, C, 1, M, -(-C // 16) * 16,
                                            CONV_MAX_ACC_PERSIST_ENTRIES, Q, False)
        delta = np.repeat(sh - S, T)                                  # pixel p = h' T + t
        rec = _const(tensors, f"{y.onnx_name}__att8_p", records(np.zeros(C, np.int64), np.full(C, S)))
        nb = -(-HD // 32)
        dpl = _const(tensors, f"{y.onnx_name}__att8_d",
                     np.tile(delta.astype(np.uint8), nb).tobytes())  # [ceil(HD/32)][out_h][out_w]
        return cls(onnx_node=node, inputs=[kc, qx, pos] + ([n] if n is not None else []) + [rec, dpl],
                   output=y, index=index, align_elems=align_elems, kind="qk", group=g, T=T, H=H, KV=KV,
                   HD=HD, C=C, kw=1, out_h=oh, out_w=ow, Q=Q, F=ctx.frac_bits, est_cycles=est, static=False,
                   has_n=n is not None, S=S, delta=delta, fk8=fk8)

    def emit_comment(self) -> str:
        return (f"    /* [{self.index}] {self.onnx_node.op_type}({self.inputs[0].onnx_name}, "
                f"{self.inputs[1].onnx_name}) -> {self.output.onnx_name}  q.K^T group {self.group} on "
                f"ConvKernel8: weight = the K cache rows (int8), x = qx int8 blocked (δ per head "
                f"{sorted(set(int(d) for d in self.delta))}, shift {self.S}), out_ch = keys, "
                f"out {self.out_h}x{self.out_w}; keys = roundup(pos + n, {self.Q}) at run time */")

    def emit_call(self, layouts: dict) -> str:  # noqa: ARG002
        kc, qx, pos = self.inputs[:3]
        rec, dpl = self.inputs[-2:]
        n = f"(unsigned){self.inputs[3].c_name}[0]" if self.has_n else f"{self.T}u"
        xo = self.group * self.HD * self.G * self.T                   # bytes (int8)
        wo = self.group * self.C * self.HD
        return "\n".join([
            "    {",
            f"        const unsigned _keys = llm_keys((unsigned){pos.c_name}[0], {n}, {self.T}u, {self.C}u,"
            f" {self.Q}u);",
            f"        run_conv8_at({qx.c_name}, {xo}u, {kc.c_name}, {wo}u, {rec.c_name}, {self.output.c_name},"
            f" 0u, {dpl.c_name},",
            f"                     1u, {self.HD}u, {self.out_h}u, {self.out_w}u, _keys, {self.out_h}u,"
            f" {self.out_w}u,",
            f"                     1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 0u, {self.fmt8}u, 0u);",
            "    }",
        ])

    def reference(self, ins, dtype):  # noqa: ARG002
        keys = attn_keys(_i32(ins[2]), _i32(ins[3]) if self.has_n else self.T, self.T, self.C, self.Q)[1]
        g, HD = self.group, self.HD
        K = np.rint(np.asarray(ins[0], np.float64)[:keys, g * HD:(g + 1) * HD] * 2.0 ** self.fk8)
        q = np.rint(np.asarray(ins[1], np.float64)[g]).astype(np.int64)            # [HD][G*T] raw
        xq = q << (7 - self.delta.astype(np.int64))[None, :]
        acc = _s8.wrap(K.astype(np.int64) @ xq, _s8.ACC_BITS)
        out = np.zeros((self.C, self.G * self.T))
        out[:keys] = np.clip(_s8.rne_shr(acc, self.S), -32768, 32767)
        return out


@dataclass
class LlmAttnPV8Node(LlmKernelNode):
    """P.V of KV group ``group`` on MatmulKernel8, W8A16 (see the module docstring).
    inputs = [P, V cache, pos, (n), records]."""
    kernel_name: ClassVar[str] = "MatmulKernel"
    is_llm_op:   ClassVar[bool] = True

    onnx_node:   object
    inputs:      List
    output:      object
    index:       int = 0
    align_elems: int = 8
    group:       int = 0
    T:           int = 1
    H:           int = 1
    KV:          int = 1
    HD:          int = 16
    C:           int = 16
    Q:           int = KEY_QUANTUM
    F:           int = 8
    has_n:       bool = True
    static:      bool = False          # a runtime key count (codegen/timing.py prices it at keys_of)
    fp:          int = 14              # P's exponent
    fv8:         int = 0               # the V cache's (group)
    fo:          int = 0               # the output's (int8)
    shift:       int = 0
    gemv_kw:     int = 1               # 1: the GEMV path (row-major B), 0: tiles
    fmt8:        int = FMT_A16
    k8:          bool = True
    kind:        str = "pv"
    est_cycles:  Tuple = ()

    # Compatibility shims (read by the layout / header passes)
    outer_count:        int  = field(default=1,    init=False)
    chunk_size:         int  = field(default=0,    init=False)
    aligned_chunk_size: int  = field(default=0,    init=False)
    a_advances:         bool = field(default=True, init=False)
    b_advances:         bool = field(default=True, init=False)

    @property
    def G(self) -> int:
        return self.H // self.KV

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        _require(platform_config.is_i8(), node, "i8 = 1: the 8-bit platform's MatmulKernel8 only")
        ins = _llm_inputs(node, tensors)
        _require(len(ins) == 4, node, "inputs: P, cache_v, pos, n (may be empty: n = T)")
        p, vc, pos, n = ins
        y = _resolve(tensors, node.output[0], node)
        a, H, KV, HD = _heads_attrs(node)
        G = H // KV
        g = int(a["group"])
        _require(0 <= g < KV, node, f"group {g} of {KV}")
        C = int(vc.shape[0])
        T = p.numel // (G * C)
        Q = int(a.get("key_quantum", KEY_QUANTUM))
        _require(C % Q == 0 and Q % KEY_QUANTUM == 0 and C <= 4096, node,
                 f"cache rows {C} % key_quantum {Q}, at most 4096 (MatmulKernel8's k)")
        _require(vc.is_state and vc.dma == "i8" and vc.group_layout == (KV, HD) and vc.group_kw == 1, node,
                 "cache_v: an int8 DMA state stored group-major, rows not interleaved")
        _require(p.dma is None and not p.is_host and list(p.shape) == [G * T, C], node,
                 f"P: an int16 DMA tensor [{G * T}][{C}]")
        _require(y.dma == "i8" and not y.is_host and list(y.shape) == [G * T, HD], node,
                 f"output: an int8 DMA tensor [{G * T}][{HD}]")
        for t, w in ((pos, "pos"), (n, "n")):
            _require(t is None or t.host == "i32", node, f"{w} must be an i32 host tensor")
        fp, fv8, fo = int(a["p_exp"]), int(a["v8_exp"]), int(a["o_exp"])
        _require(_one_exp(vc, g * HD, (g + 1) * HD, node, "cache_v") == fv8, node,
                 f"cache_v's exponent for group {g} is not v8_exp {fv8}")
        shift = fp + fv8 - fo
        _require(0 <= shift <= SHIFT_MAX, node, f"the output shift p_exp + v8_exp - o_exp = {shift}: "
                                                f"outside [0, {SHIFT_MAX}]")
        rec = _const(tensors, f"{y.onnx_name}__att8_p", records(np.zeros(HD, np.int64), np.full(HD, shift)))
        return cls(onnx_node=node, inputs=[p, vc, pos] + ([n] if n is not None else []) + [rec], output=y,
                   index=index, align_elems=align_elems, group=g, T=T, H=H, KV=KV, HD=HD, C=C, Q=Q,
                   F=ctx.frac_bits, has_n=n is not None, fp=fp, fv8=fv8, fo=fo, shift=shift,
                   gemv_kw=1 if G * T <= 4 else 0)

    def describe(self) -> str:
        return (f"P.V group {self.group}: [{self.G * self.T}][keys]x[keys][{self.HD}] on MatmulKernel8 "
                f"(W8A16: P int16, the V cache rows int8{', GEMV' if self.gemv_kw else ''}) -> int8, "
                f"shift {self.shift}")

    def emit_comment(self) -> str:
        return (f"    /* [{self.index}] {self.onnx_node.op_type}({self.inputs[0].onnx_name}, "
                f"{self.inputs[1].onnx_name}) -> {self.output.onnx_name}  {self.describe()}; "
                f"keys = roundup(pos + n, {self.Q}) at run time */")

    def emit_call(self, layouts: dict) -> str:  # noqa: ARG002
        p, vc, pos = self.inputs[:3]
        rec = self.inputs[-1]
        n = f"(unsigned){self.inputs[3].c_name}[0]" if self.has_n else f"{self.T}u"
        return "\n".join([
            "    {",
            f"        const unsigned _keys = llm_keys((unsigned){pos.c_name}[0], {n}, {self.T}u, {self.C}u,"
            f" {self.Q}u);",
            f"        run_matmul8_off({p.c_name}, 0u, {vc.c_name}, {self.group * self.C * self.HD}u,"
            f" {self.output.c_name}, 0u, {rec.c_name},",
            f"                        {self.G * self.T}u, _keys, {self.HD}u, 1u, 0u, 0u, 0u, 0u,"
            f" {self.gemv_kw}u, {self.fmt8}u);",
            "    }",
        ])

    def kernel_calls(self, layouts: dict, keys: int = None) -> list:  # noqa: ARG002
        """The MatmulKernel call emit_call() issues at ``keys`` keys (default C)."""
        from .perf_calls import KernelCall
        keys = self.C if keys is None else int(keys)
        return [KernelCall.of("MatmulKernel", n=self.G * self.T, k=keys, m=self.HD, batch=1, b_packed=0,
                              gemv_kw=self.gemv_kw)]

    def reference(self, ins, dtype):  # noqa: ARG002
        keys = attn_keys(_i32(ins[2]), _i32(ins[3]) if self.has_n else self.T, self.T, self.C, self.Q)[1]
        g, HD = self.group, self.HD
        P = np.rint(np.asarray(ins[0], np.float64)[:, :keys]).astype(np.int64)           # raw at 2^-fp
        V = np.rint(np.asarray(ins[1], np.float64)[:keys, g * HD:(g + 1) * HD] * 2.0 ** self.fv8)
        acc, gg = _s8.matmul_w8a16(P, self.fp, V.astype(np.int64), np.full(HD, self.fv8), clamp=True)
        return _s8.requant(acc, gg[None, :], self.fo).astype(np.float64)


def from_onnx_node(node, tensors, index, align_elems, ctx: HostContext):
    """LlmAttnScores / LlmAttnPV with ``i8 = 1``."""
    if node.op_type == "LlmAttnScores":
        return LlmAttnScores8Node.from_onnx_node(node, tensors, index, align_elems, ctx)
    return LlmAttnPV8Node.from_onnx_node(node, tensors, index, align_elems, ctx)


__all__ = ("LlmAttnScores8Node", "LlmAttnPV8Node", "from_onnx_node")
