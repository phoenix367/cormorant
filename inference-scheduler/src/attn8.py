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
           exactly.  y int16 raw at f_s[h] — with ``s_cols`` W (the decode on a platform with
           the softmax unit's narrow mode, doc/plans/CONV8_WIDE_PLAN.md §9) a key's scores
           as a row of W (the G*T pixels first, the rest not written) through the y channel
           pattern (y_cs W, y_cn 16, y_gs 16 W): one word a key for the narrow softmax.
    P.V    ConvKernel8 (LlmAttnPV8Node, INT8_PLAN §11.9: no MatmulKernel8), W8A16: the conv
           weights = P [G*T][keys] int16 raw at 2^-p_exp (the softmax's, row stride keys; fmt
           b5, int8_spec.w16_operand), x = the group's V cache rows [keys][HD] int8 at the
           byte offset g C HD (in_ch = keys <= 1024: the library's context), y = o [G*T][HD]
           int16 raw at f_o (o_proj's W8A16 input, one exponent: the study's i8o16), through
           the y channel pattern straight into the merged tensor in prefill:
           sat16(rne(sum P v 2^7 / 2^(p_exp + f_v8 + 7 - f_o))).

An int16 K cache (the study's i8k16: Qwen3, whose keys lose too much at one int8 exponent
per head; LlmAttnScores ``k_exp`` in place of ``k8_exp``): the cache rows are the int16 conv
weights (fmt b5, int8_spec.w16_operand: saturated to +-32639, a low byte 0x80 read one
higher) at the K cache's exponent f_k, the shifts f_q8 + 7 + f_k - f_s, the rest as above;
an int8 q image only (int16 weights take an int8 x).

Both key counts are runtime values (keys = llm_keys(pos, n, T, C, Q)), as
LlmAttnConvNode's — or static (no pos / n inputs: keys = C; the text encoder of Piper's
8-bit library, src/piper.py ``i8``).  There the q image is int16 (W8A16: fmt x int16, one
KV head per group): the scores' shift f_q + f_k8 - f_s is one per call, no δ plane."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import int8_spec as _s8
from . import kernels
from . import platform_config
from .llm_nodes import (KEY_QUANTUM, HostContext, LlmAttnConvNode, _attr_ints, _heads_attrs,
                        _i32, _llm_inputs, _require, _resolve, attn_keys)
from .matmul8 import bytes_as_data, records
from .tensor import TensorInfo

FMT_X_BLOCKED = 1             # ConvKernel8 fmt b1:0: x int8 blocked (the δ plane d)
FMT_X16 = 2                   # fmt b1:0: x int16 (W8A16)
FMT_Y16 = 4                   # ConvKernel8 fmt b2: y int16
FMT_W16 = 32                  # ConvKernel8 fmt b5: the conv weights int16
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
    inputs = [K cache, q image, (pos, (n),) records, (δ plane)]: pos / n unless the keys are
    static, the δ plane with an int8 q image."""
    S:     int = 0                                                   # the records' shift
    delta: np.ndarray = field(default=None, repr=False)              # [G*T] δ per pixel
    fk8:   int = 0                                                   # the K cache's exponent (group)
    fmt8:  int = FMT_X_BLOCKED | FMT_Y16
    k8:    bool = True                                               # False: the K cache int16 (fmt b5)
    x16:   bool = False                                              # the q image int16 (W8A16)
    kexp:  int = 0                    # the cache's exponent: k8_exp, or 0 (raw integers: a static encoder's)
    R:     int = 0                    # keys a call (ConvKernel8's out_ch); 0 or C: one call
    W:     int = 0                    # s_cols: the scores' row length (0: G*T, dense)

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        _require(platform_config.is_i8(), node, "i8 = 1: the 8-bit platform's ConvKernel8 only")
        ins = _llm_inputs(node, tensors)
        _require(len(ins) in (2, 4), node, "inputs: cache_k, qx[, pos, n] (n may be empty: n = T; no pos / n: "
                                           "static keys = the cache rows)")
        static = len(ins) == 2
        kc, qx = ins[:2]
        pos, n = (None, None) if static else ins[2:]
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
        k16 = kc.dma is None and not kc.is_host
        _require(kc.is_state and kc.dma in ("i8", None) and not kc.is_host and kc.group_layout == (KV, HD)
                 and kc.group_kw == 1, node,
                 "cache_k: an int8 (or int16) DMA state stored group-major, rows not interleaved")
        x16 = qx.dma is None
        _require(not (k16 and (x16 or static)), node,
                 "an int16 K cache: an int8 q image (int16 conv weights take an int8 x), runtime keys")
        _require(("k_exp" in a) == k16 and ("k8_exp" in a) != k16, node,
                 "k_exp with an int16 K cache, k8_exp with an int8 one")
        _require(qx.dma in ("i8", None) and not qx.is_host and list(qx.shape) == [KV, HD, G * T], node,
                 f"qx: an int8 or int16 DMA tensor [{KV}][{HD}][{G * T}]")
        W = int(a.get("s_cols", 0))
        _require(y.dma is None and not y.is_host and list(y.shape) == [C, W or G * T]
                 and (not W or (W >= G * T and W % 8 == 0)), node,
                 f"scores: an int16 DMA tensor [{C}][{W or G * T}]" + (" (s_cols: whole words)" if W else ""))
        for t, w in ((pos, "pos"), (n, "n")):
            _require(t is None or t.host == "i32", node, f"{w} must be an i32 host tensor")
        fq8 = np.asarray(_attr_ints(a, "q_exp" if x16 else "q8_exp", node, G), np.int64)
        fs = np.asarray(_attr_ints(a, "s_exp", node, G), np.int64)
        fk8 = int(a["k_exp" if k16 else "k8_exp"])
        kexp = _one_exp(kc, g * HD, (g + 1) * HD, node, "cache_k")
        _require(kexp in (fk8, 0) and (kexp == fk8 or static), node,
                 f"cache_k's exponent for group {g} is not {'k_exp' if k16 else 'k8_exp'} {fk8} "
                 f"(0: raw integers, static keys only)")
        sh = fq8 + (0 if x16 else 7) + fk8 - fs                        # an int8 x enters the sums times 2^7
        _require(not x16 or int(sh.max()) == int(sh.min()), node,
                 f"an int16 qx: one shift q_exp + k8_exp - s_exp in a group ({sorted(set(sh.tolist()))})")
        S = int(sh.min())
        _require(0 <= S and int(sh.max()) <= CONV_SHIFT_MAX and int(sh.max()) - S <= 7, node,
                 f"the scores' shifts f_q8 + 7 + f_k8 - f_s {sorted(set(sh.tolist()))}: within [0, "
                 f"{CONV_SHIFT_MAX}], at most 7 apart in a group (the δ plane)")
        M = G * T
        from ._conv_hw_config import CONV_MAX_ACC_PERSIST_ENTRIES, CONV_MAX_IN_CH, CONV_MAX_OUT_CH
        _require(HD <= CONV_MAX_IN_CH, node, "beyond ConvKernel8's bounds")
        # out_ch = keys: a cache beyond ConvKernel8's out_ch is read in ranges of R keys (runtime
        # keys only; Qwen3's 4096 positions, doc/plans/CHAT_PLAN.md §33), each a call
        R = C if C <= CONV_MAX_OUT_CH else CONV_MAX_OUT_CH // Q * Q
        _require(R >= Q and (C <= CONV_MAX_OUT_CH or not static), node,
                 f"beyond ConvKernel8's bounds (out_ch {CONV_MAX_OUT_CH}: static keys {C})")
        oh, ow, est = LlmAttnConvNode._plan("qk", T, G, HD, C, 1, M, -(-R // 16) * 16,
                                            CONV_MAX_ACC_PERSIST_ENTRIES, Q, static)
        delta = np.repeat(sh - S, T)                                  # pixel p = h' T + t
        rec = _const(tensors, f"{y.onnx_name}__att8_p", records(np.zeros(R, np.int64), np.full(R, S)))
        dpl = []
        if not x16:
            nb = -(-HD // 32)
            dpl = [_const(tensors, f"{y.onnx_name}__att8_d",
                          np.tile(delta.astype(np.uint8), nb).tobytes())]   # [ceil(HD/32)][out_h][out_w]
        return cls(onnx_node=node, inputs=[kc, qx] + ([] if static else [pos] + ([n] if n is not None else []))
                   + [rec] + dpl, output=y, index=index, align_elems=align_elems, kind="qk", group=g, T=T, H=H,
                   KV=KV, HD=HD, C=C, kw=1, out_h=oh, out_w=ow, Q=Q, F=ctx.frac_bits, est_cycles=est,
                   static=static, has_n=n is not None, S=S, delta=delta, fk8=fk8, x16=x16, kexp=kexp,
                   k8=not k16, fmt8=(FMT_X16 if x16 else FMT_X_BLOCKED) | FMT_Y16 | (FMT_W16 if k16 else 0),
                   R=R, W=W)

    def emit_comment(self) -> str:
        x = (f"qx int16 (shift {self.S})" if self.x16 else
             f"qx int8 blocked (δ per head {sorted(set(int(d) for d in self.delta))}, shift {self.S})")
        return (f"    /* [{self.index}] {self.onnx_node.op_type}({self.inputs[0].onnx_name}, "
                f"{self.inputs[1].onnx_name}) -> {self.output.onnx_name}  q.K^T group {self.group} on "
                f"ConvKernel8: weight = the K cache rows ({'int8' if self.k8 else 'int16, fmt b5'}), x = {x}, "
                f"out_ch = keys"
                + (f" ({self.R} a call)" if 0 < self.R < self.C else "")
                + (f", a key's scores a row of {self.W} (y pattern)" if self.W else "")
                + f", out {self.out_h}x{self.out_w}; {_keys_note(self)} */")

    def kernel_calls(self, layouts: dict, keys: int = None) -> list:
        """One call per range of R keys (the last one partial)."""
        keys = self.C if (self.static or keys is None) else int(keys)
        R = self.R or self.C
        calls = []
        for k0 in range(0, keys, R):
            calls += super().kernel_calls(layouts, keys=min(R, keys - k0))
        return calls

    def emit_call(self, layouts: dict) -> str:  # noqa: ARG002
        kc, qx = self.inputs[:2]
        rec = self.inputs[-1] if self.x16 else self.inputs[-2]
        dpl = "NULL" if self.x16 else self.inputs[-1].c_name
        xo = self.group * self.HD * self.G * self.T * (2 if self.x16 else 1)   # bytes
        wo = self.group * self.C * self.HD * (1 if self.k8 else 2)                # bytes
        # the y channel pattern: key c's scores at element c W (s_cols), else dense
        pat = f"{self.W}u, 16u, {16 * self.W}u" if self.W else "0u, 0u, 0u"
        if 0 < self.R < self.C:                 # ranges of R keys: weight rows, score rows
            wb, yb = self.HD * (1 if self.k8 else 2), (self.W or self.G * self.T) * 2
            return "\n".join([
                "    {",
                _keys_line(self),
                "        unsigned _k0;",
                f"        for (_k0 = 0u; _k0 < _keys; _k0 += {self.R}u) {{   /* ConvKernel8's out_ch: "
                f"{self.R} keys a call */",
                "            if (_k0) kernel_wait(KERNEL_CONV);",
                f"            run_conv8_at({qx.c_name}, {xo}u, {kc.c_name}, {wo}u + _k0 * {wb}u, {rec.c_name},"
                f" {self.output.c_name}, _k0 * {yb}u, {dpl},",
                f"                         1u, {self.HD}u, {self.out_h}u, {self.out_w}u,"
                f" _keys - _k0 < {self.R}u ? _keys - _k0 : {self.R}u, {self.out_h}u, {self.out_w}u,",
                f"                         1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 0u, {self.fmt8}u, 0u, {pat});",
                "        }",
                "    }",
            ])
        return "\n".join([
            "    {",
            _keys_line(self),
            *_keys_calc(self, "out_ch"),
            f"        run_conv8_at({qx.c_name}, {xo}u, {kc.c_name}, {wo}u, {rec.c_name}, {self.output.c_name},"
            f" 0u, {dpl},",
            f"                     1u, {self.HD}u, {self.out_h}u, {self.out_w}u, _keys, {self.out_h}u,"
            f" {self.out_w}u,",
            f"                     1u, 1u, 1u, 1u, 1u, 1u, 0u, 0u, 0u, {self.fmt8}u, 0u, {pat});",
            "    }",
        ])

    def reference(self, ins, dtype):  # noqa: ARG002
        keys = _ref_keys(self, ins)
        g, HD = self.group, self.HD
        K = np.rint(np.asarray(ins[0], np.float64)[:keys, g * HD:(g + 1) * HD] * 2.0 ** self.kexp)
        if not self.k8:                                     # int16 conv weights as the kernel reads them
            K = _s8.w16_operand(K)
        q = np.rint(np.asarray(ins[1], np.float64)[g]).astype(np.int64)            # [HD][G*T] raw
        xq = q if self.x16 else q << (7 - self.delta.astype(np.int64))[None, :]
        acc = _s8.wrap(K.astype(np.int64) @ xq, _s8.ACC_BITS)
        out = np.zeros((self.C, self.W or self.G * self.T))
        out[:keys, :self.G * self.T] = np.clip(_s8.rne_shr(acc, self.S), -32768, 32767)
        return out


@dataclass
class LlmAttnPV8Node(LlmAttnConvNode):
    """P.V of KV group ``group`` on ConvKernel8 (see the module docstring): the int16 P rows
    as the conv weights (fmt b5, int8_spec.w16_operand: MatmulKernel8's A rule), the V cache
    rows of the group as x, o int16.  inputs = [P, V cache, (pos, (n),) records]."""
    fp:    int = 14                # P's exponent
    fv8:   int = 0                 # the V cache's (group)
    fo:    int = 0                 # the output's (int16, the o input's one exponent)
    vexp:  int = 0                 # the cache's exponent: v8_exp, or 0 (raw integers: a static encoder's)
    shift: int = 0
    fmt8:  int = FMT_Y16 | FMT_W16
    k8:    bool = True

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        _require(platform_config.is_i8(), node, "i8 = 1: the 8-bit platform's ConvKernel8 only")
        ins = _llm_inputs(node, tensors)
        _require(len(ins) in (2, 4), node, "inputs: P, cache_v[, pos, n] (n may be empty: n = T; no pos / n: "
                                           "static keys = the cache rows)")
        static = len(ins) == 2
        p, vc = ins[:2]
        pos, n = (None, None) if static else ins[2:]
        y = _resolve(tensors, node.output[0], node)
        a, H, KV, HD = _heads_attrs(node)
        G = H // KV
        g = int(a["group"])
        _require(0 <= g < KV, node, f"group {g} of {KV}")
        C = int(vc.shape[0])
        T = p.numel // (G * C)
        Q = int(a.get("key_quantum", KEY_QUANTUM))
        from ._conv_hw_config import CONV_MAX_ACC_PERSIST_ENTRIES, CONV_MAX_IN_CH, CONV_MAX_OUT_CH
        kw = int(vc.group_kw)                   # the V cache's interleave: a 1 x kw kernel of P
        _require(C % Q == 0 and Q % (16 * kw) == 0 and C // kw <= CONV_MAX_IN_CH, node,
                 f"cache rows {C} % key_quantum {Q} (a multiple of 16 x the V cache's interleave "
                 f"{kw}: P's rows are the conv weights' rows), at most {CONV_MAX_IN_CH} x {kw} "
                 f"(ConvKernel8's in_ch)")
        _require(G * T <= CONV_MAX_OUT_CH, node, f"P rows {G * T} beyond ConvKernel8's out_ch")
        _require(vc.is_state and vc.dma == "i8" and vc.group_layout == (KV, HD) and kw in (1, 2, 4)
                 and (kw == 1 or not static), node,
                 "cache_v: an int8 DMA state stored group-major, rows not interleaved or (runtime keys) "
                 "interleaved by 2 or 4 (a 1 x kw kernel: kw x 16 keys a channel tile)")
        _require(p.dma is None and not p.is_host and list(p.shape) == [G * T, C], node,
                 f"P: an int16 DMA tensor [{G * T}][{C}]")
        _require(y.dma is None and not y.is_host and list(y.shape) == [G * T, HD], node,
                 f"output: an int16 DMA tensor [{G * T}][{HD}]")
        for t, w in ((pos, "pos"), (n, "n")):
            _require(t is None or t.host == "i32", node, f"{w} must be an i32 host tensor")
        fp, fv8, fo = int(a["p_exp"]), int(a["v8_exp"]), int(a["o_exp"])
        vexp = _one_exp(vc, g * HD, (g + 1) * HD, node, "cache_v")
        _require(vexp in (fv8, 0) and (vexp == fv8 or static), node,
                 f"cache_v's exponent for group {g} is not v8_exp {fv8} (0: raw integers, static keys only)")
        shift = fp + fv8 + 7 - fo                       # an int8 x enters the sums times 2^7
        _require(0 <= shift <= CONV_SHIFT_MAX, node, f"the output shift p_exp + v8_exp + 7 - o_exp = {shift}: "
                                                     f"outside [0, {CONV_SHIFT_MAX}]")
        M = G * T
        oh, ow, est = LlmAttnConvNode._plan("pv", T, G, HD, C, kw, HD, -(-M // 16) * 16,
                                            CONV_MAX_ACC_PERSIST_ENTRIES, Q, static)
        rec = _const(tensors, f"{y.onnx_name}__att8_p", records(np.zeros(M, np.int64), np.full(M, shift)))
        return cls(onnx_node=node, inputs=[p, vc] + ([] if static else [pos] + ([n] if n is not None else []))
                   + [rec], output=y, index=index, align_elems=align_elems, kind="pv", group=g, T=T, H=H, KV=KV,
                   HD=HD, C=C, kw=kw, out_h=oh, out_w=ow, Q=Q, F=ctx.frac_bits, est_cycles=est, static=static,
                   has_n=n is not None, fp=fp, fv8=fv8, fo=fo, shift=shift, vexp=vexp)

    def emit_comment(self) -> str:
        return (f"    /* [{self.index}] {self.onnx_node.op_type}({self.inputs[0].onnx_name}, "
                f"{self.inputs[1].onnx_name}) -> {self.output.onnx_name}  P.V group {self.group} on "
                f"ConvKernel8: weight = P rows (int16), x = the V cache rows (int8"
                + (f", interleaved by {self.kw}: in_ch = keys / {self.kw}, 1 x {self.kw}" if self.kw > 1 else "")
                + f"), out_ch = {self.G * self.T}, out {self.out_h}x{self.out_w}, shift {self.shift}; "
                f"{_keys_note(self)} */")

    def emit_call(self, layouts: dict) -> str:  # noqa: ARG002
        p, vc = self.inputs[:2]
        rec = self.inputs[-1]
        pat = ", ".join(f"{v}u" for v in (self.y_pat or (0, 0, 0)))
        kw = self.kw
        in_ch = "_keys" if kw == 1 else f"_keys / {kw}u"
        return "\n".join([
            "    {",
            _keys_line(self),
            *(_keys_calc(self, "in_ch") if kw == 1 else []),
            f"        run_conv8_at({vc.c_name}, {self.group * self.C * self.HD}u, {p.c_name}, 0u, {rec.c_name},"
            f" {self.output.c_name}, 0u, NULL,",
            f"                     1u, {in_ch}, {self.out_h}u, {kw * self.out_w}u, {self.G * self.T}u,"
            f" {self.out_h}u, {self.out_w}u,",
            f"                     1u, {kw}u, 1u, {kw}u, 1u, 1u, 0u, 0u, 0u, {self.fmt8}u, 0u, {pat});",
            "    }",
        ])

    def reference(self, ins, dtype):  # noqa: ARG002
        keys = _ref_keys(self, ins)
        g, HD = self.group, self.HD
        P =np.rint(np.asarray(ins[0], np.float64)[:, :keys]).astype(np.int64)           # raw at 2^-fp
        V = np.rint(np.asarray(ins[1], np.float64)[:keys, g * HD:(g + 1) * HD] * 2.0 ** self.vexp)
        acc, gg = _s8.matmul_w8a16(P, self.fp, V.astype(np.int64), np.full(HD, self.fv8), clamp=True)
        return _s8.requant(acc, gg[None, :], self.fo, -32768, 32767).astype(np.float64)


def _keys_note(sn) -> str:
    return f"keys = {sn.C}" if sn.static else f"keys = roundup(pos + n, {sn.Q}) at run time"


def _keys_line(sn) -> str:
    """The C line that sets _keys: the static count, else llm_keys(pos, n, T, C, Q)."""
    if sn.static:
        return f"        const unsigned _keys = {sn.C}u;"
    n = f"(unsigned){sn.inputs[3].c_name}[0]" if sn.has_n else f"{sn.T}u"
    return (f"        const unsigned _keys = llm_keys((unsigned){sn.inputs[2].c_name}[0], {n}, {sn.T}u, {sn.C}u,"
            f" {sn.Q}u);")


def _keys_calc(sn, reg: str) -> list:
    """ConvKernel8's register that takes the key count, as the card's sequencer
    computes it from the position (kernels.seq_keys_calc; [] where it cannot: a
    static or run-time n count, off the card)."""
    if sn.static or sn.has_n:
        return []
    line = kernels.seq_keys_calc("ConvKernel", reg, f"(unsigned){sn.inputs[2].c_name}[0]", sn.T, sn.C, sn.Q)
    return [line] if line else []


def _ref_keys(sn, ins) -> int:
    """The simulation's key count (_keys_line's)."""
    if sn.static:
        return sn.C
    return attn_keys(_i32(ins[2]), _i32(ins[3]) if sn.has_n else sn.T, sn.T, sn.C, sn.Q)[1]


def from_onnx_node(node, tensors, index, align_elems, ctx: HostContext):
    """LlmAttnScores / LlmAttnPV with ``i8 = 1``."""
    if node.op_type == "LlmAttnScores":
        return LlmAttnScores8Node.from_onnx_node(node, tensors, index, align_elems, ctx)
    return LlmAttnPV8Node.from_onnx_node(node, tensors, index, align_elems, ctx)


__all__ = ("LlmAttnScores8Node", "LlmAttnPV8Node", "from_onnx_node")
