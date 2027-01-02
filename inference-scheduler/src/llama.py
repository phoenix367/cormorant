# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
Llama-family frontend: config.json + safetensors weights + calibrated
formats -> fixed-shape ONNX entry graphs for the scheduler
(doc/plans/CHAT_PLAN.md §3.2 B1 / §10.5; decision and rationale in §12).

Instead of exporting the Hugging Face model with torch and pattern-matching
the result back into RMSNorm / RoPE / SwiGLU / KV-cache structure, the graphs
are written directly from the checkpoint with ``onnx.helper``: one standard
``MatMul`` per linear (per layer and class, weights as initializers shared
by name across the entries) and ``axi.llm`` host ops (src/llm_nodes.py) for
everything else.  Numerics — the power-of-two exponents of every int16
tensor, the host tensors (float32 residual stream, int32 ids / positions,
the int16 KV cache) and the states — ride in the model's ``axi.numeric``
metadata (src/numeric.py).  Nothing is model specific beyond what
config.json says (layers, hidden, heads, KV heads, head_dim, FFN, vocab,
RoPE theta, RMSNorm eps, tied embedding), so a SmolLM2-360M or another
Llama-architecture checkpoint only needs its formats (llm_study.py formats)
and a regeneration.  src/llm_arch.py refuses a config.json this block does
not implement, and generate_llm_project.py a checkpoint with tensors it did
not read (src/checkpoint.py check_consumed).

Entries (T = rows per call, C = context incl. the position-0 sink):

  decode       ids[1], pos[1]      -> logits[V] (float32)      KV cache += 1 row
  prefill_T    ids[T], pos[1], n[1] -> state h_last            KV cache += n rows
  head         (state h_last)      -> logits[V] (float32)

``pos`` is the cache position of the first new token (the number of
positions already filled, >= 1: row 0 is the sink), ``n <= T`` the number of
valid rows of a padded prefill (rows >= n are computed but write nothing
and are never read).  The KV caches (``kv.k.l<i>`` / ``kv.v.l<i>``, logical
[C][KV*HD] raw int16 states stored group-major [KV][C][HD]) start with the
sink row: the float run of the position-0 token, rounded at the cache
exponents (formats JSON).

Attention (``prefill_attn``):
  "fpga" (default, policy pow2+sink+p12+mix, doc/plans/CHAT_PLAN.md §16): decode
         steps run the xattn host region (LlmAttention); prefill runs q.K^T
         and P.V on ConvKernel per KV group with the p12 host softmax
         (LlmAttnPrep / LlmAttnScores / LlmAttnSoftmax / LlmAttnPV /
         LlmAttnMerge) over keys16 = roundup(pos + n, 16) keys — a runtime
         dimension.  The caches are DMA states in the CMA pool.
  "host" (phase 3, pow2+sink+p12+xattn): LlmAttention everywhere, the caches
         host-memory i16 states.
Decode attention (``decode_attn``, with prefill_attn "fpga"):
  "host" (default): the xattn host region above (policy pow2+sink+p12+mix).
  "fpga" (doc/plans/KV_DECODE_PLAN.md, policy pow2+sink+p12): decode steps run
         the prefill path with one row — LlmAttnPrep (no n: the step's own cache
         rows flushed), q.K^T / P.V on ConvKernel over roundup(pos + 1, Q) keys,
         the p12 softmax, LlmAttnMerge.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import onnx
from onnx import TensorProto

from . import platform_config, rope
from .graph_builder import (ORDERS, RES_BITS, ExponentTable, GraphBuilder, cheapest_qk_kw, entry_info,
                            group_order, pv_exp, score_exp)
from .llm_arch import LlamaConfig
from .llm_nodes import LLM_DOMAIN
from .llm_weights import LINEARS, prepare, rope_kind, rope_kinds, rope_spec
from .vectorop_smx import NARROW_COLS


# ------------------------------------------------------------------ #
# Config / weights                                                     #
# ------------------------------------------------------------------ #

def rope_tables(cfg: LlamaConfig, n: int, layer: Optional[int] = None):
    """float32 cos / sin [n][HD/2] as llm_study.rope_tables (src/rope.py:
    inv_j = float32(1 / theta^(2j/HD)) or its scaling, a = float32(float32(pos)
    * inv_j), cos = float32(cos(double(a))) (libm); partial rotation's
    pass-through pairs cos 1, sin 0); ``layer``: that layer's (a sliding
    layer's own theta)."""
    return rope.half_tables(rope_spec(cfg, layer), n)


ROPE_NAMES = {"global": ("rope.cos", "rope.sin"), "local": ("rope.local.cos", "rope.local.sin")}


# ------------------------------------------------------------------ #
# Formats                                                              #
# ------------------------------------------------------------------ #

class Formats(ExponentTable):
    """Exponents per ``class@layer`` (llm_study.py ``formats`` JSON; layer L
    = the final norm / LM head) and the sink rows."""

    def __init__(self, d: dict, cfg: LlamaConfig):
        super().__init__(d)
        self.cfg = cfg
        self.sink_k = d.get("sink_k_raw")
        self.sink_v = d.get("sink_v_raw")
        # the 8-bit policy's int16 K cache (llm_study.py i8k16: the K cache at the k class's
        # int16 exponents, q.K^T with it as ConvKernel8's int16 conv weights; src/attn8.py)
        self.k16 = "i8k16" in str(d.get("policy") or "").split("+")

    @property
    def res_bits(self) -> int:
        """The int32 residual's exponent: RES_BITS, or the calibration's coarser one
        ("res@L", a residual beyond 2^16: Gemma 3)."""
        return int(self.exp.get(f"res@{self.cfg.L}", RES_BITS))

    def get(self, cls_: str, layer: int, n: int) -> np.ndarray:
        """Exponent vector of length n (a scalar is broadcast).  A class the
        calibration did not write is an error, not a default: a new tensor
        class (or a misspelled one) would otherwise run at 2^-F silently."""
        return self.lookup(f"{cls_}@{layer}", n)

    def heads(self, cls_: str, layer: int, n_heads: int) -> np.ndarray:
        return self.get(cls_, layer, n_heads)

    def k_cache(self, li: int) -> np.ndarray:
        """[KV*HD]: the K cache exponent (per KV head) over the channels."""
        c = self.cfg
        return np.repeat(self.heads("k", li, c.KV), c.HD)

    def v_cache(self, li: int) -> np.ndarray:
        c = self.cfg
        key = "vc" if f"vc@{li}" in self.exp else "v"
        return self.get(key, li, c.KV * c.HD)

    # the 8-bit platform's classes (llm_study.I8Cal, doc/plans/INT8_PLAN.md §11.4 step 3)
    def q8(self, li: int) -> np.ndarray:
        """[H]: q's int8 exponent per head (RowOpsKernel8's ROPE output)."""
        return self.heads("q8", li, self.cfg.H)

    def k8(self, li: int) -> np.ndarray:
        """[KV]: the int8 K cache's exponent per KV head."""
        return self.heads("k8", li, self.cfg.KV)

    def vc8(self, li: int) -> np.ndarray:
        """[KV]: the int8 V cache's exponent per KV head."""
        return self.heads("vc8", li, self.cfg.KV)

    def pv8(self, li: int) -> int:
        """P.V's int8 output exponent (o_proj's int8 input)."""
        return int(self.get("pv8", li, 1)[0])

    def pv(self, li: int) -> np.ndarray:
        """P.V output exponent per channel of [H*HD]: f_p[h] + f_vc[g(h)] - F."""
        c = self.cfg
        if f"pv@{li}" in self.exp:
            return self.get("pv", li, c.H * c.HD)
        return pv_exp(self.heads("p", li, c.H), self.v_cache(li), c.KV, c.HD)


# ------------------------------------------------------------------ #
# Graph builder                                                        #
# ------------------------------------------------------------------ #

class LlamaFrontend(GraphBuilder):
    """Builds the entry graphs of one model.  ``weights``: the checkpoint's
    tensors by Hugging Face name (float32), ``formats``: see Formats."""

    PRODUCER = "inference-scheduler/src/llama.py"

    def __init__(self, cfg: LlamaConfig, weights: Dict[str, np.ndarray], formats: Formats,
                 ctx: int = 1024, name: str = "llama", prefill_attn: str = "fpga",
                 decode_attn: str = "host",
                 qk_kw: Optional[int] = None, pv_kw: Optional[int] = None,
                 image_rows: int = 0, image_state: str = "vlm.img", vsmx: bool = False,
                 rowops: bool = False, drope: bool = False, uprep: Optional[bool] = None, i8: bool = False,
                 attn_order: Optional[str] = None, dsmx: bool = False):
        # vsmx (policy pow2+sink+p12+vsmx, doc/plans/SOFTMAX_PLAN.md): the FPGA
        # prefill's softmax on VectorOPKernel's softmax unit (LlmAttnSoftmax
        # vsmx = 1, src/smx_nodes.py); decode steps keep the host softmax — but with
        # dsmx (policy ...+dsmx, the 8-bit decode on a platform whose unit has the narrow
        # column mode: the BCU-1525, doc/plans/CONV8_WIDE_PLAN.md §9) a decode step's too:
        # q.K^T writes a key's scores as one word (s_cols 8), one narrow call per KV group
        self.vsmx = bool(vsmx)
        self.dsmx = bool(dsmx)
        if self.dsmx and not (self.vsmx and i8 and decode_attn == "fpga"):
            raise ValueError("dsmx (the decode softmax on the unit's narrow mode) needs vsmx, i8 and "
                             "decode_attn 'fpga'")
        if self.dsmx and cfg.H // cfg.KV > NARROW_COLS:
            raise ValueError(f"dsmx: {cfg.H // cfg.KV} heads a KV group, the narrow mode takes {NARROW_COLS}")
        # the issue order of a layer's per-group attention calls around a host softmax
        # (graph_builder.group_order): "ahead1" hides each softmax behind a ConvKernel call;
        # on a PCIe card (platform host "pcie") "grouped", one sequencer program boundary
        # per layer instead of one per KV group (doc/plans/CONV8_WIDE_PLAN.md §8).  A
        # softmax on the unit (vsmx) keeps "ahead1": it overlaps ConvKernel there
        self.attn_order = attn_order or ("grouped" if platform_config.host() == "pcie" else "ahead1")
        if self.attn_order not in ORDERS:
            raise ValueError(f"attn_order {self.attn_order!r}: one of {', '.join(ORDERS)}")
        # rowops (policy ...+rowops, doc/plans/HOSTOPS_PLAN.md §6): the residual
        # stream as the int32 DMA tensor at 2^-RES_BITS and the residual adds,
        # RMSNorms and SiLU * up on the row-ops unit (src/rowops_nodes.py); the
        # deltas' exponents must not exceed RES_BITS (the adds are then exact)
        self.rowops = bool(rowops)
        if self.rowops and decode_attn != "fpga":
            # the unit writes the caches through a port that does not snoop the
            # CPU caches: every CPU writer of them must flush, which the host
            # attention of decode_attn "host" does not (HOSTOPS_PLAN §10.5)
            raise ValueError("rowops needs decode_attn 'fpga' (the row-ops unit writes the KV caches)")
        # drope (policy ...+rowops+drope, RPU_PLAN §13.4): the decode steps' attention
        # prep on the unit too — every step's RoPE the integer one (rowops_spec.rope),
        # the step's cache rows and q image written by the unit, no CPU cache line
        # touched (rowops_nodes.AttnPrepRoNode with one row)
        self.drope = bool(drope)
        if self.drope and not self.rowops:
            raise ValueError("drope needs rowops (the decode prep on the row-ops unit)")
        # uprep (rowops): the attention prep — RoPE, the cache rows, the q image — on the unit
        # (HOSTOPS_PLAN §10); its ROPE takes heads of at most 128 dims, so a wider head (Gemma 3's
        # 256) keeps the prep on the host (policy ...+rowops+hprep)
        self.uprep = (self.rowops and cfg.HD <= 128) if uprep is None else bool(uprep)
        if self.uprep and not self.rowops:
            raise ValueError("uprep needs rowops")
        if self.uprep and cfg.HD > 128:
            raise ValueError(f"uprep: head_dim {cfg.HD} beyond the unit's ROPE segment (128)")
        if self.drope and not self.uprep:
            raise ValueError("drope needs the attention prep on the unit (uprep)")
        # i8 (the 8-bit platform, platforms/kv260_i8.json; the study's ...+i8a16+i8r1+i8p16+i8o16,
        # doc/plans/INT8_PLAN.md §11.4 step 3, §11.9): int8 caches, q, the scores' int8 operands
        # on ConvKernel8, P.V on ConvKernel8 into o_proj's int16 input, every linear W8A16 on
        # ConvKernel8 in P4's roles (src/matmul_conv8.py).  The attention prep on the unit in
        # prefill and decode (drope), or — heads beyond the unit's ROPE (Gemma 3's 256) — on the
        # host in both (hprep: LlmAttnPrep's int8 mode, the study's i8r1 rounding on the host)
        self.i8 = bool(i8)
        if self.i8 and not (self.rowops and (self.drope or not self.uprep)
                            and decode_attn == "fpga" and prefill_attn == "fpga"):
            raise ValueError("i8 needs the attention on the FPGA and the row ops on the unit, its prep "
                             "on the unit in decode too (drope) or on the host throughout (hprep)")
        # the K cache int16 (the formats' i8k16), q and the V cache int8: the prep on the unit only
        self.k16 = self.i8 and bool(getattr(formats, "k16", False))
        if self.k16 and not self.uprep:
            raise ValueError("an int16 K cache (i8k16) needs the attention prep on the row-ops unit "
                             "(head_dim <= 128); the host prep (hprep) has int8 caches only")
        if self.i8:
            # ConvKernel8's P.V reads the V cache rows as x as they are (in_ch = keys) up to its
            # in_ch bound; a longer context interleaves them by 2 (in_ch = keys / 2, a 1 x 2 kernel
            # of the int16 P) or, beyond twice the bound, by 4 (Qwen3's 4096, doc/plans/CHAT_PLAN.md §33)
            from ._conv_hw_config import CONV_MAX_IN_CH
            pv_kw = next(k for k in (1, 2, 4) if int(ctx) <= k * CONV_MAX_IN_CH or k == 4)
        # image_rows > 0 (a VLM's text model, src/vit.py): the prefill entries'
        # LlmEmbed also reads image_state [image_rows][D] (float32 host state the
        # vision entry writes); ids V .. V + image_rows - 1 select its rows
        self.image_rows = int(image_rows)
        self.image_state = image_state
        self.cfg = cfg
        # the plain block's tensors: fused projections split, partial rotation's q / k
        # permutation and the multipliers folded in (src/llm_weights.py, the study's too)
        self.W = prepare(cfg, weights)
        self.fmt = formats
        self.C = int(ctx)
        self.res_bits = formats.res_bits
        if self.image_rows and cfg.emb_mult != 1.0:
            raise ValueError("an embedding multiplier with image rows is not implemented")
        self.name = name
        if prefill_attn not in ("fpga", "host"):
            raise ValueError(f"prefill_attn must be 'fpga' or 'host', got {prefill_attn!r}")
        self.prefill_attn = prefill_attn
        if decode_attn not in ("fpga", "host"):
            raise ValueError(f"decode_attn must be 'fpga' or 'host', got {decode_attn!r}")
        if decode_attn == "fpga" and prefill_attn != "fpga":
            raise ValueError("decode_attn 'fpga' needs prefill_attn 'fpga' (the caches in the pool)")
        self.decode_attn = decode_attn
        self.qk_kw = qk_kw
        # The V cache's interleave K = the P.V call's kernel width: the cache
        # is stored as that conv's input image, so each P row of a weight slab
        # is one 16K-lane request (K = 4: 2.3-2.6x faster P.V on the board than
        # K = 1, CHAT_PLAN §16).  Needs context % 16K == 0; host mode: 1.
        if pv_kw is None:
            pv_kw = next(k for k in (4, 2, 1) if self.C % (16 * k) == 0) \
                if prefill_attn == "fpga" else 1
        if self.C % (16 * int(pv_kw)):
            raise ValueError(f"pv_kw {pv_kw}: context {self.C} must be a multiple of {16 * pv_kw}")
        self.pv_kw = int(pv_kw)
        if prefill_attn == "fpga" and self.C % 16:
            raise ValueError(f"FPGA prefill attention: context {self.C} must be a multiple of 16")
        if formats.sink_k is None or formats.sink_v is None:
            raise ValueError("formats: sink_k_raw / sink_v_raw missing (policy with a sink)")
        if any(cfg.layer_window(li) is not None for li in range(cfg.L)) and (prefill_attn, decode_attn) != (
                "fpga", "fpga"):
            # LlmAttention (the host region) has no window; the FPGA attention's host softmax does
            raise ValueError("sliding windows need the FPGA attention in prefill and decode")
        # the RoPE tables per kind ("global"; Gemma 3's sliding layers' own theta: "local")
        self._rope = {k: rope_tables(cfg, self.C, li) for k, li in rope_kinds(cfg).items()}
        self._cos, self._sin = self._rope["global"]
        self._consts: Dict[str, np.ndarray] = {}

    # ---- shared constants ------------------------------------------------ #
    def _w(self, li: int, fname: str) -> np.ndarray:
        return self.W[f"model.layers.{li}.{fname}.weight"]

    def lm_weight(self) -> np.ndarray:
        """The LM head as Hugging Face builds it (llm_weights.Prepared): the
        embedding when tied, else lm_head.weight; logits_scaling folded in."""
        return self.W["lm_head.weight"]

    def _cache_init(self, li: int, which: str) -> np.ndarray:
        c = self.cfg
        raw = np.asarray((self.fmt.sink_k if which == "k" else self.fmt.sink_v)[li],
                         np.float64).reshape(-1)                      # [KV*HD]
        f = self.fmt.k_cache(li) if which == "k" else self.fmt.v_cache(li)
        init = np.zeros((self.C, c.KV * c.HD), np.float32)
        if self.i8 and not (self.k16 and which == "k"):
            # the int8 caches: the sink row's int16 rounded once to the int8 exponents, as the
            # study's attention reads the cache (llm_study.Model.attn8_head)
            f8 = np.repeat(self.fmt.k8(li) if which == "k" else self.fmt.vc8(li), c.HD).astype(np.float64)
            q = np.clip(np.rint(raw * np.power(2.0, f8 - f.astype(np.float64))), -127, 127)
            init[0] = (q * np.power(2.0, -f8)).astype(np.float32)
            return init
        init[0] = (raw * np.power(2.0, -f.astype(np.float64))).astype(np.float32)
        return init

    # ---- entries ----------------------------------------------------------- #
    def entry(self, kind: str, T: int = 1, with_head: bool = False) -> onnx.ModelProto:
        """``kind`` in ("decode", "prefill", "head"); T = rows of a prefill.
        ``with_head``: a prefill that also returns the logits of row n-1
        (one self-contained graph, e.g. for the board's model suite)."""
        if kind == "decode":
            return self._build("decode", 1, head=True, select=False)
        if kind == "prefill":
            return self._build(f"prefill_{T}" + ("_logits" if with_head else ""), T,
                               head=with_head, select=True)
        if kind == "head":
            return self._build_head()
        raise ValueError(kind)

    def _linear(self, li, key, x, T, out_exp, lm=False):
        """Layer li's linear ``key`` (LINEARS), or the LM head."""
        e = self._e
        if lm:
            return self._matmul(x, "w.lm_head", self.lm_weight().T, T, f"{e}.logits_q", out_exp,
                                f"{e}.lm_head")
        fname = dict((k, f) for k, f, _, _ in LINEARS)[key]
        return self._matmul(x, f"w.l{li}.{key}", self._w(li, fname).T, T, f"{e}.l{li}.{key}", out_exp,
                            f"{e}.l{li}.{key}_proj")

    def _res(self, name, T, state=False):
        """A residual-stream tensor [T][D]: with rowops the int32 DMA tensor (at
        2^-res_bits), else float32 host."""
        return self._residual(name, T, self.cfg.D, self.rowops, state, self.res_bits)

    def _resadd(self, h, delta, out, T, name, key, li):
        if self.rowops:
            fd = np.asarray(self.fmt.get(key, li, self.cfg.D), np.int64)
            if (fd > self.res_bits).any():
                raise ValueError(f"rowops: the {key} exponents of layer {li} exceed 2^-{self.res_bits} "
                                 f"(max {int(fd.max())}): the residual add would not be exact")
        y = self._res(out, T)
        self._node("LlmResAdd", [h, delta], [y], name, domain=LLM_DOMAIN)
        return y

    def _rmsnorm(self, h, gamma_name, gamma, T, out, exp, name, width=None):
        self._init(gamma_name, gamma)
        y = self._t(out, [T, width or self.cfg.D], exp=exp)
        self._node("LlmRMSNorm", [h, gamma_name], [y], name, domain=LLM_DOMAIN,
                   axi_eps=repr(float(self.cfg.eps)))
        return y

    def _out_norm(self, li, x, cin, cls, wname, T, width, nh=None):
        """An RMSNorm of the kernel output x [T][width] (cin its formats class): Gemma's
        attention / MLP output norms (cls on / dn) and q / k head norms (qn / kn, nh heads:
        gamma [HD]).  With rowops, x is first widened exactly to int32 at its finest
        exponent (LlmWiden, one COPY) and normed on the unit; else the host norms the
        int16 rows."""
        e = self._e
        src = x
        if self.rowops:
            fc = int(np.max(self.fmt.get(cin, li, width)))
            src = self._t(f"{e}.l{li}.{cls}w", [T, width], exp=fc, dma="i32")
            self._node("LlmWiden", [x], [src], f"{e}.l{li}.{cls}_widen", domain=LLM_DOMAIN)
        return self._rmsnorm(src, f"g.l{li}.{cls}", self.W[f"model.layers.{li}.{wname}.weight"], T,
                             f"{e}.l{li}.{cls}", self.fmt.get(cls, li, width), f"{e}.l{li}.norm_{cls}",
                             width=width)

    def choose_qk_kw(self, T: int) -> int:
        """Kernel width of the q.K^T calls' q image (the frontend writes the
        image, so any kw with head_dim % (16 kw) == 0 is free): the cheapest
        by cost_model.conv_cycles at C / 2 keys."""
        if self.qk_kw is not None:
            return int(self.qk_kw)
        c = self.cfg
        return cheapest_qk_kw(c.HD, (c.H // c.KV) * T, max(16, (self.C // 2) // 16 * 16))

    def _caches(self, li):
        c, fm = self.cfg, self.fmt
        host = "i16" if self.prefill_attn == "host" else None
        if self.i8:                                    # int8 caches at the int8 exponents per KV head
            kc = (self._t(f"kv.k.l{li}", [self.C, c.KV * c.HD], exp=fm.k_cache(li), state=True) if self.k16
                  else self._t(f"kv.k.l{li}", [self.C, c.KV * c.HD], exp=np.repeat(fm.k8(li), c.HD), dma="i8",
                               state=True))
            vc = self._t(f"kv.v.l{li}", [self.C, c.KV * c.HD], exp=np.repeat(fm.vc8(li), c.HD), dma="i8",
                         state=True)
        else:
            kc = self._t(f"kv.k.l{li}", [self.C, c.KV * c.HD], exp=fm.k_cache(li), host=host, state=True)
            vc = self._t(f"kv.v.l{li}", [self.C, c.KV * c.HD], exp=fm.v_cache(li), host=host, state=True)
        self._meta["layout"][kc] = [c.KV, c.HD]
        self._meta["layout"][vc] = [c.KV, c.HD] + ([self.pv_kw] if self.pv_kw > 1 else [])
        self._init(kc, self._cache_init(li, "k"))
        self._init(vc, self._cache_init(li, "v"))
        return kc, vc

    def _fpga_attention(self, li, q0, k0, v, T, pos, n, kc, vc, rope_in):
        """Per layer: LlmAttnPrep, then per KV group q.K^T (ConvKernel), the
        p12 softmax (host) and P.V (ConvKernel), then LlmAttnMerge — in the
        order graph_builder.group_order ``attn_order`` ("ahead1": each softmax
        follows a ConvKernel call it can hide behind)."""
        c, fm, e = self.cfg, self.fmt, self._e
        G, KV, HD, H = c.H // c.KV, c.KV, c.HD, c.H
        fq = fm.heads("q", li, H)
        fk = fm.heads("k", li, KV)
        fs = fm.heads("s", li, H) if f"s@{li}" in fm.exp else score_exp(fq, fk, KV)
        fp = fm.heads("p", li, H)
        # rowops (HOSTOPS_PLAN §10): the prefill's prep runs on the unit, which
        # writes the q image at kw = 1 (its TRANSPOSE granules are one column)
        # (and ConvKernel8's int8 q image, i8: kw = 1 too)
        kw = 1 if (self.uprep or self.i8) else self.choose_qk_kw(T)
        common = dict(num_heads=H, num_kv_heads=KV, head_dim=HD, key_quantum=16 * self.pv_kw)
        i8 = {"dma": "i8"} if self.i8 else {}
        qx = self._t(f"{e}.l{li}.qx", [KV, HD, G * T], exp=0, **i8)
        prep_in = [q0, k0, v, pos, n, kc, vc] + list(rope_in)
        prep_attrs = {}
        if self.uprep and (n or self.drope):
            # the unit's jobs stage the rotated rows in DMA states of the entry
            # (rowops_nodes.AttnPrepRoNode); v is re-rounded only where the V
            # cache's exponents differ from the projection's
            qs = self._t(f"{e}.ro.qs", [T, H * HD], exp=0, state=True, **i8)
            ks = self._t(f"{e}.ro.ks", [T, KV * HD], exp=0, state=True, **({} if self.k16 else i8))
            self._init(qs, np.zeros((T, H * HD), np.float32))
            self._init(ks, np.zeros((T, KV * HD), np.float32))
            vs = ""
            if self.i8 or not np.array_equal(np.broadcast_to(fm.v_cache(li), (KV * HD,)),
                                             np.broadcast_to(fm.get("v", li, KV * HD), (KV * HD,))):
                vs = self._t(f"{e}.ro.vs", [T, KV * HD], exp=0, state=True, **i8)
                self._init(vs, np.zeros((T, KV * HD), np.float32))
            prep_in += [qs, ks, vs]
            # first: zero the q staging rows past n once per run (a decode step's one row is
            # always written)
            prep_attrs = dict(rowops=1, first=int(li == 0 and bool(n)))
        elif self.uprep:
            # a decode step: the host prep writes 2-byte V slots into lines the
            # unit filled during the prefill — invalidate them first (§10.5)
            prep_attrs = dict(rowops_cache=1)
        self._node("LlmAttnPrep", prep_in, [qx], f"{e}.l{li}.attn_prep", domain=LLM_DOMAIN, qk_kw=kw,
                   q_exp=[int(x) for x in (fm.q8(li) if self.i8 else fq)], **common, **prep_attrs)
        # dsmx: a decode step's scores a row of NARROW_COLS a key (the narrow softmax's words)
        win = c.layer_window(li)
        dsmx = self.dsmx and not n and win is None
        W8 = NARROW_COLS if dsmx else 0
        s = [self._t(f"{e}.l{li}.s{g}", [self.C, W8 or G * T], exp=0) for g in range(KV)]
        p = [self._t(f"{e}.l{li}.p{g}", [G * T, self.C], exp=0) for g in range(KV)]
        # i8 (INT8_PLAN §11.9, the study's i8o16): P.V writes the o input int16 at the pv class's
        # coarsest exponent, which o_proj reads W8A16 on ConvKernel8 (P4's roles)
        fo16 = int(np.asarray(fm.pv(li)).min())
        o = [self._t(f"{e}.l{li}.o{g}", [G * T, HD], exp=fo16 if self.i8 else 0) for g in range(KV)]
        if self.i8:
            # the study's attention (llm_study.Model.attn8_head): scores at f_s from q8 x k8, P at
            # 2^-14 (P8_SRC), P.V into int16 at fo16
            fp = np.full(H, 14, np.int64)

        def qk(g):
            hs = slice(g * G, (g + 1) * G)
            a8 = {}
            if self.i8:                 # the K cache's exponent: int16 (i8k16) or int8
                kx = dict(k_exp=int(fk[g])) if self.k16 else dict(k8_exp=int(fm.k8(li)[g]))
                a8 = dict(i8=1, q8_exp=[int(x) for x in fm.q8(li)[hs]], **kx, s_exp=[int(x) for x in fs[hs]],
                          **(dict(s_cols=W8) if W8 else {}))
            self._node("LlmAttnScores", [kc, qx, pos, n], [s[g]], f"{e}.l{li}.qk{g}",
                       domain=LLM_DOMAIN, group=g, qk_kw=kw, **common, **a8)
        if self.vsmx and n and T % 16:
            raise ValueError(f"vsmx: prefill rows {T} must be a multiple of 16 (the softmax "
                             f"unit's column blocks)")
        # a sliding layer: the host's softmax with its window (the unit's mask is a valid
        # length), in prefill and decode alike (llm_study softmax unit=False)
        vsmx = dict(vsmx=1) if (self.vsmx and n and win is None) else {}
        if dsmx:
            vsmx = dict(vsmx=1, s_cols=W8)
        if win is not None:
            vsmx = dict(window=int(win)) if win < self.C else {}

        def softmax(g):
            hs = slice(g * G, (g + 1) * G)
            self._node("LlmAttnSoftmax", [s[g], pos, n], [p[g]], f"{e}.l{li}.softmax{g}",
                       domain=LLM_DOMAIN, group=g, s_exp=[int(x) for x in fs[hs]],
                       p_exp=[int(x) for x in fp[hs]], **common, **vsmx)

        def pv_(g):
            a8 = dict(i8=1, p_exp=14, v8_exp=int(fm.vc8(li)[g]), o_exp=fo16) if self.i8 else {}
            self._node("LlmAttnPV", [p[g], vc, pos, n], [o[g]], f"{e}.l{li}.pv{g}",
                       domain=LLM_DOMAIN, group=g, **common, **a8)
        order = self.attn_order if "vsmx" not in vsmx else "ahead1"
        if order == "grouped" and KV > 1 and (self.C * G * T * 2) % 64 == 0:
            # one host softmax over every group (LlmAttnSoftmax groups = KV): the groups' scores
            # pieces of one tensor, which the q.K^T calls write in place (an in-place Concat,
            # CodeGenerator._merge_in_place), and P one tensor, whose pieces (Slice views) the
            # P.V calls read — one read and one write of card memory a layer instead of KV each
            # (doc/plans/CONV8_WIDE_PLAN.md §8)
            for g in range(KV):
                qk(g)
            s_all = self._t(f"{e}.l{li}.s", [KV * self.C, G * T], exp=0)
            self._node("Concat", s, [s_all], f"{e}.l{li}.s_cat", axis=0)
            p_all = self._t(f"{e}.l{li}.p", [KV * G * T, self.C], exp=0)
            self._node("LlmAttnSoftmax", [s_all, pos, n], [p_all], f"{e}.l{li}.softmax",
                       domain=LLM_DOMAIN, group=0, groups=KV, s_exp=[int(x) for x in fs],
                       p_exp=[int(x) for x in fp], **common, **vsmx)
            axis0 = self._int_init("llm.axis0", np.array([0], np.int64))
            for g in range(KV):
                r0 = self._int_init(f"llm.rows{g * G * T}", np.array([g * G * T], np.int64))
                r1 = self._int_init(f"llm.rows{(g + 1) * G * T}", np.array([(g + 1) * G * T], np.int64))
                self._node("Slice", [p_all, r0, r1, axis0], [p[g]], f"{e}.l{li}.p_slice{g}")
                pv_(g)
        else:
            stage = {"qk": qk, "softmax": softmax, "pv": pv_}
            for st, g in group_order(KV, order):
                stage[st](g)
        pv = self._t(f"{e}.l{li}.pv", [T, H * HD], exp=fo16 if self.i8 else fm.pv(li))
        self._node("LlmAttnMerge", o, [pv], f"{e}.l{li}.attn_merge", domain=LLM_DOMAIN,
                   num_heads=H, num_kv_heads=KV, head_dim=HD)
        return pv

    def _layers(self, h, T, pos, n):
        c, fm, e = self.cfg, self.fmt, self._e
        for kind, (cn, sn) in ROPE_NAMES.items():
            if kind in self._rope:
                self._init(cn, self._rope[kind][0])
                self._init(sn, self._rope[kind][1])
        for li in range(c.L):
            rope_in = ROPE_NAMES[rope_kind(c, li)]
            x = self._rmsnorm(h, f"g.l{li}.in", self.W[f"model.layers.{li}.input_layernorm.weight"],
                              T, f"{e}.l{li}.x", fm.get("x", li, c.D), f"{e}.l{li}.norm_in")
            q0 = self._linear(li, "q", x, T, fm.get("q0", li, c.H * c.HD))
            k0 = self._linear(li, "k", x, T, fm.get("k0", li, c.KV * c.HD))
            v = self._linear(li, "v", x, T, fm.get("v", li, c.KV * c.HD))
            if c.qk_norm:                       # an RMSNorm of every q / k head before RoPE
                q0 = self._out_norm(li, q0, "q0", "qn", "self_attn.q_norm", T, c.H * c.HD, c.H)
                k0 = self._out_norm(li, k0, "k0", "kn", "self_attn.k_norm", T, c.KV * c.HD, c.KV)
            kc, vc = self._caches(li)
            if self.prefill_attn == "fpga" and (n is not None or self.decode_attn == "fpga"):
                pv = self._fpga_attention(li, q0, k0, v, T, pos, n or "", kc, vc, rope_in)
            else:
                pv = self._t(f"{e}.l{li}.pv", [T, c.H * c.HD], exp=fm.pv(li))
                self._node("LlmAttention", [q0, k0, v, pos, n or "", kc, vc] + list(rope_in),
                           [pv], f"{e}.l{li}.attn", domain=LLM_DOMAIN,
                           num_heads=c.H, num_kv_heads=c.KV, head_dim=c.HD)
            o = self._linear(li, "o", pv, T, fm.get("o", li, c.D))
            if c.post_norms:                    # the attention output's norm before its add
                o = self._out_norm(li, o, "o", "on", "attn_out_norm", T, c.D)
            h1 = self._resadd(h, o, f"{e}.l{li}.h1", T, f"{e}.l{li}.res_attn",
                              "on" if c.post_norms else "o", li)
            x2 = self._rmsnorm(h1, f"g.l{li}.post",
                               self.W[f"model.layers.{li}.post_attention_layernorm.weight"],
                               T, f"{e}.l{li}.x2", fm.get("x2", li, c.D), f"{e}.l{li}.norm_post")
            g = self._linear(li, "g", x2, T, fm.get("g", li, c.FF))
            u = self._linear(li, "u", x2, T, fm.get("u", li, c.FF))
            a = self._t(f"{e}.l{li}.a", [T, c.FF], exp=fm.get("a", li, c.FF))
            if c.act == "gelu_tanh":            # Gemma's GELU-tanh gate: a host op (no unit op)
                self._node("LlmGeluMul", [g, u], [a], f"{e}.l{li}.gelu_mul", domain=LLM_DOMAIN)
            else:
                self._node("LlmSiluMul", [g, u], [a], f"{e}.l{li}.silu_mul", domain=LLM_DOMAIN,
                           **(dict(rowops=1) if self.rowops else {}))
            d = self._linear(li, "d", a, T, fm.get("d", li, c.D))
            if c.post_norms:
                d = self._out_norm(li, d, "d", "dn", "mlp_out_norm", T, c.D)
            h = self._resadd(h1, d, f"{e}.l{li}.h2", T, f"{e}.l{li}.res_mlp",
                             "dn" if c.post_norms else "d", li)
        return h

    def _head(self, h):
        c, fm, e, L = self.cfg, self.fmt, self._e, self.cfg.L
        xf = self._rmsnorm(h, "g.final", self.W["model.norm.weight"], 1, f"{e}.xf",
                           fm.get("xf", L, c.D), f"{e}.norm_final")
        lq = self._linear(L, "lm", xf, 1, fm.get("logits", L, c.V), lm=True)
        y = self._t(f"{e}.logits", [1, c.V], host="f32")
        if self.rowops:                     # the unit's DEQUANT into a float32 DMA row, then the copy out
            yd = self._t(f"{e}.logits_d", [1, c.V], dma="f32")
            self._node("LlmDequant", [lq], [yd], f"{e}.dequant", domain=LLM_DOMAIN)
            self._node("LlmToHost", [yd], [y], f"{e}.logits_out", domain=LLM_DOMAIN)
            return y
        self._node("LlmDequant", [lq], [y], f"{e}.dequant", domain=LLM_DOMAIN)
        return y

    def _build(self, ename, T, head, select):
        c = self.cfg
        self._new(ename)
        ids = self._t(f"{ename}.ids", [T], TensorProto.INT32, host="i32")
        pos = self._t(f"{ename}.pos", [1], TensorProto.INT32, host="i32")
        inputs = [ids, pos]
        n = None
        if select:
            n = self._t(f"{ename}.n", [1], TensorProto.INT32, host="i32")
            inputs.append(n)
        self._init("emb", self.W["model.embed_tokens.weight"])
        h0 = self._res(f"{ename}.h0", T)
        emb_in = [ids, "emb"]
        if select and self.image_rows:      # float32 host, or (rowops) the vision entry's DEQUANT output in DMA
            img = self._t(self.image_state, [self.image_rows, c.D], state=True,
                          **(dict(dma="f32") if self.rowops else dict(host="f32")))
            self._init(img, np.zeros((self.image_rows, c.D), np.float32))
            emb_in.append(img)
        # the embedding multiplier (Gemma's sqrt(hidden), Granite's): a float32 product at the lookup
        self._node("LlmEmbed", emb_in, [h0], f"{ename}.embed", domain=LLM_DOMAIN,
                   **(dict(axi_scale=repr(float(c.emb_mult))) if c.emb_mult != 1.0 else {}))
        h = self._layers(h0, T, pos, n)
        outputs = []
        if select:
            hl = self._res("h_last", 1, state=True)
            self._node("LlmSelectRow", [h, n], [hl], f"{ename}.select_last", domain=LLM_DOMAIN)
            h = hl
        if head:
            outputs.append(self._head(h))
        self._meta["test_fill"][pos] = 3
        if n:
            self._meta["test_fill"][n] = max(1, T - 1)
        return self._model(ename, inputs, outputs)

    def _build_head(self):
        c = self.cfg
        self._new("head")
        hl = self._res("h_last", 1, state=True)
        self._init(hl, np.zeros((1, c.D), np.float32))
        y = self._head(hl)
        return self._model("head", [], [y])

    def _model(self, ename, inputs, outputs):
        c = self.cfg
        return self._make_model(f"{self.name}_{ename}", inputs, outputs,
                                {"entry": ename, "model": self.name, "context": self.C,
                                 "prefill_attn": self.prefill_attn, "decode_attn": self.decode_attn,
                                 "pv_kw": self.pv_kw, "layers": c.L, "hidden": c.D, "heads": c.H,
                                 "kv_heads": c.KV, "head_dim": c.HD, "vocab": c.V}
                                | ({"image_rows": self.image_rows} if self.image_rows else {}))


__all__ = ("LlamaConfig", "LlamaFrontend", "Formats", "rope_tables", "entry_info", "LINEARS")
