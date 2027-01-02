# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Llama-family decoders (doc/plans/CHAT_PLAN.md phase 3) on the tiny random Llama
fixture of test/gen_llama_models.py (hidden 64, 2 layers, 4 / 2 heads
(GQA), head_dim 16, FFN 128, vocab 256, context 32):

  * the frontend's entry graphs (src/llama.py): structure, numerics metadata;
  * the scheduler's simulation equals the study's emulation of the shipped
    policy bit for bit — demo/chat/scripts/llm_study.py pow2+sink+p12+mix
    (FPGA prefill attention, xattn decode; the frontend's default) and
    pow2+sink+p12+xattn (prefill_attn="host") — prefill in one call or split
    over padded bucket calls, greedy decode, truncate and re-prefill, a second
    turn prefilled after decode steps (the library's use);
  * the generated C of every entry and of the multi-entry project, compiled
    with -Werror against the software kernels, reproduces the simulation
    (cacheable / staged buffers, 1 / 4 host threads, and with separate CPU /
    DDR copies so that every cache sync — the KV caches' row flushes
    included — matters), incl. the inference_deinit() / inference_init()
    cycle, and over a library-style call sequence (prefill split over
    buckets, decode, a second turn, truncate);
  * the multi-entry project shares weights (packed MatmulKernel copy for
    decode + head, one ConvKernel copy for all prefill buckets) and states;
  * the cache-coherency audit is clean and still catches a dropped sync.
"""

import os
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

import shutil
import subprocess

import gen_llama_models as G
import host_emu
from helpers import matmul_impl
from src.codegen import CodeGenerator
from src.codegen.multi import MultiEntryGenerator
from src.graph import OnnxGraph
from src.llm_entries import entry_graphs
from src.llm_nodes import (LlmAttnConvNode, LlmAttnMergeNode, LlmAttnSoftmaxNode, LlmResAddNode,
                            LlmRMSNormNode, LlmSelectRowNode)
from src.nodes import MatmulConvNode, MatmulNode
from test_cache_coherency import CoherencyChecker

study = G.study

_TINY = None
_TINY_HOST = None
_TINY_FPGA = None
_TINY_GROUPED = None


def tiny():
    global _TINY
    if _TINY is None:
        _TINY = G.tiny(0)
    return _TINY


def tiny_host():
    """The tiny fixture with prefill_attn="host" (phase 3's xattn everywhere)."""
    global _TINY_HOST
    if _TINY_HOST is None:
        cfg, W, formats, _fe = tiny()
        _TINY_HOST = (cfg, W, formats, G.frontend(cfg, W, formats, prefill_attn="host"))
    return _TINY_HOST


def tiny_fpga():
    """The tiny fixture with decode_attn="fpga" (doc/plans/KV_DECODE_PLAN.md:
    decode attention on ConvKernel too, policy pow2+sink+p12)."""
    global _TINY_FPGA
    if _TINY_FPGA is None:
        cfg, W, formats, _fe = tiny()
        _TINY_FPGA = (cfg, W, formats, G.frontend(cfg, W, formats, decode_attn="fpga"))
    return _TINY_FPGA


def tiny_grouped():
    """tiny_fpga with the decode attention in the order "grouped" (a PCIe card's:
    platform host "pcie", doc/plans/CONV8_WIDE_PLAN.md §8)."""
    global _TINY_GROUPED
    if _TINY_GROUPED is None:
        cfg, W, formats, _fe = tiny()
        _TINY_GROUPED = (cfg, W, formats, G.frontend(cfg, W, formats, decode_attn="fpga", attn_order="grouped"))
    return _TINY_GROUPED


def graphs(fe, kinds, **kw):
    out = {}
    for name, (kind, T, wh) in kinds.items():
        out[name] = OnnxGraph(fe.entry(kind, T, with_head=wh), fuse_act=True, s2d_stem=True, **kw)
    return out


class Session:
    """The library's calling convention over simulations of the entries."""

    def __init__(self, cgs, buckets):
        self.cgs = cgs
        self.buckets = sorted(buckets)
        self.states = {}
        for cg in cgs.values():
            for k, v in cg.initial_states().items():
                self.states.setdefault(k, v)
        self.pos = 1

    def _run(self, e, feeds):
        return self.cgs[e]._forward_pass({k: np.asarray(v, np.float64) for k, v in feeds.items()},
                                         states=self.states)

    def prefill(self, toks, split=None):
        i = 0
        chunks = split or []
        if not chunks:
            n = len(toks)
            while n:
                fit = [b for b in self.buckets if b <= n]
                B = fit[-1] if fit else self.buckets[0]
                chunks.append(min(n, B))
                n -= chunks[-1]
        for k in chunks:
            B = min(b for b in self.buckets if b >= k)
            ids = np.zeros(B)
            ids[:k] = toks[i:i + k]
            e = f"prefill_{B}"
            self._run(e, {f"{e}.ids": ids, f"{e}.pos": [self.pos], f"{e}.n": [k]})
            self.pos += k
            i += k
        return self._run("head", {})["head.logits"].reshape(-1)

    def decode(self, tok):
        out = self._run("decode", {"decode.ids": [tok], "decode.pos": [self.pos]})
        self.pos += 1
        return out["decode.logits"].reshape(-1)


def study_steps(sm, sc, script, cap=64):
    """The study's emulation of a library call script: ("prefill", tokens)
    (the first one starts with the sink token 1), ("decode", token),
    ("truncate", n) -> the logits after every prefill / decode."""
    seq = study.Seq(sc, cap)
    out = []
    for op, arg in script:
        if op == "prefill":
            out.append(sm.forward([seq], [np.asarray(arg, np.int64)])[0][-1])
        elif op == "decode":
            out.append(sm.forward([seq], [np.array([arg])], phase="decode")[0][-1])
        else:
            seq.n = arg
    return out


def sched_steps(ses, script):
    """The same script over the scheduler simulation (Session)."""
    out = []
    for op, arg in script:
        if op == "prefill":
            toks = list(arg[1:]) if ses.pos == 1 and arg[0] == 1 else list(arg)
            out.append(ses.prefill(toks))
        elif op == "decode":
            out.append(ses.decode(arg))
        else:
            ses.pos = arg
    return out


class TestFrontend(unittest.TestCase):

    @matmul_impl("hls")         # the one-row linears on the HLS kernel's GEMV path
    def test_decode_graph(self):
        cfg, W, formats, fe = tiny()
        g = OnnxGraph(fe.entry("decode"))
        kinds = [type(sn).__name__ for sn in g.nodes]
        L = cfg["num_hidden_layers"]
        self.assertEqual(kinds.count("MatmulNode"), 7 * L + 1)
        self.assertEqual(kinds.count("LlmAttentionNode"), L)
        self.assertEqual(kinds.count("LlmRMSNormNode"), 2 * L + 1)
        self.assertEqual(kinds.count("LlmResAddNode"), 2 * L)
        self.assertEqual(kinds.count("LlmSiluMulNode"), L)
        self.assertEqual(kinds.count("LlmEmbedNode"), 1)
        self.assertEqual(kinds.count("LlmDequantNode"), 1)
        self.assertEqual([t.host for t in g.input_tensors], ["i32", "i32"])
        self.assertEqual([t.host for t in g.output_tensors], ["f32"])
        self.assertEqual(len(g.state_tensors), 2 * L)
        # the KV caches: DMA states in the pool (the FPGA prefill attention reads
        # them), group-major [KV][C][HD], the sink row as their initial value
        self.assertTrue(all(t.host is None and t.init_data is not None
                            and t.group_layout == (cfg["num_key_value_heads"], cfg["head_dim"])
                            for t in g.state_tensors))
        gh = OnnxGraph(tiny_host()[3].entry("decode"))
        self.assertTrue(all(t.host == "i16" and t.group_layout for t in gh.state_tensors))
        # decode linears: N = 1 -> MatmulKernel: the GEMV streaming path where
        # it applies (matmul_gemv.py; the k / v projections of this tiny model
        # have m = 32 < 64 in the plain image), else the packed constant B
        from src.matmul_gemv import ineligible_reason
        mms = [sn for sn in g.nodes if isinstance(sn, MatmulNode)]
        for sn in mms:
            self.assertNotEqual(bool(sn.gemv_kw), bool(sn.b_packed), sn.onnx_node.name)
            self.assertEqual(bool(sn.gemv_kw), ineligible_reason(sn, 1) is None,
                             sn.onnx_node.name)
        self.assertTrue(any(sn.gemv_kw for sn in mms))
        self.assertTrue(any(sn.b_packed for sn in mms))
        # every MatMul weight encoded at its rank-1 exponent, none saturated
        self.assertTrue(all(sn.inputs[1].wexp is not None for sn in g.nodes
                            if isinstance(sn, MatmulNode)))
        self.assertEqual(sum(g.weights_saturated.values()), 0)

    def test_residual_stream_is_float_host(self):
        _cfg, _W, _f, fe = tiny()
        g = OnnxGraph(fe.entry("decode"))
        for sn in g.nodes:
            if isinstance(sn, LlmResAddNode):
                self.assertEqual(sn.output.host, "f32")
                self.assertEqual(sn.inputs[0].host, "f32")
            if isinstance(sn, LlmRMSNormNode):
                self.assertEqual(sn.inputs[0].host, "f32")
                self.assertIsNone(sn.output.host)
        self.assertTrue(all(t.host == "f32" for t in g.host_tensors))

    @matmul_impl("hls")         # RTL: this tiny model's linears stay on MatmulKernel
    def test_prefill_uses_conv_and_head_state(self):
        _cfg, _W, _f, fe = tiny()
        g = OnnxGraph(fe.entry("prefill", 16))
        self.assertTrue(any(isinstance(sn, MatmulConvNode) for sn in g.nodes))
        last = g.nodes[-1]
        self.assertIsInstance(last, LlmSelectRowNode)
        self.assertTrue(last.output.is_state)
        self.assertEqual([t.onnx_name for t in g.output_tensors], [])

    def test_prefill_fpga_attention(self):
        """Per layer: LlmAttnPrep, per KV group q.K^T / softmax / P.V, each
        softmax issued behind a ConvKernel call it overlaps, LlmAttnMerge; no
        host attention in prefill."""
        cfg, _W, _f, fe = tiny()
        g = OnnxGraph(fe.entry("prefill", 16))
        L, KV = cfg["num_hidden_layers"], cfg["num_key_value_heads"]
        kinds = [type(sn).__name__ for sn in g.nodes]
        self.assertNotIn("LlmAttentionNode", kinds)
        self.assertEqual(kinds.count("LlmAttnPrepNode"), L)
        self.assertEqual(kinds.count("LlmAttnConvNode"), 2 * KV * L)
        self.assertEqual(kinds.count("LlmAttnSoftmaxNode"), KV * L)
        self.assertEqual(kinds.count("LlmAttnMergeNode"), L)
        i = kinds.index("LlmAttnPrepNode")
        seq = [(type(sn).__name__, getattr(sn, "kind", ""), getattr(sn, "group", None))
               for sn in g.nodes[i:i + 2 + 3 * KV]]
        self.assertEqual(seq, [("LlmAttnPrepNode", "", None), ("LlmAttnConvNode", "qk", 0),
                               ("LlmAttnConvNode", "qk", 1), ("LlmAttnSoftmaxNode", "", 0),
                               ("LlmAttnConvNode", "pv", 0), ("LlmAttnSoftmaxNode", "", 1),
                               ("LlmAttnConvNode", "pv", 1), ("LlmAttnMergeNode", "", None)])
        cg = CodeGenerator(g, model_path="p.onnx")
        ev = [e for e in cg._compute_event_stream() if e[0] in ("start", "cpu", "wait")]
        idx = {sn.index: sn for sn in g.nodes}
        sm0 = next(sn.index for sn in g.nodes if isinstance(sn, LlmAttnSoftmaxNode))
        qk1 = sm0 - 1
        # softmax 0 runs while q.K^T 1 is in flight: no wait between its start and it
        a = ev.index(("start", qk1))
        b = ev.index(("cpu", sm0))
        self.assertTrue(all(e[0] != "wait" for e in ev[a:b]), ev[a:b + 1])
        self.assertEqual(idx[qk1].kind, "qk")
        # the host mode keeps LlmAttention (phase 3)
        gh = OnnxGraph(tiny_host()[3].entry("prefill", 16))
        self.assertIn("LlmAttentionNode", [type(sn).__name__ for sn in gh.nodes])


class TestSimVsStudy(unittest.TestCase):
    """Bit-exact against llm_study.Model (pow2+sink+p12+mix: FPGA prefill
    attention, xattn decode — the frontend's default)."""
    TINY = staticmethod(tiny)
    POLICY = G.MIX_POLICY

    @classmethod
    def setUpClass(cls):
        cfg, W, formats, fe = cls.TINY()
        gs = graphs(fe, {"decode": ("decode", 1, False), "prefill_8": ("prefill", 8, False),
                         "prefill_16": ("prefill", 16, False), "head": ("head", 1, False)})
        cls.cgs = {n: CodeGenerator(g, model_path=n) for n, g in gs.items()}
        cls.sm, cls.sc = G.study_model(cfg, W, formats, policy=cls.POLICY)

    def _study_run(self, prompt, steps):
        s = study.Seq(self.sc, 64)
        lg = [self.sm.forward([s], [np.concatenate([[1], prompt])])[0][-1]]
        for _ in range(steps):
            lg.append(self.sm.forward([s], [np.array([int(np.argmax(lg[-1]))])],
                                      phase="decode")[0][-1])
        return lg

    def _sched_run(self, prompt, steps, split=None):
        ses = Session(self.cgs, [8, 16])
        lg = [ses.prefill(list(prompt), split)]
        for _ in range(steps):
            lg.append(ses.decode(int(np.argmax(lg[-1]))))
        return lg

    def test_prefill_and_decode(self):
        rng = np.random.default_rng(11)
        for n, split in ((11, None), (16, [16]), (5, [5]), (13, [3, 8, 2])):
            prompt = rng.integers(2, 256, n)
            a = self._sched_run(prompt, 5, split)
            b = self._study_run(prompt, 5)
            with self.subTest(n=n, split=split):
                for i, (x, y) in enumerate(zip(a, b, strict=True)):
                    np.testing.assert_array_equal(x, y, err_msg=f"step {i}")

    def test_truncate_and_reprefill(self):
        """A second turn: truncate to the common prefix, prefill the new
        tokens — equal to prefilling the whole conversation at once."""
        rng = np.random.default_rng(12)
        p1, p2 = rng.integers(2, 256, 9), rng.integers(2, 256, 6)
        ses = Session(self.cgs, [8, 16])
        ses.prefill(list(p1))
        for _ in range(3):
            ses.decode(7)
        ses.pos = 1 + len(p1)                     # llm_truncate(1 + len(p1))
        a = ses.prefill(list(p2))
        b = self._study_run(np.concatenate([p1, p2]), 0)[0]
        np.testing.assert_array_equal(a, b)

    def test_second_turn(self):
        """A chat's second turn: prefill, greedy decode steps (their cache rows
        come from decode — xattn under the mixed policy), then the next turn's
        tokens prefilled at position > 1 on top of them, decode again; and a
        truncate into the answer followed by a re-prefill."""
        rng = np.random.default_rng(13)
        p1, p2, p3 = (rng.integers(2, 256, k) for k in (10, 7, 4))
        ses = Session(self.cgs, [8, 16])
        steps, toks = [], []
        a = ses.prefill(list(p1))
        steps.append(("prefill", [1] + list(p1)))
        for _ in range(4):
            t = int(np.argmax(a))
            toks.append(t)
            steps.append(("decode", t))
            a = ses.decode(t)
        steps.append(("prefill", list(p2)))
        a = ses.prefill(list(p2))
        for _ in range(3):
            t = int(np.argmax(a))
            steps.append(("decode", t))
            a = ses.decode(t)
        steps += [("truncate", 1 + len(p1) + 2), ("prefill", list(p3)), ("decode", 5)]
        b = study_steps(self.sm, self.sc, steps)
        a = sched_steps(Session(self.cgs, [8, 16]), steps)
        self.assertEqual(len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            np.testing.assert_array_equal(x, y, err_msg=f"step {i} {steps[i]}")


class TestSimVsStudyHost(TestSimVsStudy):
    """prefill_attn="host": bit-exact against pow2+sink+p12+xattn (phase 3)."""
    TINY = staticmethod(tiny_host)
    POLICY = G.POLICY


class TestSimVsStudyFpgaDecode(TestSimVsStudy):
    """decode_attn="fpga": bit-exact against pow2+sink+p12 (the p12 kernel
    attention in prefill and decode, doc/plans/KV_DECODE_PLAN.md)."""
    TINY = staticmethod(tiny_fpga)
    POLICY = G.FPGA_POLICY

    def test_decode_graph(self):
        """The decode entry runs the FPGA attention path with one row: no n
        input, keys from pos, the prep flushing only its own cache rows; no
        host attention region."""
        g = OnnxGraph(self.TINY()[3].entry("decode"), fuse_act=True, s2d_stem=True)
        kinds = [type(sn).__name__ for sn in g.nodes]
        self.assertNotIn("LlmAttentionNode", kinds)
        conv = [sn for sn in g.nodes if isinstance(sn, LlmAttnConvNode)]
        self.assertEqual(len(conv), 2 * 2 * 2)               # 2 layers x 2 KV groups x (q.K^T, P.V)
        self.assertTrue(all(not sn.has_n and sn.T == 1 and not sn.static for sn in conv))
        self.assertTrue(all(not sn.has_n for sn in g.nodes if isinstance(sn, LlmAttnSoftmaxNode)))
        src = CodeGenerator(g, model_path="llama_tiny_decode.onnx").generate_source()
        self.assertIn("llm_cache_flush_rows(", src)
        self.assertNotIn("    llm_cache_flush(kv_", src)

    def test_decode_merge_in_place(self):
        """RPU_PLAN §13 (A2.0): at T = 1 each P.V output is a contiguous piece
        of the merged tensor — the P.V calls write it there and the merge
        emits nothing; the merged buffer is live from the first P.V call;
        AXI_INPLACE_MERGE=0 keeps the host copy; prefill keeps it too (its
        rows interleave across the heads)."""
        fe = self.TINY()[3]
        g = OnnxGraph(fe.entry("decode"), fuse_act=True, s2d_stem=True)
        cg = CodeGenerator(g, model_path="llama_tiny_decode.onnx")
        merges = [sn for sn in g.nodes if isinstance(sn, LlmAttnMergeNode)]
        self.assertTrue(merges and all(sn.in_place for sn in merges))
        src = cg.generate_source()
        self.assertNotIn("llm_attn_merge(_o", src)
        self.assertEqual(src.count("merged in place"), len(merges))
        views = cg._view_aliases
        ev = cg._compute_event_stream()
        start = {e[1]: i for i, e in enumerate(ev) if e[0] in ("start", "start_sync", "cpu")}
        iv = cg._compute_live_intervals()
        for m in merges:
            G = m.H // m.KV
            self.assertEqual([views[t.onnx_name][1:] for t in m.inputs],
                             [(gi * G * m.HD, G * m.HD) for gi in range(m.KV)])
            pvs = [sn.index for sn in g.nodes
                   if isinstance(sn, LlmAttnConvNode) and sn.output in m.inputs]
            self.assertEqual(len(pvs), m.KV)
            self.assertLessEqual(iv[m.output.onnx_name][0], min(start[i] for i in pvs))
            self.assertTrue(all(t.onnx_name not in iv for t in m.inputs))
        with mock.patch.dict(os.environ, {"AXI_INPLACE_MERGE": "0"}):
            g0 = OnnxGraph(fe.entry("decode"), fuse_act=True, s2d_stem=True)
            src0 = CodeGenerator(g0, model_path="llama_tiny_decode.onnx").generate_source()
        self.assertEqual(src0.count("llm_attn_merge(_o"), len(merges))
        # without ConvKernel's y channel pattern (kernels.conv.y_pattern) prefill keeps the copy
        from src import _conv_hw_config
        with mock.patch.object(_conv_hw_config, "CONV_Y_PATTERN", False):
            gp = OnnxGraph(fe.entry("prefill", 16), fuse_act=True, s2d_stem=True)
            CodeGenerator(gp, model_path="llama_tiny_prefill.onnx")
        self.assertFalse(any(sn.in_place for sn in gp.nodes if isinstance(sn, LlmAttnMergeNode)))


class TestSimVsStudyGrouped(TestSimVsStudyFpgaDecode):
    """The decode attention in the order "grouped" (a PCIe card's): the same numbers."""
    TINY = staticmethod(tiny_grouped)

    def test_grouped_order(self):
        """Per layer every q.K^T, then one host softmax over every KV group (LlmAttnSoftmax
        groups = KV: the groups' scores pieces of one tensor the q.K^T calls write in place,
        P one tensor whose pieces the P.V calls read), then every P.V: one host op a layer,
        so one sequencer program ends there; a softmax on the unit (vsmx, prefill) keeps
        "ahead1"; the platform's host picks the default."""
        from src.host_nodes import ConcatNode, SliceNode
        cfg, _W, _f, fe = self.TINY()
        KV, L = cfg["num_key_value_heads"], cfg["num_hidden_layers"]
        g = OnnxGraph(fe.entry("decode"), fuse_act=True, s2d_stem=True)
        cg = CodeGenerator(g, model_path="llama_tiny_decode.onnx")
        src = cg.generate_source()
        att = [sn for sn in g.nodes if isinstance(sn, (LlmAttnConvNode, LlmAttnSoftmaxNode, ConcatNode, SliceNode))]
        kinds = [getattr(sn, "kind", type(sn).__name__) for sn in att]
        self.assertEqual(kinds, (["qk"] * KV + ["ConcatNode", "LlmAttnSoftmaxNode"]
                                 + ["SliceNode", "pv"] * KV) * L)
        sms = [sn for sn in att if isinstance(sn, LlmAttnSoftmaxNode)]
        self.assertTrue(all(sn.groups == KV for sn in sms))
        self.assertTrue(all(sn.in_place for sn in att if isinstance(sn, ConcatNode)))
        self.assertTrue(all(sn.is_view for sn in att if isinstance(sn, SliceNode)))
        self.assertEqual(src.count("llm_attn_softmax(&_a);"), KV * L)
        ev = [e for e in cg._compute_event_stream() if e[0] in ("start", "start_sync", "cpu")]
        host = ["cpu" if e[0] == "cpu" else "k" for e in ev
                if isinstance(g.nodes[e[1]], (LlmAttnConvNode, LlmAttnSoftmaxNode))]
        self.assertEqual(host.count("cpu"), L)
        self.assertEqual(tiny_fpga()[3].attn_order, "ahead1")
        cfg, W, formats, _fe = tiny()
        fv = G.frontend(cfg, W, formats, decode_attn="fpga", vsmx=True, attn_order="grouped")
        gp = OnnxGraph(fv.entry("prefill", 16), fuse_act=True, s2d_stem=True)
        i = next(j for j, sn in enumerate(gp.nodes) if isinstance(sn, (LlmAttnConvNode, LlmAttnSoftmaxNode)))
        self.assertEqual([getattr(sn, "kind", "softmax") for sn in gp.nodes[i:i + 4]], ["qk", "qk", "softmax", "pv"])
        with mock.patch.dict(os.environ, {"AXI_PLATFORM": "bcu1525"}):
            self.assertEqual(G.frontend(cfg, W, formats, decode_attn="fpga").attn_order, "grouped")
        with self.assertRaises(ValueError):
            G.frontend(cfg, W, formats, decode_attn="fpga", attn_order="sideways")


class TestOtherShapes(unittest.TestCase):
    """Llama-generic: the SmolLM2-360M layer shape (hidden 960, 15 / 5 heads,
    head_dim 64, FFN 2560 — its K = 2560 down-projection needs kw >= 3 on
    ConvKernel) and plain multi-head attention, 2 random layers each."""

    def _run(self, cfg, seed, W=None, policy=G.MIX_POLICY, formats=None, **fe_kw):
        W = W if W is not None else G.tiny_weights(cfg, seed)
        formats = formats or G.calibrate(cfg, W, n_seq=2, length=20)
        fe = G.frontend(cfg, W, formats, ctx=48, name="shape", **fe_kw)
        gs = graphs(fe, {"decode": ("decode", 1, False), "prefill_16": ("prefill", 16, False),
                         "head": ("head", 1, False)})
        cgs = {n: CodeGenerator(g, model_path=n) for n, g in gs.items()}
        sm, sc = G.study_model(cfg, W, formats, policy=policy)
        rng = np.random.default_rng(seed)
        prompt = rng.integers(2, cfg["vocab_size"], 12)
        ses = Session(cgs, [16])
        a = [ses.prefill(list(prompt))]
        s = study.Seq(sc, 32)
        b = [sm.forward([s], [np.concatenate([[1], prompt])])[0][-1]]
        for _ in range(3):
            tok = int(np.argmax(a[-1]))
            a.append(ses.decode(tok))
            b.append(sm.forward([s], [np.array([tok])], phase="decode")[0][-1])
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            np.testing.assert_array_equal(x, y, err_msg=f"step {i}")
        return gs

    @matmul_impl("hls")         # RTL: 16-row linears on MatmulKernel (phase 3)
    def test_smollm2_360m_layer_shape(self):
        cfg = dict(G.TINY, hidden_size=960, num_attention_heads=15, num_key_value_heads=5,
                   head_dim=64, intermediate_size=2560, vocab_size=1024, rope_theta=100000.0)
        gs = self._run(cfg, 3)
        down = [sn for sn in gs["prefill_16"].nodes
                if isinstance(sn, MatmulConvNode) and sn.k == 2560]
        self.assertEqual(len(down), 2)
        self.assertTrue(all(sn.kw >= 3 and sn.in_ch <= 1024 for sn in down))
        attn = [sn for sn in gs["prefill_16"].nodes if isinstance(sn, LlmAttnConvNode)]
        self.assertEqual(len(attn), 2 * 5 * 2)
        # head_dim 64: the q image may use kw > 1 (the cost model's choice)
        self.assertTrue(all(sn.kw in (1, 2, 4) for sn in attn))
        cg = CodeGenerator(gs["prefill_16"], model_path="shape_prefill_16.onnx")
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(cg, td, threads=4, incoherent=True)
            self.assertEqual(rc, 0, out[-3000:])
            self.assertIn("test_inference PASSED", out)

    def test_multi_head_attention(self):
        self._run(dict(G.TINY, num_key_value_heads=4), 4)

    # ── blocks folded into the plain one (src/llm_weights.py, src/rope.py; CHAT_PLAN §29) ──
    GRANITE = dict(G.TINY, model_type="granite", embedding_multiplier=4.0, residual_multiplier=0.5,
                   attention_multiplier=0.1, logits_scaling=2.0)
    PHI3 = dict(G.TINY, model_type="phi3", partial_rotary_factor=0.75, max_position_embeddings=128,
                original_max_position_embeddings=32, tie_word_embeddings=False,
                rope_scaling={"type": "longrope", "short_factor": [1.0, 1.2, 1.5, 2.0, 2.5, 3.0],
                              "long_factor": [4.0] * 6})
    LLAMA3 = dict(G.TINY, max_position_embeddings=2048,
                  rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                "high_freq_factor": 4.0, "original_max_position_embeddings": 16})

    @staticmethod
    def fused(cfg, seed):
        """Phi-3's checkpoint layout: q / k / v and gate / up as one tensor each, an LM head."""
        W = G.tiny_weights(dict(cfg, tie_word_embeddings=True), seed)
        out = {k: v for k, v in W.items() if not any(p in k for p in ("q_proj", "k_proj", "v_proj",
                                                                         "gate_proj", "up_proj"))}
        for li in range(cfg["num_hidden_layers"]):
            pre = f"model.layers.{li}."
            out[pre + "self_attn.qkv_proj.weight"] = np.concatenate(
                [W[pre + f"self_attn.{x}_proj.weight"] for x in "qkv"])
            out[pre + "mlp.gate_up_proj.weight"] = np.concatenate(
                [W[pre + "mlp.gate_proj.weight"], W[pre + "mlp.up_proj.weight"]])
        out["lm_head.weight"] = G.bf16(np.random.default_rng(seed + 7).normal(
            0, 0.05, W["model.embed_tokens.weight"].shape).astype(np.float32))
        return out

    def test_granite_multipliers(self):
        self._run(self.GRANITE, 5)

    def test_phi3_fused_partial_longrope(self):
        self._run(self.PHI3, 6, W=self.fused(self.PHI3, 6))

    def test_llama3_scaling(self):
        self._run(self.LLAMA3, 7)

    def test_folded_blocks_on_the_unit(self):
        """The same with the residual stream, norms, SiLU * up and every
        attention prep on the row-ops unit (the integer RoPE over the permuted
        partial rotation's pass-through pairs)."""
        from unittest import mock
        from src import _rowops_hw_config
        for name, cfg, W in (("granite", self.GRANITE, None), ("phi3", self.PHI3, self.fused(self.PHI3, 6))):
            with self.subTest(name), mock.patch.object(_rowops_hw_config, "ROWOPS_UNIT", True):
                self._run(cfg, 6, W=W, policy="pow2+sink+p12+rowops+drope", decode_attn="fpga",
                          rowops=True, drope=True)


class TestNewNumerics(unittest.TestCase):
    """The blocks of doc/plans/CHAT_PLAN.md §31 — Gemma 3: (1 + w) norms, the
    sqrt(hidden) embedding (a float32 product at the lookup), q / k head norms,
    the attention / MLP output norms before their adds, GELU tanh * up, a
    sliding layer (window 8, its own RoPE theta) beside a full one, a score
    scale other than head_dim's; Qwen3's head norms — the simulation equal to
    the study's emulation bit for bit, and the generated C to the simulation."""
    GEMMA3 = dict(G.TINY, model_type="gemma3_text", hidden_size=96, hidden_activation="gelu_pytorch_tanh",
                  query_pre_attn_scalar=24, sliding_window=8, rope_local_base_freq=100.0,
                  layer_types=["sliding_attention", "full_attention"])
    QWEN3 = dict(G.TINY, model_type="qwen3")
    # (policy, frontend options): host row ops; the unit's row ops with the prep on the host
    # (Gemma 3's 256-dim heads: hprep) and the unit's softmax on the full layer; everything on the unit
    POLICIES = (("pow2+sink+p12", {}),
                ("pow2+sink+p12+vsmx+rowops+hprep", dict(vsmx=True, rowops=True, uprep=False)),
                ("pow2+sink+p12+rowops+drope", dict(rowops=True, drope=True)))

    @classmethod
    def setUpClass(cls):
        cls.W = G.tiny_gemma_weights(cls.GEMMA3, 8)
        cls.formats = G.calibrate(cls.GEMMA3, cls.W, n_seq=2, length=20)

    def _run(self, *a, **kw):
        return TestOtherShapes._run(self, *a, **kw)

    def test_gemma3(self):
        from src import _rowops_hw_config
        from src.llm_nodes import LlmEmbedNode, LlmGeluMulNode
        from src.rowops_nodes import RMSNormRoNode, WidenRoNode
        from src.smx_nodes import LlmAttnSoftmaxVopNode
        L = self.GEMMA3["num_hidden_layers"]
        for pol, kw in self.POLICIES:
            with self.subTest(pol), mock.patch.object(_rowops_hw_config, "ROWOPS_UNIT", True):
                gs = self._run(self.GEMMA3, 8, W=self.W, policy=pol, formats=self.formats,
                               decode_attn="fpga", **kw)
                g = gs["prefill_16"]
                emb = next(sn for sn in g.nodes if isinstance(sn, LlmEmbedNode))
                self.assertEqual((emb.scale, emb.table.kind), (float(np.float32(np.sqrt(96))), "bf16"))
                self.assertEqual(sum(isinstance(sn, LlmGeluMulNode) for sn in g.nodes), L)
                smx = [sn for sn in g.nodes if isinstance(sn, (LlmAttnSoftmaxNode, LlmAttnSoftmaxVopNode))]
                # layer 0 slides (the host's softmax with its window), layer 1 attends everything
                self.assertEqual([getattr(sn, "window", 0) for sn in smx], [8, 8, 0, 0])
                self.assertEqual(sum(isinstance(sn, LlmAttnSoftmaxVopNode) for sn in smx),
                                 2 if kw.get("vsmx") else 0)
                if kw.get("rowops"):            # q / k / o / d widened and normed on the unit
                    self.assertEqual(sum(isinstance(sn, WidenRoNode) for sn in g.nodes), 4 * L)
                    self.assertEqual(sum(isinstance(sn, RMSNormRoNode) for sn in g.nodes), 6 * L)
                else:
                    self.assertEqual(sum(isinstance(sn, LlmRMSNormNode) for sn in g.nodes), 6 * L)
                for name in ("prefill_16", "decode"):
                    cg = CodeGenerator(gs[name], model_path=f"gemma_{name}.onnx")
                    with tempfile.TemporaryDirectory() as td:
                        rc, out = host_emu.build_and_run(cg, td, threads=4, incoherent=True)
                        self.assertEqual(rc, 0, out[-3000:])
                        self.assertIn("test_inference PASSED", out)

    def test_gemma3_library_sequence(self):
        """The multi-entry project's C over prefill / decode calls past the window
        (decode steps whose keys start beyond the sink), with the row ops on the unit."""
        from src import _rowops_hw_config
        with mock.patch.object(_rowops_hw_config, "ROWOPS_UNIT", True):
            fe = G.frontend(self.GEMMA3, self.W, self.formats, ctx=48, name="gemma", decode_attn="fpga",
                            vsmx=True, rowops=True, uprep=False)
            gs = graphs(fe, {"decode": ("decode", 1, False), "prefill_16": ("prefill", 16, False),
                             "head": ("head", 1, False)})
            mg = MultiEntryGenerator(list(gs.items()), "gemma_tiny")
            rng = np.random.default_rng(31)
            calls = [("prefill_16", list(rng.integers(2, 256, 16)), 1, 16), ("head", [], 0, 0)]
            calls += [("decode", [int(rng.integers(2, 256))], 17 + i, 1) for i in range(4)]
            calls += [("prefill_16", list(rng.integers(2, 256, 9)) + [0] * 7, 21, 9), ("head", [], 0, 0),
                      ("decode", [5], 30, 1)]
            states = mg.initial_states()
            want = []
            for e, ids, p, n in calls:
                feeds = {} if e == "head" else {f"{e}.ids": ids, f"{e}.pos": [p]}
                if e.startswith("prefill"):
                    feeds[f"{e}.n"] = [n]
                out = mg.cgs[e]._forward_pass({k: np.asarray(v, np.float64) for k, v in feeds.items()},
                                              states=states)
                if e in ("head", "decode"):
                    want.append(np.asarray(out[f"{e}.logits"], np.float32).reshape(-1))
            with tempfile.TemporaryDirectory() as td:
                got = run_calls(mg, td, calls, incoherent=True)
        self.assertEqual(len(got), len(want))
        for i, (x, y) in enumerate(zip(got, want, strict=True)):
            np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32), err_msg=f"logits {i}")

    def test_gemma3_residual_bits(self):
        """A residual the int32 stream cannot hold at 2^-15 (Gemma 3's reaches 1e5): the
        calibration's coarser exponent ("res@L") for the stream, the deltas capped at it."""
        from src import _rowops_hw_config
        fm = {k: v for k, v in self.formats.items()}
        ex = dict(fm["exponents"])
        L = self.GEMMA3["num_hidden_layers"]
        ex[f"res@{L}"] = 13
        for li in range(L):
            for cls in ("on", "dn"):
                ex[f"{cls}@{li}"] = np.minimum(np.asarray(ex[f"{cls}@{li}"]), 13).tolist()
        fm["exponents"] = ex
        with mock.patch.object(_rowops_hw_config, "ROWOPS_UNIT", True):
            gs = self._run(self.GEMMA3, 8, W=self.W, policy="pow2+sink+p12+rowops+drope", formats=fm,
                           decode_attn="fpga", rowops=True, drope=True)
        res = [t for t in gs["decode"]._tensors.values() if t.dma == "i32" and t.onnx_name.endswith(".h1")]
        self.assertTrue(res and all(int(t.exp_channels(8)[0]) == 13 for t in res))

    def test_policy_names(self):
        """llm_study.policy_spec: a POLICIES name, or a base and modifiers — the composed
        names of the shipped policies are their explicit entries."""
        for name in ("pow2+sink+p12+vsmx", "pow2+sink+p12+vsmx+rowops", "pow2+sink+p12+rowops+drope",
                     "pow2+sink+p12+vsmx+rowops+drope", "pow2+sink+p12+vsmx+rowops+hprep"):
            parts = name.split("+")
            pol = dict(study.POLICIES["pow2+sink+p12"])
            for m in parts[3:]:
                pol.update(study._MODS[m])
                if pol.get("irope") is None:
                    pol.pop("irope", None)
            self.assertEqual(pol, study.policy_spec(name), name)
        p = study.policy_spec("pow2+sink+p12+xf5+vc6+m4+p13+vsmx+rowops+hprep")
        self.assertEqual((p["in_caps"], p["margin"], p["p_bits"], p["vsmx"], p["res_bits"], "irope" in p),
                         ({"xf": 5, "vc": 6}, 4.0, 13, "prefill", 15, False))
        for bad in ("pow2+sink+p12+wobble", "nothing+vsmx", "pow2+sink+p12+drope"):
            with self.assertRaises(KeyError):
                study.policy_spec(bad)

    def test_formats(self):
        """make_formats' new rules: the int32 residual's exponent where the stream outgrows
        2^-15 (the deltas capped at it), the per-class caps, the kernel outputs a norm reads
        within 16 bits of each other (one widening shift)."""
        sc = G.study_cfg(self.GEMMA3)
        fm = study.Model(self.W, sc, None)
        cm = study.Model(self.W, sc, None, base=fm, sink=True, sink_model=fm, record_ch=True)
        rng = np.random.default_rng(1)
        study.teacher_forced(cm, np.concatenate([[1], rng.integers(2, sc.V, 19)]))
        ch = dict(cm.stats.ch)
        f = study.make_formats(study.policy_spec("pow2+sink+p12+xf5+vc6"), ch, self.W, sc)
        L = sc.L
        self.assertNotIn(("res", L), f)
        self.assertLessEqual(int(np.max(f[("xf", L)])), 5)
        self.assertTrue(all(int(np.max(f[("vc", l)])) <= 6 for l in range(L)))
        for l in range(L):
            for cls in ("q0", "k0", "o", "d"):
                e = np.atleast_1d(f[(cls, l)])
                self.assertLessEqual(int(e.max() - e.min()), study.WIDEN_BITS, (cls, l))
        ch[("h", 0)] = ch[("h", 0)] * 0 + 1.0e5                         # Gemma 3's residual
        f = study.make_formats(study.policy_spec("pow2+sink+p12"), ch, self.W, sc)
        self.assertEqual(f[("res", L)], 13)
        self.assertTrue(all(int(np.max(f[(c, l)])) <= 13 for l in range(L) for c in ("on", "dn")))

    def test_qwen3(self):
        from src import _rowops_hw_config
        W = G.tiny_gemma_weights(self.QWEN3, 9)        # its q / k norms (stored as w: Qwen3 has no + 1)
        W = {k: v for k, v in W.items() if "feedforward" not in k}
        for pol, kw in (self.POLICIES[0], self.POLICIES[2]):
            with self.subTest(pol), mock.patch.object(_rowops_hw_config, "ROWOPS_UNIT", True):
                self._run(self.QWEN3, 9, W=W, policy=pol, decode_attn="fpga", **kw)


class TestHostEmulation(unittest.TestCase):
    """Generated C (-Werror) against the software kernels == simulation."""

    def test_entries(self):
        for fx in (tiny, tiny_host, tiny_fpga, tiny_grouped):
            _cfg, _W, _f, fe = fx()
            gs = graphs(fe, {"decode": ("decode", 1, False), "prefill8": ("prefill", 8, True),
                             "prefill16": ("prefill", 16, True), "head": ("head", 1, False)})
            for name, g in gs.items():
                cg = CodeGenerator(g, model_path=f"llama_tiny_{name}.onnx")
                for cached, threads, inc in ((True, 4, False), (False, 1, False),
                                             (True, 3, True)):
                    with self.subTest(fixture=fx.__name__, entry=name, cached=cached,
                                      threads=threads, incoherent=inc), \
                            tempfile.TemporaryDirectory() as td:
                        rc, out = host_emu.build_and_run(cg, td, cached=cached, threads=threads,
                                                         min_elems=1, incoherent=inc)
                        self.assertEqual(rc, 0, out[-3000:])
                        self.assertIn("test_inference PASSED", out)

    def test_prefill_merge_patterned(self):
        """RPU_PLAN §13.4 (A2.4): with ConvKernel's y channel pattern
        (kernels.conv.y_pattern) a prefill's P.V calls write the merged tensor
        through the pattern — y_cs = H*HD, y_cn = T, y_gs = HD — and the merge
        emits nothing; the generated C on the software kernels equals the
        simulation.  T = 8 is outside the contract (y_cn % 16) and keeps the
        merge; without the flag every prefill keeps it."""
        from src import _conv_hw_config
        for fx in (tiny, tiny_fpga):
            _cfg, _W, _f, fe = fx()
            with mock.patch.object(_conv_hw_config, "CONV_Y_PATTERN", True):
                gs = graphs(fe, {"prefill8": ("prefill", 8, True), "prefill16": ("prefill", 16, True)})
                cgs = {n: CodeGenerator(g, model_path=f"llama_tiny_{n}.onnx") for n, g in gs.items()}
            m8 = [sn for sn in gs["prefill8"].nodes if isinstance(sn, LlmAttnMergeNode)]
            self.assertTrue(m8 and not any(sn.in_place for sn in m8))
            g16 = gs["prefill16"]
            merges = [sn for sn in g16.nodes if isinstance(sn, LlmAttnMergeNode)]
            self.assertTrue(merges and all(sn.in_place and sn.patterned for sn in merges))
            views = cgs["prefill16"]._view_aliases
            for m in merges:
                G_, T = m.H // m.KV, m.T
                pvs = {sn.output.onnx_name: sn for sn in g16.nodes if isinstance(sn, LlmAttnConvNode)
                       and sn.kind == "pv"}
                for gi, t in enumerate(m.inputs):
                    self.assertEqual(pvs[t.onnx_name].y_pat, (m.H * m.HD, T, m.HD))
                    self.assertEqual(views[t.onnx_name][1:],
                                     (gi * G_ * m.HD, (T - 1) * m.H * m.HD + G_ * m.HD))
            src = cgs["prefill16"].generate_source()
            self.assertNotIn("llm_attn_merge(_o", src)
            self.assertIn("run_conv_at_y(", src)
            self.assertIn("llm_attn_merge(_o", cgs["prefill8"].generate_source())
            for inc in (False, True):
                with self.subTest(fixture=fx.__name__, incoherent=inc), tempfile.TemporaryDirectory() as td:
                    rc, out = host_emu.build_and_run(cgs["prefill16"], td, cached=True, threads=4,
                                                     min_elems=1, incoherent=inc)
                    self.assertEqual(rc, 0, out[-3000:])
                    self.assertIn("test_inference PASSED", out)
            # a later generation without the flag: the graph's nodes are reset
            with mock.patch.object(_conv_hw_config, "CONV_Y_PATTERN", False):
                CodeGenerator(g16, model_path="llama_tiny_prefill16.onnx")
            self.assertFalse(any(sn.in_place for sn in merges))
            self.assertTrue(all(sn.y_pat is None for sn in g16.nodes if isinstance(sn, LlmAttnConvNode)))

    def test_multi_entry_project(self):
        _cfg, _W, _f, fe = tiny()
        kinds = {"decode": ("decode", 1, False), "prefill_8": ("prefill", 8, False),
                 "prefill_16": ("prefill", 16, False), "head": ("head", 1, False)}
        models = {n: fe.entry(kind, T, with_head=wh) for n, (kind, T, wh) in kinds.items()}
        entries = entry_graphs(models, matmul_on_conv="always")
        gs = dict(entries)
        # entry_graphs consumes the models and shares the entries' weight
        # arrays: one copy per weight in memory
        self.assertEqual(models, {})
        w_dec = {t.onnx_name: t for t in gs["decode"].weight_tensors}
        w_pre = {t.onnx_name: t for t in gs["prefill_16"].weight_tensors}
        shared = [n for n in w_dec if n in w_pre and w_dec[n].data is not None
                  and w_dec[n].data.nbytes >= 4096]
        self.assertTrue(shared)
        self.assertTrue(all(w_dec[n].data is w_pre[n].data for n in shared))
        self.assertEqual([n for n, _ in entries], ["decode", "prefill_8", "prefill_16", "head"])
        mg = MultiEntryGenerator(entries, "llama_tiny")
        s = mg.summary()
        # Both prefill buckets read one conv image of each linear; decode reads
        # it too through MatmulKernel's GEMV path (src/llm_entries.py) — one
        # copy.  A decode linear GEMV cannot take keeps the packed image, and
        # the prefill copy is renamed <name>@1.  decode and head share the LM
        # head.
        n_lin = 7 * 2
        conv_w = {sn.inputs[1].onnx_name: sn.kw for sn in gs["prefill_16"].nodes
                  if isinstance(sn, MatmulConvNode)}
        dec = {sn.inputs[1].onnx_name: sn for sn in gs["decode"].nodes
               if isinstance(sn, MatmulNode)}
        self.assertEqual(len(conv_w), n_lin)
        self.assertTrue(all(kw in (1, 2, 4, 8) for kw in conv_w.values()))
        for w, sn in dec.items():
            if w in conv_w and sn.gemv_kw:
                self.assertEqual(sn.gemv_kw, conv_w[w], w)
        packed = sorted(w for w, sn in dec.items() if w in conv_w and not sn.gemv_kw)
        self.assertLess(len(packed), n_lin // 2)
        self.assertEqual(sorted(s["renamed_weights"]), packed)
        self.assertTrue(all(v == [k + "@1"] for k, v in s["renamed_weights"].items()))
        self.assertEqual(s["weights"], n_lin + 1 + len(packed))
        self.assertEqual(sorted(t.onnx_name for t in mg.combined.state_tensors),
                         sorted([f"kv.{w}.l{l}" for w in "kv" for l in range(2)] + ["h_last"]))
        src = mg.generate_source()
        for e in ("decode", "prefill_8", "prefill_16", "head"):
            self.assertIn(f"\nvoid inference_run_{e}(", src)
        self.assertIn("XMatmulkernel_Release(&s_matmulkernel)", src)
        # the KV caches: DMA states in the pool, between the weights and the
        # intermediates region
        self.assertEqual(s["dma_state_bytes"], 2 * 2 * 32 * 2 * 16 * 2)
        for cached, inc in ((True, False), (False, False), (True, True)):
            with self.subTest(cached=cached, incoherent=inc), tempfile.TemporaryDirectory() as td:
                rc, out = host_emu.build_and_run(mg, td, cached=cached, threads=4, min_elems=1,
                                                 incoherent=inc)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertIn("re-open: ok", out)
                self.assertIn("test_inference PASSED", out)

    def test_multi_entry_project_rtl_matmul(self):
        """With the RTL MatmulKernel's cost model (``kernels.matmul.impl ==
        "rtl"``) a MatMul kept on MatmulKernel reads its weight in the layout
        the first prefill bucket pinned — the ConvKernel image whatever its row
        count — so the project still holds ONE copy of every weight, and the
        generated C (software kernels: the image read with several rows)
        equals the simulation."""
        from unittest import mock

        from src import cost_model
        from src.matmul_lowering import shared_weight_layouts
        _cfg, _W, _f, fe = tiny()
        with mock.patch.object(cost_model, "MATMUL_IMPL", "rtl"):
            # the first bucket on ConvKernel (forced: the tiny dims are below
            # its tile), the others pinned to its layouts as entry_graphs does
            big = OnnxGraph(fe.entry("prefill", 16), fuse_act=True, matmul_on_conv="always")
            pins = shared_weight_layouts(big.nodes)
            gs = {"decode": OnnxGraph(fe.entry("decode", 1), fuse_act=True, matmul_gemv_kw=pins),
                  "prefill_8": OnnxGraph(fe.entry("prefill", 8), fuse_act=True,
                                         matmul_conv_kw=pins),
                  "prefill_16": big,
                  "head": OnnxGraph(fe.entry("head", 1), fuse_act=True, matmul_gemv_kw=pins)}
            mg = MultiEntryGenerator(list(gs.items()), "llama_tiny")
            s = mg.summary()
        self.assertEqual(s["renamed_weights"], {})
        conv_w = {sn.inputs[1].onnx_name: sn.kw for sn in gs["prefill_16"].nodes
                  if isinstance(sn, MatmulConvNode)}
        self.assertTrue(conv_w)
        rows_on_image = 0
        for name, g in gs.items():
            for sn in g.nodes:
                if type(sn) is MatmulNode and sn.inputs[1].onnx_name in conv_w:
                    self.assertEqual(sn.gemv_kw, conv_w[sn.inputs[1].onnx_name], (name, sn.inputs[1].onnx_name))
                    rows_on_image += sn.n > 1
        self.assertGreater(rows_on_image, 0)          # prefill_8 on MatmulKernel, the conv image
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(mg, td, cached=True, threads=4, min_elems=1,
                                             incoherent=True)
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("test_inference PASSED", out)

    def test_library_sequence(self):
        """The multi-entry project driven like llm_api.c — prefill split over
        the buckets, head, decode steps, a second turn on top of the decoded
        rows, a truncate — compiled against the software kernels with
        separate CPU / DDR copies (every cache flush matters): every logits
        vector equals the simulation of the same calls."""
        for fx in (tiny, tiny_host, tiny_fpga):
            _cfg, _W, _f, fe = fx()
            gs = graphs(fe, {"decode": ("decode", 1, False), "prefill_8": ("prefill", 8, False),
                             "prefill_16": ("prefill", 16, False), "head": ("head", 1, False)})
            mg = MultiEntryGenerator(list(gs.items()), "llama_tiny")
            rng = np.random.default_rng(21)
            calls = []                    # (entry, ids, pos, n)
            pos = 1

            def prefill(toks, calls=calls):
                nonlocal pos
                i = 0
                for k, B in ((min(8, len(toks) - j), 8 if len(toks) - j <= 8 else 16)
                             for j in range(0, len(toks), 16)):
                    k = min(len(toks) - i, B)
                    calls.append((f"prefill_{B}", list(toks[i:i + k]) + [0] * (B - k), pos, k))
                    pos += k
                    i += k
                calls.append(("head", [], 0, 0))
            prefill(rng.integers(2, 256, 11))
            for _ in range(3):
                calls.append(("decode", [int(rng.integers(2, 256))], pos, 1))
                pos += 1
            prefill(rng.integers(2, 256, 20))          # second turn: 16 + 4 rows
            calls.append(("decode", [7], pos, 1))
            pos = 6                                     # truncate
            prefill(rng.integers(2, 256, 5))
            calls.append(("decode", [9], pos, 1))
            states = mg.initial_states()
            want = []
            for e, ids, p, n in calls:
                cg = mg.cgs[e]
                feeds = {} if e == "head" else {f"{e}.ids": ids, f"{e}.pos": [p]}
                if e.startswith("prefill"):
                    feeds[f"{e}.n"] = [n]
                out = cg._forward_pass({k: np.asarray(v, np.float64) for k, v in feeds.items()},
                                       states=states)
                if e in ("head", "decode"):
                    want.append(np.asarray(out[f"{e}.logits"], np.float32).reshape(-1))
            with self.subTest(fixture=fx.__name__), tempfile.TemporaryDirectory() as td:
                got = run_calls(mg, td, calls, incoherent=True)
                self.assertEqual(len(got), len(want))
                for i, (x, y) in enumerate(zip(got, want, strict=True)):
                    np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32),
                                                  err_msg=f"logits {i}")

    def test_kw_unification(self):
        """Pinned kernel widths make the prefill buckets' conv images equal."""
        _cfg, _W, _f, fe = tiny()
        big = OnnxGraph(fe.entry("prefill", 16), matmul_on_conv="always")
        kw = {sn.inputs[1].onnx_name: sn.kw for sn in big.nodes if isinstance(sn, MatmulConvNode)}
        forced = {k: 2 for k in kw}
        small = OnnxGraph(fe.entry("prefill", 8), matmul_on_conv="always", matmul_conv_kw=forced)
        self.assertTrue(all(sn.kw == 2 for sn in small.nodes if isinstance(sn, MatmulConvNode)))


def run_calls(mg, workdir, calls, incoherent=False):
    """Build mg's project against the software kernels with a driver that
    runs ``calls`` [(entry, ids, pos, n)] in order; returns the logits of
    every head / decode call (float32)."""
    from src._conv_hw_config import CONV_TILE_IC
    from src._matmul_hw_config import MATMUL_TILE_M
    inc, src, emu = (os.path.join(workdir, d) for d in ("include", "src", "emu"))
    for d in (inc, src, emu):
        os.makedirs(d, exist_ok=True)
    files = {os.path.join(inc, "inference.h"): mg.generate_header(),
             os.path.join(src, "inference.c"): mg.generate_source(),
             os.path.join(emu, "inference_buf_emu.c"): host_emu.buf_emu_source(),
             os.path.join(emu, "emu_common.h"): host_emu._COMMON,
             os.path.join(emu, "xvectoropkernel.h"): host_emu.vop_source(),
             os.path.join(emu, "xmatmulkernel.h"): host_emu._MM,
             os.path.join(emu, "xconvkernel.h"): host_emu._CONV,
             os.path.join(emu, "xrowopskernel.h"): host_emu._ROWOPS}
    V = mg.entries[0][1].output_tensors[0].numel
    body = []
    for k, (e, ids, p, n) in enumerate(calls):
        if e == "head":
            body.append("    inference_run_head(lg); dump(lg);")
            continue
        body.append(f"    {{ static const int32_t ids{k}[] = {{ {', '.join(str(int(x)) for x in ids)} }};"
                    f" const int32_t p = {p}, n = {n};")
        if e == "decode":
            body.append(f"      inference_run_decode(ids{k}, &p, lg); dump(lg); (void)n; }}")
        else:
            body.append(f"      inference_run_{e}(ids{k}, &p, &n); }}")
    files[os.path.join(src, "drive.c")] = (
        "#include <stdio.h>\n#include <stdint.h>\n#include \"inference.h\"\n"
        f"static float lg[{V}];\n"
        f"static void dump(const float *x) {{ fwrite(x, sizeof(float), {V}u, stdout); }}\n"
        "int main(void)\n{\n    if (inference_init(" + ", ".join(
            f'"{kd.uio_default}"' for kd in mg._active_kernels) + ") != 0) return 1;\n"
        + "\n".join(body) + "\n    inference_deinit();\n    return 0;\n}\n")
    for path, text in files.items():
        with open(path, "w") as f:
            f.write(text)
    shutil.copy(os.path.join(host_emu._ROOT, "runtime", "inference_prof.h"), inc)
    shutil.copy(os.path.join(host_emu._ROOT, "runtime", "inference_rpu.h"), inc)      # the R5 recorder: linked, never attached
    shutil.copy(os.path.join(host_emu._ROOT, "runtime", "rpu", "rpu_ctrl.h"), inc)
    shutil.copy(os.path.join(host_emu._ROOT, "runtime", "inference_irq.h"), inc)      # the A53's interrupt waits
    for name, tb in mg.host_table_files():
        os.makedirs(os.path.join(workdir, "weights"), exist_ok=True)
        with open(os.path.join(workdir, "weights", f"{name}.dat"), "wb") as f:
            f.write(tb.dat_bytes())
    for t in mg.large_weight_tensors:
        os.makedirs(os.path.join(workdir, "weights"), exist_ok=True)
        with open(os.path.join(workdir, "weights", f"{t.c_name}.dat"), "wb") as f:
            f.write(mg.generate_weight_dat(t))
    exe = os.path.join(workdir, "drive")
    r = subprocess.run([host_emu.which_cc(), "-std=gnu99", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-Wno-unused-function", "-pthread", f"-DEMU_TILE_M={MATMUL_TILE_M}",
                        f"-DEMU_CONV_TILE_IC={CONV_TILE_IC}",
                        *(["-DEMU_INCOHERENT"] if incoherent else []),
                        f'-DINFERENCE_WEIGHTS_DIR="{workdir}"', "-I", inc, "-I", emu,
                        os.path.join(src, "inference.c"), os.path.join(emu, "inference_buf_emu.c"),
                        os.path.join(host_emu._ROOT, "runtime", "inference_rpu.c"),
                        os.path.join(host_emu._ROOT, "runtime", "inference_irq.c"),
                        os.path.join(src, "drive.c"), "-lm", "-o", exe],
                       capture_output=True, text=True)
    if r.returncode:
        raise AssertionError("compile failed:\n" + r.stderr[-4000:])
    r = subprocess.run([exe], capture_output=True, timeout=600, cwd=workdir)
    if r.returncode:
        raise AssertionError(f"drive failed: {r.stderr[-2000:]}")
    return list(np.frombuffer(r.stdout, np.float32).reshape(-1, V))


class TestCli(unittest.TestCase):

    def test_multi_entry_cli(self):
        """inference_scheduler.py --entry NAME=MODEL.onnx ... writes one project
        with one run function per entry; a model plus --entry is an error."""
        from inference_scheduler import main
        _cfg, _W, _f, fe = tiny()
        import onnx
        with tempfile.TemporaryDirectory() as td:
            paths = {}
            for name, (kind, T) in {"decode": ("decode", 1), "head": ("head", 1)}.items():
                paths[name] = os.path.join(td, f"{name}.onnx")
                onnx.save(fe.entry(kind, T), paths[name])
            out = os.path.join(td, "proj")
            rc = main(["--entry", f"decode={paths['decode']}", "--entry", f"head={paths['head']}",
                       "--out-dir", out])
            self.assertEqual(rc, 0)
            with open(os.path.join(out, "include", "inference.h")) as f:
                h = f.read()
            self.assertIn("void inference_run_decode(", h)
            self.assertIn("void inference_run_head(", h)
            self.assertIn("#define INFERENCE_NUM_ENTRIES  2u", h)
            for rel in ("CMakeLists.txt", "src/inference.c", "src/inference_buf.c",
                        "test/test_inference.c", "driver/README.md"):
                self.assertTrue(os.path.exists(os.path.join(out, rel)), rel)
            self.assertEqual(main([paths["decode"], "--entry", f"head={paths['head']}"]), 1)
            self.assertEqual(main(["--entry", "nonsense"]), 1)


class TestCoherency(unittest.TestCase):

    def test_multi_entry_project(self):
        """Every entry of the multi-entry project (compact codegen: the run
        functions' noinline parts inlined) is clean; the KV caches (DMA
        states) start dirty, so a prefill without its prep op's
        llm_cache_flush is caught."""
        _cfg, _W, _f, fe = tiny()
        gs = graphs(fe, {"decode": ("decode", 1, False), "prefill_8": ("prefill", 8, False),
                         "prefill_16": ("prefill", 16, False), "head": ("head", 1, False)})
        mg = MultiEntryGenerator(list(gs.items()), "llama_tiny")
        src = mg.generate_source()
        for name in mg.cgs:
            with self.subTest(entry=name):
                chk = CoherencyChecker(mg.cgs[name], src, run_name=f"inference_run_{name}")
                self.assertEqual(chk.check(), [])
        self.assertIn("inference_run_prefill_16_part1(", src)
        start = src.index("static void __attribute__((noinline)) inference_run_prefill_16_part0(")
        for cache in ("kv_k_l1", "kv_v_l0"):
            m = re.compile(rf"\n *llm_cache_flush\({cache},[^\n]*").search(src, start)
            bad = src[:m.start()] + src[m.end():]
            errs = CoherencyChecker(mg.cgs["prefill_16"], bad,
                                    run_name="inference_run_prefill_16").check()
            self.assertTrue(any(f"reads '{cache}' with CPU-dirty lines" in e for e in errs), errs)

    def test_entries_clean_and_mutations_caught(self):
        _cfg, _W, _f, fe = tiny()
        for name, (kind, T, wh) in {"decode": ("decode", 1, False),
                                    "prefill": ("prefill", 16, True),
                                    "head": ("head", 1, False)}.items():
            cg = CodeGenerator(OnnxGraph(fe.entry(kind, T, with_head=wh), fuse_act=True),
                               model_path=name)
            src = cg.generate_source()
            with self.subTest(entry=name):
                self.assertEqual(CoherencyChecker(cg, src).check(), [])
                m = re.search(r"\n *inference_buf_sync_from_device\((\w+)\);  /\* written by a "
                              r"kernel \*/", src)
                errs = CoherencyChecker(cg, src.replace(m.group(0), "", 1)).check()
                self.assertTrue(any(f"CPU reads '{m.group(1)}'" in e for e in errs), errs)
                m = re.search(r"\n *host_out_done\((\w+),[^\n]*", src)
                errs = CoherencyChecker(cg, src.replace(m.group(0), "", 1)).check()
                self.assertTrue(any("CPU-dirty" in e for e in errs), errs)
                # host-memory tensors never reach a sync or a kernel call
                host = {t.c_name for t in cg._graph.host_tensors + cg._graph.state_tensors
                        + cg._graph.input_tensors + cg._graph.output_tensors if t.is_host}
                for m in re.finditer(r"\b(inference_buf_sync_\w+|run_\w+|host_in|host_out)\(\s*(\w+)",
                                     src):
                    self.assertNotIn(m.group(2), host, m.group(0))


if __name__ == "__main__":
    unittest.main()
