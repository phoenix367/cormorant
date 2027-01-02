# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""A Llama on the 8-bit platform (doc/plans/INT8_PLAN.md §11.4 step 3, §11.9, src/attn8.py;
src/llama.py ``i8``): every linear W8A16 on ConvKernel8 in P4's roles (no MatmulKernel8),
the attention prep on RowOpsKernel8 (K_I8: ROPE of q / k and the COPY of v into int8,
rounded once), q.K^T on ConvKernel8 (the K cache rows as runtime weights, the q image
blocked with a constant δ plane: one shift per head), the softmax on VectorOPKernel8's unit
(a prefill) or the host (a decode step), P.V on ConvKernel8 (W8A16: the softmax's int16 P as
the conv weights, the int8 V cache rows as x) into o_proj's int16 input — merged in place
in a decode step, through ConvKernel8's y channel pattern in a prefill.

Gates on the tiny Llama of gen_llama_models.py: a session of the entries (prefills of one
and two chunks, the head, decode steps; test_llama.Session) equals the study's
...+i8a16+i8r1+i8p16+i8o16 bit for bit; the generated C of the decode and prefill entries on
the software kernels (test/host_emu.py) equals the simulation.  The same with the prep on the host (heads beyond RowOpsKernel8's ROPE, Gemma
3's 256: the study's ...+hprep+i8a16+i8r1+i8p16+i8o16, LlmAttnPrep's int8 mode).  And with an
int16 K cache on a tiny Qwen3 (its q / k head norms; the study's ...+i8o16+i8k16: k's ROPE writes
int16, q.K^T with the cache as ConvKernel8's int16 conv weights, fmt b5).  And with the decode
softmax on the unit's narrow column mode (the BCU-1525's VectorOPKernel8, platform
kernels.vectorop.smx_narrow; the study's ...+dsmx, doc/plans/CONV8_WIDE_PLAN.md §9): q.K^T
writes a key's scores as one word, one narrow call per KV group.

As test_conv8.py: the 8-bit tests run in a process started with
``AXI_PLATFORM=kv260_i8`` (``TestUnderThe8BitPlatform`` starts it)."""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import host_emu  # noqa: E402
from src import platform_config  # noqa: E402

ON_I8 = platform_config.is_i8()
BUCKETS = (16, 32)                      # the softmax unit's column blocks: multiples of 16


class _Tiny:
    @classmethod
    def setUpClass(cls):
        import gen_llama_models as G
        cls.G = G
        cls.W = G.tiny_weights(G.TINY, 0)
        cls.formats = G.calibrate(G.TINY, cls.W, policy=G.I8_POLICY)

    def _fe(self, **kw):
        return self.G.frontend(self.G.TINY, self.W, self.formats, decode_attn="fpga", vsmx=True, rowops=True,
                               drope=True, i8=True, **kw)


class TestLlama8(_Tiny, unittest.TestCase):
    def test_graphs(self):
        from src.attn8 import LlmAttnPV8Node, LlmAttnScores8Node
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        from src.llm_nodes import LlmAttnMergeNode
        from src.nodes import MatmulConvNode, MatmulNode
        from src.rowops_nodes import AttnPrepRoNode
        c = self.G.TINY
        L, KV = c["num_hidden_layers"], c["num_key_value_heads"]
        for kind, T in (("decode", 1), ("prefill", 16)):
            with self.subTest(kind=kind):
                g = OnnxGraph(self._fe().entry(kind, T), fuse_act=True, s2d_stem=True)
                cg = CodeGenerator(g, model_path=kind)
                kinds = [type(sn) for sn in g.nodes]
                self.assertEqual(kinds.count(LlmAttnScores8Node), L * KV)
                self.assertEqual(kinds.count(LlmAttnPV8Node), L * KV)
                self.assertTrue(all(sn.i8 for sn in g.nodes if isinstance(sn, AttnPrepRoNode)))
                self.assertEqual(kinds.count(MatmulNode), 0)                 # no MatmulKernel8
                self.assertGreaterEqual(kinds.count(MatmulConvNode), 7 * L)  # q k v o gate up down (+ head)
                self.assertTrue(all(sn.k8 for sn in g.nodes if isinstance(sn, MatmulConvNode)))
                for sn in g.nodes:
                    if isinstance(sn, LlmAttnScores8Node):
                        self.assertTrue(0 <= sn.S and sn.delta.min() == 0 and sn.delta.max() <= 7)
                    if isinstance(sn, LlmAttnPV8Node):
                        self.assertEqual((sn.k8, sn.output.dma, sn.fmt8), (True, None, 36))
                merges = [sn for sn in g.nodes if isinstance(sn, LlmAttnMergeNode)]
                self.assertEqual(len(merges), L)
                # merged in place: views in a decode step, the y channel pattern in a prefill
                self.assertTrue(all(isinstance(sn, LlmAttnMergeNode) and sn.in_place for sn in merges))
                self.assertEqual(all(sn.patterned for sn in merges), T > 1)
                src = cg.generate_source()
                for k in ("run_conv8_at(", "XRowopskernel8_"):
                    self.assertIn(k, src)
                for k in ("XConvkernel_", "XMatmulkernel", "run_matmul8", "XRowopskernel_", "XVectoropkernel_"):
                    self.assertNotIn(k, src)
                self.assertEqual(src.count("llm_attn_merge("), src.count("static void llm_attn_merge("))

    def test_entries_share_the_weights(self):
        """The entries hold one copy of each weight: ConvKernel8's finalize writes the
        weights anew after the first sharing pass, and the replacements are shared at the
        second (graph.share_constant_arrays) — the simulation gates hold one copy, not one per
        entry."""
        from src.llm_entries import EntryModels, entry_graphs
        em = EntryModels()
        em.add("decode", lambda: self._fe().entry("decode"))
        for T in BUCKETS:
            em.add(f"prefill_{T}", lambda T=T: self._fe().entry("prefill", T))
        em.add("head", lambda: self._fe().entry("head"))
        gs = dict(entry_graphs(em))
        n = 0
        for name, t in gs["decode"]._tensors.items():
            for e in [f"prefill_{T}" for T in BUCKETS] + ["head"]:
                u = gs[e]._tensors.get(name)
                for attr in ("data", "packed_data", "wexp", "init_data"):
                    a, b = getattr(t, attr, None), getattr(u, attr, None)
                    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.nbytes >= 4096:
                        if a.shape == b.shape and np.array_equal(a, b):
                            self.assertIs(a, b, f"{e}: {name}.{attr}")
                            n += 1
        self.assertGreater(n, 0)

    def test_session_matches_study(self):
        """Prefills of one and two chunks, then decode steps: the logits after every call
        bit for bit."""
        import test_llama as TL
        from src.codegen import CodeGenerator
        G = self.G
        fe = self._fe()
        kinds = {"decode": ("decode", 1, False), "head": ("head", 1, False)}
        kinds.update({f"prefill_{b}": ("prefill", b, False) for b in BUCKETS})
        cgs = {n: CodeGenerator(g, model_path=n) for n, g in TL.graphs(fe, kinds).items()}
        sm, sc = G.study_model(G.TINY, self.W, self.formats, policy=G.I8_POLICY)
        rng = np.random.default_rng(100)
        for plen in (13, 20):                        # one chunk of 16; 16 + 4 rows
            prompt = np.random.default_rng(plen).integers(2, 256, plen)
            toks = [int(t) for t in rng.integers(2, 256, 6)]
            ses = TL.Session(cgs, list(BUCKETS))
            a = [ses.prefill(list(prompt))] + [ses.decode(t) for t in toks]
            seq = TL.study.Seq(sc, G.TINY_CTX)
            b = [sm.forward([seq], [np.concatenate([[1], prompt])])[0][-1]]
            b += [sm.forward([seq], [np.array([t])], phase="decode")[0][-1] for t in toks]
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                np.testing.assert_array_equal(x, y, err_msg=f"prompt {plen}, call {i}")

    def test_library_keeps_one_copy_per_weight(self):
        """llm_entries.entry_graphs: every reader of a weight — the decode and prefill
        linears and the LM head, all P4 convs — reads it as the image of kernel width
        matmul_conv8.kw_for(K), so no weight has a second copy (multi.py would rename it
        '<name>@1')."""
        from src.codegen.multi import MultiEntryGenerator
        from src.llm_entries import entry_graphs
        from src.matmul_conv8 import kw_for
        from src.nodes import MatmulConvNode, MatmulNode
        fe = self._fe()
        models = {"decode": fe.entry("decode", 1), "head": fe.entry("head", 1)}
        models.update({f"prefill_{b}": fe.entry("prefill", b) for b in BUCKETS})
        gs = entry_graphs(models)
        layouts = {}
        for _name, g in gs:
            self.assertFalse(any(isinstance(sn, MatmulNode) and not isinstance(sn, MatmulConvNode)
                                 for sn in g.nodes))
            for sn in g.nodes:
                if isinstance(sn, MatmulConvNode):
                    layouts.setdefault(sn.inputs[1].onnx_name, set()).add((sn.kw, kw_for(sn.k)))
        self.assertTrue(layouts)
        for w, lay in layouts.items():
            self.assertEqual(len(lay), 1, f"{w}: {lay}")
            self.assertEqual(len(set(next(iter(lay)))), 1, f"{w}: {lay}")      # the pinned kw_for(K)
        mg = MultiEntryGenerator(gs, "llama_tiny_i8")
        names = [n for n, t in mg.cg._graph._tensors.items() if getattr(t, "is_weight", False)]
        self.assertTrue(names)
        self.assertEqual([n for n in names if "@" in n], [])

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulated_runs_match_simulation(self):
        import onnx

        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        for kind, T in (("decode", 1), ("prefill", 16)):
            with tempfile.TemporaryDirectory() as td, self.subTest(kind=kind):
                path = os.path.join(td, f"{kind}.onnx")
                onnx.save(self._fe().entry(kind, T), path)
                cg = CodeGenerator(OnnxGraph(path), model_path=path)
                rc, out = host_emu.build_and_run(cg, td, incoherent=True)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertEqual(host_emu.failures(out), [])
                self.assertIn("test_inference PASSED", out)


class TestLlama8HostPrep(_Tiny, unittest.TestCase):
    """The attention prep on the host (uprep False, no drope): LlmAttnPrepNode writes the int8
    caches and q image itself; the rest as TestLlama8."""
    POLICY = "pow2+sink+p12+vsmx+rowops+hprep+i8a16+i8r1+i8p16+i8o16"

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.formats = cls.G.calibrate(cls.G.TINY, cls.W, policy=cls.POLICY)

    def _fe(self, **kw):
        return self.G.frontend(self.G.TINY, self.W, self.formats, decode_attn="fpga", vsmx=True, rowops=True,
                               drope=False, uprep=False, i8=True, **kw)

    def test_graphs(self):
        from src.attn8 import LlmAttnScores8Node
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        from src.llm_nodes import LlmAttnPrepNode
        from src.rowops_nodes import AttnPrepRoNode
        c = self.G.TINY
        L, KV = c["num_hidden_layers"], c["num_key_value_heads"]
        for kind, T in (("decode", 1), ("prefill", 16)):
            with self.subTest(kind=kind):
                g = OnnxGraph(self._fe().entry(kind, T), fuse_act=True, s2d_stem=True)
                preps = [sn for sn in g.nodes if isinstance(sn, LlmAttnPrepNode)]
                self.assertEqual(len(preps), L)
                self.assertTrue(all(sn.i8 and sn.kw == 1 for sn in preps))
                self.assertFalse(any(isinstance(sn, AttnPrepRoNode) for sn in g.nodes))
                self.assertEqual(sum(isinstance(sn, LlmAttnScores8Node) for sn in g.nodes), L * KV)
                src = CodeGenerator(g, model_path=kind).generate_source()
                self.assertEqual(src.count("llm_attn_prep8(&_a);"), L)
                self.assertNotIn("    llm_attn_prep(&_a);", src)

    def test_session_matches_study(self):
        import test_llama as TL
        from src.codegen import CodeGenerator
        G = self.G
        kinds = {"decode": ("decode", 1, False), "head": ("head", 1, False)}
        kinds.update({f"prefill_{b}": ("prefill", b, False) for b in BUCKETS})
        cgs = {n: CodeGenerator(g, model_path=n) for n, g in TL.graphs(self._fe(), kinds).items()}
        sm, sc = G.study_model(G.TINY, self.W, self.formats, policy=self.POLICY)
        rng = np.random.default_rng(101)
        for plen in (13, 20):
            prompt = np.random.default_rng(plen).integers(2, 256, plen)
            toks = [int(t) for t in rng.integers(2, 256, 6)]
            ses = TL.Session(cgs, list(BUCKETS))
            a = [ses.prefill(list(prompt))] + [ses.decode(t) for t in toks]
            seq = TL.study.Seq(sc, G.TINY_CTX)
            b = [sm.forward([seq], [np.concatenate([[1], prompt])])[0][-1]]
            b += [sm.forward([seq], [np.array([t])], phase="decode")[0][-1] for t in toks]
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                np.testing.assert_array_equal(x, y, err_msg=f"prompt {plen}, call {i}")

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulated_runs_match_simulation(self):
        import onnx

        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        for kind, T in (("decode", 1), ("prefill", 16)):
            with tempfile.TemporaryDirectory() as td, self.subTest(kind=kind):
                path = os.path.join(td, f"{kind}.onnx")
                onnx.save(self._fe().entry(kind, T), path)
                cg = CodeGenerator(OnnxGraph(path), model_path=path)
                rc, out = host_emu.build_and_run(cg, td, incoherent=True)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertEqual(host_emu.failures(out), [])
                self.assertIn("test_inference PASSED", out)


class TestQwen3K16(unittest.TestCase):
    """The int16 K cache (Qwen3-0.6B's 8-bit policy, CHAT_PLAN §33): the K cache an int16 DMA
    state at the k class's exponents, its staging row int16, the score calls with fmt b5; q,
    the V cache and the rest as TestLlama8."""
    POLICY = "pow2+sink+p12+vsmx+rowops+drope+i8a16+i8r1+i8p16+i8o16+i8k16"

    @classmethod
    def setUpClass(cls):
        import gen_llama_models as G
        cls.G = G
        cls.CFG = dict(G.TINY, model_type="qwen3")
        W = G.tiny_gemma_weights(cls.CFG, 9)          # the q / k norms (Qwen3 stores w, no + 1)
        cls.W = {k: v for k, v in W.items() if "feedforward" not in k}
        cls.formats = G.calibrate(cls.CFG, cls.W, policy=cls.POLICY)

    def _fe(self, **kw):
        return self.G.frontend(self.CFG, self.W, self.formats, decode_attn="fpga", vsmx=True, rowops=True,
                               drope=True, i8=True, **kw)

    def test_graphs(self):
        from src.attn8 import FMT_W16, LlmAttnScores8Node
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        from src.rowops_nodes import AttnPrepRoNode
        c = self.CFG
        L, KV = c["num_hidden_layers"], c["num_key_value_heads"]
        self.assertTrue(self._fe().k16)
        for kind, T in (("decode", 1), ("prefill", 16)):
            with self.subTest(kind=kind):
                g = OnnxGraph(self._fe().entry(kind, T), fuse_act=True, s2d_stem=True)
                preps = [sn for sn in g.nodes if isinstance(sn, AttnPrepRoNode)]
                self.assertEqual(len(preps), L)
                self.assertTrue(all(sn.i8 and sn.k16 for sn in preps))
                self.assertTrue(all(sn.ck.dma is None and sn.cv.dma == "i8" and sn.ks.dma is None
                                    and sn.qs.dma == "i8" for sn in preps))
                sc = [sn for sn in g.nodes if isinstance(sn, LlmAttnScores8Node)]
                self.assertEqual(len(sc), L * KV)
                self.assertTrue(all(not sn.k8 and sn.fmt8 & FMT_W16 and not sn.x16 for sn in sc))
                src = CodeGenerator(g, model_path=kind).generate_source()
                self.assertIn("(int16: the int16 K cache)", src)
                self.assertIn("weight = the K cache rows (int16, fmt b5)", src)
        # the host prep has int8 caches only
        with self.assertRaisesRegex(ValueError, "i8k16"):
            self.G.frontend(self.CFG, self.W, self.formats, decode_attn="fpga", vsmx=True, rowops=True,
                            drope=False, uprep=False, i8=True)

    def test_session_matches_study(self):
        import test_llama as TL
        from src.codegen import CodeGenerator
        G = self.G
        kinds = {"decode": ("decode", 1, False), "head": ("head", 1, False)}
        kinds.update({f"prefill_{b}": ("prefill", b, False) for b in BUCKETS})
        cgs = {n: CodeGenerator(g, model_path=n) for n, g in TL.graphs(self._fe(), kinds).items()}
        sm, sc = G.study_model(self.CFG, self.W, self.formats, policy=self.POLICY)
        self.assertTrue(sm.i8_k16)
        rng = np.random.default_rng(103)
        for plen in (13, 20):
            prompt = np.random.default_rng(plen).integers(2, 256, plen)
            toks = [int(t) for t in rng.integers(2, 256, 6)]
            ses = TL.Session(cgs, list(BUCKETS))
            a = [ses.prefill(list(prompt))] + [ses.decode(t) for t in toks]
            seq = TL.study.Seq(sc, G.TINY_CTX)
            b = [sm.forward([seq], [np.concatenate([[1], prompt])])[0][-1]]
            b += [sm.forward([seq], [np.array([t])], phase="decode")[0][-1] for t in toks]
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                np.testing.assert_array_equal(x, y, err_msg=f"prompt {plen}, call {i}")

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulated_runs_match_simulation(self):
        import onnx

        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        for kind, T in (("decode", 1), ("prefill", 16)):
            with tempfile.TemporaryDirectory() as td, self.subTest(kind=kind):
                path = os.path.join(td, f"{kind}.onnx")
                onnx.save(self._fe().entry(kind, T), path)
                cg = CodeGenerator(OnnxGraph(path), model_path=path)
                rc, out = host_emu.build_and_run(cg, td, incoherent=True)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertEqual(host_emu.failures(out), [])
                self.assertIn("test_inference PASSED", out)


class TestQwen3LongContext(TestQwen3K16):
    """A context beyond ConvKernel8's in_ch (1024) and out_ch (1280) and the softmax unit's
    1024 keys (Qwen3-0.6B's 2048, CHAT_PLAN §33): the V cache interleaved by 2 (P.V a 1 x 2
    kernel, the row-ops unit's byte TRANSPOSEs), q.K^T in key ranges of 1280, a prefill's
    softmax beyond 1024 keys on the A53 (the unit's specification, kernel_skip) — a session
    crossing every bound equals the study, and the C of the entries the simulation."""
    CTX = 1536
    KW = 2                  # the V cache's interleave (src/llama.py pv_kw)
    RANGES = 2              # q.K^T calls at CTX keys (ranges of 1280)
    PROMPT = (1000, 330)    # the session's two prefills
    POS = 1300              # the C harness's position (test_fill)

    def _fe(self, **kw):
        return self.G.frontend(self.CFG, self.W, self.formats, ctx=self.CTX, decode_attn="fpga", vsmx=True,
                               rowops=True, drope=True, i8=True, **kw)

    def test_graphs(self):
        from src.attn8 import LlmAttnPV8Node, LlmAttnScores8Node
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        from src.rowops_nodes import AttnPrepRoNode
        from src.smx_nodes import LlmAttnSoftmaxVopNode
        fe = self._fe()
        K = self.KW
        self.assertEqual(fe.pv_kw, K)
        g = OnnxGraph(fe.entry("prefill", 16), fuse_act=True, s2d_stem=True)
        sc = [sn for sn in g.nodes if isinstance(sn, LlmAttnScores8Node)]
        pv = [sn for sn in g.nodes if isinstance(sn, LlmAttnPV8Node)]
        self.assertTrue(sc and all(sn.R == 1280 and sn.C == self.CTX for sn in sc))
        self.assertTrue(pv and all(sn.kw == K and sn.Q == 16 * K for sn in pv))
        self.assertTrue(all(sn.K == K for sn in g.nodes if isinstance(sn, AttnPrepRoNode)))
        self.assertTrue(all(sn.skips_start for sn in g.nodes if isinstance(sn, LlmAttnSoftmaxVopNode)))
        # the calls: a key range every 1280 keys, none on the unit beyond 1024
        self.assertEqual(len(sc[0].kernel_calls({}, keys=self.CTX)), self.RANGES)
        self.assertEqual(len(sc[0].kernel_calls({}, keys=1280)), 1)
        sm = next(sn for sn in g.nodes if isinstance(sn, LlmAttnSoftmaxVopNode))
        self.assertEqual(sm.kernel_calls({}, keys=1056), [])
        self.assertEqual(pv[0].kernel_calls({}, keys=self.CTX)[0].fields["in_ch"], self.CTX // K)
        src = CodeGenerator(g, model_path="prefill").generate_source()
        for s in ("kernel_skip(KERNEL_VECTOROP)", "llm_smx_unit_cols(", "llm_ro_vimage8(",
                  "_state_scatter8k(", "_k0 += 1280u", f"_keys / {K}u"):
            self.assertIn(s, src)

    def test_session_matches_study(self):
        import test_llama as TL
        from src.codegen import CodeGenerator
        G = self.G
        kinds = {"decode": ("decode", 1, False), "head": ("head", 1, False)}
        kinds.update({f"prefill_{b}": ("prefill", b, False) for b in BUCKETS})
        cgs = {n: CodeGenerator(g, model_path=n) for n, g in TL.graphs(self._fe(), kinds).items()}
        sm, sc = G.study_model(self.CFG, self.W, self.formats, policy=self.POLICY, positions=self.CTX)
        rng = np.random.default_rng(107)
        n0, n1 = self.PROMPT
        prompt = rng.integers(2, 256, n0 + n1)       # prefills up to position n0 + n1 + 1, past the last range's start
        toks = [int(t) for t in rng.integers(2, 256, 4)]
        ses = TL.Session(cgs, list(BUCKETS))
        seq = TL.study.Seq(sc, self.CTX)
        a = [ses.prefill(list(prompt[:n0]))] + [ses.prefill(list(prompt[n0:]))]
        a += [ses.decode(t) for t in toks]
        b = [sm.forward([seq], [np.concatenate([[1], prompt[:n0]])])[0][-1]]
        b += [sm.forward([seq], [prompt[n0:]])[0][-1]]
        b += [sm.forward([seq], [np.array([t])], phase="decode")[0][-1] for t in toks]
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            np.testing.assert_array_equal(x, y, err_msg=f"call {i}")

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulated_runs_match_simulation(self):
        """The entries' C at position POS (the harness's pos, test_fill): a prefill of 15 rows
        with its logits past the last q.K^T range's start (the softmax on the A53, P.V a 1 x KW kernel,
        the V image's byte TRANSPOSEs at an unaligned position) and a decode step, against the
        simulation."""
        import json

        import onnx

        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        from src.numeric import METADATA_KEY
        for kind, T in (("decode", 1), ("prefill", 16)):
            with tempfile.TemporaryDirectory() as td, self.subTest(kind=kind):
                m = self._fe().entry(kind, T, with_head=True)          # the prefill's logits checked too
                p = next(p for p in m.metadata_props if p.key == METADATA_KEY)
                meta = json.loads(p.value)
                pos = next(k for k, v in meta["test_fill"].items() if v == 3)
                meta["test_fill"][pos] = self.POS
                p.value = json.dumps(meta)
                path = os.path.join(td, f"{kind}.onnx")
                onnx.save(m, path)
                cg = CodeGenerator(OnnxGraph(path), model_path=path)
                rc, out = host_emu.build_and_run(cg, td, incoherent=True)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertEqual(host_emu.failures(out), [])
                self.assertIn("test_inference PASSED", out)


class TestQwen3LongContext4k(TestQwen3LongContext):
    """... and a context beyond twice ConvKernel8's in_ch (Qwen3-0.6B's 4096, CHAT_PLAN §33):
    the V cache interleaved by 4 (P.V a 1 x 4 kernel, key quantum 64), q.K^T in three ranges."""
    CTX = 2816
    KW = 4
    RANGES = 3
    PROMPT = (1300, 1300)
    POS = 2600


class TestLlama8NarrowSoftmax(_Tiny, unittest.TestCase):
    """dsmx: a decode step's softmax on VectorOPKernel8's narrow column mode (the platform's
    kernels.vectorop.smx_narrow patched on)."""

    def setUp(self):
        from unittest import mock

        from src import _vectorop_hw_config
        p = mock.patch.object(_vectorop_hw_config, "VECTOROP_SMX_NARROW", True)
        p.start()
        self.addCleanup(p.stop)

    def _fe(self, **kw):
        return super()._fe(dsmx=True, **kw)

    def test_graphs(self):
        from src.attn8 import LlmAttnScores8Node
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        from src.llm_nodes import LlmAttnSoftmaxNode
        from src.smx_nodes import LlmAttnSoftmaxNarrowNode, LlmAttnSoftmaxVopNode
        c = self.G.TINY
        L, KV = c["num_hidden_layers"], c["num_key_value_heads"]
        for kind, T in (("decode", 1), ("prefill", 16)):
            with self.subTest(kind=kind):
                g = OnnxGraph(self._fe().entry(kind, T), fuse_act=True, s2d_stem=True)
                kinds = [type(sn) for sn in g.nodes]
                nar = kinds.count(LlmAttnSoftmaxNarrowNode)
                self.assertEqual(nar, L * KV if T == 1 else 0)
                self.assertEqual(kinds.count(LlmAttnSoftmaxVopNode), 0 if T == 1 else L * KV)
                self.assertEqual(kinds.count(LlmAttnSoftmaxNode), 0)       # no host softmax
                for sn in g.nodes:
                    if isinstance(sn, LlmAttnScores8Node):
                        self.assertEqual(sn.W, 8 if T == 1 else 0)
                    if isinstance(sn, LlmAttnSoftmaxNarrowNode):
                        self.assertEqual(len(sn.offs), c["num_attention_heads"] // KV)
                src = CodeGenerator(g, model_path=kind).generate_source()
                self.assertEqual("XVectoropkernel8_Set_smx_ncol(" in src, True)
                if T == 1:
                    self.assertIn("8u, 16u, 128u", src)                    # the scores' y pattern

    def test_session_matches_study(self):
        """As TestLlama8's, against the study's ...+dsmx (the decode softmax the unit's)."""
        import test_llama as TL
        from src.codegen import CodeGenerator
        G = self.G
        fe = self._fe()
        kinds = {"decode": ("decode", 1, False), "head": ("head", 1, False)}
        kinds.update({f"prefill_{b}": ("prefill", b, False) for b in BUCKETS})
        cgs = {n: CodeGenerator(g, model_path=n) for n, g in TL.graphs(fe, kinds).items()}
        sm, sc = G.study_model(G.TINY, self.W, self.formats, policy=G.I8_POLICY + "+dsmx")
        sh, _ = G.study_model(G.TINY, self.W, self.formats, policy=G.I8_POLICY)
        rng = np.random.default_rng(101)
        differ = 0
        for plen in (13, 20):
            prompt = np.random.default_rng(plen).integers(2, 256, plen)
            toks = [int(t) for t in rng.integers(2, 256, 8)]
            ses = TL.Session(cgs, list(BUCKETS))
            a = [ses.prefill(list(prompt))] + [ses.decode(t) for t in toks]
            out = []
            for m in (sm, sh):
                seq = TL.study.Seq(sc, G.TINY_CTX)
                b = [m.forward([seq], [np.concatenate([[1], prompt])])[0][-1]]
                b += [m.forward([seq], [np.array([t])], phase="decode")[0][-1] for t in toks]
                out.append(b)
            for i, (x, y) in enumerate(zip(a, out[0], strict=True)):
                np.testing.assert_array_equal(x, y, err_msg=f"prompt {plen}, call {i}")
            differ += sum(not np.array_equal(x, y) for x, y in zip(out[0], out[1], strict=True))
        self.assertGreater(differ, 0)       # the unit's softmax is not the host's: the gate sees it

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulated_runs_match_simulation(self):
        import onnx

        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "decode.onnx")
            onnx.save(self._fe().entry("decode", 1), path)
            cg = CodeGenerator(OnnxGraph(path), model_path=path)
            rc, out = host_emu.build_and_run(cg, td, incoherent=True)
            self.assertEqual(rc, 0, out[-3000:])
            self.assertEqual(host_emu.failures(out), [])
            self.assertIn("test_inference PASSED", out)


class TestLlama8Refused(_Tiny, unittest.TestCase):
    """The frontend's i8 needs the FPGA attention with its prep on the unit; outside the
    8-bit platform its graphs are refused."""

    def test_frontend_needs_the_fpga_attention(self):
        with self.assertRaisesRegex(ValueError, "drope"):
            self.G.frontend(self.G.TINY, self.W, self.formats, i8=True, decode_attn="fpga", rowops=True)
        with self.assertRaises(ValueError):           # the prefill attention on the host
            self._fe(prefill_attn="host")

    def test_int16_platform(self):
        from src.graph import OnnxGraph
        from src.nodes import SchedulerError
        with self.assertRaisesRegex(SchedulerError, "8-bit"):
            OnnxGraph(self._fe().entry("decode", 1), fuse_act=True, s2d_stem=True)


if ON_I8:
    del TestLlama8Refused
else:
    del (TestLlama8, TestLlama8HostPrep, TestQwen3K16, TestQwen3LongContext, TestQwen3LongContext4k,
         TestLlama8NarrowSoftmax)


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=1800)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("20 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
