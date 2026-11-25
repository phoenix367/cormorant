# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""A Llama on the 8-bit platform (doc/plans/INT8_PLAN.md §11.4 step 3, src/attn8.py;
src/llama.py ``i8``): the linears W8A16 on MatmulKernel8, the attention prep on
RowOpsKernel8 (K_I8: ROPE of q / k and the COPY of v into int8, rounded once), q.K^T on
ConvKernel8 (the K cache rows as runtime weights, the q image blocked with a constant δ
plane: one shift per head), the softmax on VectorOPKernel8's unit (a prefill) or the host
(a decode step), P.V on MatmulKernel8 (W8A16: the softmax's int16 P times the int8 V cache
rows) into o_proj's int8 input — merged in place in a decode step, by the row-ops unit's
byte TRANSPOSEs in a prefill.

Gates on the tiny Llama of gen_llama_models.py: a session of the entries (prefills of one
and two chunks, the head, decode steps; test_llama.Session) equals the study's
...+i8a16+i8r1+i8p16 bit for bit; the generated C of the decode and prefill entries on
the software kernels (test/host_emu.py) equals the simulation.

As test_matmul8.py: the 8-bit tests run in a process started with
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
        from src.nodes import MatmulNode
        from src.rowops_nodes import AttnMerge8RoNode, AttnPrepRoNode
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
                self.assertTrue(all(sn.k8 for sn in g.nodes if isinstance(sn, MatmulNode)))
                for sn in g.nodes:
                    if isinstance(sn, LlmAttnScores8Node):
                        self.assertTrue(0 <= sn.S and sn.delta.min() == 0 and sn.delta.max() <= 7)
                    if isinstance(sn, LlmAttnPV8Node):
                        self.assertEqual(sn.gemv_kw, int(T * sn.G <= 4))
                merges = [sn for sn in g.nodes if isinstance(sn, (LlmAttnMergeNode, AttnMerge8RoNode))]
                self.assertEqual(len(merges), L)
                if T == 1:                     # merged in place: the helper (the LLM library's) never called
                    self.assertTrue(all(isinstance(sn, LlmAttnMergeNode) and sn.in_place for sn in merges))
                else:
                    self.assertTrue(all(isinstance(sn, AttnMerge8RoNode) for sn in merges))
                src = cg.generate_source()
                for k in ("run_conv8_at(", "run_matmul8_off(", "XRowopskernel8_"):
                    self.assertIn(k, src)
                for k in ("XConvkernel_", "XMatmulkernel_", "XRowopskernel_", "XVectoropkernel_"):
                    self.assertNotIn(k, src)
                self.assertEqual(src.count("llm_attn_merge("), src.count("static void llm_attn_merge("))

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
        """llm_entries.entry_graphs: every reader of a weight reads it in one layout — a
        weight a prefill reads in the image of kernel width matmul_conv8.kw_for(K)
        (MatmulKernel8 streams B per 4-row panel in any layout; P4's x is that image) — so
        no weight has a second copy (multi.py would rename it '<name>@1')."""
        from src.codegen.multi import MultiEntryGenerator
        from src.llm_entries import entry_graphs
        from src.matmul_conv8 import kw_for
        from src.nodes import MatmulNode
        fe = self._fe()
        models = {"decode": fe.entry("decode", 1), "head": fe.entry("head", 1)}
        models.update({f"prefill_{b}": fe.entry("prefill", b) for b in BUCKETS})
        gs = entry_graphs(models)
        layouts = {}
        for _name, g in gs:
            for sn in g.nodes:
                if isinstance(sn, MatmulNode) and sn.m >= 64:        # the GEMV image's plane
                    layouts.setdefault(sn.inputs[1].onnx_name, set()).add((sn.gemv_kw, bool(sn.b_packed)))
        self.assertTrue(layouts)
        for w, lay in layouts.items():
            self.assertEqual(len(lay), 1, f"{w}: {lay}")
        # a weight a prefill reads is pinned to kw_for(K) (P4's x, the decode GEMVs' B)
        pre = {sn.inputs[1].onnx_name: kw_for(sn.k) for name, g in gs if name.startswith("prefill_")
               for sn in g.nodes if isinstance(sn, MatmulNode)}
        for w, kw in pre.items():
            self.assertEqual(layouts.get(w, {(kw, False)}), {(kw, False)}, w)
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
    del TestLlama8


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=1800)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("4 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
