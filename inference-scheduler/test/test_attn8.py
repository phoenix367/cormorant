# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""The decode step of a Llama on the 8-bit platform (doc/plans/INT8_PLAN.md §11.4 step 3,
src/attn8.py; src/llama.py ``i8``): the linears W8A16 on MatmulKernel8, the attention
prep on RowOpsKernel8 (K_I8: ROPE of q / k and the COPY of v into int8, rounded once),
q.K^T on ConvKernel8 (the K cache rows as runtime weights, the q image blocked with a
constant δ plane: one shift per head), P.V on MatmulKernel8 (W8A16: the softmax's int16 P
times the int8 V cache rows) into o_proj's int8 input, merged in place.

Gates on the tiny Llama of gen_llama_models.py: the scheduler's simulation equals the
study's ...+i8a16+i8r1+i8p16 bit for bit over decode steps whose caches the study's
prefill filled; the generated C on the software kernels (test/host_emu.py) equals the
simulation.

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


class TestDecode8(_Tiny, unittest.TestCase):
    def _graph(self):
        from src.graph import OnnxGraph
        return OnnxGraph(self._fe().entry("decode", 1), fuse_act=True, s2d_stem=True)

    def test_graph(self):
        from src.attn8 import LlmAttnPV8Node, LlmAttnScores8Node
        from src.codegen import CodeGenerator
        from src.llm_nodes import LlmAttnMergeNode
        from src.nodes import MatmulNode
        from src.rowops_nodes import AttnPrepRoNode
        g = self._graph()
        cg = CodeGenerator(g, model_path="decode")
        c = self.G.TINY
        L, KV = c["num_hidden_layers"], c["num_key_value_heads"]
        kinds = [type(sn) for sn in g.nodes]
        self.assertEqual(kinds.count(LlmAttnScores8Node), L * KV)
        self.assertEqual(kinds.count(LlmAttnPV8Node), L * KV)
        preps = [sn for sn in g.nodes if isinstance(sn, AttnPrepRoNode)]
        self.assertTrue(len(preps) == L and all(sn.i8 for sn in preps))
        self.assertTrue(all(sn.k8 for sn in g.nodes if isinstance(sn, MatmulNode)))
        self.assertTrue(all(sn.in_place for sn in g.nodes if isinstance(sn, LlmAttnMergeNode)))
        for sn in g.nodes:
            if isinstance(sn, LlmAttnScores8Node):
                self.assertTrue(0 <= sn.S and sn.delta.min() == 0 and sn.delta.max() <= 7)
        src = cg.generate_source()
        for k in ("run_conv8_at(", "run_matmul8_off(", "XRowopskernel8_", "_state_scatter8("):
            self.assertIn(k, src)
        for k in ("XConvkernel_", "XMatmulkernel_", "XRowopskernel_"):
            self.assertNotIn(k, src)
        # the merges in place: the helper (the LLM library's) is never called
        self.assertEqual(src.count("llm_attn_merge("), src.count("static void llm_attn_merge("))

    def test_simulation_matches_study(self):
        """Decode steps over the caches of the study's prefill (rounded to the int8
        exponents as the study's attention reads them): the logits bit for bit."""
        from src.codegen import CodeGenerator
        G = self.G
        study = G.study
        cg = CodeGenerator(self._graph(), model_path="decode")
        sm, sc = G.study_model(G.TINY, self.W, self.formats, policy=G.I8_POLICY)
        seq = study.Seq(sc, G.TINY_CTX)
        prompt = np.random.default_rng(11).integers(2, 256, 13)
        sm.forward([seq], [np.concatenate([[1], prompt])])
        n = seq.n
        ex = self.formats["exponents"]
        states = cg.initial_states()
        for li in range(sc.L):
            for which, cache, cls in (("k", seq.k[li], "k8"), ("v", seq.v[li], "vc8")):
                f = np.asarray(ex[f"{cls}@{li}"], np.float64).reshape(-1, 1, 1)
                q = np.clip(np.rint(cache[:, :n] * 2 ** f), -127, 127) / 2 ** f
                states[f"kv.{which}.l{li}"][:n] = q.transpose(1, 0, 2).reshape(n, -1)
        rng = np.random.default_rng(100)
        for i in range(6):
            tok = int(rng.integers(2, 256))
            a = cg._forward_pass({"decode.ids": [tok], "decode.pos": [n + i]}, states=states)["decode.logits"]
            b = sm.forward([seq], [np.array([tok])], phase="decode")[0][-1]
            np.testing.assert_array_equal(np.asarray(a).reshape(-1), b, err_msg=f"step {i}")

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulated_run_matches_simulation(self):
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

    def test_prefill_refused(self):
        with self.assertRaisesRegex(ValueError, "decode step only"):
            self._fe().entry("prefill", 8)


class TestDecode8Refused(_Tiny, unittest.TestCase):
    """Outside the 8-bit platform the frontend's i8 graphs are refused."""

    def test_frontend_needs_drope(self):
        with self.assertRaisesRegex(ValueError, "drope"):
            self.G.frontend(self.G.TINY, self.W, self.formats, decode_attn="fpga", rowops=True, i8=True)

    def test_int16_platform(self):
        from src.graph import OnnxGraph
        from src.nodes import SchedulerError
        with self.assertRaisesRegex(SchedulerError, "8-bit"):
            OnnxGraph(self._fe().entry("decode", 1), fuse_act=True, s2d_stem=True)


if ON_I8:
    del TestDecode8Refused
else:
    del TestDecode8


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
