# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""P4: MatMuls on ConvKernel8 with int16 conv weights (src/matmul_conv8.py,
doc/plans/INT8_PLAN.md §11.5) — the 8-bit platform's prefill linears in swapped roles,
with ``AXI_CONV_W16=1`` (also the platform's ``kernels.conv.w16`` since bitstream 9bba6431cc33).

Gates: a lowered MatMul's simulation equals int8_spec's W8A16 (the operand rule
``w16_operand``, rne per column at the output's exponents); a spread of shifts beyond 7
is refused (no MatmulKernel8 on the 8-bit platform, INT8_PLAN §11.9); the generated C on
the software kernels equals the simulation; the tiny Llama's session with every linear
on P4 equals the study, its library keeps one copy of every weight.

As test_conv8.py: the 8-bit tests run in a process started with
``AXI_PLATFORM=kv260_i8`` (``TestUnderThe8BitPlatform`` starts it)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import onnx.helper as oh
from onnx import TensorProto as TP

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import host_emu  # noqa: E402
from src import int8_spec as s8  # noqa: E402
from src import numeric, platform_config  # noqa: E402

ON_I8 = platform_config.is_i8()
vi = oh.make_tensor_value_info


def _model(n, k, m, ea, fo, seed=0):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((k, m)) * 0.05 * rng.uniform(0.5, 2.0, m)).astype(np.float32)
    g = oh.make_graph([oh.make_node("MatMul", ["A", "W"], ["Y"], name="lin")], "t",
                      [vi("A", TP.FLOAT, [n, k])], [vi("Y", TP.FLOAT, [n, m])],
                      initializer=[oh.make_tensor("W", TP.FLOAT, [k, m], w.reshape(-1).tolist())])
    mo = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)])
    mo.ir_version = 8
    p = mo.metadata_props.add()
    p.key = numeric.METADATA_KEY
    p.value = json.dumps({"exp": {"A": int(ea), "Y": [int(v) for v in fo]}})
    return mo


def _fo(k, m, ea, spread, seed=0):
    """Output exponents making the shifts e + f_w - f_out span ``spread``."""
    from src.graph import OnnxGraph
    g = OnnxGraph(_model(16, k, m, ea, [6] * m, seed))      # f_w of the encoded weight
    from src.nodes import MatmulConvNode, MatmulNode
    sn = next(s for s in g.nodes if isinstance(s, (MatmulNode, MatmulConvNode)))
    fw = np.asarray(sn.inputs[1].wexp8, np.int64)
    base = ea + fw - 12                                      # shifts of 12 .. with fo = base
    return base - np.arange(m) % (spread + 1)


@mock.patch.dict(os.environ, {"AXI_CONV_W16": "1"})
class TestP4(unittest.TestCase):
    N, K, M, EA = 32, 128, 96, 10

    def _graph(self, spread):
        from src.graph import OnnxGraph
        fo = _fo(self.K, self.M, self.EA, spread)
        return OnnxGraph(_model(self.N, self.K, self.M, self.EA, fo)), fo

    def test_lowered_simulation_is_w8a16(self):
        from src.codegen import CodeGenerator
        from src.nodes import MatmulConvNode
        g, fo = self._graph(7)
        sn, = [s for s in g.nodes if isinstance(s, MatmulConvNode)]
        self.assertTrue(sn.k8 and sn.kw == 4 and sn.fmt8 & 32)
        self.assertEqual(int(sn.p4_delta.min()), 0)
        rng = np.random.default_rng(3)
        a16 = rng.integers(-32768, 32768, (self.N, self.K))
        a16[0, :6] = [-32768, -32640, 128, -128, 32640, 32767]            # the operand rule's corners
        got = CodeGenerator(g, model_path="t.onnx").simulate({"A": a16 / 2.0 ** self.EA})["Y"]
        b = sn.inputs[1]
        fw = np.asarray(b.wexp8, np.int64)
        wq = np.rint(np.asarray(b.data, np.float64).reshape(self.K, self.M) * 2.0 ** fw)
        acc, gg = s8.matmul_w8a16(a16, self.EA, wq.astype(np.int64), fw, clamp=True)
        want = s8.requant(acc, gg[None, :], fo[None, :], -32768, 32767) / 2.0 ** fo[None, :]
        np.testing.assert_array_equal(np.asarray(got).reshape(self.N, self.M), want)

    def test_spread_beyond_7_is_refused(self):
        """No MatmulKernel8 to fall back on (INT8_PLAN §11.9): a shift spread beyond the δ
        plane's 7 is refused, naming the reason."""
        from src.matmul8 import Matmul8Error
        with self.assertRaisesRegex(Matmul8Error, "no MatmulKernel8.*shift spread"):
            self._graph(8)

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulation(self):
        from src.codegen import CodeGenerator
        g, _ = self._graph(7)
        cg = CodeGenerator(g, model_path="p4.onnx")
        src = cg.generate_source()
        self.assertIn("run_conv8_at(", src)
        self.assertNotIn("XConvkernel_", src)
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(cg, td, incoherent=True)
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("test_inference PASSED", out)

    def test_llama_session_and_library(self):
        """The tiny Llama with P4: the prefill linears but o_proj (P.V's int8 input) on
        ConvKernel8, a session bit for bit with the study, one copy of every weight."""
        import gen_llama_models as G
        import test_llama as TL
        from src.codegen import CodeGenerator
        from src.codegen.multi import MultiEntryGenerator
        from src.llm_entries import entry_graphs
        from src.nodes import MatmulConvNode, MatmulNode
        W = G.tiny_weights(G.TINY, 0)
        fm = G.calibrate(G.TINY, W, policy=G.I8_POLICY)
        fe = G.frontend(G.TINY, W, fm, decode_attn="fpga", vsmx=True, rowops=True, drope=True, i8=True)
        buckets = (16, 32)
        kinds = {"decode": ("decode", 1, False), "head": ("head", 1, False)}
        kinds.update({f"prefill_{b}": ("prefill", b, False) for b in buckets})
        gs = TL.graphs(fe, kinds)
        p4 = [s for s in gs["prefill_16"].nodes if isinstance(s, MatmulConvNode) and s.k8]
        self.assertEqual(len(p4), 7 * G.TINY["num_hidden_layers"])          # q k v o gate up down
        cgs = {n: CodeGenerator(g, model_path=n) for n, g in gs.items()}
        sm, sc = G.study_model(G.TINY, W, fm, policy=G.I8_POLICY)
        prompt = np.random.default_rng(20).integers(2, 256, 20)                # two chunks
        ses = TL.Session(cgs, list(buckets))
        a = [ses.prefill(list(prompt))] + [ses.decode(t) for t in (7, 99, 201)]
        seq = TL.study.Seq(sc, G.TINY_CTX)
        b = [sm.forward([seq], [np.concatenate([[1], prompt])])[0][-1]]
        b += [sm.forward([seq], [np.array([t])], phase="decode")[0][-1] for t in (7, 99, 201)]
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            np.testing.assert_array_equal(x, y, err_msg=f"call {i}")
        models = {n: fe.entry(*kinds[n][:2]) for n in kinds}
        lib = entry_graphs(models)
        kw = {}
        for _name, g in lib:
            for s in g.nodes:
                if isinstance(s, MatmulConvNode) and s.k8:
                    kw.setdefault(s.inputs[1].onnx_name, set()).add(("conv", s.kw))
                elif isinstance(s, MatmulNode) and s.m >= 64:
                    kw.setdefault(s.inputs[1].onnx_name, set()).add(("gemv", s.gemv_kw))
        self.assertTrue(all(len({k for _e, k in v}) == 1 for v in kw.values()), kw)
        mg = MultiEntryGenerator(lib, "llama_tiny_p4")
        names = [n for n, t in mg.cg._graph._tensors.items() if getattr(t, "is_weight", False)]
        self.assertEqual([n for n in names if "@" in n], [])


@mock.patch.dict(os.environ, {"AXI_CONV_W16": "1"})
class TestP4ColumnChunks(unittest.TestCase):
    """A one-row MatMul whose image planes (M·kw bytes) are a multiple of 32 KB (the LM
    head's) runs as column chunks (matmul_conv8.col_chunks, INT8_PLAN §11.10): the chunked
    image, a call and a δ plane per chunk, the simulation W8A16 and the C on the software
    kernels equal to it."""
    N, K, M, EA = 1, 128, 8192, 10

    def _graph(self):
        from src.graph import OnnxGraph
        fo = _fo(self.K, self.M, self.EA, 7)
        return OnnxGraph(_model(self.N, self.K, self.M, self.EA, fo)), fo

    def test_chunks(self):
        from src.matmul_conv8 import col_chunks
        self.assertEqual(col_chunks(1, 49152, 2, 32), 2)              # SmolLM2's LM head (kw 2): 24 576 columns
        self.assertEqual(col_chunks(1, 49152, 4, 32), 4)
        self.assertEqual(col_chunks(1, 1536, 4, 32), 1)
        self.assertEqual(col_chunks(16, 49152, 4, 32), 1)             # one row only
        self.assertEqual(col_chunks(1, 8192, 4, 32), 2)

    def test_simulation_and_host_emulation(self):
        from src.codegen import CodeGenerator
        from src.nodes import MatmulConvNode
        g, fo = self._graph()
        sn, = [s for s in g.nodes if isinstance(s, MatmulConvNode)]
        self.assertTrue(sn.k8 and sn.kw == 4)
        self.assertEqual((sn.calls, sn.out_h * sn.out_w), (2, 4096))
        self.assertEqual(len(sn.inputs), 5)                           # A, B, records, two δ planes
        rng = np.random.default_rng(5)
        a16 = rng.integers(-32768, 32768, (self.N, self.K))
        got = CodeGenerator(g, model_path="t.onnx").simulate({"A": a16 / 2.0 ** self.EA})["Y"]
        b = sn.inputs[1]
        fw = np.asarray(b.wexp8, np.int64)
        wq = np.rint(np.asarray(b.data, np.float64).reshape(self.K, self.M) * 2.0 ** fw)
        acc, gg = s8.matmul_w8a16(a16, self.EA, wq.astype(np.int64), fw, clamp=True)
        want = s8.requant(acc, gg[None, :], fo[None, :], -32768, 32767) / 2.0 ** fo[None, :]
        np.testing.assert_array_equal(np.asarray(got).reshape(self.N, self.M), want)
        if not host_emu.which_cc():
            self.skipTest("C compiler not available on host")
        cg = CodeGenerator(g, model_path="p4c.onnx")
        src = cg.generate_source()
        self.assertEqual(src.count("run_conv8_at(" + b.c_name), 2)
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(cg, td, incoherent=True)
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("test_inference PASSED", out)


if not ON_I8:
    del TestP4
    del TestP4ColumnChunks


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=1800)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("6 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
