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


def _model(n, k, m, ea, fo, seed=0, ablk=False):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((k, m)) * 0.05 * rng.uniform(0.5, 2.0, m)).astype(np.float32)
    g = oh.make_graph([oh.make_node("MatMul", ["A", "W"], ["Y"], name="lin")], "t",
                      [vi("A", TP.FLOAT, [n, k])], [vi("Y", TP.FLOAT, [n, m])],
                      initializer=[oh.make_tensor("W", TP.FLOAT, [k, m], w.reshape(-1).tolist())])
    mo = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)])
    mo.ir_version = 8
    p = mo.metadata_props.add()
    p.key = numeric.METADATA_KEY
    meta = {"exp": {"A": int(ea), "Y": [int(v) for v in fo]}}
    if ablk:
        meta["ablk"] = ["Y"]
    p.value = json.dumps(meta)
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


def _a16(n, k, seed):
    """int16 rows with whole blocks at each shift's threshold, one past it, -32768, ties."""
    rng = np.random.default_rng(seed)
    a = (rng.integers(-32768, 32768, (n, k)) >> rng.integers(0, 16, (n, 1, 1))
         .repeat(-(-k // 32), 1).repeat(32, 2).reshape(n, -1)[:, :k])
    for i, d in enumerate(range(8)):
        th = 255 * (1 << (7 - d)) - 1
        a[i, :32] = 0
        a[i, :4] = [th, -th, (2 * 3 + 1) << (7 - d) if d < 8 else 0, -((2 * 5 + 1) << (7 - d))]
        a[8 + i, :32] = 0
        a[8 + i, :2] = [min(th + 1, 32767), -32768 if d == 0 else -th - 1]
    return a


@mock.patch.dict(os.environ, {"AXI_CONV_W16": "1", "AXI_CONV_W16BLK": "1"})
class TestP4Blk(unittest.TestCase):
    """A MatMul listed under axi.numeric ablk (INT8_PLAN §11.11 step 3): its int16 A rounded
    into int8 blocks of 32 on load (fmt b5 + b6) — kw 2, the records' shift S - 1, the
    simulation int8_spec.matmul_w16blk, the C on the software kernels equal to it, refused
    where the platform's ConvKernel8 lacks the mode."""
    N, K, M, EA = 48, 128, 96, 10

    def _graph(self, n=None, k=None, m=None):
        from src.graph import OnnxGraph
        n, k, m = n or self.N, k or self.K, m or self.M
        fo = _fo(k, m, self.EA, 7)
        return OnnxGraph(_model(n, k, m, self.EA, fo, ablk=True)), fo

    def _want(self, sn, a16, fo):
        b = sn.inputs[1]
        fw = np.asarray(b.wexp8, np.int64)
        wq = np.rint(np.asarray(b.data, np.float64).reshape(sn.k, sn.m) * 2.0 ** fw)
        acc, gg = s8.matmul_w16blk(a16, self.EA, wq.astype(np.int64), fw)
        return s8.requant(acc, gg[None, :], fo[None, :], -32768, 32767) / 2.0 ** fo[None, :]

    def test_simulation_is_w16blk(self):
        from src.codegen import CodeGenerator
        from src.nodes import MatmulConvNode
        g, fo = self._graph()
        sn, = [s for s in g.nodes if isinstance(s, MatmulConvNode)]
        self.assertTrue(sn.k8 and sn.p4_blk and sn.kw == 2 and sn.fmt8 == 1 | 4 | 32 | 64)
        rec = np.rint(np.asarray(sn.inputs[2].data, np.float64) * 256).astype("<i2").view(np.uint8).reshape(-1, 8)
        self.assertEqual(int(rec[0, 4]), sn.p4_shift - 1)              # A' at the base e - 8
        a16 = _a16(self.N, self.K, 3)
        got = CodeGenerator(g, model_path="t.onnx").simulate({"A": a16 / 2.0 ** self.EA})["Y"]
        np.testing.assert_array_equal(np.asarray(got).reshape(self.N, self.M), self._want(sn, a16, fo))

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulation(self):
        from src.codegen import CodeGenerator
        g, _ = self._graph()
        cg = CodeGenerator(g, model_path="p4b.onnx")
        self.assertIn("1u, 2u, 1u, 2u, 1u, 1u, 0u, 0u, 0u, 101u", cg.generate_source())
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(cg, td, incoherent=True)
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("test_inference PASSED", out)

    def test_refused_without_the_mode(self):
        from src.nodes import SchedulerError
        with mock.patch.dict(os.environ, {"AXI_CONV_W16BLK": "0"}):
            with self.assertRaisesRegex(SchedulerError, "kernels.conv.w16blk"):
                self._graph()

    def test_row_pieces(self):
        """600 rows of K = M = 288 (tiny's q at a long bucket): two calls of 304 and 296 rows
        (matmul_conv8.row_pieces), A's and y's offsets advancing, B and its δ plane shared;
        the simulation and the C on the software kernels as one call's."""
        from src.codegen import CodeGenerator
        from src.matmul_conv8 import p4_cycles, row_pieces
        from src.nodes import MatmulConvNode
        self.assertEqual(row_pieces(1024, 416, 416, 2, 32, True), 352)
        self.assertEqual(row_pieces(256, 576, 1536, 2, 32, False), 256)     # SmolLM2's 256 bucket: one call
        self.assertAlmostEqual(p4_cycles(1024, 416, 416, 2, 32, True) / 378430, 1.0, delta=0.05)  # Verilator
        self.assertAlmostEqual(p4_cycles(1024, 1664, 416, 4, 32, False) / 2993298, 1.0, delta=0.05)
        n, k, m = 600, 288, 288
        g, fo = self._graph(n, k, m)
        sn, = [s for s in g.nodes if isinstance(s, MatmulConvNode)]
        self.assertEqual((sn.p4_rows, sn.calls, sn.conv_n), (304, 2, 304))
        self.assertEqual([(c.count, c.fields["out_ch"]) for c in sn.kernel_calls({})], [(1, 304), (1, 296)])
        a16 = _a16(n, k, 5)
        got = CodeGenerator(g, model_path="t.onnx").simulate({"A": a16 / 2.0 ** self.EA})["Y"]
        np.testing.assert_array_equal(np.asarray(got).reshape(n, m), self._want(sn, a16, fo))
        if not host_emu.which_cc():
            self.skipTest("C compiler not available on host")
        cg = CodeGenerator(g, model_path="p4r.onnx")
        src = cg.generate_source()
        self.assertEqual(src.count("run_conv8_at(" + sn.inputs[1].c_name), 2)
        self.assertIn(f"{304 * k * 2}u", src)
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(cg, td, incoherent=True)
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("test_inference PASSED", out)


if not ON_I8:
    del TestP4
    del TestP4ColumnChunks
    del TestP4Blk


class TestAblkMetadata(unittest.TestCase):
    @unittest.skipIf(ON_I8, "the int16 platform's refusal")
    def test_needs_the_8bit_platform(self):
        from src.graph import OnnxGraph
        with self.assertRaisesRegex(numeric.NumericError, "ablk.*8-bit platform"):
            OnnxGraph(_model(16, 64, 32, 10, [6] * 32, ablk=True))


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=1800)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("10 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
