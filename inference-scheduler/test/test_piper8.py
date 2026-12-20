# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Piper on the 8-bit platform (doc/plans/INT8_PLAN.md §11.11): W8A16 — int8 weights per
output channel, int16 activations — as SmolLM2 and Moonshine run there.  The chunk's flow and
HiFi-GAN convs on ConvKernel8 in its int16-x mode (src/conv8.py; the row-ops ops unchanged),
the text encoder's linears in P4's roles (src/matmul_conv8.py), its K / V caches int8 (the
VitAttnPrep COPYs into RowOpsKernel8's K_I8, the relative keys int8), q.K^T with the q image
int16 and P.V on ConvKernel8 (src/attn8.py, static keys), the softmax on VectorOPKernel8's unit
at 2^-14.

Gates against the specification demo/tts/scripts/piper_vits.py, bit for bit:
``chunk_forward(gate_q=True, w8=True)`` and ``encoder_forward(w8=True)`` (exponents
encoder_exponents8) on test_piper's random model; the generated C of the encode entry on the
software kernels (test/host_emu.py) equals the simulation.

As test_moonshine8.py: the 8-bit tests run in a process started with ``AXI_PLATFORM=kv260_i8``
(``TestUnderThe8BitPlatform`` starts it)."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import host_emu  # noqa: E402
import test_piper as TP  # noqa: E402
from src import platform_config  # noqa: E402
from src.codegen import CodeGenerator  # noqa: E402
from src.graph import OnnxGraph  # noqa: E402
from src.piper import FLOW_FRAMES, PiperChunkFrontend, PiperEncoderFrontend, encoder8_exponent_keys  # noqa: E402

ON_I8 = platform_config.is_i8()
pv = TP.pv
_ENC8 = None
_CHUNK8 = None


def encoder8_setup():
    """(W, EW, E + the 8-bit encoder's exponents): test_piper's encoder_setup calibration,
    then encoder_exponents8 over the same random ids (piper_study.py encoder8's flow)."""
    global _ENC8
    if _ENC8 is None:
        W, EW, E = TP.encoder_setup()
        rng = np.random.default_rng(3)
        rec = {}
        for n in (40, 90):
            pv.encoder_float(EW, rng.integers(0, 256, n), rec)
        _ENC8 = (W, EW, dict(E, **pv.encoder_exponents8(EW, rec)))
    return _ENC8


def chunk8_cg():
    """The chunk as libpiper_tts.so builds it on the 8-bit platform (the unit's FOLD, GATE and
    SCALE, the split stage averages)."""
    global _CHUNK8
    if _CHUNK8 is None:
        W, E = TP.random_weights(), TP.exponents()
        _CHUNK8 = (W, E, CodeGenerator(OnnxGraph(PiperChunkFrontend(W, E, split_avg=True).entry(), fuse_act=True,
                                                 s2d_stem=True), model_path="piper_chunk8.onnx"))
    return _CHUNK8


def encoder8_cg(T):
    W, _, E8 = encoder8_setup()
    return CodeGenerator(OnnxGraph(PiperEncoderFrontend(W, E8, T, vsmx=True, rowops=True, i8=True).entry()),
                         model_path=f"enc8_{T}.onnx")


class TestPiperChunk8(unittest.TestCase):
    def test_simulation_matches_specification(self):
        W, E, cg = chunk8_cg()
        rng = np.random.default_rng(14)
        zp = (rng.standard_normal((192, FLOW_FRAMES)) * 0.8).astype(np.float32)
        for lo, hi in ((64, 256), (0, 256), (-64, 121), (70, 90)):
            z = zp.copy()
            z[:, :max(lo, 0)] = 0
            z[:, max(min(hi, FLOW_FRAMES), 0):] = 0
            sim = cg._forward_pass({"zp": z.astype(np.float64), "lo": np.array([lo]), "hi": np.array([hi])},
                                   keep=["pcm"])["pcm"]
            np.testing.assert_array_equal(np.asarray(sim).astype(np.int64),
                                          pv.chunk_forward(W, E, z, lo, hi, gate_q=True, w8=True).astype(np.int64),
                                          err_msg=f"lo {lo} hi {hi}")
        self.assertFalse(np.array_equal(pv.chunk_forward(W, E, zp, 0, 256, gate_q=True, w8=True),
                                        pv.chunk_forward(W, E, zp, 0, 256, gate_q=True)))

    def test_census(self):
        """Every conv on ConvKernel8 with int16 x (no MatmulKernel8); the row-ops ops as on the
        int16 platform."""
        from src.nodes import ConvNode, MatmulNode
        _, _, cg = chunk8_cg()
        kinds = {}
        for sn in cg._graph.nodes:
            kinds[type(sn).__name__] = kinds.get(type(sn).__name__, 0) + 1
        self.assertNotIn(MatmulNode.__name__, kinds)
        convs = [sn for sn in cg._graph.nodes if isinstance(sn, ConvNode)]
        self.assertEqual(len(convs), 66)
        self.assertTrue(all(sn.k8 for sn in convs))
        self.assertEqual({k: kinds.get(k) for k in ("GateRoNode", "FoldRoNode", "TtsSumRoNode")},
                         {"GateRoNode": 16, "FoldRoNode": 15, "TtsSumRoNode": 22})


class TestPiperEncoder8(unittest.TestCase):
    def test_simulation_matches_specification(self):
        W, EW, E8 = encoder8_setup()
        rng = np.random.default_rng(7)
        for T in (32, 64):
            cg = encoder8_cg(T)
            for n in (T, T - 5, 17, 1):
                ids = rng.integers(0, 256, n)
                pad = np.zeros(T, np.int64)
                pad[:n] = ids
                out = cg._forward_pass({f"enc{T}.ids": pad, f"enc{T}.n": np.array([n])},
                                       keep=[f"enc{T}.x", f"enc{T}.stats"])
                x = np.asarray(out[f"enc{T}.x"]).reshape(T, 192)
                st = np.asarray(out[f"enc{T}.stats"]).reshape(T, 384)
                xs, ss = pv.encoder_forward(EW, E8, ids, vsmx_unit=True, rowops_unit=True, rel_kernel=True, w8=True)
                np.testing.assert_array_equal(x[:n].astype(np.float32), xs, err_msg=f"x T {T} n {n}")
                np.testing.assert_array_equal(st[:n].astype(np.float32), ss, err_msg=f"stats T {T} n {n}")
                self.assertFalse(x[n:].any() or st[n:].any(), f"padding rows T {T} n {n}")
        ids = rng.integers(0, 256, 40)
        self.assertFalse(np.array_equal(
            pv.encoder_forward(EW, E8, ids, vsmx_unit=True, rowops_unit=True, rel_kernel=True, w8=True)[0],
            pv.encoder_forward(EW, E8, ids, vsmx_unit=True, rowops_unit=True, rel_kernel=True)[0]))

    def test_graph(self):
        """The attention on ConvKernel8 (int16 q image, static keys, the V cache not interleaved),
        the caches int8, the linears W8A16; no host attention prep."""
        from src.attn8 import FMT_X16, LlmAttnPV8Node, LlmAttnScores8Node
        from src.nodes import MatmulConvNode, MatmulNode
        from src.rowops_nodes import VitAttnPrepRoNode
        cg = encoder8_cg(64)
        nodes = cg._graph.nodes
        kinds = {}
        for sn in nodes:
            kinds[type(sn).__name__] = kinds.get(type(sn).__name__, 0) + 1
        self.assertEqual(kinds, {"TtsEmbedNode": 1, "TtsRowPrepRoNode": 19, "MatmulConvNode": 37,
                                 "VitAttnPrepRoNode": 6, "LlmAttnScores8Node": 12, "TtsRelBandRoNode": 12,
                                 "TtsAttnSoftmaxVopNode": 12, "LlmAttnPV8Node": 12, "TtsAttnMergeNode": 6,
                                 "ResAddBiasRoNode": 12, "LayerNorm32RoNode": 12, "TtsEncOutNode": 2})
        self.assertNotIn(MatmulNode.__name__, kinds)
        self.assertTrue(all(sn.k8 for sn in nodes if isinstance(sn, MatmulConvNode)))
        self.assertTrue(all(sn.k8 for sn in nodes if isinstance(sn, VitAttnPrepRoNode)))
        for sn in nodes:
            if isinstance(sn, LlmAttnScores8Node):
                self.assertTrue(sn.static and sn.x16 and sn.fmt8 & 3 == FMT_X16, sn.onnx_node.name)
                self.assertEqual(sn.C, 64 + 16)
            if isinstance(sn, LlmAttnPV8Node):
                self.assertTrue(sn.static, sn.onnx_node.name)
        for sn in nodes:
            if isinstance(sn, VitAttnPrepRoNode):
                self.assertEqual((sn.ck.dma, sn.cv.dma), ("i8", "i8"), sn.onnx_node.name)

    def test_kernel_calls_are_the_emitted_ones(self):
        """The int8 caches' prep (the emitted-call parser reads the row-ops jobs, not run_conv8_at)."""
        from test_perf_calls import _Eval, node_emitted_calls
        from src.rowops_nodes import VitAttnPrepRoNode
        cg = encoder8_cg(32)
        ev = _Eval(cg.generate_header())
        for sn in cg._graph.nodes:
            if isinstance(sn, VitAttnPrepRoNode):
                self.assertEqual(sn.kernel_calls(cg._layouts), node_emitted_calls(sn, cg, ev), sn.onnx_node.name)

    def test_needs_its_exponents(self):
        W, _, E = TP.encoder_setup()
        with self.assertRaisesRegex(ValueError, "encoder8"):
            PiperEncoderFrontend(W, E, 32, vsmx=True, rowops=True, i8=True)
        self.assertEqual(len(encoder8_exponent_keys()), 1 + 6 * (2 * 2 + 2))

    @unittest.skipUnless(shutil.which("cc"), "needs cc")
    def test_generated_c_matches_simulation(self):
        cg = encoder8_cg(32)
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(cg, os.path.join(td, "p"), timeout=1800)
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("PASSED", out)


class TestPiperEncoder8Refused(unittest.TestCase):
    """Outside the 8-bit platform the i8 encoder is refused (int8 caches need RowOpsKernel8)."""

    def test_int16_platform(self):
        from src.nodes import SchedulerError
        W, _, E8 = encoder8_setup()
        with self.assertRaises(SchedulerError):
            OnnxGraph(PiperEncoderFrontend(W, E8, 32, vsmx=True, rowops=True, i8=True).entry())


if ON_I8:
    del TestPiperEncoder8Refused
else:
    del TestPiperChunk8, TestPiperEncoder8


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=3600)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("7 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
