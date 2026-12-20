# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""BERT-SQuAD (bertsquad-12) on the 8-bit platform (doc/plans/INT8_PLAN.md §11.11 step 5):
src/bert8.py's graph — W8A16 linears on ConvKernel8 with their input rounded into int8 blocks
on load (kernels.conv.w16blk), the attention of Piper's 8-bit encoder (int8 K / V caches, q.K^T
and P.V on ConvKernel8, the softmax unit over the n valid keys BertMaskLen counts) — against
its specification, demo/bert_squad/scripts/bert_study.py's policy sched+vsmx+iln+w8eb with the
checked-in formats demo/bert_squad/bertsquad-12_w8_formats.json, bit for bit; the generated C
on the software kernels (test/host_emu.py).

The model and the SQuAD assets come as for test_bert_base.py (downloaded once; BERT_SQUAD_DOWNLOAD=0
skips).  As test_piper8.py: the 8-bit tests run in a process started with AXI_PLATFORM=kv260_i8
(``TestUnderThe8BitPlatform`` starts it)."""

import collections
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import host_emu  # noqa: E402
from src import bert8, platform_config  # noqa: E402

ON_I8 = platform_config.is_i8()
_DEMO = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                     "demo", "bert_squad")
FORMATS = os.path.join(_DEMO, "bertsquad-12_w8_formats.json")
_SETUP = None


def setup():
    """(model, assets, the rewritten model's path, OnnxGraph, CodeGenerator), once."""
    global _SETUP
    if _SETUP is None:
        import onnx
        import test_bert_base as TB
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        model, assets = TB._assets()
        td = tempfile.mkdtemp(prefix="bert8_")
        path = os.path.join(td, "bertsquad-12_w8eb.onnx")
        onnx.save(bert8.rewrite(onnx.load(model), bert8.load_formats(FORMATS), eb=True), path)
        g = OnnxGraph(path, fuse_act=True, s2d_stem=True)
        _SETUP = (model, assets, path, g, CodeGenerator(g, model_path=path))
    return _SETUP


class TestBertMaskLen(unittest.TestCase):
    def test_reference(self):
        n = bert8.BertMaskLenNode.reference(None, [np.array([[1] * 37 + [0] * 219])], None)
        self.assertEqual(n.tolist(), [37.0])

    def test_formats_file(self):
        d = bert8.load_formats(FORMATS)
        self.assertEqual(sorted(d["layers"]), sorted(f"layer_{i}" for i in range(12)))
        for v in d["layers"].values():
            self.assertEqual((len(v["k8"]), len(v["v8"])), (12, 12))
            # q / logits / attention output exponents within the specification's bounds
            self.assertTrue(0 < v["l"] <= v["q"] <= 14 and 0 < v["o"] <= 14, v)


class TestBert8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.assets, cls.path, cls.g, cls.cg = setup()

    def test_partition(self):
        k = collections.Counter(type(sn).__name__ for sn in self.g.nodes)
        self.assertEqual((k["MatmulConvNode"], k["VitAttnPrepRoNode"], k["LlmAttnScores8Node"],
                          k["TtsAttnSoftmaxVopNode"], k["LlmAttnPV8Node"], k["LlmAttnMergeNode"],
                          k["LayerNormRoNode"], k["BertMaskLenNode"]), (73, 12, 144, 144, 144, 12, 25, 1))
        self.assertEqual(k["MatmulNode"], 0)                  # no MatmulKernel on the 8-bit platform
        # every linear's input rounded into int8 blocks on load (eb), the token type a Gather
        self.assertEqual(len(self.g.numeric.get("ablk", [])), 73)
        self.assertEqual(bert8.info(__import__("onnx").load(self.path, load_external_data=False))["eb"], True)

    def test_bit_exact_vs_study_on_squad(self):
        _STUDY = os.path.join(_DEMO, "scripts")
        if _STUDY not in sys.path:
            sys.path.append(_STUDY)
        import bert_sched_check as chk
        import bert_study as bs
        bs.HERE = self.assets
        _, pick = bs.pick_examples(1)
        bert = bs.Bert(self.model, bs.POLS["sched+vsmx+iln+w8eb"], i8fmt=bs.w8_formats_load(FORMATS))
        res, a, b, (n_cmp, n_bad) = chk.compare(self.cg, bert, bs.feeds_of(pick[0][1]))
        self.assertEqual(n_bad, 0)
        self.assertGreater(n_cmp, 100)
        for o, (n_diff, _m) in res.items():
            self.assertEqual(n_diff, 0, o)
            np.testing.assert_array_equal(a[o], b[o])

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulated_run(self):
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(self.cg, td, timeout=3600)
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("test_inference PASSED", out)


class TestBert8Refused(unittest.TestCase):
    """Outside the 8-bit platform the rewritten graph is refused (int8 caches need RowOpsKernel8)."""

    def test_int16_platform(self):
        import onnx
        import test_bert_base as TB
        from src.graph import OnnxGraph
        from src.nodes import SchedulerError
        model, _ = TB._assets()
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bert8.onnx")
            onnx.save(bert8.rewrite(onnx.load(model), bert8.load_formats(FORMATS)), path)
            with self.assertRaises(SchedulerError):
                OnnxGraph(path, fuse_act=True, s2d_stem=True)


if ON_I8:
    del TestBert8Refused
else:
    del TestBert8


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=7200)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("5 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
