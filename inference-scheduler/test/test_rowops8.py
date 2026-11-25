# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""RowOpsKernel8's int8 outputs on the 8-bit platform (doc/plans/INT8_PLAN.md
§10.10, §11.3 step 2.5): an int8 tensor's Transpose is the unit's TRANSPOSE in
bytes (A = C = K_I8); the shapes it cannot take are refused (the unit's COPY reads
no int8, the host op knows no int8 storage).  The stream ops' and ROPE's int8
outputs (sat8) are modelled in test/host_emu.py for the attention prep of step 3.

As test_matmul8.py: the 8-bit tests run in a process started with
``AXI_PLATFORM=kv260_i8`` (``TestUnderThe8BitPlatform`` starts it)."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import onnx.helper as oh
from onnx import TensorProto as TP

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from src import numeric, platform_config  # noqa: E402

ON_I8 = platform_config.is_i8()
vi = oh.make_tensor_value_info


def _model(perm, xs, ys, ex=4, ey=4):
    g = oh.make_graph([oh.make_node("Transpose", ["X"], ["Y"], perm=perm)], "t",
                      [vi("X", TP.FLOAT, xs)], [vi("Y", TP.FLOAT, ys)])
    mo = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)])
    mo.ir_version = 8
    p = mo.metadata_props.add()
    p.key = numeric.METADATA_KEY
    p.value = json.dumps({"exp": {"X": ex, "Y": ey}, "dma": {"X": "i8", "Y": "i8"}})
    return mo


class TestRowOps8Transpose(unittest.TestCase):
    CASES = {"kimage_b2_m16_l48": ([0, 2, 1], [2, 16, 48], [2, 48, 16]),
             "kimage_b1_m8_l64": ([0, 2, 1], [1, 8, 64], [1, 64, 8]),        # contiguous granules
             "2d_m32_l48": ([1, 0], [32, 48], [48, 32])}

    def test_byte_transpose(self):
        from src.graph import OnnxGraph
        from src.rowops_nodes import TransposeRoNode
        from src import rowops_spec as rs
        for name, (perm, xs, ys) in self.CASES.items():
            with self.subTest(name=name):
                sn, = OnnxGraph(_model(perm, xs, ys)).nodes
                self.assertIsInstance(sn, TransposeRoNode)
                self.assertEqual(sn.opword, rs.opword(rs.OP_XPOSE, rs.K_I8, rs.K_I16, rs.K_I8))

    def test_refused(self):
        from src.graph import OnnxGraph
        from src.nodes import SchedulerError
        for perm, xs, ys, ey, msg in (
                ([0, 2, 1], [2, 16, 40], [2, 40, 16], 4, "cannot do this one"),        # 40-byte rows
                ([0, 2, 1, 3], [1, 4, 3, 16], [1, 3, 4, 16], 4, "cannot do this one"),  # a head split: a COPY
                ([0, 2, 1], [2, 16, 48], [2, 48, 16], 5, "keeps one exponent")):
            with self.subTest(perm=perm, xs=xs, ey=ey):
                with self.assertRaisesRegex(SchedulerError, msg):
                    OnnxGraph(_model(perm, xs, ys, 4, ey))

    @unittest.skipUnless(shutil.which("cc"), "needs cc")
    def test_host_emulation(self):
        import host_emu
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        for name, (perm, xs, ys) in self.CASES.items():
            with self.subTest(name=name):
                cg = CodeGenerator(OnnxGraph(_model(perm, xs, ys)), model_path=f"{name}.onnx")
                self.assertIn("XRowopskernel8_", cg.generate_source())
                with tempfile.TemporaryDirectory() as td:
                    rc, out = host_emu.build_and_run(cg, td)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertIn("test_inference PASSED", out)


if not ON_I8:
    del TestRowOps8Transpose


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=1800)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("3 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
