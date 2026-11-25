# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""VectorOPKernel8 and RowOpsKernel8 on the 8-bit platform (doc/plans/INT8_PLAN.md
§11.3 steps 2.3 / 2.5): their int16 modes are the int16 kernels', so the generated
calls are the same under the 8-bit drivers' names (``kernels.rename_8bit``);
VectorOPKernel8 has no DIV.  Its int8 mode (src/vectorop8.py) runs the element-wise
nodes on int8 tensors: the exact result rounded once into the output's format.

As test_matmul8.py: the 8-bit tests run in a process started with
``AXI_PLATFORM=kv260_i8`` (``TestUnderThe8BitPlatform`` starts it); the generated
C on the software kernels (test/host_emu.py: the int16 models under the 8-bit
names) equals the simulation."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx.helper as oh
from onnx import TensorProto as TP

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from src import int8_spec as s8  # noqa: E402
from src import numeric, platform_config  # noqa: E402

ON_I8 = platform_config.is_i8()
vi = oh.make_tensor_value_info


def _model(nodes, ins, outs, inits=(), opset=17):
    g = oh.make_graph(nodes, "t", ins, outs, initializer=list(inits))
    mo = oh.make_model(g, opset_imports=[oh.make_opsetid("", opset)])
    mo.ir_version = 8
    return mo


def _cases():
    g_ = np.linspace(0.5, 1.5, 64).astype(np.float32)
    b_ = np.linspace(-0.2, 0.2, 64).astype(np.float32)
    return {
        "add_mul_relu": _model([oh.make_node("Add", ["A", "B"], ["S"]), oh.make_node("Mul", ["S", "A"], ["M"]),
                                oh.make_node("Relu", ["M"], ["Y"])],
                               [vi("A", TP.FLOAT, [4, 64]), vi("B", TP.FLOAT, [4, 64])],
                               [vi("Y", TP.FLOAT, [4, 64])]),
        "gelu": _model([oh.make_node("Gelu", ["A"], ["Y"], approximate="tanh")], [vi("A", TP.FLOAT, [2, 64])],
                       [vi("Y", TP.FLOAT, [2, 64])], opset=20),
        "softmax": _model([oh.make_node("Softmax", ["A"], ["Y"], axis=-1)], [vi("A", TP.FLOAT, [4, 64])],
                          [vi("Y", TP.FLOAT, [4, 64])]),
        "layernorm": _model([oh.make_node("LayerNormalization", ["A", "G", "Bt"], ["Y"], axis=-1)],
                            [vi("A", TP.FLOAT, [4, 64])], [vi("Y", TP.FLOAT, [4, 64])],
                            [oh.make_tensor("G", TP.FLOAT, [64], g_), oh.make_tensor("Bt", TP.FLOAT, [64], b_)]),
    }


class TestVectorOp8Int16(unittest.TestCase):
    def test_div_refused(self):
        from src.graph import OnnxGraph
        from src.nodes import SchedulerError
        mo = _model([oh.make_node("Div", ["A", "B"], ["Y"])],
                    [vi("A", TP.FLOAT, [4, 64]), vi("B", TP.FLOAT, [4, 64])], [vi("Y", TP.FLOAT, [4, 64])])
        with self.assertRaisesRegex(SchedulerError, "no DIV"):
            OnnxGraph(mo)

    def test_rename(self):
        from src.kernels import rename_8bit
        self.assertEqual(rename_8bit("XVectoropkernel_Set_a(&v); XROWOPSKERNEL_CTRL_ADDR_P_DATA; "
                                     "XConvkernel_Set_x; XVectoropkernel v;"),
                         "XVectoropkernel8_Set_a(&v); XROWOPSKERNEL8_CTRL_ADDR_P_DATA; "
                         "XConvkernel_Set_x; XVectoropkernel v;")

    @unittest.skipUnless(shutil.which("cc"), "needs cc")
    def test_host_emulation(self):
        """Element-wise ops, the activation unit, the softmax unit, the row-ops unit's
        NORM: the generated C under the 8-bit names == the simulation."""
        import host_emu
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        for name, mo in _cases().items():
            with self.subTest(name=name):
                cg = CodeGenerator(OnnxGraph(mo), model_path=f"{name}.onnx")
                src = cg.generate_source()
                self.assertTrue("XVectoropkernel8_" in src or "XRowopskernel8_" in src)
                self.assertNotIn("XVectoropkernel_", src)
                self.assertNotIn("XRowopskernel_", src)
                with tempfile.TemporaryDirectory() as td:
                    rc, out = host_emu.build_and_run(cg, td)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertIn("test_inference PASSED", out)


def _i8_model(nodes, ins, outs, meta, inits=()):
    mo = _model(nodes, ins, outs, inits)
    p = mo.metadata_props.add()
    p.key = numeric.METADATA_KEY
    p.value = json.dumps(meta)
    return mo


def _i8_cases():
    S = [4, 64]
    A, B, Y = vi("A", TP.FLOAT, S), vi("B", TP.FLOAT, S), vi("Y", TP.FLOAT, S)
    d3 = {"A": "i8", "B": "i8", "Y": "i8"}
    lohi = [oh.make_tensor("lo", TP.FLOAT, [], [0.0]), oh.make_tensor("hi", TP.FLOAT, [], [6.0])]
    return {
        "add": (_i8_model([oh.make_node("Add", ["A", "B"], ["Y"])], [A, B], [Y],
                          {"exp": {"A": 4, "B": 5, "Y": 4}, "dma": d3}), lambda a, b: a + b),
        "sub_finer": (_i8_model([oh.make_node("Sub", ["A", "B"], ["Y"])], [A, B], [Y],
                                {"exp": {"A": 4, "B": 4, "Y": 6}, "dma": d3}), lambda a, b: a - b),
        "mul": (_i8_model([oh.make_node("Mul", ["A", "B"], ["Y"])], [A, B], [Y],
                          {"exp": {"A": 4, "B": 4, "Y": 6}, "dma": d3}), lambda a, b: a * b),
        "relu6": (_i8_model([oh.make_node("Clip", ["A", "lo", "hi"], ["Y"])], [A], [Y],
                            {"exp": {"A": 4, "Y": 4}, "dma": {"A": "i8", "Y": "i8"}}, lohi),
                  lambda a, b: np.clip(a, 0, 6)),
        "add_relu": (_i8_model([oh.make_node("Add", ["A", "B"], ["S"]), oh.make_node("Relu", ["S"], ["Y"])],
                               [A, B], [Y], {"exp": {"A": 4, "B": 4, "S": 3, "Y": 3},
                                             "dma": {"A": "i8", "B": "i8", "S": "i8", "Y": "i8"}}), None),
        "mixed_q88_i8": (_i8_model([oh.make_node("Add", ["A", "B"], ["Y"]), oh.make_node("Mul", ["C", "D"], ["Z"])],
                                   [A, B, vi("C", TP.FLOAT, S), vi("D", TP.FLOAT, S)], [Y, vi("Z", TP.FLOAT, S)],
                                   {"exp": {"A": 4, "B": 4, "Y": 4}, "dma": d3}), None),
    }


class TestVectorOp8Int8(unittest.TestCase):
    def test_exact_rounded_once(self):
        """The simulation (int8_spec.vop8 at vop8_shifts) == the exact value rounded
        once into the output's int8 format."""
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        rng = np.random.default_rng(0)
        for name, (mo, f) in _i8_cases().items():
            if f is None:
                continue
            with self.subTest(name=name):
                g = OnnxGraph(mo)
                sn = g.nodes[0]
                self.assertTrue(sn.k8)
                fa, fb, fo = sn.vop8_exps
                a = rng.integers(-128, 128, (4, 64)) / 2.0 ** fa
                b = rng.integers(-128, 128, (4, 64)) / 2.0 ** fb
                ins = {"A": a, "B": b} if sn.arity == 2 else {"A": a}
                got = np.asarray(CodeGenerator(g, model_path="t.onnx").simulate(ins)["Y"])
                want = np.clip(s8.rne_float(f(a, b) * 2.0 ** fo), -128, 127) / 2.0 ** fo
                np.testing.assert_array_equal(got, want)

    @unittest.skipUnless(shutil.which("cc"), "needs cc")
    def test_host_emulation(self):
        import host_emu
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        for name, (mo, _) in _i8_cases().items():
            with self.subTest(name=name):
                cg = CodeGenerator(OnnxGraph(mo), model_path=f"{name}.onnx")
                self.assertIn("run_op8(", cg.generate_source())
                with tempfile.TemporaryDirectory() as td:
                    rc, out = host_emu.build_and_run(cg, td)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertIn("test_inference PASSED", out)

    def test_refused(self):
        from src.graph import OnnxGraph
        from src.nodes import SchedulerError
        A, Y = vi("A", TP.FLOAT, [4, 64]), vi("Y", TP.FLOAT, [4, 64])
        with self.assertRaisesRegex(SchedulerError, "int8 tensors only"):   # an int16 operand
            OnnxGraph(_i8_model([oh.make_node("Add", ["A", "B"], ["Y"])], [A, vi("B", TP.FLOAT, [4, 64])], [Y],
                                {"exp": {"A": 4, "B": 4, "Y": 4}, "dma": {"A": "i8", "Y": "i8"}}))
        with self.assertRaisesRegex(SchedulerError, "broadcasting"):
            OnnxGraph(_i8_model([oh.make_node("Add", ["A", "B"], ["Y"])], [A, vi("B", TP.FLOAT, [1, 64])], [Y],
                                {"exp": {"A": 4, "B": 4, "Y": 4}, "dma": {"A": "i8", "B": "i8", "Y": "i8"}}))


if not ON_I8:
    del TestVectorOp8Int16
    del TestVectorOp8Int8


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
