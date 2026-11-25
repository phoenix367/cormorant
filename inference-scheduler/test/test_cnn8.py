# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""CNNs on the 8-bit platform as the study computes them (doc/plans/INT8_PLAN.md §11.7):
the formats of ``demo/image_classification/scripts/onnx_i8.py``'s calibration in the ONNX
model's ``axi.numeric`` (``onnx_i8.annotate``: static int8 tensors, unsigned ones as
``u8``, the outputs int16), a Conv's Relu / Relu6 and a Gemm's bias folded into the
kernel nodes (src/fuse8.py).

Gates: the scheduler's simulation equals ``onnx_i8``'s 8-bit run bit for bit (tiny CNNs
with unsigned and signed tensors, a residual Add + Relu, MaxPool, AveragePool,
GlobalAveragePool, Flatten, a depthwise and a strided Conv, a Gemm with its bias); the
generated C on the software 8-bit kernels (test/host_emu.py) equals the simulation; what
ConvKernel8 cannot express is refused.

As test_matmul8.py: the 8-bit tests run in a process started with
``AXI_PLATFORM=kv260_i8`` (``TestUnderThe8BitPlatform`` starts it)."""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import onnx.helper as oh
from onnx import TensorProto as TP
from onnx import numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "demo", "image_classification", "scripts"))

import host_emu  # noqa: E402
from src import platform_config  # noqa: E402

ON_I8 = platform_config.is_i8()
vi = oh.make_tensor_value_info


def _init(name, a):
    return numpy_helper.from_array(np.asarray(a, np.float32), name)


def _conv_w(rng, o, c, k, scale=None):
    return rng.standard_normal((o, c, k, k)) * (scale or 1.0 / np.sqrt(c * k * k)) * rng.uniform(0.5, 2.0, (o, 1, 1, 1))


def tiny_resnet(seed=0, c=8, hw=16, classes=10, relu6=False, stem7=False):
    """Conv 3x3 (``stem7``: 7x7 stride 2, ResNet's stem) + Relu -> MaxPool 2x2 -> Conv 3x3
    (signed) + the pool output -> Relu -> depthwise 3x3 + Relu -> Conv 3x3 stride 2 + Relu ->
    AveragePool 2x2 -> GAP -> Flatten -> Gemm (transB, bias)."""
    rng = np.random.default_rng(seed)
    act = (lambda i, o: oh.make_node("Clip", [i, "c_lo", "c_hi"], [o])) if relu6 else \
        (lambda i, o: oh.make_node("Relu", [i], [o]))
    nodes = [
        oh.make_node("Conv", ["X", "w1", "b1"], ["t1"], kernel_shape=[7, 7], strides=[2, 2], pads=[3, 3, 3, 3],
                     name="c1") if stem7 else
        oh.make_node("Conv", ["X", "w1", "b1"], ["t1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="c1"),
        act("t1", "r1"),
        oh.make_node("MaxPool", ["r1"], ["p1"], kernel_shape=[2, 2], strides=[2, 2], name="mp"),
        oh.make_node("Conv", ["p1", "w2", "b2"], ["t2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name="c2"),
        oh.make_node("Add", ["p1", "t2"], ["s1"], name="add"),
        oh.make_node("Relu", ["s1"], ["r2"]),
        oh.make_node("Conv", ["r2", "w3", "b3"], ["t3"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=c,
                     name="dw"),
        act("t3", "r3"),
        oh.make_node("Conv", ["r3", "w4", "b4"], ["t4"], kernel_shape=[3, 3], strides=[2, 2],
                     pads=[1, 1, 1, 1], name="c4"),
        oh.make_node("Relu", ["t4"], ["r4"]),
        oh.make_node("AveragePool", ["r4"], ["a4"], kernel_shape=[2, 2], strides=[2, 2], name="ap"),
        oh.make_node("GlobalAveragePool", ["a4"], ["g"], name="gap"),
        oh.make_node("Flatten", ["g"], ["f"], axis=1),
        oh.make_node("Gemm", ["f", "w5", "b5"], ["Y"], transB=1, name="fc"),
    ]
    c4 = 2 * c
    inits = [_init("w1", _conv_w(rng, c, 3, 7 if stem7 else 3)), _init("b1", rng.standard_normal(c) * 0.1),
             _init("w2", _conv_w(rng, c, c, 3)), _init("b2", rng.standard_normal(c) * 0.1),
             _init("w3", _conv_w(rng, c, 1, 3)), _init("b3", rng.standard_normal(c) * 0.1),
             _init("w4", _conv_w(rng, c4, c, 3)), _init("b4", rng.standard_normal(c4) * 0.1),
             _init("w5", rng.standard_normal((classes, c4)) / np.sqrt(c4)),
             _init("b5", rng.standard_normal(classes) * 0.1)]
    if relu6:
        inits += [_init("c_lo", np.float32(0.0)), _init("c_hi", np.float32(6.0))]
    g = oh.make_graph(nodes, "tiny_resnet", [vi("X", TP.FLOAT, [1, 3, hw, hw])],
                      [vi("Y", TP.FLOAT, [1, classes])], initializer=inits)
    mo = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)])
    mo.ir_version = 8
    return mo


def _study(mo, policy="i8", signed_input=False, n_cal=4, seed=1):
    """(onnx_i8 Graph, formats, the annotated model) calibrated on random inputs."""
    import onnx_i8 as oi
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "m.onnx")
        import onnx
        onnx.save(mo, p)
        g = oi.Graph(p)
        rng = np.random.default_rng(seed)
        shape = [d.dim_value for d in mo.graph.input[0].type.tensor_type.shape.dim]

        def sample():
            return rng.standard_normal(shape) if signed_input else rng.uniform(0.0, 1.0, shape)
        fm = oi.calibrate(g, [{g.inputs[0]: sample()} for _ in range(n_cal)], **oi.policy_options(policy))
        return g, fm, oi.annotate(p, fm), sample


class TestCnn8(unittest.TestCase):

    def _check(self, mo, signed_input=False, n=3, **kw):
        """The scheduler's simulation == onnx_i8.run_i8 on n random inputs; returns the graph."""
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        g8, fm, ann, sample = _study(mo, signed_input=signed_input)
        og = OnnxGraph(ann, **kw)
        cg = CodeGenerator(og, model_path="cnn8.onnx")
        xn = g8.inputs[0]
        for i in range(n):
            tr = {}
            want = g8.run_i8({xn: sample()}, fm, trace=tr)[0]
            got = cg.simulate({xn: tr[xn].v})[g8.outputs[0]]
            np.testing.assert_array_equal(np.asarray(got).reshape(want.shape), want, err_msg=f"input {i}")
        return og, cg, fm

    def test_tiny_resnet_unsigned_input(self):
        from src.nodes import ConvNode, MatmulNode, ScheduledNode
        og, _cg, fm = self._check(tiny_resnet())
        convs = [s for s in og.nodes if isinstance(s, ConvNode)]
        self.assertEqual([s.act8 for s in convs if getattr(s, "act8", None)], ["relu"] * 3)
        self.assertTrue(all(s.k8 for s in convs))
        mm, = [s for s in og.nodes if isinstance(s, MatmulNode)]
        self.assertIsNotNone(mm.mm8_bias)
        self.assertTrue(mm.mm8_au and not mm.mm8_cu)
        add, = [s for s in og.nodes if type(s) is ScheduledNode]
        self.assertTrue(add.k8 and add.vop8_u[2])                        # the Relu: an unsigned output
        self.assertTrue(fm["X"].unsigned and not fm["t2"].unsigned)

    def test_tiny_resnet_signed_input(self):
        self._check(tiny_resnet(seed=3), signed_input=True)

    def test_s2d_stem(self):
        """The stem rewrite (s2d_stem: SpaceToDepth + a 4x4 conv) is exact: the int8 bytes
        reordered on the host, the conv's weights encoded as the 7x7 one's."""
        from src.nodes import SpaceToDepthNode
        for signed in (False, True):
            og, cg, _fm = self._check(tiny_resnet(seed=11, hw=32, stem7=True), signed_input=signed,
                                      s2d_stem=True, fuse_act=True)
            s2d, = [s for s in og.nodes if isinstance(s, SpaceToDepthNode)]
            self.assertEqual((s2d.output.dma, s2d.output.u8), ("i8", not signed))
        self.assertIn("const int8_t *s = src", cg.generate_source())
        if host_emu.which_cc():
            with tempfile.TemporaryDirectory() as td:
                rc, out = host_emu.build_and_run(cg, td, incoherent=True)
            self.assertEqual(rc, 0, out[-3000:])
            self.assertIn("test_inference PASSED", out)

    def test_tiny_resnet_relu6(self):
        """A Relu6 folds where the unsigned output's saturation reaches 6 first (f >= 6: r1 at
        2^-7 here); r3 at 2^-5 stays a VectorOPKernel8 clamp at 6 * 2^5 after the Conv's unsigned
        output — the study's clip-then-round either way, bit for bit."""
        import json
        from src.graph import OnnxGraph
        from src.nodes import ConvNode, ScheduledNode
        mo = tiny_resnet(seed=5, relu6=True)
        _g8, fm, ann, _s = _study(mo)
        self.assertEqual((fm["r1"].f, fm["r3"].f), (7, 5))
        og, _cg, _fm = self._check(mo)
        self.assertEqual(og.fuse8_counts["relu6_on_vop"], 1)
        clip, = [s for s in og.nodes if type(s) is ScheduledNode and s.inputs[0].onnx_name == "t3"]
        self.assertTrue(clip.k8 and clip.vop8_u == (True, False, True) and clip.vop8_hi == 6 * 2 ** 5)
        meta = json.loads(next(p.value for p in ann.metadata_props if p.key == "axi.numeric"))
        meta["exp"]["r3"] = 6                       # the saturation at 255 / 64 < 6: the Relu6 folds
        for p in ann.metadata_props:
            if p.key == "axi.numeric":
                p.value = json.dumps(meta)
        og = OnnxGraph(ann)
        self.assertEqual(sorted(s.act8 for s in og.nodes if isinstance(s, ConvNode) and getattr(s, "act8", None)),
                         ["relu", "relu6", "relu6"])

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulation(self):
        """The generated C on the software 8-bit kernels == the simulation (ramp input)."""
        _g8, _fm, ann, _s = _study(tiny_resnet(seed=7))
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        cg = CodeGenerator(OnnxGraph(ann), model_path="cnn8.onnx")
        src = cg.generate_source()
        for f in ("run_conv8(", "run_matmul8(", "run_op8(", "run_pool8("):
            self.assertIn(f, src)
        self.assertIn("(uint32_t)(-16384)", src)                          # an unsigned x's xpad
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(cg, td, incoherent=True)
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("test_inference PASSED", out)

    def test_refusals(self):
        """A Relu into a signed int8 output, and an unsigned tensor a node cannot handle."""
        import json
        from src.conv8 import Conv8Error
        from src.fuse8 import Fuse8Error
        from src.graph import OnnxGraph
        _g8, _fm, ann, _s = _study(tiny_resnet(seed=9))
        meta = json.loads(next(p.value for p in ann.metadata_props if p.key == "axi.numeric"))
        m2 = dict(meta, u8=[t for t in meta["u8"] if t != "r1"])           # r1 signed: its Relu cannot fold
        for p in ann.metadata_props:
            if p.key == "axi.numeric":
                p.value = json.dumps(m2)
        with self.assertRaises(Conv8Error):
            OnnxGraph(ann)
        x = oh.make_node("Flatten", ["X"], ["Y"], axis=1)                    # an unsigned alias of a signed one
        g = oh.make_graph([x], "t", [vi("X", TP.FLOAT, [1, 2, 4, 4])], [vi("Y", TP.FLOAT, [1, 32])])
        mo = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)])
        mo.ir_version = 8
        mo.metadata_props.add(key="axi.numeric", value=json.dumps(
            {"exp": {"X": 6, "Y": 6}, "dma": {"X": "i8", "Y": "i8"}, "u8": ["X"]}))
        with self.assertRaisesRegex(Fuse8Error, "both be unsigned"):
            OnnxGraph(mo)


if not ON_I8:
    del TestCnn8


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(HERE, ".."), env=env, capture_output=True, text=True, timeout=1800)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("6 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
