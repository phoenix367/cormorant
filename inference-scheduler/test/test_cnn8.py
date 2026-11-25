# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""CNNs on the 8-bit platform as the study computes them (doc/plans/INT8_PLAN.md §11.7):
the formats of ``demo/image_classification/scripts/onnx_i8.py``'s calibration in the ONNX
model's ``axi.numeric`` (``onnx_i8.annotate``: static int8 tensors, unsigned ones as
``u8``, the outputs int16), a Conv's Relu / Relu6 folded into the kernel node, a one-row
Gemm a ConvKernel8 conv (src/fuse8.py; no MatmulKernel8, INT8_PLAN §11.9).

Gates: the scheduler's simulation equals ``onnx_i8``'s 8-bit run bit for bit (tiny CNNs
with unsigned and signed tensors, a residual Add + Relu, MaxPool, AveragePool,
GlobalAveragePool, Flatten, a depthwise and a strided Conv, a Gemm with its bias); the
generated C on the software 8-bit kernels (test/host_emu.py) equals the simulation; what
ConvKernel8 cannot express is refused.

As test_conv8.py: the 8-bit tests run in a process started with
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


def tiny_yolo(seed=0, c=8, hw=32, stem6=False):
    """YOLOv5's pattern: Conv -> x * Sigmoid(x) (SiLU) everywhere; a C3-like split into two
    convs, a residual Add, a channel Concat; SPPF's MaxPool 5x5; a nearest x2 Resize and a
    Concat with an earlier map; three heads.  ``stem6``: the 6x6 stride-2 stem."""
    rng = np.random.default_rng(seed)
    nodes, inits = [], []

    def conv(x, y, ci, co, k=1, s=1, silu=True):
        w, b = f"{y}_w", f"{y}_b"
        inits.extend([_init(w, _conv_w(rng, co, ci, k)), _init(b, rng.standard_normal(co) * 0.1)])
        p = (k - 1) // 2 if k != 6 else 2
        out = f"{y}_c" if silu else y
        nodes.append(oh.make_node("Conv", [x, w, b], [out], kernel_shape=[k, k], strides=[s, s],
                                  pads=[p] * 4, name=y))
        if silu:
            nodes.append(oh.make_node("Sigmoid", [out], [f"{y}_sg"]))
            nodes.append(oh.make_node("Mul", [out, f"{y}_sg"], [y]))
        return y
    x0 = conv("X", "stem", 3, c, 6 if stem6 else 3, 2 if stem6 else 1)
    a = conv(x0, "c3a", c, c // 2)
    b = conv(x0, "c3b", c, c // 2)
    m = conv(conv(a, "bt1", c // 2, c // 2), "bt2", c // 2, c // 2, k=3)
    nodes.append(oh.make_node("Add", [a, m], ["res"], name="res"))
    nodes.append(oh.make_node("Concat", ["res", b], ["cat"], axis=1, name="cat"))
    y1 = conv("cat", "c3o", c, c)
    d = conv(y1, "down", c, 2 * c, k=3, s=2)
    nodes.append(oh.make_node("MaxPool", [d], ["mp"], kernel_shape=[5, 5], strides=[1, 1], pads=[2] * 4,
                              name="sppf"))
    up = conv("mp", "lat", 2 * c, c)
    inits.append(_init("rs_scales", np.array([1.0, 1.0, 2.0, 2.0], np.float32)))
    nodes.append(oh.make_node("Resize", [up, "", "rs_scales"], ["up"], mode="nearest",
                              coordinate_transformation_mode="asymmetric", nearest_mode="floor", name="up"))
    nodes.append(oh.make_node("Concat", ["up", y1], ["cat2"], axis=1, name="cat2"))
    f = conv("cat2", "fuse", 2 * c, c, k=3)
    h = hw // (2 if stem6 else 1)
    outs = []
    for i, (src, ci) in enumerate(((f, c), ("mp", 2 * c), (y1, c))):
        outs.append(conv(src, f"head{i}", ci, 9, silu=False))
    sh = {0: [1, 9, h, h], 1: [1, 9, h // 2, h // 2], 2: [1, 9, h, h]}
    g = oh.make_graph(nodes, "tiny_yolo", [vi("X", TP.FLOAT, [1, 3, hw, hw])],
                      [vi(o, TP.FLOAT, sh[i]) for i, o in enumerate(outs)], initializer=inits)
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

    def _check(self, mo, signed_input=False, n=3, policy="i8", **kw):
        """The scheduler's simulation == onnx_i8.run_i8 on n random inputs (every output);
        returns the graph."""
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        g8, fm, ann, sample = _study(mo, policy=policy, signed_input=signed_input)
        og = OnnxGraph(ann, **kw)
        cg = CodeGenerator(og, model_path="cnn8.onnx")
        xn = g8.inputs[0]
        for i in range(n):
            tr = {}
            wants = g8.run_i8({xn: sample()}, fm, trace=tr)
            got = cg.simulate({xn: tr[xn].v})
            for o, want in zip(g8.outputs, wants, strict=True):
                np.testing.assert_array_equal(np.asarray(got[o]).reshape(want.shape), want,
                                              err_msg=f"input {i}, output {o}")
        return og, cg, fm

    def test_tiny_resnet_unsigned_input(self):
        from src.nodes import ConvNode, MatmulNode, ScheduledNode
        og, _cg, fm = self._check(tiny_resnet())
        convs = [s for s in og.nodes if isinstance(s, ConvNode)]
        self.assertEqual([s.act8 for s in convs if getattr(s, "act8", None)], ["relu"] * 3)
        self.assertTrue(all(s.k8 for s in convs))
        self.assertFalse(any(isinstance(s, MatmulNode) for s in og.nodes))     # no MatmulKernel8 (§11.9)
        fc = convs[-1]                                                          # the Gemm: a 1 x 1 conv
        self.assertEqual((og.gemm_conv8_count, fc.in_h, fc.in_w, fc.out_h, fc.out_w), (1, 1, 1, 1, 1))
        self.assertTrue(fc.cv8_xu and not fc.cv8_yu and fc.output.dma is None)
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

    def test_tiny_yolo(self):
        """YOLOv5's policy without blocks (i8+a16+in16): the int16 input into the first conv,
        every conv's output int16 into its SiLU, which VectorOPKernel8's table mode writes as
        static int8 (int8_spec.act8); the int8 Add, MaxPool, Concat (in place) and Resize."""
        from src.nodes import ConvNode, ScheduledNode
        from src.host_nodes import ConcatNode, ResizeNode
        for stem6 in (False, True):
            og, cg, fm = self._check(tiny_yolo(seed=13, stem6=stem6), signed_input=False,
                                     policy="i8+a16+in16", s2d_stem=True, fuse_act=True)
            acts = [s for s in og.nodes if getattr(s, "act8", False)]
            self.assertEqual(len(acts), 9)
            self.assertTrue(all(s.inputs[0].dma is None and s.output.dma == "i8" for s in acts))
            convs = [s for s in og.nodes if isinstance(s, ConvNode)]
            self.assertTrue(all(s.k8 and s.output.dma is None for s in convs))     # int16 y (a16)
            self.assertEqual(convs[0].inputs[0].dma, None)                          # int16 x (in16)
            self.assertTrue(any(isinstance(s, ResizeNode) for s in og.nodes))
            self.assertEqual(len([s for s in og.nodes if isinstance(s, ConcatNode)]), 2)
            self.assertTrue(any(type(s) is ScheduledNode and s.k8 and not getattr(s, "act8", False)
                                for s in og.nodes))                                  # the int8 Add
        src = cg.generate_source()
        for f in ("run_act8(", "host_copy_nd8(", "run_pool8("):
            self.assertIn(f, src)
        if host_emu.which_cc():
            with tempfile.TemporaryDirectory() as td:
                rc, out = host_emu.build_and_run(cg, td, incoherent=True)
            self.assertEqual(rc, 0, out[-3000:])
            self.assertIn("test_inference PASSED", out)

    def test_cli(self):
        """inference_scheduler.py on the 8-bit platform (no MatmulKernel8 in its registry): a
        project of the annotated model, its drivers the 8-bit ones."""
        import inference_scheduler as cli
        _g8, _fm, ann, _s = _study(tiny_resnet(seed=17))
        import onnx
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "m.onnx")
            onnx.save(ann, p)
            self.assertEqual(cli.main([p, "--out-dir", os.path.join(td, "out")]), 0)
            src = open(os.path.join(td, "out", "src", "inference.c")).read()
        self.assertIn('#include "xconvkernel8.h"', src)
        for k in ("XMatmulkernel", "xmatmulkernel", "run_matmul"):
            self.assertNotIn(k, src)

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
        for f in ("run_conv8(", "run_op8(", "run_pool8("):
            self.assertIn(f, src)
        self.assertNotIn("matmul8", src)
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
        self.assertIn("8 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
