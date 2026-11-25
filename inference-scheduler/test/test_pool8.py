# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""PoolingKernel8 on the 8-bit platform (src/pool8.py, doc/plans/INT8_PLAN.md §11.3
step 2.4): the Q8.8 MAX / AVG under the 8-bit driver's names, the int8 mode on int8
tensors, Lp refused.

As test_matmul8.py: the 8-bit tests run in a process started with
``AXI_PLATFORM=kv260_i8`` (``TestUnderThe8BitPlatform`` starts it).  Gates: the
int8 mode's simulation equals the float computation (the largest tap; the mean
rounded half to even into the output's format, as kernels/pool_i8_rtl's fixtures
assert); the generated C on the software PoolingKernel8 (test/host_emu.py) equals
the simulation."""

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


def _model(node, xs, ys, meta=None):
    g = oh.make_graph([node], "t", [vi("X", TP.FLOAT, xs)], [vi("Y", TP.FLOAT, ys)])
    mo = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)])
    mo.ir_version = 8
    if meta:
        p = mo.metadata_props.add()
        p.key = numeric.METADATA_KEY
        p.value = json.dumps(meta)
    return mo


def _i8(fi, fo):
    return {"exp": {"X": fi, "Y": fo}, "dma": {"X": "i8", "Y": "i8"}}


def _cases():
    max3 = oh.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
    avg3 = oh.make_node("AveragePool", ["X"], ["Y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    gap = oh.make_node("GlobalAveragePool", ["X"], ["Y"])
    return {
        "q88_max3s2": (_model(max3, [1, 16, 12, 12], [1, 16, 6, 6]), None),
        "q88_avg2s2": (_model(oh.make_node("AveragePool", ["X"], ["Y"], kernel_shape=[2, 2], strides=[2, 2]),
                              [1, 16, 12, 12], [1, 16, 6, 6]), None),
        "q88_avg3_cip": (_model(oh.make_node("AveragePool", ["X"], ["Y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                                             count_include_pad=1), [1, 8, 9, 9], [1, 8, 9, 9]), None),
        "q88_gap": (_model(gap, [1, 32, 7, 7], [1, 32, 1, 1]), None),
        "i8_max3s2": (_model(max3, [1, 16, 12, 12], [1, 16, 6, 6], _i8(4, 4)), (3, 2, 1, "max")),
        "i8_avg3_excl_sh2": (_model(avg3, [1, 8, 9, 9], [1, 8, 9, 9], _i8(4, 6)), (3, 1, 1, "avg")),
        "i8_gap_shm1": (_model(gap, [1, 32, 7, 7], [1, 32, 1, 1], _i8(5, 4)), (7, 1, 0, "avg")),
    }


def _float_pool(v, k, s, p, kind, fo):
    """the float semantics on the stored integers v [N, C, H, W]: the largest in-bounds
    tap, or the in-bounds taps' mean (padding excluded) at 2^fo rounded half to even."""
    n, c, h, w = v.shape
    oh_ = (h + 2 * p - k) // s + 1
    ow_ = (w + 2 * p - k) // s + 1
    y = np.zeros((n, c, oh_, ow_))
    for i in range(oh_):
        for j in range(ow_):
            taps = [v[:, :, a, b] for a in range(i * s - p, i * s - p + k) for b in range(j * s - p, j * s - p + k)
                    if 0 <= a < h and 0 <= b < w]
            y[:, :, i, j] = np.max(taps, axis=0) if kind == "max" else np.mean(taps, axis=0) * 2.0 ** fo
    return np.clip(s8.rne_float(y), -128, 127)


class TestPool8(unittest.TestCase):
    def test_int8_is_the_float_computation(self):
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        rng = np.random.default_rng(1)
        for name, (mo, geo) in _cases().items():
            if geo is None:
                continue
            with self.subTest(name=name):
                g = OnnxGraph(mo)
                sn = g.nodes[0]
                self.assertTrue(sn.k8)
                fi, fo = int(sn.inputs[0].exp), int(sn.output.exp)
                q = rng.integers(-128, 128, tuple(sn.inputs[0].shape))
                got = np.asarray(CodeGenerator(g, model_path="t.onnx").simulate({"X": q / 2.0 ** fi})["Y"])
                k, s, p, kind = geo
                want = _float_pool(q.astype(np.float64), k, s, p, kind, fo - fi)
                np.testing.assert_array_equal(got * 2.0 ** fo, want)

    def test_lp_refused(self):
        from src.graph import OnnxGraph
        from src.nodes import SchedulerError
        mo = _model(oh.make_node("LpPool", ["X"], ["Y"], kernel_shape=[2, 2], strides=[2, 2], p=2),
                    [1, 16, 12, 12], [1, 16, 6, 6])
        with self.assertRaisesRegex(SchedulerError, "no Lp"):
            OnnxGraph(mo)

    def test_int8_max_keeps_the_exponent(self):
        from src.graph import OnnxGraph
        from src.nodes import SchedulerError
        mo = _model(oh.make_node("MaxPool", ["X"], ["Y"], kernel_shape=[2, 2], strides=[2, 2]),
                    [1, 16, 8, 8], [1, 16, 4, 4], _i8(4, 5))
        with self.assertRaisesRegex(SchedulerError, "keeps the input's exponent"):
            OnnxGraph(mo)

    @unittest.skipUnless(shutil.which("cc"), "needs cc")
    def test_host_emulation(self):
        import host_emu
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        for name, (mo, geo) in _cases().items():
            with self.subTest(name=name):
                cg = CodeGenerator(OnnxGraph(mo), model_path=f"{name}.onnx")
                src = cg.generate_source()
                self.assertIn("run_pool8(" if geo else "run_pool(", src)
                self.assertNotIn("XPoolingkernel_", src)
                with tempfile.TemporaryDirectory() as td:
                    rc, out = host_emu.build_and_run(cg, td)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertIn("test_inference PASSED", out)


if not ON_I8:
    del TestPool8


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
