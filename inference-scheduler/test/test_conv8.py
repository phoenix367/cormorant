# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Convolutions on ConvKernel8, the 8-bit platform (src/conv8.py,
doc/plans/INT8_PLAN.md §11.3 step 2.2a): W8A16 — int16 x at one exponent, int8
weights per output channel, the conv's bias at the accumulator's grid, int16 y.

As test_matmul8.py: the 8-bit tests run in a process started with
``AXI_PLATFORM=kv260_i8`` (``TestUnderThe8BitPlatform`` starts it).  Gates: the
simulation equals int8_spec (im2col + matmul_w8a16 + requant, as ConvKernel8's
fixtures compute it); the weight image is the fixture generator's; the
generated C on the software ConvKernel8 (test/host_emu.py, the testbench
oracle's port) equals the simulation."""

import importlib.util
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
_REPO = os.path.join(os.path.dirname(__file__), "..", "..")


def _model(n, c, h, w, m, k, s=1, p=0, d=1, group=1, bias=True, e_x=10, seed=0, x_chexp=None):
    rng = np.random.default_rng(seed)
    cw = 1 if group > 1 else c
    W = rng.normal(0, 1 / np.sqrt(cw * k * k), (m, cw, k, k)).astype(np.float32)
    B = rng.normal(0, 0.3, m).astype(np.float32)
    oh_ = (h + 2 * p - d * (k - 1) - 1) // s + 1
    ow_ = (w + 2 * p - d * (k - 1) - 1) // s + 1
    node = oh.make_node("Conv", ["X", "W"] + (["B"] if bias else []), ["Y"], kernel_shape=[k, k],
                        strides=[s, s], pads=[p, p, p, p], dilations=[d, d], group=group)
    inits = [oh.make_tensor("W", TP.FLOAT, W.shape, W.flatten())]
    if bias:
        inits.append(oh.make_tensor("B", TP.FLOAT, B.shape, B.flatten()))
    g = oh.make_graph([node], "t", [oh.make_tensor_value_info("X", TP.FLOAT, [n, c, h, w])],
                      [oh.make_tensor_value_info("Y", TP.FLOAT, [n, m, oh_, ow_])], initializer=inits)
    mo = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)])
    mo.ir_version = 8
    fo = [int(v) for v in rng.integers(7, 10, m)]
    meta = {"exp": {} if x_chexp else {"X": e_x}, "chexp": {"Y": fo}}
    if x_chexp:
        meta["chexp"]["X"] = x_chexp
    pr = mo.metadata_props.add()
    pr.key = numeric.METADATA_KEY
    pr.value = json.dumps(meta)
    return mo, W, (B if bias else None), np.asarray(fo, np.int64)


def _im2col(a, kh, kw, sh, sw, dh, dw, pt, pl, oh_, ow_):
    n, c, h, w = a.shape
    out = np.zeros((n, oh_, ow_, kh, kw, c), dtype=a.dtype)
    for i in range(kh):
        for j in range(kw):
            for y in range(oh_):
                for x in range(ow_):
                    ih, iw = y * sh - pt + i * dh, x * sw - pl + j * dw
                    if 0 <= ih < h and 0 <= iw < w:
                        out[:, y, x, i, j, :] = a[:, :, ih, iw]
    return out


class TestConv8(unittest.TestCase):
    CASES = [dict(n=1, c=16, h=8, w=8, m=24, k=3, p=1), dict(n=1, c=20, h=7, w=9, m=16, k=3, p=1),
             dict(n=1, c=32, h=9, w=9, m=32, k=3, s=2, p=1, group=32),
             dict(n=1, c=24, h=6, w=6, m=40, k=1, bias=False),
             dict(n=2, c=16, h=10, w=10, m=16, k=3, p=2, d=2)]

    def _graph(self, **kw):
        from src.graph import OnnxGraph
        mo, W, B, fo = _model(**kw)
        g = OnnxGraph(mo)
        sn, = [s for s in g.nodes if type(s).__name__ == "ConvNode"]
        return g, sn, W, B, fo

    def test_simulation_is_the_spec(self):
        from src.codegen import CodeGenerator
        for i, cs in enumerate(self.CASES):
            with self.subTest(**cs):
                g, sn, W, B, fo = self._graph(seed=i, **cs)
                rng = np.random.default_rng(10 + i)
                x16 = rng.integers(-32768, 32768, (cs["n"], cs["c"], cs["h"], cs["w"]))
                got = np.asarray(CodeGenerator(g, model_path="t.onnx").simulate({"X": x16 / 2.0 ** 10})["Y"])
                wq, fw = s8.encode_weights(W.astype(np.float64), axis=0)
                wq, fw = np.asarray(wq), np.asarray(fw)
                gg = 10 + fw
                bias = s8.bias_raw(B.astype(np.float64), gg) if B is not None else np.zeros(cs["m"], np.int64)
                k, st, pd, dl = cs["k"], cs.get("s", 1), cs.get("p", 0), cs.get("d", 1)
                oh_, ow_ = got.shape[2:]
                cols = _im2col(x16, k, k, st, st, dl, dl, pd, pd, oh_, ow_)
                if cs.get("group", 1) > 1:
                    acc = s8.wrap(np.einsum("nyxabc,cab->ncyx", cols, wq.reshape(cs["m"], k, k))
                                  + bias[None, :, None, None])
                else:
                    kk = cols.reshape(-1, k * k * cs["c"])
                    wk = wq.transpose(2, 3, 1, 0).reshape(k * k * cs["c"], cs["m"])
                    acc, _ = s8.matmul_w8a16(kk, 10, wk, fw, bias_acc=bias)
                    acc = acc.reshape(cs["n"], oh_, ow_, cs["m"]).transpose(0, 3, 1, 2)
                want = s8.requant(acc, gg[None, :, None, None], fo[None, :, None, None], -32768, 32767)
                np.testing.assert_array_equal(got, want / 2.0 ** fo[None, :, None, None])

    def test_weight_image_is_the_fixtures(self):
        spec = importlib.util.spec_from_file_location(
            "cv8_gen", os.path.join(_REPO, "kernels", "conv_i8_rtl", "scripts", "gen_fixtures.py"))
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        from src.conv8 import w_image
        rng = np.random.default_rng(5)
        for shape, dw in (((24, 20, 3, 3), False), ((32, 1, 3, 3), True), ((40, 24, 1, 1), False)):
            wq = rng.integers(-127, 128, shape)
            self.assertEqual(w_image(wq, dw), gen.w_image(wq, dw, shape[2], shape[3]).tobytes())

    def test_records(self):
        g, sn, W, B, fo = self._graph(**self.CASES[0])
        p = np.round(np.asarray(sn.inputs[2].data, np.float64) * 256).astype("<i2").tobytes()
        rec = np.frombuffer(p, np.uint8).reshape(-1, 8)
        _, fw = s8.encode_weights(W.astype(np.float64), axis=0)
        np.testing.assert_array_equal(rec[:, 4], 10 + np.asarray(fw) - fo)
        np.testing.assert_array_equal(rec[:, :4].copy().view("<i4").reshape(-1),
                                      s8.bias_raw(B.astype(np.float64), 10 + np.asarray(fw)))
        self.assertEqual([t.onnx_name for t in sn.inputs], ["X", "W", "Y__cv8_p"])

    def test_errors(self):
        from src.nodes import SchedulerError
        with self.assertRaisesRegex(SchedulerError, "one exponent"):
            self._graph(n=1, c=16, h=4, w=4, m=16, k=1, x_chexp=[10] * 8 + [11] * 8)

    @unittest.skipUnless(shutil.which("cc"), "needs cc")
    def test_host_emulation(self):
        import host_emu
        from src.codegen import CodeGenerator
        for i, cs in enumerate(self.CASES):
            with self.subTest(**cs):
                g, *_ = self._graph(seed=i, **cs)
                cg = CodeGenerator(g, model_path=f"cv8_{i}.onnx")
                src = cg.generate_source()
                self.assertIn('#include "xconvkernel8.h"', src)
                self.assertIn("run_conv8(", src)
                self.assertNotIn("XConvkernel_Set_", src)
                with tempfile.TemporaryDirectory() as td:
                    rc, out = host_emu.build_and_run(cg, td)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertIn("test_inference PASSED", out)


if not ON_I8:
    # under another platform only the runner below is collected
    del TestConv8


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=1800)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("5 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
