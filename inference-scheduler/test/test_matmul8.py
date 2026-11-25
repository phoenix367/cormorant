# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""MatMuls on MatmulKernel8, the 8-bit platform (src/matmul8.py,
doc/plans/INT8_PLAN.md §11.3 step 2.1): W8A16 — int16 A at one exponent, int8
weights per output column, int16 C.

The hardware bounds are resolved at import (``_matmul_hw_config``), so the
8-bit platform's tests run in a process started with ``AXI_PLATFORM=kv260_i8``:
under the default platform, ``TestUnderThe8BitPlatform`` runs this file again
in such a subprocess.  Gates: the scheduler's simulation equals int8_spec
computed from the float weights; the generated C on the software MatmulKernel8
(test/host_emu.py, the testbench oracle's port) equals the simulation."""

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


def _model(n, k, m, e_a=10, f_out=None, seed=0, a_batch=(), a_exp=None, dma=None):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1 / np.sqrt(k), (k, m)).astype(np.float32)
    g = oh.make_graph([oh.make_node("MatMul", ["A", "W"], ["Y"])], "t",
                      [oh.make_tensor_value_info("A", TP.FLOAT, [*a_batch, n, k])],
                      [oh.make_tensor_value_info("Y", TP.FLOAT, [*a_batch, n, m])],
                      initializer=[oh.make_tensor("W", TP.FLOAT, w.shape, w.flatten())])
    mo = oh.make_model(g, opset_imports=[oh.make_opsetid("", 17)])
    mo.ir_version = 8
    fo = f_out if f_out is not None else [int(v) for v in rng.integers(7, 10, m)]
    p = mo.metadata_props.add()
    p.key = numeric.METADATA_KEY
    meta = {"exp": {"A": e_a if a_exp is None else a_exp, "Y": fo}}
    if dma:
        meta["dma"] = dma
    p.value = json.dumps(meta)
    return mo, w, np.asarray(fo, np.int64)


class TestMatmul8(unittest.TestCase):
    def _graph(self, *a, gemv="auto", gemv_kw=None, **kw):
        from src.graph import OnnxGraph
        mo, w, fo = _model(*a, **kw)
        g = OnnxGraph(mo, matmul_gemv=gemv, matmul_gemv_kw=gemv_kw)
        sn, = [s for s in g.nodes if type(s).__name__ == "MatmulNode"]
        return g, sn, w, fo

    def test_node(self):
        g, sn, w, fo = self._graph(1, 256, 96)
        self.assertEqual(sn.fmt8, 6)                       # A int16, C int16
        self.assertEqual([t.onnx_name for t in sn.inputs], ["A", "W", "Y__mm8_p"])
        self.assertEqual(sn.gemv_kw, 1)                    # one row: the GEMV
        g8, sn8, *_ = self._graph(8, 128, 80)
        self.assertTrue(sn8.b_packed and sn8.gemv_kw == 0)  # tiles of 64 columns
        self.assertEqual(sn8.inputs[1].packed_data.size, 128 * 128 // 2)

    def test_simulation_is_the_spec(self):
        from src.codegen import CodeGenerator
        for n, k, m, batch in ((1, 256, 96, ()), (8, 128, 80, ()), (3, 64, 40, (2,))):
            g, sn, w, fo = self._graph(n, k, m, a_batch=batch, seed=k)
            rng = np.random.default_rng(1)
            x16 = rng.integers(-32768, 32768, (*batch, n, k))
            got = CodeGenerator(g, model_path="t.onnx").simulate({"A": x16 / 2.0 ** 10})["Y"]
            wq, fw = s8.encode_weights(w.astype(np.float64), axis=1)
            acc, gg = s8.matmul_w8a16(x16.reshape(-1, k), 10, np.asarray(wq), np.asarray(fw), clamp=True)
            want = s8.requant(acc, gg[None, :], fo[None, :], -32768, 32767) / 2.0 ** fo[None, :]
            np.testing.assert_array_equal(np.asarray(got).reshape(-1, m), want)

    def test_int8_simulation_is_the_spec(self):
        """int8 A (static: x 2^7, int8_spec.matmul) into int8 C ([-128, 127])."""
        from src.codegen import CodeGenerator
        g, sn, w, fo = self._graph(3, 64, 40, e_a=4, f_out=[3] * 40, dma={"A": "i8", "Y": "i8"})
        self.assertEqual(sn.fmt8, 0)
        xq = np.random.default_rng(2).integers(-128, 128, (3, 64))
        got = CodeGenerator(g, model_path="t.onnx").simulate({"A": xq / 2.0 ** 4})["Y"]
        wq, fw = s8.encode_weights(w.astype(np.float64), axis=1)
        acc, gg = s8.matmul(xq, 4, 0, np.asarray(wq), np.asarray(fw))
        np.testing.assert_array_equal(np.asarray(got), s8.requant(acc, gg[None, :], 3) / 8.0)

    def test_records_and_image(self):
        g, sn, w, fo = self._graph(1, 128, 48, gemv="always", gemv_kw={"W": 4})
        self.assertEqual(sn.gemv_kw, 4)
        p = np.round(np.asarray(sn.inputs[2].data, np.float64) * 256).astype("<i2").tobytes()
        rec = np.frombuffer(p, np.uint8).reshape(48, 8)
        self.assertTrue((rec[:, :4] == 0).all())                       # no bias
        np.testing.assert_array_equal(rec[:, 4], sn.mm8_shift)
        wq, fw = s8.encode_weights(w.astype(np.float64), axis=1)
        np.testing.assert_array_equal(sn.mm8_shift, 10 + np.asarray(fw) - fo)

    def test_errors(self):
        from src.nodes import SchedulerError
        with self.assertRaisesRegex(SchedulerError, "one exponent"):
            self._graph(1, 64, 16, a_exp=[10] * 32 + [11] * 32)
        with self.assertRaisesRegex(SchedulerError, "outside"):
            self._graph(1, 64, 16, f_out=[40] * 16)                    # a negative shift

    @unittest.skipUnless(shutil.which("cc"), "needs cc")
    def test_host_emulation(self):
        """The generated C on the software MatmulKernel8 == the simulation:
        GEMV (row-major and images), tiles of 64, batches, ragged rows."""
        import host_emu
        from src.codegen import CodeGenerator
        cases = [((1, 256, 96), {}), ((8, 128, 80), {}), ((5, 64, 130), {"gemv": "off"}),
                 ((1, 128, 48), {"gemv": "always", "gemv_kw": {"W": 4}}),
                 ((1, 128, 64), {"gemv": "always", "gemv_kw": {"W": 8}}),
                 ((3, 64, 40), {"a_batch": (2,)}), ((2, 96, 24), {"a_batch": (3,), "gemv": "off"}),
                 # int8 tensors: A, C, both with an odd byte count (a pad byte in the last word)
                 ((4, 64, 48), {"e_a": 4, "f_out": [8] * 48, "dma": {"A": "i8"}}),
                 ((1, 64, 48), {"f_out": [3] * 48, "dma": {"Y": "i8"}}),
                 ((3, 64, 47), {"e_a": 4, "f_out": [2] * 47, "dma": {"A": "i8", "Y": "i8"}})]
        for (n, k, m), kw in cases:
            with self.subTest(n=n, k=k, m=m, **{k_: str(v) for k_, v in kw.items()}):
                g, *_ = self._graph(n, k, m, seed=n + k + m, **kw)
                cg = CodeGenerator(g, model_path=f"mm8_{n}_{k}_{m}.onnx")
                src = cg.generate_source()
                self.assertIn('#include "xmatmulkernel8.h"', src)
                self.assertIn("run_matmul8(", src)
                self.assertNotIn("XMatmulkernel_Set_", src)
                with tempfile.TemporaryDirectory() as td:
                    rc, out = host_emu.build_and_run(cg, td)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertIn("test_inference PASSED", out)


if not ON_I8:
    # under another platform only the runner below is collected (not 5 skips)
    del TestMatmul8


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
