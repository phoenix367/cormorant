# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""SmolVLM's vision encoder on the 8-bit platform (doc/plans/INT8_PLAN.md §11.11 step 6;
src/vit.py ``i8``) on test_vit.py's tiny random ViT: every linear W8A16 on ConvKernel8 in
P4's roles (with the formats' w8eb the inputs but the pixels rounded into int8 blocks on load,
axi.numeric ablk), the attention prep on RowOpsKernel8 (q int16, the K / V caches int8 per
head), q.K^T and P.V on ConvKernel8 (src/attn8.py, static keys), the softmax on
VectorOPKernel8's unit (column mode, P at 2^-14).

Gates against the specification demo/chat/scripts/vlm_study.py VisionModel under the 8-bit
library's policy (vlm_study.VISION_W8, its formats from w8_vformats over the tiny model's
calibration), bit for bit: the image features of the simulation, with and without the blocked
inputs; the generated C on the software kernels (test/host_emu.py) equals the simulation.

As test_bert8.py: the 8-bit tests run in a process started with AXI_PLATFORM=kv260_i8
(``TestUnderThe8BitPlatform`` starts it); on the 16-bit platform the 8-bit encoder is refused."""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import host_emu  # noqa: E402
import test_vit as TV  # noqa: E402
import vlm_study as vs  # noqa: E402
from src import platform_config  # noqa: E402
from src.codegen import CodeGenerator  # noqa: E402
from src.graph import OnnxGraph  # noqa: E402
from src.vit import VisionFormats, VitConfig, VitFrontend, patches  # noqa: E402

ON_I8 = platform_config.is_i8()
BASE = "pow2+p12+vgelu+vsmx+rowops"            # the 16-bit policy the 8-bit one builds on


class Tiny8:
    """{policy: (config, weights, study model, frontend)} of the tiny ViT under the 8-bit
    library's policies (BASE + w8eb, BASE + w8): its formats from the tiny model's float and
    8-bit calibrations (vision_i8cal) through vlm_study.w8_vformats."""
    _cache = {}

    @classmethod
    def get(cls, mod="w8eb"):
        if mod not in cls._cache:
            W = TV.tiny_weights(0)
            Wv = {k[len("model."):]: v for k, v in W.items()}
            vc = vs.VCfg(TV.TINY_CFG["vision_config"])
            scale = TV.TINY_CFG["scale_factor"]
            KW = vs.kernel_weights(Wv, vc)
            vf = vs.VisionModel(Wv, KW, vc, scale, record_ch=True)
            vf.conn_k = TV.CONN_K
            ims = TV.images(4, 100)
            for im in ims:
                vf.forward(im)
            i8f = vs.vision_i8cal(Wv, KW, vc, scale, vf.stats.ch, ims)
            name = f"{BASE}+{mod}"
            pol = vs.vpolicy_spec(name)
            fmt = vs.w8_vformats(vs.make_vformats(pol, vf.stats.ch, KW, vc, scale), i8f, vc, Wv)
            vm = vs.VisionModel(Wv, KW, vc, scale, pol, fmt)
            vm.conn_k = TV.CONN_K
            cfg = VitConfig.from_dict(TV.TINY_CFG)
            fe = VitFrontend(cfg, W, VisionFormats(vs.formats_json(fmt, pol, name), cfg), name="vit8_tiny",
                             conn_k=TV.CONN_K, vsmx=True, rowops=True, i8=True)
            cls._cache[mod] = (cfg, W, vm, fe)
        return cls._cache[mod]


class TestVision8(unittest.TestCase):
    def test_partition(self):
        _cfg, _W, _vm, fe = Tiny8.get()
        g = OnnxGraph(fe.entry(), fuse_act=True, s2d_stem=True)
        kinds = [type(sn).__name__ for sn in g.nodes]
        L, H = 2, 4
        self.assertEqual(kinds.count("MatmulConvNode"), 1 + 6 * L + 2)        # pe, 6 a layer, 2 connector chunks
        self.assertEqual(kinds.count("MatmulNode"), 0)
        self.assertEqual(kinds.count("VitAttnPrepRoNode"), L)
        self.assertEqual(kinds.count("LlmAttnScores8Node"), L * H)
        self.assertEqual(kinds.count("VitAttnSoftmaxVopNode"), L * H)
        self.assertEqual(kinds.count("LlmAttnPV8Node"), L * H)
        self.assertEqual(kinds.count("VitGeluVopNode") + kinds.count("VitGeluNode"), L)
        self.assertEqual(len(g.numeric["ablk"]), 6 * L + 2)                    # every linear but the pe
        for sn in g.nodes:
            if type(sn).__name__ in ("LlmAttnScores8Node", "LlmAttnPV8Node"):
                self.assertTrue(sn.static and sn.C == 64)
        caches = [g.get_tensor(n) for n in ("vit.k", "vit.v")]
        self.assertTrue(len(caches) == 2 and all(t.dma == "i8" and t.is_state for t in caches))

    def test_simulation_equals_study(self):
        for mod in ("w8eb", "w8"):
            cfg, _W, vm, fe = Tiny8.get(mod)
            g = OnnxGraph(fe.entry(), fuse_act=True, s2d_stem=True)
            cg = CodeGenerator(g, model_path="vit8_tiny.onnx")
            for im in TV.images(3, 7):
                with self.subTest(mod=mod):
                    states = cg.initial_states()
                    cg._forward_pass({"vision.patches": patches(im, cfg.P).astype(np.float64)}, states=states)
                    np.testing.assert_array_equal(states["vlm.img"], vm.forward(im))

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_host_emulation(self):
        """Generated C (-Werror) against the software kernels == simulation."""
        _cfg, _W, _vm, fe = Tiny8.get()
        g = OnnxGraph(fe.entry(output=True), fuse_act=True, s2d_stem=True)
        cg = CodeGenerator(g, model_path="vit8_tiny_vision.onnx")
        for cached, threads in ((True, 4), (False, 1)):
            with self.subTest(cached=cached, threads=threads), tempfile.TemporaryDirectory() as td:
                rc, out = host_emu.build_and_run(cg, td, cached=cached, threads=threads, min_elems=1)
                self.assertEqual(rc, 0, out[-3000:])
                self.assertIn("test_inference PASSED", out)


class TestVision8Refused(unittest.TestCase):
    def test_options(self):
        """i8 needs the units (vsmx, rowops) and the scores keys-major; w8eb formats only with i8."""
        cfg, W, _vm, fe = TV.Tiny.get()
        fd = {"policy": f"{BASE}+w8eb", "exponents": fe.fmt.exp}
        with self.assertRaisesRegex(ValueError, "w8eb is an 8-bit"):
            VitFrontend(cfg, W, VisionFormats(fd, cfg), conn_k=TV.CONN_K, vsmx=True, rowops=True)
        with self.assertRaisesRegex(ValueError, "needs vsmx and rowops"):
            VitFrontend(cfg, W, fe.fmt, conn_k=TV.CONN_K, i8=True)
        with self.assertRaisesRegex(ValueError, "have no k8"):
            VitFrontend(cfg, W, fe.fmt, conn_k=TV.CONN_K, vsmx=True, rowops=True, i8=True)


if ON_I8:
    del TestVision8Refused
else:
    del TestVision8


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=3600)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("3 passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
