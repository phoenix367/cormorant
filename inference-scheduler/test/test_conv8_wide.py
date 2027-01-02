# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""ConvKernel8's wide configuration in the scheduler (doc/plans/CONV8_WIDE_PLAN.md E3):
the platform keys (``kernels.conv`` xb / npix / pbank / cbal,
``platform_config.conv8_build``), P4's output width (src/matmul_conv8.py ``_out_w``:
whole pixel groups, x rows of whole XB-byte words, so the x stream takes the GEMVs; the
KV260's rule unchanged), the x-stream predicate (``x_stream``) against the kernel's rule,
the attention's P·V widths, and the tiny Llama on the card's platform: its session bit for
bit with the study, every P4 call of at most one m-group on the x stream at its pool
addresses.

The card's tests run in a process started with ``AXI_PLATFORM=bcu1525_i8``
(``TestUnderTheCard`` starts it)."""

import os
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from src import matmul_conv8, platform_config  # noqa: E402
from src.platform_config import Conv8Build  # noqa: E402

ON_CARD = platform_config.name() == "bcu1525_i8"
KV, CARD = Conv8Build(), Conv8Build(xb=64, npix=4, pbank=True, cbal=True)


def _out_w(platform, m, kw):
    with mock.patch.dict(os.environ, {"AXI_PLATFORM": platform}):
        return matmul_conv8._out_w(m, kw)


class TestBuildKeys(unittest.TestCase):
    def test_values(self):
        self.assertEqual(platform_config.conv8_build("bcu1525_i8"), CARD)
        self.assertEqual(platform_config.conv8_build("kv260_i8"), KV)
        self.assertEqual((CARD.macs, KV.macs), (2048, 1024))

    def test_refused(self):
        for conv, what in (({"xb": 48}, "xb"), ({"xb": True}, "xb"), ({"npix": 3}, "npix"),
                           ({"pbank": 1}, "pbank")):
            with self.subTest(conv=conv), mock.patch.object(
                    platform_config, "_load", return_value={"kernels": {"conv": conv}}):
                with self.assertRaisesRegex(platform_config.PlatformConfigError, f"kernels.conv.{what}"):
                    platform_config.conv8_build("x")


class TestOutW(unittest.TestCase):
    def test_narrow_unchanged(self):
        """The KV260's 8-bit platform keeps its rule at every M and kw: the largest divisor
        of M up to 32 (its projects are unchanged)."""
        for m in range(1, 1100):
            want = max(d for d in range(1, min(32, m) + 1) if m % d == 0)
            for kw in (1, 2, 4):
                self.assertEqual(_out_w("kv260_i8", m, kw), want, (m, kw))

    def test_card(self):
        """Whole pixel groups and x rows of whole 64-byte words: kw 1 takes 64 pixels, kw 2
        and 4 keep 32; an M without such a width keeps the narrow rule."""
        for m, kw, want in ((576, 1, 64), (576, 2, 32), (576, 4, 32), (192, 1, 64), (320, 1, 64),
                            (49152, 2, 32), (151936, 1, 64), (1000, 4, 25), (48, 4, 16), (96, 1, 32)):
            with self.subTest(m=m, kw=kw):
                ow = _out_w("bcu1525_i8", m, kw)
                self.assertEqual(ow, want)
                self.assertEqual(m % ow, 0)

    def test_card_rows_on_the_x_stream(self):
        """Every such width puts a one-row GEMV on the x stream."""
        for m in (64, 192, 576, 960, 1024, 1536, 2560, 3072, 49152):
            for kw in (1, 2, 4):
                ow = _out_w("bcu1525_i8", m, kw)
                with self.subTest(m=m, kw=kw, ow=ow):
                    self.assertEqual(ow % 4, 0)
                    self.assertTrue(matmul_conv8.x_stream(kw, ow * kw, ow, 1, 37, cfg=CARD))


class TestXStream(unittest.TestCase):
    """x_stream against cv8_core's q_xs (and the Verilator runs of CONV8_WIDE_PLAN E2 / E3)."""

    def test_narrow(self):
        xs = matmul_conv8.x_stream
        self.assertTrue(xs(1, 32, 32, 1, 37, cfg=KV))                 # a GEMV at kw 1, any address
        self.assertTrue(xs(4, 128, 32, 1, 37, 16, 48, cfg=KV))
        self.assertTrue(xs(4, 128, 32, 32, 101, cfg=KV))              # two m-tiles, rounded on load
        self.assertFalse(xs(4, 128, 32, 32, 37, cfg=KV))              # two m-tiles, int16 in two planes
        self.assertFalse(xs(1, 32, 32, 32, 101, cfg=KV))              # two m-tiles at kw 1
        self.assertFalse(xs(4, 128, 32, 48, 101, cfg=KV))
        self.assertFalse(xs(3, 96, 32, 1, 37, cfg=KV))
        self.assertFalse(xs(4, 120, 30, 1, 37, cfg=KV))               # rows not whole words
        self.assertFalse(xs(4, 128, 32, 1, 39, cfg=KV))               # an int16 x

    def test_card(self):
        xs = matmul_conv8.x_stream
        self.assertTrue(xs(4, 128, 32, 1, 37, cfg=CARD))
        self.assertTrue(xs(4, 128, 32, 64, 37, cfg=CARD))             # up to one m-group
        self.assertTrue(xs(1, 64, 64, 64, 101, cfg=CARD))
        self.assertFalse(xs(4, 128, 32, 65, 101, cfg=CARD))
        self.assertFalse(xs(1, 32, 32, 1, 37, cfg=CARD))              # 32-byte rows
        self.assertFalse(xs(4, 128, 32, 1, 37, 16, 0, cfg=CARD))      # x off a 64-byte word
        self.assertFalse(xs(4, 128, 32, 1, 37, 0, 32, cfg=CARD))      # the δ plane
        self.assertTrue(xs(1, 64, 64, 1, 36, 0, 32, cfg=CARD))        # a static x has no δ plane


class TestP4Model(unittest.TestCase):
    """p4_cycles / row_pieces: the KV260's formula as it was; the card's (``_p4_wide``)
    against its Verilator runs (CONV8_WIDE_PLAN E3, ideal memory, fast timing), its row
    pieces where they are faster."""

    def test_narrow_unchanged(self):
        from src.matmul_conv8 import p4_cycles, row_pieces
        self.assertEqual(p4_cycles(1024, 416, 416, 2, 32, True, KV), 382736)       # the values before E3
        self.assertEqual(p4_cycles(1024, 1664, 416, 4, 32, False, KV), 2991888)
        self.assertEqual(row_pieces(1024, 416, 416, 2, 32, True, KV), 352)
        self.assertEqual(row_pieces(256, 576, 1536, 2, 32, False, KV), 256)

    def test_card_against_verilator(self):
        from src.matmul_conv8 import p4_cycles
        for n, k, m, kw, blk, cycles in ((16, 576, 576, 2, True, 4142),       # one m-tile, the x stream
                                         (64, 576, 1536, 2, True, 30502),     # one m-group, the x stream
                                         (256, 576, 576, 2, True, 44313),     # the line buffer
                                         (512, 576, 576, 4, True, 122338),    # A re-read per chunk and tile
                                         (512, 1536, 576, 4, True, 310128),
                                         (256, 1024, 1024, 4, True, 134729),
                                         (64, 1024, 3072, 4, False, 199689),  # int16 in two planes
                                         (256, 1536, 576, 2, False, 224221)):
            with self.subTest(n=n, k=k, m=m, kw=kw, blk=blk):
                self.assertAlmostEqual(p4_cycles(n, k, m, kw, 32, blk, CARD) / cycles, 1.0, delta=0.12)

    def test_card_row_pieces(self):
        """512 rows: kw 4 re-reads A per ow-tile of 16, so pieces are 14–27 % faster on
        Verilator (K 576: one call 122 338 cycles, 224 + 224 + 64 rows 105 102); at kw 2
        one call is within 4 % of the best split and stays one."""
        from src.matmul_conv8 import row_pieces
        self.assertEqual(row_pieces(512, 576, 576, 4, 32, True, CARD), 224)
        self.assertEqual(row_pieces(512, 1536, 576, 4, 32, True, CARD), 224)
        self.assertEqual(row_pieces(512, 576, 1536, 4, 32, True, CARD), 128)
        for k, m in ((576, 576), (576, 1536), (1536, 576)):
            self.assertEqual(row_pieces(512, k, m, 2, 32, True, CARD), 512)
        self.assertEqual(row_pieces(256, 576, 1536, 2, 32, True, CARD), 256)


class TestPvWidths(unittest.TestCase):
    def test_decode_pv_rows(self):
        """The attention planner gives decode's P·V (one m-tile, x = the int8 V cache) rows of
        whole 64-byte words at head dims 64 and 128, every cache interleave: on the x stream
        on the card as it is."""
        from src._conv_hw_config import CONV_MAX_ACC_PERSIST_ENTRIES as ACC
        from src.llm_nodes import LlmAttnConvNode
        for hd in (64, 128):
            for g in (1, 2, 3, 4, 8):
                for kw, c in ((1, 1024), (2, 2048), (4, 4096)):
                    oh, ow, _ = LlmAttnConvNode._plan("pv", 1, g, hd, c, kw, hd, 16, ACC, 64, False)
                    with self.subTest(hd=hd, g=g, kw=kw):
                        self.assertTrue(matmul_conv8.x_stream(kw, kw * ow, ow, g, 36, cfg=CARD))


class TestCardLlama(unittest.TestCase):
    def test_session_and_x_stream(self):
        """The tiny Llama on bcu1525_i8: the session bit for bit with the study (the wide
        geometry computes the same), and in its library every P4 call of at most one m-group
        (decode's GEMVs, the 16- and 32-token prefills) on the x stream at its pool addresses."""
        import gen_llama_models as G
        import test_llama as TL
        from src.codegen import CodeGenerator
        from src.codegen.multi import MultiEntryGenerator
        from src.llm_entries import entry_graphs
        from src.nodes import MatmulConvNode
        W = G.tiny_weights(G.TINY, 0)
        fm = G.calibrate(G.TINY, W, policy=G.I8_POLICY)
        fe = G.frontend(G.TINY, W, fm, decode_attn="fpga", vsmx=True, rowops=True, drope=True, i8=True)
        buckets = (16, 32)
        kinds = {"decode": ("decode", 1, False), "head": ("head", 1, False)}
        kinds.update({f"prefill_{b}": ("prefill", b, False) for b in buckets})
        gs = TL.graphs(fe, kinds)
        cgs = {n: CodeGenerator(g, model_path=n) for n, g in gs.items()}
        sm, sc = G.study_model(G.TINY, W, fm, policy=G.I8_POLICY)
        prompt = np.random.default_rng(20).integers(2, 256, 20)
        ses = TL.Session(cgs, list(buckets))
        a = [ses.prefill(list(prompt))] + [ses.decode(t) for t in (7, 99, 201)]
        seq = TL.study.Seq(sc, G.TINY_CTX)
        b = [sm.forward([seq], [np.concatenate([[1], prompt])])[0][-1]]
        b += [sm.forward([seq], [np.array([t])], phase="decode")[0][-1] for t in (7, 99, 201)]
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            np.testing.assert_array_equal(x, y, err_msg=f"call {i}")

        lib = entry_graphs({n: fe.entry(*kinds[n][:2]) for n in kinds})
        mg = MultiEntryGenerator(lib, "llama_tiny_card")
        layout, _total = mg.pool_layout()
        bpe = mg.cg._dtype.bytes_per_elem
        off = {name: o * bpe for name, o, _a in layout}
        n_xs = 0
        for ename, g in lib:
            for sn in g.nodes:
                if not (isinstance(sn, MatmulConvNode) and sn.k8) or -(-(sn.p4_rows or sn.n) // 16) > 4:
                    continue
                x, d = sn.inputs[1], sn.inputs[3]
                mc = sn.m // matmul_conv8.col_calls(sn)
                for c in range(matmul_conv8.col_calls(sn)):
                    d = sn.inputs[3 + c]
                    with self.subTest(entry=ename, node=sn.onnx_node.name, chunk=c):
                        self.assertEqual(sn.out_w % 4, 0)
                        self.assertTrue(matmul_conv8.x_stream(sn.kw, sn.in_w, sn.out_w, sn.p4_rows or sn.n, sn.fmt8,
                                                              off[x.onnx_name] + c * sn.k * mc, off[d.onnx_name]))
                    n_xs += 1
        self.assertGreaterEqual(n_xs, 7 * G.TINY["num_hidden_layers"] * 3)   # decode + two prefills


class TestCardKw1(unittest.TestCase):
    """K = 96 takes kw 1 (kw_for: 96 / 32 whole lane tiles), where the card's width differs
    from the KV260's: 64 pixels (64-byte x rows) instead of 32.  The lowered MatMul's
    simulation is int8_spec's W8A16 and the generated C on the software kernels equals it,
    one row (a GEMV) and 48 (three m-tiles)."""
    K, M, EA = 96, 192, 10

    def _check(self, n):
        import host_emu
        import test_matmul_conv8 as T8
        from src import int8_spec as s8
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        from src.nodes import MatmulConvNode
        fo = T8._fo(self.K, self.M, self.EA, 7)
        g = OnnxGraph(T8._model(n, self.K, self.M, self.EA, fo))
        sn, = [s for s in g.nodes if isinstance(s, MatmulConvNode)]
        self.assertEqual((sn.k8, sn.kw, sn.out_w, sn.in_w, sn.out_h), (True, 1, 64, 64, 3))
        self.assertTrue(matmul_conv8.x_stream(sn.kw, sn.in_w, sn.out_w, n, sn.fmt8))
        a16 = np.random.default_rng(n).integers(-32768, 32768, (n, self.K))
        got = CodeGenerator(g, model_path="t.onnx").simulate({"A": a16 / 2.0 ** self.EA})["Y"]
        b = sn.inputs[1]
        fw = np.asarray(b.wexp8, np.int64)
        wq = np.rint(np.asarray(b.data, np.float64).reshape(self.K, self.M) * 2.0 ** fw)
        acc, gg = s8.matmul_w8a16(a16, self.EA, wq.astype(np.int64), fw, clamp=True)
        want = s8.requant(acc, gg[None, :], fo[None, :], -32768, 32767) / 2.0 ** fo[None, :]
        np.testing.assert_array_equal(np.asarray(got).reshape(n, self.M), want)
        if not host_emu.which_cc():
            self.skipTest("C compiler not available on host")
        import tempfile
        cg = CodeGenerator(g, model_path=f"kw1_{n}.onnx")
        self.assertIn(f"{self.K}u, 3u, 64u, {n}u, 3u, 64u", cg.generate_source())
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(cg, td, incoherent=True)
        self.assertEqual(rc, 0, out[-3000:])
        self.assertIn("test_inference PASSED", out)

    def test_gemv(self):
        self._check(1)

    def test_three_m_tiles(self):
        self._check(48)


class TestUnderTheCard(unittest.TestCase):
    def test_run_on_bcu1525_i8(self):
        env = dict(os.environ, AXI_PLATFORM="bcu1525_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=1800)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn("14 passed", r.stdout)
        self.assertNotIn("skipped", r.stdout)


if ON_CARD:
    del TestUnderTheCard
else:
    # under another platform the card's classes run in TestUnderTheCard's process
    del TestCardLlama
    del TestCardKw1


if __name__ == "__main__":
    unittest.main()
