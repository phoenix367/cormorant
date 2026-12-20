# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Moonshine on the 8-bit platform (doc/plans/INT8_PLAN.md §11; src/moonshine.py ``i8``):
W8A16 — int8 weights, int16 activations — as SmolLM2 runs there.  Every linear on
ConvKernel8 in P4's roles (src/matmul_conv8.py), the conv stem in ConvKernel8's int16-x
mode (src/conv8.py), the attention prep on RowOpsKernel8 (K_I8: ROPE of q / k and the COPY
of v into int8, rounded once), q.K^T and P.V on ConvKernel8 (src/attn8.py: the encoder's
softmax on VectorOPKernel8's unit, non-causal; a decode step's on the host; P.V's int16
output at one exponent), the cross caches int8 (AsrCrossPrep's COPYs per head) and the
cross q image int8 (AsrCrossQ's COPY).

Gates against the specification demo/asr/scripts/moonshine_q.py under the study's W8A16
policy (asr_study.W16_POLICY, opt+i8a16+i8r1+i8p16+i8o16; QM.kmm8w / attention8w), bit for
bit: the encoder output over a bucket longer than the audio and the decoder's logits step by
step over the cross caches the encode entry wrote (test_moonshine's small random Moonshine,
its W8A16 formats calibrated on synthetic audio: moonshine_q.i8_calibrator / i8_formats_w16);
the generated C of both entries on the software kernels (test/host_emu.py) equals the
simulation; the library (generate_asr_project.py, asr_api.c) on the host emulation equals
transcribe_long; the real moonshine-tiny where its assets and W8A16 formats are there
(asr_study.py fetch / formats).

As test_attn8.py: the 8-bit tests run in a process started with ``AXI_PLATFORM=kv260_i8``
(``TestUnderThe8BitPlatform`` starts it)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

import host_emu  # noqa: E402
import test_moonshine as TM  # noqa: E402
from src import platform_config  # noqa: E402
from src.codegen import CodeGenerator  # noqa: E402
from src.graph import OnnxGraph  # noqa: E402
from src.moonshine import MoonshineConfig, MoonshineFormats, MoonshineFrontend, samples, stem_frames  # noqa: E402

ON_I8 = platform_config.is_i8()
mq = TM.mq
POLICY8 = dict(TM.POLICY, i8=True, i8_a16=True, i8_r1=True, i8_p16=True, i8_o16=True)
_SETUP = None
_CAL = {}                       # setup8's calibration: the float QM, its maxima, the 8-bit pass, the int16 formats


def setup8():
    """(cfg, W, spec, formats JSON): test_moonshine's model and calibration (float, synthetic
    audio), its W8A16 formats (make_formats, then the 8-bit pass i8_calibrator(w16) and
    i8_formats_w16 — asr_study.py's flow), the specification under POLICY8."""
    global _SETUP
    if _SETUP is None:
        W = TM.random_weights()
        W64 = {k.removeprefix("model."): v.astype(np.float64) for k, v in W.items()}
        rec = mq.QM(TM.CFG, W64, record=True)
        cal = [(TM.audio(s, seed), [5, 9, 17, 33]) for s, seed in ((1.1, 11), (0.7, 12))]
        for a, f in cal:
            mq.transcribe(rec, TM.CFG, a, forced=f)
        mf = mq.QM(TM.CFG, W64)
        fmt = mq.make_formats(mf, rec.ch, POLICY8, ms={k: sq / n for k, (sq, n) in rec.ms.items()})
        mf.i8cal = mq.i8_calibrator(mf, rec.ch, w16=True)
        for a, f in cal:
            mq.transcribe(mf, TM.CFG, a, forced=f)
        fmt16 = dict(fmt)
        fmt.update(mq.i8_formats_w16(mf, rec.ch, mf.i8cal, fmt16))
        _CAL.update(mf=mf, ch=rec.ch, sse=mf.i8cal, fmt16=fmt16)
        js = {"exponents": {f"{c}@{p}{l}": (int(v) if np.ndim(v) == 0 else [int(x) for x in np.ravel(v)])
                            for (c, p, l), v in fmt.items()}}
        spec = mq.QM(TM.CFG, W64, pol=POLICY8, fmt=mq.load_formats_dict(js))
        _SETUP = (MoonshineConfig.from_dict(TM.CFG), W, spec, js)
    return _SETUP


def frontend8():
    cfg, W, _, js = setup8()
    return MoonshineFrontend(cfg, W, MoonshineFormats(js, cfg), i8=True)


class TestMoonshine8(unittest.TestCase):
    T = 64

    def test_formats(self):
        """The W8A16 inputs at one exponent, the encoder's GELU output at 2^-8 (VectorOPKernel8's
        activation unit), the int8 operands per head."""
        m = setup8()[2]
        for part, L in (("e", m.L), ("d", m.Ld)):
            for l in range(L):
                for c in ("q8", "k8", "vc8") + (("cq8", "ck8", "cv8") if part == "d" else ()):
                    self.assertIn(np.size(m.E(c, (part, l))), (1, m.H), (c, part, l))      # per head
                for c in ("x", "x2", "a", "pv16") if part == "e" else ("y", "y2", "y3", "a", "pv16", "cpv16"):
                    self.assertEqual(np.ndim(m.E(c, (part, l))), 0, (c, part, l))
                if part == "e":
                    self.assertEqual(m.E("a", (part, l)), 8)
        for c, sc in (("xf", ("e", m.L)), ("yf", ("h", 0)), ("gn", ("s", 0)), ("g2", ("s", 0))):
            self.assertEqual(np.ndim(m.E(c, sc)), 0, c)

    def test_shift_spread(self):
        """i8_formats_w16 checks that every linear's per-column shifts e + f_w - f_out lie within
        7 of each other (P4's δ): a column of fc2 scaled by 2^-12 (its f_w 12 finer) is refused."""
        setup8()
        mf, ch, sse, fmt16 = _CAL["mf"], _CAL["ch"], _CAL["sse"], _CAL["fmt16"]
        key = ("e", 0, "f2")
        w = mf.w[key]
        try:
            mf.w[key] = w.copy()
            mf.w[key][:, 5] *= 2.0 ** -12
            with self.assertRaisesRegex(ValueError, "within 7 of each other"):
                mq.i8_formats_w16(mf, ch, sse, fmt16)
        finally:
            mf.w[key] = w

    def test_graph(self):
        from src.asr_nodes import AsrCrossPrepRoNode, AsrCrossQRoNode
        from src.attn8 import LlmAttnPV8Node, LlmAttnScores8Node
        from src.llm_nodes import LlmAttnMergeNode
        from src.nodes import ConvNode, MatmulConvNode, MatmulNode
        from src.rowops_nodes import AttnPrepRoNode
        fe = frontend8()
        H, L, Ld = 4, 2, 2
        for kind, m in (("encode", fe.encode_entry(self.T)), ("decode", fe.decode_entry())):
            with self.subTest(kind=kind):
                cg = CodeGenerator(OnnxGraph(m), model_path=kind)
                nodes = cg._graph.nodes
                kinds = [type(sn) for sn in nodes]
                self.assertEqual(kinds.count(MatmulNode), 0)                       # no MatmulKernel8
                self.assertTrue(all(sn.k8 for sn in nodes if isinstance(sn, (MatmulConvNode, ConvNode))))
                attn = L if kind == "encode" else 2 * Ld                            # self (+ cross)
                self.assertEqual(kinds.count(LlmAttnScores8Node), H * attn)
                self.assertEqual(kinds.count(LlmAttnPV8Node), H * attn)
                self.assertTrue(all(sn.i8 for sn in nodes if isinstance(sn, (AttnPrepRoNode, AsrCrossPrepRoNode))))
                self.assertTrue(all(sn.q8 is not None for sn in nodes if isinstance(sn, AsrCrossQRoNode)))
                if kind == "encode":
                    self.assertEqual(kinds.count(ConvNode), 3)                     # the stem, int16 x
                    self.assertTrue(all(sn.fmt8 == 6 for sn in nodes if isinstance(sn, ConvNode)))
                    self.assertEqual(kinds.count(AsrCrossPrepRoNode), Ld)
                    self.assertEqual(kinds.count(MatmulConvNode), 6 * L + 2 * Ld)
                else:
                    self.assertEqual(kinds.count(MatmulConvNode), 8 * Ld + 1)       # + the LM head
                merges = [sn for sn in nodes if isinstance(sn, LlmAttnMergeNode)]
                self.assertTrue(merges and all(sn.in_place for sn in merges))       # nothing on the host
                self.assertEqual(all(sn.patterned for sn in merges), kind == "encode")
                src = cg.generate_source()
                for k in ("run_conv8_at(", "XRowopskernel8_") + (("XVectoropkernel8_",) if kind == "encode" else ()):
                    self.assertIn(k, src)
                for k in ("XConvkernel_", "XMatmulkernel", "XRowopskernel_", "XVectoropkernel_"):
                    self.assertNotIn(k, src)

    def _encode(self, cg, pcm, states):
        T = self.T
        x = np.zeros(samples(T))
        x[:len(pcm)] = pcm / 32768.0
        out = cg._forward_pass({f"enc{T}.pcm": x, f"enc{T}.n": np.array([len(pcm)]),
                                f"enc{T}.pos": np.array([0])}, states=states, keep=[f"enc{T}.xf_out"])
        return np.asarray(out[f"enc{T}.xf_out"]).reshape(T, TM.CFG["hidden_size"])

    def test_simulation_matches_specification(self):
        spec = setup8()[2]
        fe = frontend8()
        cge = CodeGenerator(OnnxGraph(fe.encode_entry(self.T, output_xf=True)), model_path="enc.onnx")
        cgd = CodeGenerator(OnnxGraph(fe.decode_entry()), model_path="dec.onnx")
        states = cge.initial_states()
        for k, v in cgd.initial_states().items():
            states.setdefault(k, v)
        for secs, seed in ((0.9, 3), (0.45, 4)):
            pcm = TM.audio(secs, seed)
            nf = stem_frames(len(pcm))[2]
            self.assertLess(nf, self.T)
            xf = self._encode(cge, pcm, states)
            xs = spec.encode(pcm)
            np.testing.assert_array_equal(xf[:nf], xs, err_msg=f"xf {secs} s")
            spec.start(xs)
            tok = TM.CFG["decoder_start_token_id"]
            for i, nxt in enumerate([7, 40, 3, 99]):
                o = cgd._forward_pass({"decode.ids": np.array([tok]), "decode.pos": np.array([i]),
                                       "decode.xpos": np.array([nf - 1])}, states=states,
                                      keep=["decode.id", "decode.logits"])
                lg = spec.step(tok)
                np.testing.assert_array_equal(np.asarray(o["decode.logits"]).reshape(-1), lg,
                                              err_msg=f"logits {secs} s step {i}")
                self.assertEqual(int(np.asarray(o["decode.id"]).reshape(-1)[0]), int(np.argmax(lg)))
                tok = nxt

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_generated_c_matches_simulation(self):
        fe = frontend8()
        for m in (fe.encode_entry(self.T, output_xf=True), fe.decode_entry()):
            cg = CodeGenerator(OnnxGraph(m), model_path="m.onnx")
            with tempfile.TemporaryDirectory() as td:
                rc, out = host_emu.build_and_run(cg, os.path.join(td, "p"), timeout=1800, incoherent=True)
            self.assertEqual(rc, 0, out[-3000:])
            self.assertEqual(host_emu.failures(out), [])
            self.assertIn("test_inference PASSED", out)

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_library_matches_specification(self):
        """The library on the host emulation: buckets 64 / 128, one utterance in the small
        bucket, one of 7 s split into three parts — every token id equal to the
        specification's transcribe_long, the re-open identical, one copy of every weight."""
        import asr_host_emu
        import generate_asr_project as gap
        cfg, W, spec, js = setup8()
        pcms = [TM.audio(1.1, 31), TM.audio(7.0, 32)]
        with tempfile.TemporaryDirectory() as td:
            fj = os.path.join(td, "formats.json")
            with open(fj, "w") as f:
                json.dump(dict(js, policy="opt+i8a16+i8r1+i8p16+i8o16"), f)
            proj = os.path.join(td, "p")
            s = gap.generate(proj, cfg, W, MoonshineFormats(js, cfg), "moonshine-test", (64, 128),
                             extra={"formats": fj})
            self.assertEqual(s["renamed_weights"], {})
            self.assertEqual(set(s["active_kernels"]), {"VectorOPKernel", "ConvKernel", "RowOpsKernel"})
            exe = asr_host_emu.build(proj, td)
            res, got = asr_host_emu.run_bench(exe, td, pcms)
        self.assertTrue(res["reopen"]["identical"])
        self.assertEqual([u["parts"] for u in res["utts"]], [1, 3])
        for pcm, ids, u in zip(pcms, got, res["utts"], strict=True):
            self.assertTrue(u["reps_identical"])
            self.assertEqual(ids, mq.transcribe_long(spec, TM.CFG, pcm, 128))
            self.assertGreater(len(ids), 0)


EB_POLICY = "opt+i8a16+i8r1+i8p16+i8o16+i8eb"


@mock.patch.dict(os.environ, {"AXI_CONV_W16BLK": "1"})
class TestMoonshine8Blk(unittest.TestCase):
    """The policy's i8_eb (INT8_PLAN §11.11 step 3): the encoder's six linears and the cross
    K / V read their int16 input as int8 blocks, ConvKernel8 rounding it on load (fmt b5 + b6,
    axi.numeric ablk) — o_proj's blocks over P.V's head-padded layout (head dim 20 -> 32 here);
    the decoder's own linears W8A16 as before.  The encoder output and the first logits equal
    the specification's (QM with i8_eb), the encode entry's C on the software kernels its
    simulation."""
    T = 64

    def _fe(self):
        cfg, W, _, js = setup8()
        return MoonshineFrontend(cfg, W, MoonshineFormats(dict(js, policy=EB_POLICY), cfg), i8=True)

    def test_simulation_matches_specification(self):
        from src.nodes import MatmulConvNode
        cfg, W, _, js = setup8()
        spec = mq.QM(TM.CFG, {k.removeprefix("model."): v.astype(np.float64) for k, v in W.items()},
                     pol=dict(POLICY8, i8_eb=True), fmt=mq.load_formats_dict(js))
        fe = self._fe()
        ge = OnnxGraph(fe.encode_entry(self.T, output_xf=True))
        p4 = [sn for sn in ge.nodes if isinstance(sn, MatmulConvNode)]
        self.assertEqual(sum(sn.p4_blk for sn in p4), 6 * 2 + 2 * 2)       # 6 L + 2 Ld, every one
        self.assertTrue(all(sn.fmt8 == 101 for sn in p4))
        gd = OnnxGraph(fe.decode_entry())
        self.assertFalse(any(sn.p4_blk for sn in gd.nodes if isinstance(sn, MatmulConvNode)))
        cge = CodeGenerator(ge, model_path="enc.onnx")
        cgd = CodeGenerator(gd, model_path="dec.onnx")
        states = cge.initial_states()
        for k, v in cgd.initial_states().items():
            states.setdefault(k, v)
        pcm = TM.audio(0.9, 3)
        nf = stem_frames(len(pcm))[2]
        xf = TestMoonshine8._encode(self, cge, pcm, states)
        xs = spec.encode(pcm)
        np.testing.assert_array_equal(xf[:nf], xs)
        ref = setup8()[2].encode(pcm)                                       # the W8A16 encoder
        self.assertFalse(np.array_equal(xs, ref))                           # i8_eb changes the numbers
        spec.start(xs)
        tok = TM.CFG["decoder_start_token_id"]
        for i, nxt in enumerate([7, 40]):
            o = cgd._forward_pass({"decode.ids": np.array([tok]), "decode.pos": np.array([i]),
                                   "decode.xpos": np.array([nf - 1])}, states=states, keep=["decode.logits"])
            np.testing.assert_array_equal(np.asarray(o["decode.logits"]).reshape(-1), spec.step(tok),
                                          err_msg=f"step {i}")
            tok = nxt

    @unittest.skipUnless(host_emu.which_cc(), "C compiler not available on host")
    def test_generated_c_matches_simulation(self):
        cg = CodeGenerator(OnnxGraph(self._fe().encode_entry(self.T, output_xf=True)), model_path="m.onnx")
        self.assertIn(", 101u,", cg.generate_source())
        with tempfile.TemporaryDirectory() as td:
            rc, out = host_emu.build_and_run(cg, os.path.join(td, "p"), timeout=1800, incoherent=True)
        self.assertEqual(rc, 0, out[-3000:])
        self.assertEqual(host_emu.failures(out), [])
        self.assertIn("test_inference PASSED", out)


_TINY_FMT8 = os.path.join(TM._REPO, "demo", "asr", "moonshine-tiny_opt_i8a16_i8r1_i8p16_i8o16_formats.json")
_TINY_FMT8EB = os.path.join(TM._REPO, "demo", "asr", "moonshine-tiny_opt_i8a16_i8r1_i8p16_i8o16_i8eb_formats.json")
_TINY_OK = os.path.exists(os.path.join(TM._TINY, "model.safetensors")) and os.path.exists(_TINY_FMT8)
_TINY_EB_OK = _TINY_OK and os.path.exists(_TINY_FMT8EB)


@unittest.skipUnless(_TINY_OK, "needs the moonshine-tiny assets and its W8A16 formats (asr_study.py fetch, "
                               "formats --policy opt+i8a16+i8r1+i8p16+i8o16)")
class TestMoonshineTiny8(unittest.TestCase):
    def test_encoder_and_first_steps_match_specification(self):
        self._check(_TINY_FMT8)

    @unittest.skipUnless(_TINY_EB_OK, "needs its i8eb formats (asr_study.py formats --policy ...+i8eb)")
    @mock.patch.dict(os.environ, {"AXI_CONV_W16BLK": "1"})
    def test_i8eb_matches_specification(self):
        self._check(_TINY_FMT8EB)

    def _check(self, path):
        import asr_study
        from src.checkpoint import load_safetensors
        cfgd, W64 = TM.mn.load(TM._TINY)
        fdoc = json.load(open(path))
        spec = mq.QM(cfgd, W64, pol=asr_study.POLICIES[fdoc["policy"]], fmt=mq.load_formats_dict(fdoc))
        cfg = MoonshineConfig.from_dict(cfgd)
        fe = MoonshineFrontend(cfg, load_safetensors(os.path.join(TM._TINY, "model.safetensors")),
                               MoonshineFormats(fdoc, cfg), i8=True)
        T = 128
        pcm = TM.audio(1.6, 21)
        nf = stem_frames(len(pcm))[2]
        cge = CodeGenerator(OnnxGraph(fe.encode_entry(T, output_xf=True)), model_path="enc.onnx")
        cgd = CodeGenerator(OnnxGraph(fe.decode_entry()), model_path="dec.onnx")
        states = cge.initial_states()
        for k, v in cgd.initial_states().items():
            states.setdefault(k, v)
        x = np.zeros(samples(T))
        x[:len(pcm)] = pcm / 32768.0
        out = cge._forward_pass({f"enc{T}.pcm": x, f"enc{T}.n": np.array([len(pcm)]), f"enc{T}.pos": np.array([0])},
                                states=states, keep=[f"enc{T}.xf_out"])
        xs = spec.encode(pcm)
        np.testing.assert_array_equal(np.asarray(out[f"enc{T}.xf_out"]).reshape(T, cfg.d)[:nf], xs)
        spec.start(xs)
        tok = cfg.bos
        for i in range(2):
            o = cgd._forward_pass({"decode.ids": np.array([tok]), "decode.pos": np.array([i]),
                                   "decode.xpos": np.array([nf - 1])}, states=states, keep=["decode.logits"])
            lg = spec.step(tok)
            np.testing.assert_array_equal(np.asarray(o["decode.logits"]).reshape(-1), lg)
            tok = int(np.argmax(lg))


class TestMoonshine8Refused(unittest.TestCase):
    """Outside the 8-bit platform the frontend's i8 graphs are refused (ConvKernel8's nodes)."""

    def test_int16_platform(self):
        from src.nodes import SchedulerError
        with self.assertRaisesRegex(SchedulerError, "8-bit"):
            OnnxGraph(frontend8().decode_entry())


if ON_I8:
    del TestMoonshine8Refused
else:
    del TestMoonshine8, TestMoonshine8Blk, TestMoonshineTiny8


@unittest.skipIf(ON_I8, "already on the 8-bit platform")
class TestUnderThe8BitPlatform(unittest.TestCase):
    def test_run_on_kv260_i8(self):
        env = dict(os.environ, AXI_PLATFORM="kv260_i8")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                           cwd=os.path.join(os.path.dirname(__file__), ".."), env=env,
                           capture_output=True, text=True, timeout=3600)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-4000:])
        self.assertIn(f"{8 + int(_TINY_OK) + int(_TINY_EB_OK)} passed", r.stdout)


if __name__ == "__main__":
    unittest.main()
