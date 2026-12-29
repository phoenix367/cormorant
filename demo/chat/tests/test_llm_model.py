# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""scripts/llm_model.py: a checkpoint's names and profile (chat or text, the
sink token, the end-of-generation ids, the context) from its own files —
synthetic checkpoints shaped like SmolLM2's, stories15m's, a Llama-3-style
one and SmolVLM's (doc/plans/CHAT_PLAN.md §28)."""

import json
import os
import sys
import tempfile
import unittest

from _util import CHAT

sys.path.insert(0, os.path.join(CHAT, "scripts"))
import llm_model as lm  # noqa: E402

CHATML = ("{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}"
          "{{ '<|im_start|>system\nYou are a helpful AI assistant<|im_end|>\n' }}{% endif %}"
          "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
          "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")
LLAMA3 = ("{{- bos_token }}{% for message in messages %}{{ '<|start_header_id|>' + message['role'] "
          "+ '<|end_header_id|>\n\n' + message['content'] + '<|eot_id|>' }}{% endfor %}"
          "{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}")


class _Ckpt(unittest.TestCase):

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = self.td.name

    def tearDown(self):
        self.td.cleanup()

    def ckpt(self, name, config, added, tok_cfg=None, gen=None, extra=None):
        d = os.path.join(self.root, name)
        os.makedirs(d)
        files = {"config.json": config,
                 "tokenizer.json": {"added_tokens": [{"id": i, "content": c, "special": True}
                                                     for c, i in added.items()]}}
        if tok_cfg is not None:
            files["tokenizer_config.json"] = tok_cfg
        if gen is not None:
            files["generation_config.json"] = gen
        for n, v in {**files, **(extra or {})}.items():
            with open(os.path.join(d, n), "w") as f:
                f.write(v if isinstance(v, str) else json.dumps(v))
        return d


class TestProfile(_Ckpt):

    def test_smollm2_chat(self):
        d = self.ckpt("smollm2-135m-instruct",
                      {"max_position_embeddings": 8192, "bos_token_id": 1, "eos_token_id": 2},
                      {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2},
                      {"chat_template": CHATML, "bos_token": "<|im_start|>", "eos_token": "<|im_end|>"},
                      {"bos_token_id": 1, "eos_token_id": 2})
        p = lm.Profile(d)
        self.assertEqual((p.kind, p.sink, p.eog, p.ctx, p.windows), ("chat", 1, (2,), 1024, 3))

    def test_stories_text(self):
        d = self.ckpt("stories15m", {"max_position_embeddings": 256, "bos_token_id": 1, "eos_token_id": 2},
                      {"<unk>": 0, "<s>": 1, "</s>": 2},
                      {"bos_token": {"content": "<s>"}, "eos_token": {"content": "</s>"}},
                      {"bos_token_id": 1, "eos_token_id": 2})
        p = lm.Profile(d)
        # a base model stops at the next document's BOS too
        self.assertEqual((p.kind, p.sink, p.bos, p.eog, p.ctx, p.windows), ("text", 1, 1, (1, 2), 256, 12))

    def test_llama3_style_ids(self):
        """Other ids than SmolLM2's: the sink is the BOS the template writes
        first, the end ids the union of the configs' (several in a list)."""
        d = self.ckpt("llama-3-mini", {"max_position_embeddings": 131072, "bos_token_id": 128000,
                                       "eos_token_id": [128001, 128008, 128009]},
                      {"<|begin_of_text|>": 128000, "<|end_of_text|>": 128001, "<|eot_id|>": 128009,
                       "<|start_header_id|>": 128006, "<|end_header_id|>": 128007},
                      {"chat_template": LLAMA3, "bos_token": "<|begin_of_text|>", "eos_token": "<|eot_id|>"},
                      {"bos_token_id": 128000, "eos_token_id": [128001, 128009]})
        p = lm.Profile(d)
        self.assertEqual(p.kind, "chat")
        self.assertEqual(p.sink, 128000)              # {{- bos_token }} comes first
        self.assertEqual(p.eog, (128001, 128008, 128009))
        self.assertEqual(p.ctx, 1024)

    def test_template_files(self):
        """A template beside the tokenizer config: chat_template.jinja / .json."""
        base = ({"max_position_embeddings": 2048}, {"<|im_start|>": 1, "<|im_end|>": 2},
                {"eos_token": "<|im_end|>"})
        p = lm.Profile(self.ckpt("a", *base, extra={"chat_template.jinja": CHATML}))
        self.assertEqual((p.kind, p.sink, p.eog), ("chat", 1, (2,)))
        p = lm.Profile(self.ckpt("b", *base, extra={"chat_template.json": {"chat_template": CHATML}}))
        self.assertEqual(p.kind, "chat")
        p = lm.Profile(self.ckpt("c", *base[:2], {"chat_template": [{"name": "default", "template": CHATML}],
                                                  "eos_token": "<|im_end|>"}))
        self.assertEqual(p.kind, "chat")

    def test_refusals(self):
        d = self.ckpt("nobos", {"max_position_embeddings": 512, "eos_token_id": 2}, {"</s>": 2}, {})
        with self.assertRaises(lm.ProfileError):
            lm.Profile(d)                             # a text model needs a BOS for the sink
        d = self.ckpt("noeos", {"bos_token_id": 1}, {"<|im_start|>": 1},
                      {"chat_template": "<|im_start|>{{ m }}"})
        with self.assertRaises(lm.ProfileError):
            lm.Profile(d)

    def test_llm_study_renders_the_checkpoints_template(self):
        """llm_study.Profile prompts with the checkpoint's own template (a
        Llama-3-style one here), the second turn from the same template."""
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy")
        import llm_study
        d = self.ckpt("llama-3-mini", {"max_position_embeddings": 4096, "bos_token_id": 128000,
                                       "eos_token_id": 128009},
                      {"<|begin_of_text|>": 128000, "<|eot_id|>": 128009, "<|start_header_id|>": 128006},
                      {"chat_template": LLAMA3, "bos_token": "<|begin_of_text|>"})
        p = llm_study.Profile(d)
        self.assertEqual(p.sink, 128000)
        text = p.chat_template.render(p.prompts[0][1])
        self.assertTrue(text.startswith("<|begin_of_text|><|start_header_id|>user"), text[:60])
        turn = p.chat_template.turn(p.prompts[0][1], llm_study.SECOND_TURN)
        self.assertTrue(turn.startswith("<|eot_id|><|start_header_id|>user"), turn)


EXPORT_PY = os.path.join(os.path.dirname(os.path.dirname(CHAT)), ".venv-export", "bin", "python")


@unittest.skipUnless(os.path.exists(EXPORT_PY), ".venv-export (torch, transformers) not created")
class TestBlocksVsTransformers(unittest.TestCase):
    """llm_study.py validate-arch: a tiny random checkpoint of every block the
    stack implements (Llama and its RoPE scalings, Mistral, Granite, Phi-3 with
    partial rotation and longrope, Gemma 3 with a window the sequence cuts and a
    score scale of its own, Qwen3), saved by transformers, through llm_arch /
    llm_weights / rope, against transformers' own logits."""

    def test_validate_arch(self):
        import subprocess
        r = subprocess.run([EXPORT_PY, os.path.join(CHAT, "scripts", "llm_study.py"), "validate-arch"],
                           capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
        self.assertIn("blocks equal transformers", r.stdout)


class TestEncodedWeights(unittest.TestCase):
    """llm_study.EncodedWeights (the emulation's weights, held as int8 / int16 for
    llm_sched_check.py): every read gives back the array the encoding made, bit for bit —
    dtype, shape, layout, the int16 path's negative zeros — and what is not on a grid
    stays as it was."""

    def setUp(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy")
        import llm_study
        self.EW = llm_study.EncodedWeights

    def same(self, a, b):
        import numpy as np
        self.assertEqual((a.dtype, a.shape, a.flags.f_contiguous), (b.dtype, b.shape, b.flags.f_contiguous))
        np.testing.assert_array_equal(np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8))

    def test_round_trip(self):
        import numpy as np
        rng = np.random.default_rng(0)
        i8 = rng.integers(-127, 128, (96, 64)).astype(np.int64)                 # the int8 weights
        i16 = rng.integers(-32768, 32768, (64, 96)).astype(np.int64)
        g16 = np.round(rng.normal(0, 3000, (128, 64)))                          # the int16 path's grid
        g16[g16 == 0] = -0.0
        g16[3, 5] = -0.0
        g16_f = np.asfortranarray(g16)
        cases = {"i8": (i8, np.ones(64)), "i16": i16, "g16": g16, "g16_f": g16_f,
                 "float": rng.normal(size=(64, 96)), "big": np.full((64, 96), 40000.0),
                 "small": np.arange(10, dtype=np.int64)}
        w = self.EW()
        for k, v in cases.items():
            w[k] = v
        packed = dict.__getitem__(w, "i8")[0]
        self.assertEqual(packed.a.dtype, np.int8)
        self.assertEqual(dict.__getitem__(w, "i16").a.dtype, np.int16)
        self.assertEqual(dict.__getitem__(w, "g16").a.dtype, np.int16)
        self.assertIs(dict.__getitem__(w, "float"), cases["float"])           # off the grid: as is
        self.assertIs(dict.__getitem__(w, "big"), cases["big"])               # beyond int16: as is
        for k, v in cases.items():
            got = w[k]
            if isinstance(v, tuple):
                self.assertIsInstance(got, tuple)
                for a, b in zip(got, v):
                    self.same(a, b)
            else:
                self.same(got, v)
        self.assertEqual(sorted(dict(w.items())), sorted(cases))
        self.same(w.get("g16"), g16)
        self.assertIsNone(w.get("none"))


class TestNames(unittest.TestCase):

    def test_tag_and_paths(self):
        self.assertEqual(lm.tag("smollm2-360m-instruct"), "smollm2_360m")
        self.assertEqual(lm.tag("qwen2.5-0.5b-instruct"), "qwen2_5_0_5b")
        self.assertEqual(lm.board_paths("smollm2-360m-instruct", "/r"),
                         {"lib": "/r/lib/libsmollm2_360m.so", "proj": "/r/llm_project_smollm2_360m",
                          "weights": "/root/smollm2_360m_weights"})
        self.assertEqual(lm.board_paths("stories15m", "/r", "/w")["weights"], "/w")
        self.assertTrue(lm.project_dir("stories15m", "/b").endswith("/b/llm_project_stories15m"))

    def test_legacy_135m(self):
        name = lm.DEFAULT_MODEL
        self.assertEqual(lm.board_paths(name, "/r"),
                         {"lib": "/r/lib/libsmollm2.so", "proj": "/r/llm_project",
                          "weights": "/root/smollm2_weights"})
        self.assertEqual(lm.project_dir(name, "/b"), "/b/llm_project")
        self.assertEqual(lm.study_dir(f"/a/assets/{name}"), "/a/assets/study")
        self.assertEqual(lm.study_dir("/a/assets/stories15m"), "/a/assets/study/stories15m")


if __name__ == "__main__":
    unittest.main()
