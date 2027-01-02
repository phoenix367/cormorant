#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""B0 numeric go / no-go study: SmolLM2-135M-Instruct on the KV260 Q8.8 datapath.

doc/plans/CHAT_PLAN.md §3.2 B0 (results in §9).  Mirrors the BERT study
(demo/bert_squad/scripts/bert_study.py, doc/plans/BERT_PLAN.md §0): a float
reference, and a bit-level emulation of the planned partition (CHAT_PLAN §3.2
B2) under several numeric policies, compared on

  * top-1 next-token agreement with float at every position of the prompt set
    (chat prompts + float's greedy answers, teacher-forced) and of a held-out
    text (WikiText-2 test, 3 x 1024-token windows = the context length);
  * perplexity and mean KL(float || policy) on the held-out text;
  * greedy generation (128 new tokens) per chat prompt: exact-match length
    with float and the full texts side by side;
  * value ranges per tensor class (max |x| before quantisation, saturated
    fraction), logits range, max |matmul accumulator|.

Model: a numpy float64 Llama forward written from the safetensors weights
(RMSNorm, RoPE rotate-half, GQA 9 / 3 heads, SwiGLU, tied LM head, KV cache),
validated against transformers / torch float32 (`validate`).

Emulated datapath (the semantics the scheduler must implement).  Every DDR
tensor is int16 with a power-of-two exponent: value = raw * 2^-f (f = 8 is
ap_fixed<16,8>).  f is a scalar or a vector over the tensor's last-axis
channels (per head for q, k, P); the kernels never see it:

  kernel MatMul   q/k/v/o, gate/up/down, LM head, attention q.K^T and P.V:
                  raw int16 in, exact products summed in ap_fixed<32,16> (an int32
                  raw sum that wraps at 2^31, i.e. |acc| >= 32768 in Q16.16 units —
                  emulated), out_raw = floor(acc_raw / 2^8) (AP_TRN) saturated to
                  int16 (AP_SAT).  Hence f_out[j] = f_in[i] + f_w[i][j] - 8 for every
                  i: weights are encoded (round half to even, saturate) at the rank-1
                  exponent f_w[i][j] = f_out[j] + 8 - f_in[i].
  kernel VectorOP residual add (policy q88 only): raw add, saturate.
  host regions    IEEE double, reductions left to right, read raw * 2^-f[c],
                  write round_half_even(v * 2^f[c]) saturated to int16 (NaN -> 0):
    Gather        embedding row (bf16 table read exactly, or a Q8.8 table)
    RMSNorm       [h = float32(h + delta) — the residual adds, float residual]
                  ss = sum_i h_i*h_i (left to right); r = 1 / sqrt(ss / 576 + 1e-5);
                  y_i = (h_i * r) * gamma_i          (gamma float32 from bf16)
    RoPE          y = x*cos + rotate_half(x)*sin, rotate_half(x) = [-x[32:], x[:32]];
                  float32 tables: inv_j = float32(1 / 100000^(2j/64)),
                  a = float32(float32(pos) * inv_j), cos = float32(cos(a)), sin likewise
    V cache write (p_bits policies) v re-rounded to the cache's exponent
    Softmax       over the causal row (keys 0..pos): k = raw_max - raw_j (integer),
                  e_j = exp(-k * 2^-f_s * scale), scale = 1/sqrt(head_dim) (0.125 for
                  SmolLM2; a 65 536-entry table per f_s, filled with libm exp),
                  p_j = e_j / sum(e) (left to right), written at f_p
    SiLU*up       a = silu(g) * u, silu(g) = g / (1 + exp(-g)) (a 65 536-entry
                  double table per f_g, libm exp), written at f_a
    attention     (hattn policies only) q.K^T, softmax, P.V in double, one write-back
                  (numpy / BLAS order).  xattn (the shipped policy of phase 3,
                  pow2+sink+p12+xattn): the same region with every operation order
                  fixed so that C reproduces it bit for bit — per query row t and
                  head h over the keys j <= pos(t): RoPE(q) unquantised,
                  s_j = dot8(q, k_j) * (1/sqrt(HD)) with dot8 = 8 lane sums
                  acc_l = sum_a q[8a+l]·k[8a+l] (a ascending, starting from the first
                  product) combined ((acc0+acc1)+(acc2+acc3))+((acc4+acc5)+(acc6+acc7)),
                  e_j = exp(s_j - max s) (libm), sum left to right, p_j = e_j / sum,
                  o[d] = sum_j p_j·v_j[d] (j ascending, from the first product),
                  written at f_pv = f_p + f_vc - 8 (the p12 formats; P is never quantised)
    mixed         (pow2+sink+p12+mix, phase 5): prefill calls (forward(phase="prefill"),
                  also every teacher-forced run) use the p12 attention above (q.K^T and
                  P.V as kernel MatMuls, softmax P at 2^-12 on the host; the FPGA
                  kernels in the library), decode steps (phase="decode") the xattn
                  region; both read / write the same K / V caches at the same exponents
  float residual  float32 host tensor (policies other than q88).
  sink            position 0 (<|im_start|>) is not run on the datapath: its K / V
                  rows (a float run of that token, written at the cache exponents)
                  are constants; prefill starts at position 1.
  argmax          first maximum (np.argmax).
Exponents come from a float calibration run over a separate set (WikiText-2
validation + 3 extra prompts), one bit of headroom (MARGIN), see make_formats.
Policies: POLICIES below; recommended pow2+sink+p12 (doc/plans/CHAT_PLAN.md §9).

Profiles (Profile): a checkpoint with a chat template (SmolLM2) is studied as
above; a base model without one (stories15m, CHAT_PLAN §27) on story
beginnings after <s> (STORY_PROMPTS), TinyStories held-out / calibration
stories joined by <s>, its max_position_embeddings as the context (256), and
generation ending at <s> or </s>.

Usage (.venv-export: torch CPU, transformers, safetensors, numpy):
  PY=/home/ivan/projects/axi_demo/.venv-export/bin/python
  $PY demo/chat/scripts/llm_study.py fetch        # WikiText-2 held-out / calibration text -> assets
  $PY demo/chat/scripts/llm_study.py validate     # numpy float64 vs torch float32 (+ template, greedy)
  $PY demo/chat/scripts/llm_study.py study [--policies q88,...] [--quick] [--nogreedy] [--windows N]
  $PY demo/chat/scripts/llm_study.py ablate [--base fit+sink]   # error per tensor class
  $PY demo/chat/scripts/llm_study.py formats [--base pow2+sink+p12]  # exponents + sink K/V -> JSON
  $PY demo/chat/scripts/llm_study.py costs        # decode / prefill bytes and MACs per token

Reproducibly: llm_calibrate.py runs fetch / formats / study / validate from
the inputs pinned in llm_models.json (checkpoint revision, SHA-256 of every
file and text) and checks the formats against the recorded hash; the
environment is requirements-study.txt.

Assets (not in git, see demo/chat/assets/.gitignore): SMOLLM_ASSETS or
demo/chat/assets/smollm2-135m-instruct/ (config.json, model.safetensors,
tokenizer.json, tokenizer_config.json, generation_config.json; `fetch` adds
heldout_wikitext2_test.txt and calib_wikitext2_valid.txt).  From a git
worktree the main checkout's assets are used; --assets / SMOLLM_ASSETS pick
another Llama checkpoint (e.g. assets/smollm2-360m-instruct).  Results:
<assets>/../study/ for SmolLM2-135M, <assets>/../study/<model dir>/ for
others (study_dir).
Deterministic: greedy decoding only, no sampling, fixed data.
"""
import argparse, collections, json, math, os, re, sys, time
import numpy as np

_SRC = {}


def _src(name):
    """inference-scheduler/src/<name>.py (numpy / the standard library only),
    loaded by path once, without the scheduler package."""
    if name not in _SRC:
        import importlib.util
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                         "inference-scheduler", "src", name + ".py")
        spec = importlib.util.spec_from_file_location("_axi_src_" + name, p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod                  # dataclasses look their module up
        spec.loader.exec_module(mod)
        _SRC[name] = mod
    return _SRC[name]


def rowops():
    """inference-scheduler/src/rowops_spec.py: the row-ops unit's integer
    specifications (doc/plans/HOSTOPS_PLAN.md §5)."""
    return _src("rowops_spec")


def i8spec():
    """inference-scheduler/src/int8_spec.py: the 8-bit configuration's integer
    specification (doc/plans/INT8_PLAN.md §6)."""
    return _src("int8_spec")


def vsmx():
    """inference-scheduler/src/vectorop_smx.py: the FPGA softmax's specification."""
    return _src("vectorop_smx")


def arch():
    """inference-scheduler/src/llm_arch.py: the config parser and its guard,
    shared with the scheduler frontend (doc/plans/CHAT_PLAN.md §28)."""
    return _src("llm_arch")


def ckpt():
    """inference-scheduler/src/checkpoint.py: the safetensors reader."""
    return _src("checkpoint")


def weights():
    """inference-scheduler/src/llm_weights.py: the plain block's view of a
    checkpoint (fused projections, partial rotation, multipliers folded in) and,
    as its .rope, src/rope.py — the frontend's own."""
    return _src("llm_weights")


HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import llm_model                                    # noqa: E402
from llm_model import CTX, DEFAULT_MODEL, ProfileError, default_assets, study_dir  # noqa: E402,F401


# ------------------------------------------------------------------ data
MAX_NEW = 128

PARAGRAPH = (
    "The honeybee colony is often described as a superorganism. A single colony can contain "
    "tens of thousands of workers, a few hundred drones and one queen. Workers are sterile "
    "females that change jobs as they age: young bees clean cells and feed larvae, middle-aged "
    "bees build comb and guard the entrance, and the oldest bees fly out to collect nectar, "
    "pollen and water. Foragers share the location of good flowers through the waggle dance, "
    "whose angle and duration encode the direction and distance of the food source. In winter "
    "the colony survives by clustering together and shivering its flight muscles to keep the "
    "centre of the cluster warm.")

PROMPTS = [
    ("factual", [{"role": "user", "content": "What is the capital of France?"}]),
    ("factual-2", [{"role": "user", "content": "Who wrote the novel Pride and Prejudice?"}]),
    ("instruction", [{"role": "user", "content": "Give me three tips for staying focused while studying."}]),
    ("creative", [{"role": "user", "content": "Write a short poem about the ocean."}]),
    ("summarise", [{"role": "user", "content": "Summarize the following paragraph in one sentence.\n\n" + PARAGRAPH}]),
    ("arithmetic", [{"role": "user", "content": "What is 17 + 25?"}]),
    ("word-problem", [{"role": "user", "content": "I have 3 apples, I buy 5 more and then eat 2. How many apples do I have now?"}]),
    ("code", [{"role": "user", "content": "Write a Python function that checks whether a number is prime."}]),
    ("explain", [{"role": "user", "content": "Explain why the sky is blue in simple terms."}]),
    ("translate", [{"role": "user", "content": "Translate 'Good morning, how are you?' into French."}]),
    ("system", [{"role": "system", "content": "You are a concise assistant. Answer in one sentence."},
                {"role": "user", "content": "Why do leaves change color in autumn?"}]),
    ("multi-turn", [{"role": "user", "content": "I'm planning a weekend trip to the mountains."},
                    {"role": "assistant", "content": "That sounds wonderful! Mountain trips are a great way to "
                     "relax and enjoy nature. Do you already know where you would like to go, or would you "
                     "like some suggestions?"},
                    {"role": "user", "content": "I know where I'm going. What should I pack?"}]),
]
# A gate prompt beyond a sliding window (Gemma 3's 512): its prefill and decode steps
# attend through the cut (llm_project.gate_prompts of a model with a window)
WINDOW_PROMPTS = [
    ("long-summary", [{"role": "user", "content": "Summarize the following text in two sentences.\n\n"
                       + "\n\n".join([PARAGRAPH] * 5)}]),
]
# ... and beyond 1280 positions (llm_project.gate_prompts of a library whose context exceeds
# CONTEXT — two q.K^T key ranges, the prefill softmax beyond the unit's 1024 keys) or, at a
# context of 4096 (Qwen3-0.6B's), beyond 3840: Qwen3's 3955 tokens, four key ranges
# (doc/plans/CHAT_PLAN.md §33)
LONG_PROMPTS = [
    ("long-context", [{"role": "user", "content": "Summarize the following text in two sentences.\n\n"
                       + "\n\n".join([PARAGRAPH] * 12)}]),
    ("long-context-4k", [{"role": "user", "content": "Summarize the following text in two sentences.\n\n"
                          + "\n\n".join([PARAGRAPH] * 31)}]),
]
CALIB_PROMPTS = [
    [{"role": "user", "content": "Name three primary colors."}],
    [{"role": "user", "content": "Write a haiku about winter."}],
    [{"role": "user", "content": "How do I reverse a list in Python?"}],
]


# A chat's second turn (the phase-5 gates, llm_project.second_turn_ids): appended
# to a prompt's decoded answer and prefilled at the position the decode reached.
# A text profile's second turn is more story text after the continuation.
SECOND_TURN = [{"role": "user", "content": "Tell me one more fact about it."}]
STORY_SECOND = "Then something surprising happened."


# A base model without a chat template (stories15m: Karpathy's llama2.c model trained on
# TinyStories) is studied on story beginnings in the style of its training data
LONG_STORY = (
    "Once upon a time, in a small village near a big forest, there lived a girl named Lucy. "
    "Lucy had a red hat and a little brown dog called Max. Every morning, Lucy and Max walked "
    "to the river to look at the fish. One sunny day, Lucy saw something shiny in the water. "
    "It was a golden key! Lucy picked it up and looked at it. \"What does this key open?\" she "
    "asked Max. Max wagged his tail and ran into the forest. Lucy followed him past the tall "
    "trees and the big rocks until they came to an old wooden door in a hill.")

STORY_PROMPTS = [
    ("dragon", "Once upon a time, there was a little dragon named Sparky. Sparky could not breathe "
               "fire like the other dragons."),
    ("park", "Lily and her brother Tom went to the park. They saw a big red ball under a tree."),
    ("kitten", "One day, a small kitten got stuck in a tall tree."),
    ("rain", "It was a rainy day and Ben was sad because he could not play outside."),
    ("boat", "Mia had a toy boat. She liked to sail it in the bath."),
    ("birthday", "Today was Sam's birthday. His mom made a big chocolate cake."),
    ("teddy", "Anna could not find her teddy bear anywhere."),
    ("garden", "Grandpa had a beautiful garden with many flowers."),
    ("moon", "Once upon a time, a little girl wanted to touch the moon."),
    ("friends", "Tim and Sue were best friends. One day, they had a fight about a red crayon."),
    ("dialogue", "\"Can I play with your truck?\" asked Max. Leo looked at his shiny new truck and"),
    ("long", LONG_STORY),
]
STORY_CALIB = ["The little bird sang a happy song.", "Once upon a time, there was a big brown bear.",
               "Max liked to run fast."]
STORY_END = "\n<|endoftext|>\n"        # separates the stories of the TinyStories text files
STORY_TEXTS = (("heldout_tinystories_valid.txt", 100, 48),    # (file, first row, stories)
               ("calib_tinystories_valid.txt", 5000, 16))


class Profile(llm_model.Profile):
    """llm_model.Profile (chat or text, sink, end-of-generation ids, context —
    from the checkpoint's files) plus what the study prompts and measures with.
    "chat" (SmolLM2): PROMPTS rendered by the checkpoint's own chat template
    (demo/chat/chat_template.py, as apply_chat_template), WikiText-2 texts.
    "text" (no template: stories15m): story beginnings after the BOS,
    TinyStories texts joined by the BOS, as llama2.c trained the model."""

    def __init__(self, assets):
        super().__init__(assets)
        self.prompts = PROMPTS if self.chat else STORY_PROMPTS
        self.gate_extra = WINDOW_PROMPTS + LONG_PROMPTS if self.chat else []   # gate-only prompts (not studied)
        self.texts = (("heldout_wikitext2_test.txt", "calib_wikitext2_valid.txt") if self.chat
                      else tuple(n for n, _, _ in STORY_TEXTS))

    def prompt_ids(self, tok, p):
        """Token ids of one PROMPTS / STORY_PROMPTS entry, from the sink on: a
        chat rendering as it is (the template writes every special token, so
        none is added: Llama-family templates contain the BOS), a text after
        the BOS."""
        ids = (tok.plain(self.chat_template.render(p)) if self.chat
               else np.concatenate([[self.sink], tok.plain(p)]).astype(np.int64))
        assert ids[0] == self.sink, f"the prompt must start with token {self.sink} (the sink)"
        return ids

    def second_turn_ids(self, tok):
        """A second turn's token ids, no sink: what the template writes after an
        answer to the first prompt up to SECOND_TURN's generation prompt; a text
        profile's STORY_SECOND."""
        return tok.plain(self.chat_template.turn(self.prompts[0][1], SECOND_TURN) if self.chat
                         else STORY_SECOND)

    def heldout_ids(self, tok, assets, name):
        """The held-out / calibration token stream (no sink): WikiText as it is;
        the stories joined by the BOS, as llama2.c trained the model."""
        text = open(os.path.join(assets, name), encoding="utf-8").read()
        if self.chat:
            return tok.plain(text)
        out = []
        for i, s in enumerate(text.split(STORY_END)):
            out += ([self.bos] if i else []) + tok.plain(s).tolist()
        return np.array(out, np.int64)


class Tok:
    def __init__(self, assets):
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(os.path.join(assets, "tokenizer.json"))

    def encode(self, text):
        return np.array(self.t.encode(text).ids, np.int64)

    def plain(self, text):
        """Without the special tokens the post-processor adds (<s> of a Llama tokenizer)."""
        return np.array(self.t.encode(text, add_special_tokens=False).ids, np.int64)

    def decode(self, ids):
        return self.t.decode([int(i) for i in ids], skip_special_tokens=True)


def wikitext_detok(s):
    """Light WikiText detokenisation (after lm-eval-harness' wikitext_detokenizer)."""
    for a, b in ((" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", "."), (" : ", ": "), (" ; ", "; "),
                 (" . ", ". "), (" ! ", "! "), (" ? ", "? "), (" , ", ", "), (" 's", "'s"),
                 ("( ", "("), (" )", ")"), ("\" ", "\""), (" n't", "n't")):
        s = s.replace(a, b)
    return s


def cmd_fetch(args):
    import urllib.request
    if not Profile(args.assets).chat:
        url = "https://datasets-server.huggingface.co/rows?dataset=roneneldan/TinyStories&config=default"
        for name, off, n in STORY_TEXTS:
            with urllib.request.urlopen(f"{url}&split=validation&offset={off}&length={n}") as r:
                rows = json.load(r)["rows"]
            text = STORY_END.join(x["row"]["text"].strip() for x in rows)
            path = os.path.join(args.assets, name)
            open(path, "w", encoding="utf-8").write(text)
            print(f"{path}: {len(rows)} stories, {len(text)} chars (TinyStories validation rows "
                  f"{off}..{off + len(rows) - 1}, CDLA-Sharing-1.0)")
        return
    url = "https://datasets-server.huggingface.co/rows?dataset=Salesforce/wikitext&config=wikitext-2-raw-v1"
    for split, name, nchars in (("test", "heldout_wikitext2_test.txt", 24000),
                                ("validation", "calib_wikitext2_valid.txt", 8000)):
        text, off = "", 0
        while len(text) < nchars:
            with urllib.request.urlopen(f"{url}&split={split}&offset={off}&length=100") as r:
                rows = json.load(r)["rows"]
            if not rows:
                break
            text += "".join(wikitext_detok(x["row"]["text"]) for x in rows)
            off += 100
        path = os.path.join(args.assets, name)
        open(path, "w", encoding="utf-8").write(text)
        print(f"{path}: {len(text)} chars (WikiText-2 raw {split}, CC BY-SA 3.0)")


# ------------------------------------------------------------------ weights / config
def load_safetensors(path):
    """bf16 / f16 / f32 safetensors -> dict of float32 arrays (bf16 upcast exactly);
    a file, or a checkpoint directory (sharded too): src/checkpoint.py."""
    return ckpt().load_safetensors(path)


class Cfg:
    """config.json through inference-scheduler/src/llm_arch.py — the parser and
    guard the scheduler frontend uses too — under the study's names."""

    def __init__(self, assets):
        self._set(arch().LlamaConfig.from_file(os.path.join(assets, "config.json")))

    @classmethod
    def from_dict(cls, c, check=True):
        """From a config.json dict (a VLM's text_config, a test's tiny model)."""
        return cls.from_config(arch().LlamaConfig.from_dict(c, check))

    @classmethod
    def from_config(cls, a):
        """From an llm_arch.LlamaConfig (the frontend's, src/llama.py)."""
        cfg = cls.__new__(cls)
        cfg._set(a)
        return cfg

    def _set(self, a):
        self.L, self.D, self.H, self.KV, self.HD = a.L, a.D, a.H, a.KV, a.HD
        self.F, self.V, self.eps, self.theta = a.FF, a.V, a.eps, a.theta
        self.tied, self.max_pos = a.tied, a.max_pos
        # what llm_weights / rope fold into the plain block (llm_arch.LlamaConfig)
        self.rot, self.rope_scaling, self.window = a.rot, a.rope_scaling, a.window
        self.emb_mult, self.res_mult, self.attn_mult, self.logit_div = (a.emb_mult, a.res_mult,
                                                                          a.attn_mult, a.logit_div)
        # new numerics (CHAT_PLAN §31): the gate activation, (1 + w) norms (folded by llm_weights),
        # q / k head norms, norms of the attention / MLP outputs, per-layer windows and RoPE
        self.act, self.norm_offset, self.qk_norm, self.post_norms = (a.act, a.norm_offset, a.qk_norm,
                                                                     a.post_norms)
        self.layer_types, self.local_theta = a.layer_types, a.local_theta
        self.layer_window = a.layer_window


def rope_tables(cfg, n, layer=None):
    """float32 cos / sin [n, HD] (the host RoPE tables; HF's float32 math up to 1 ulp):
    src/rope.py's half tables (scaling, partial rotation) for both halves; ``layer``:
    that layer's (a sliding layer's own theta, Gemma 3)."""
    lw = weights()
    c, s = lw.rope.half_tables(lw.rope_spec(cfg, layer), n)
    return (np.concatenate([c, c], 1).astype(np.float64), np.concatenate([s, s], 1).astype(np.float64))


def rope_sets(cfg, n):
    """{"global": (cos, sin)[, "local": ...]}: every table set the model's layers use."""
    return {k: rope_tables(cfg, n, li) for k, li in weights().rope_kinds(cfg).items()}


# ------------------------------------------------------------------ numerics
I16_LO, I16_HI = -32768, 32767
_exp_tab, _silu_tab = {}, {}
libm_exp = np.vectorize(math.exp, otypes=[np.float64])   # glibc exp, elementwise (not numpy's SIMD)


def dot8(prod):
    """Row sums of prod [n, HD] in the xattn order: 8 lanes acc_l = sum over a
    (ascending, starting from the first product) of prod[:, 8a + l], combined
    ((acc0 + acc1) + (acc2 + acc3)) + ((acc4 + acc5) + (acc6 + acc7))."""
    n, hd = prod.shape
    acc = np.cumsum(prod.reshape(n, hd // 8, 8), axis=1)[:, -1, :]
    return (((acc[:, 0] + acc[:, 1]) + (acc[:, 2] + acc[:, 3]))
            + ((acc[:, 4] + acc[:, 5]) + (acc[:, 6] + acc[:, 7])))


def exp_table(f_s, scale=0.125):
    """e[k] = exp(-k * 2^-f_s * scale), k = raw_max - raw in [0, 65535] (libm exp);
    scale = 1/sqrt(head_dim) (0.125 for head_dim 64: the values of the study's
    first runs, which hard-coded it)."""
    if (f_s, scale) not in _exp_tab:
        _exp_tab[(f_s, scale)] = np.array([math.exp(-k / 2.0 ** f_s * scale) for k in range(65536)])
    return _exp_tab[(f_s, scale)]


def silu_table(f_g, off=0.0):
    """silu(g) = g / (1 + exp(-g)) for every raw int16 r, g = (r + off) * 2^-f_g
    (off = 1/2 with the floor-bias fix), libm exp."""
    if (f_g, off) not in _silu_tab:
        t = np.empty(65536)
        for i in range(65536):
            g = (i - 32768 + off) / 2.0 ** f_g
            t[i] = g / (1.0 + math.exp(-g)) if g > -700 else 0.0
        _silu_tab[(f_g, off)] = t
    return _silu_tab[(f_g, off)]


# GELU, tanh approximation (Hugging Face's gelu_pytorch_tanh, Gemma's MLP):
# 0.5 g (1 + tanh(sqrt(2/pi) (g + 0.044715 g^3))) = g / (1 + exp(z)),
# z = GELU_K (g + GELU_A g^3), GELU_K = -2 sqrt(2/pi) — libm exp only (as SiLU)
GELU_K, GELU_A = -1.5957691216057308, 0.044715
_gelu_tab = {}


def gelu_tanh(g):
    """float GELU tanh of an array (the float reference)."""
    with np.errstate(over="ignore"):
        return g / (1.0 + np.exp(GELU_K * (g + GELU_A * g * g * g)))


def gelu_table(f_g, off=0.0):
    """gelu_tanh(g) for every raw int16 r, g = (r + off) * 2^-f_g: g / (1 + exp(z)),
    z = GELU_K * (g + GELU_A * g * g * g) in that order (0 for z >= 700), libm exp."""
    if (f_g, off) not in _gelu_tab:
        t = np.empty(65536)
        for i in range(65536):
            g = (i - 32768 + off) / 2.0 ** f_g
            z = GELU_K * (g + GELU_A * g * g * g)
            t[i] = g / (1.0 + math.exp(z)) if z < 700.0 else 0.0
        _gelu_tab[(f_g, off)] = t
    return _gelu_tab[(f_g, off)]


class Stats:
    """Per tensor class and layer: max |x| before quantisation, saturated / total
    elements (kernel accumulators "acc:*": max |acc| in Q16.16 units — ap_fixed<32,16>
    wraps at 32768 — and wrapped elements); optionally per-channel maxima (the
    calibration input of the calibrated policies)."""
    def __init__(self, L):
        self.L = L
        self.d = {}
        self.ch = {}

    def add(self, key, l, mx, sat, n):
        e = self.d.setdefault(key, [np.zeros(self.L + 1), np.zeros(self.L + 1, np.int64), np.zeros(self.L + 1, np.int64)])
        e[0][l] = max(e[0][l], mx); e[1][l] += sat; e[2][l] += n

    def add_ch(self, key, l, v, sl=None, n=None):
        cur = self.ch.get((key, l))
        if sl is not None:
            full = np.zeros(n) if cur is None else cur
            full[sl] = np.maximum(full[sl], v)
            self.ch[(key, l)] = full
        else:
            self.ch[(key, l)] = v.copy() if cur is None else np.maximum(cur, v)

    def summary(self):
        return {k: dict(max=float(v[0].max()), argmax_layer=int(v[0].argmax()), sat=int(v[1].sum()),
                        n=int(v[2].sum()), per_layer_max=[float(x) for x in v[0]])
                for k, v in sorted(self.d.items())}


I8_CAND = 8            # candidate int8 exponents: the calibration maximum's and 7 finer (clipping) ones


class I8Sse:
    """Least-error static int8 exponents (doc/plans/INT8_PLAN.md §6), one per group of a key:
    from the float calibration's maxima (``group``) the int8 exponent that does not clip; then, over
    the calibration data again, the squared error of rounding at that exponent and the I8_CAND - 1
    finer ones (``add_key``); ``best``: the least-error candidate per group."""

    def __init__(self):
        self.f8max, self.sse, self.lim = {}, {}, {}

    def group(self, key, maxima, lo=-128, hi=127):
        s8 = i8spec()
        self.f8max[key] = np.array([s8.base_exponent(float(m)) for m in np.ravel(maxima)], np.int64)
        self.sse[key] = np.zeros((len(self.f8max[key]), I8_CAND))
        self.lim[key] = (lo, hi)

    def add_key(self, key, x):                         # x [rows, groups, n] (float values)
        f0 = self.f8max[key]
        lo, hi = self.lim[key]
        for c in range(I8_CAND):
            sc = p2(f0 + c)[None, :, None]
            r = np.clip(np.rint(x * sc), lo, hi) / sc
            self.sse[key][:, c] += ((r - x) ** 2).sum(axis=(0, 2))

    def best(self):
        return {k: self.f8max[k] + self.sse[k].argmin(axis=1) for k in self.sse}


class I8Cal(I8Sse):
    """The static 8-bit operands' exponents (I8Sse): q per head, the K / V caches per KV head,
    the o projection's input (P.V's output) per tensor; ``add`` over the calibration text;
    ``formats``: the least-error candidates as the format classes q8 / k8 / vc8 / pv8, and the
    blocked inputs' int16 exponents (BLOCKED, xf)."""
    RANGE = {"q": (-128, 127), "k": (-127, 127), "vc": (-127, 127), "pv": (-128, 127)}

    # the blocked inputs of the linears (the RMSNorm / SiLU * up outputs): their int16 exponent
    # becomes E8 + 8, E8 the int8 exponent of the calibration maximum — the producer writes on a
    # grid finer than any block's (the int16 formats cap these classes at 8 for the int16 weights'
    # sake, which the 8-bit weights, per output channel, do not need)
    BLOCKED = ("x", "x2", "a")
    SRC = {"q": "q", "k": "k", "vc": "v", "pv": "pv"}     # the float classes of the static operands

    def __init__(self, ch, cfg, blocked=None, final=(("xf", "xf"),), src=None, layers=None, final_layer=None):
        """``blocked``: the blocked input classes per layer (BLOCKED); ``final``: (format class,
        float class) pairs of the blocked inputs at layer ``final_layer`` (cfg.L: the LM head's
        xf; the vision connector's xs, which is xf rearranged); ``src``: the float classes of q /
        k / vc / pv (SRC; the vision encoder records V after its bias as vc); ``layers``: the
        attention layers (range(cfg.L))."""
        super().__init__()
        s8 = i8spec()
        layers = list(range(cfg.L)) if layers is None else list(layers)
        self.base16 = {}
        for l in layers:
            for cls in (self.BLOCKED if blocked is None else blocked):
                if (cls, l) in ch:                 # (a layer without it: SmolVLA's last VLM layer)
                    self.base16[(cls, l)] = s8.base_exponent(float(np.max(ch[(cls, l)]))) + 8
        fl = cfg.L if final_layer is None else final_layer
        for cls, fcls in final:
            self.base16[(cls, fl)] = s8.base_exponent(float(np.max(ch[(fcls, fl)]))) + 8
        for l in layers:                           # i8ob: the o input's block base (int8)
            if ("pv", l) in ch:
                self.base16[("pvb", l)] = s8.base_exponent(float(np.max(ch[("pv", l)])))
        groups = {"q": cfg.H, "k": cfg.KV, "vc": cfg.KV, "pv": 1}
        src = dict(self.SRC, **(src or {}))
        for l in layers:
            for cls, n in groups.items():
                key = (src[cls], l) if (src[cls], l) in ch else (cls, l)   # (SmolVLA's cross V': vc)
                if key in ch:
                    self.group((cls, l), np.asarray(ch[key], np.float64).reshape(n, -1).max(axis=1),
                               *self.RANGE[cls])

    def add(self, cls, l, x):                          # x [rows, groups, n] (float values)
        self.add_key((cls, l), x)

    def formats(self):
        f = {(cls + "8", l): v for (cls, l), v in self.best().items()}
        f.update(self.base16)
        return f


class Seq:
    """One sequence's KV cache: per layer K, V [KV, cap, HD] (values as stored in DDR)."""
    def __init__(self, cfg, cap):
        self.k = [np.zeros((cfg.KV, cap, cfg.HD)) for _ in range(cfg.L)]
        self.v = [np.zeros((cfg.KV, cap, cfg.HD)) for _ in range(cfg.L)]
        self.n = 0


# weights: (name in the layer, input class, output class) — src/llm_weights.py's table
LINEARS = {k: (name, ci, co) for k, name, ci, co in weights().LINEARS}


def lm_weight(W, cfg):
    """The LM head as Hugging Face builds it (llm_weights.Prepared): the embedding
    when tied (a stored lm_head is ignored), else lm_head.weight; logits_scaling
    folded in."""
    return weights().prepare(cfg, W)["lm_head.weight"]


def p2(e):
    return np.power(2.0, e)


def bf16(x):
    """round to bfloat16 (nearest even), returned as float64."""
    u = np.asarray(x, np.float64).astype(np.float32).view(np.uint32)
    u = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u.view(np.float32).astype(np.float64)


# kernel outputs the host consumes (RoPE, SiLU*up, the residual adds); softmax and
# argmax are shift-invariant, so the floor-bias fix does not apply to s / logits
HOST_READ = ("q0", "k0", "g", "u", "o", "d")


class EncodedWeights(dict):
    """An emulation's encoded weights (Model.w), held small and given back on every read as
    the arrays the encoding made — a transient copy with the same bits: an integer grid
    (the int8 weights, int64) in the narrowest of int8 / int16 that holds it, a float64
    grid of int16 values (the int16 path) as int16 with its negative zeros noted.
    Qwen3-0.6B's 8-bit model: 4.5 GB of weights as 0.6 (llm_sched_check.py)."""

    class _Packed:
        __slots__ = ("a", "dtype", "negz")

        def __init__(self, a, dtype, negz):
            self.a, self.dtype, self.negz = a, dtype, negz

        def unpack(self):
            out = self.a.astype(self.dtype)
            if self.negz is not None:
                np.put(out, self.negz, -0.0)
            return out

    @classmethod
    def pack(cls, v):
        if isinstance(v, tuple):
            return tuple(cls.pack(x) for x in v)
        if not isinstance(v, np.ndarray) or v.size < 4096:
            return v
        lo, hi = v.min(), v.max()
        if v.dtype.kind == "i":
            for t in (np.int8, np.int16):
                if np.iinfo(t).min <= lo and hi <= np.iinfo(t).max:
                    return cls._Packed(v.astype(t), v.dtype, None)
        elif v.dtype == np.float64 and I16_LO <= lo and hi <= I16_HI and np.array_equal(np.rint(v), v):
            negz = np.flatnonzero((v == 0) & np.signbit(v))
            return cls._Packed(v.astype(np.int16), v.dtype, negz if negz.size else None)
        return v

    @classmethod
    def unpack(cls, v):
        if isinstance(v, tuple):
            return tuple(cls.unpack(x) for x in v)
        return v.unpack() if isinstance(v, cls._Packed) else v

    def __setitem__(self, k, v):
        super().__setitem__(k, self.pack(v))

    def __getitem__(self, k):
        return self.unpack(super().__getitem__(k))

    def get(self, k, default=None):
        return self[k] if k in self else default

    def values(self):
        return [self[k] for k in self]

    def items(self):
        return [(k, self[k]) for k in self]


class Model:
    """numpy Llama forward.

    pol None: the float64 reference.  Otherwise the emulation; fmt holds the
    exponents: fmt[(cls, l)] = f (int, or an int vector over the channels of the
    tensor's last axis; per head for q, k, s, p) — a value x is stored as the
    int16 round/floor(x * 2^f); fmt[("sh", key, l)] = the kernel's output shift
    (8 on today's bitstream; per head for "s" / "pv").  Unset exponents are 8
    (ap_fixed<16,8>).  Weight exponents follow: fw[i][j] = f_out[j] + sh - f_in[i],
    so every kernel call keeps out = floor(sum a_raw * w_raw / 2^sh) unchanged.
    sink: position 0 is not run on the datapath — its K / V (and logits) come
    from a float run of that token (sink_model), written into the cache at the
    cache's exponents (a constant of the application: position 0 is always
    <|im_start|>)."""
    # positions: the RoPE tables' rows when a library holds more than 2 * CTX
    # (Qwen3-0.6B's 4096, llm_project.context; doc/plans/CHAT_PLAN.md §33)

    # the 8-bit configuration's switches (set in __init__; the class defaults keep the models of
    # the other studies, which reuse these methods without this __init__, on the int16 path)
    i8 = i8_attn = i8_head = i8_oblk = i8_head_a16 = i8_a16 = i8_pt = i8_r1 = i8_p16 = i8_k16 = False
    i8cal = None

    def __init__(self, W, cfg, pol=None, fmt=None, cos_sin=None, sink=None, sink_model=None,
                 record_ch=False, base=None, positions=0):
        self.cfg = cfg
        self.pol = pol or {}
        self.q = pol is not None
        self.fa_diag = bool(self.pol.get("float_acts"))
        self.qclasses = self.pol.get("qclasses")          # ablation: only these classes are quantised
        self.bf = bool(self.pol.get("bf16"))               # yardstick: float path, bf16 at every boundary
        self.floor_fix = bool(self.pol.get("floor_fix"))
        self.hattn = bool(self.pol.get("hattn"))           # attention as one float host region
        # ... with a fixed operation order (C-exact): True = always; "decode" = only in
        # decode steps, prefill attention per the p_bits formats (the mixed policy)
        self.xattn_mode = self.pol.get("xattn") or False
        self.phase = "prefill"                             # forward(..., phase=)
        if self.bf:
            self.q = False
        self.i8 = self.q and bool(self.pol.get("i8"))     # the 8-bit kernels (doc/plans/INT8_PLAN.md)
        self.i8_attn = self.i8 and self.pol.get("i8_attn", True)
        self.i8_head = self.i8 and self.pol.get("i8_head", True)
        self.i8_oblk = self.i8 and bool(self.pol.get("i8_oblk"))
        self.i8_head_a16 = self.i8_head and bool(self.pol.get("i8_head_a16"))
        self.i8_a16 = self.i8 and bool(self.pol.get("i8_a16"))    # every linear W8A16 (§10.9)
        self.i8_pt = self.i8 and bool(self.pol.get("i8_pt"))      # P2: prefill rows per token
        # the row-ops unit's int8 outputs (INT8_PLAN §10.10): q / k from ROPE and the V cache
        # from v's COPY rounded once at the int8 exponents, sat8 to [-127, 127] (i8r1; no int16
        # V cache between v and vc8); P.V as W8A16 on MatmulKernel8, the
        # softmax's int16 P times the int8 V cache (i8p16; no blocked P)
        self.i8_r1 = self.i8_attn and bool(self.pol.get("i8_r1"))
        self.i8_p16 = self.i8_attn and bool(self.pol.get("i8_p16"))
        # INT8_PLAN §11.9: without MatmulKernel8, P.V writes the o input as int16 at the pv
        # class's coarsest exponent and o_proj is a W8A16 linear like the others (i8o16)
        self.i8_o16 = self.i8_attn and bool(self.pol.get("i8_o16"))
        # the K cache int16 at the int16 policy's k exponents (i8k16; Qwen3, whose keys lose
        # too much at one int8 exponent per head): ROPE writes k as int16, q.K^T on ConvKernel8
        # with the cache as int16 conv weights (fmt b5: int8_spec.w16_operand) times the int8 q
        self.i8_k16 = self.i8_attn and bool(self.pol.get("i8_k16"))
        self.fmt = fmt or {}
        if self.pol.get("res_bits") and ("res", cfg.L) in self.fmt:
            # the calibrated int32 residual's exponent (make_formats: a residual beyond 2^16)
            self.pol = dict(self.pol, res_bits=int(self.fmt[("res", cfg.L)]))
        self.sink = self.pol.get("sink", False) if sink is None else sink
        self.sink_model = sink_model
        self._sink = {}
        self.record_ch = record_ch
        self.i8cal = None                                  # an I8Cal: pass 2 of the 8-bit calibration
        W = weights().prepare(cfg, W)       # the plain block's tensors, as the frontend reads them
        L, H, KV = cfg.L, cfg.H, cfg.KV
        self.grp = np.arange(H) // (H // KV)
        # the RoPE tables per kind (weights().rope_kinds: "global", a sliding layers' "local")
        cs = cos_sin if isinstance(cos_sin, dict) else ({"global": cos_sin} if cos_sin is not None else {})
        self.cs = {k: cs[k] if k in cs else rope_tables(cfg, max(2 * CTX, int(positions)), li)
                   for k, li in weights().rope_kinds(cfg).items()}
        self.cos, self.sin = self.cs["global"]
        g64 = lambda n: W[n].astype(np.float64)
        self.gin = [g64(f"model.layers.{l}.input_layernorm.weight") for l in range(L)]
        self.gpost = [g64(f"model.layers.{l}.post_attention_layernorm.weight") for l in range(L)]
        self.gfin = g64("model.norm.weight")
        # q / k head norms [HD] (cfg.qk_norm), attention / MLP output norms [D] (cfg.post_norms)
        self.gqn = [g64(f"model.layers.{l}.self_attn.q_norm.weight") for l in range(L)] if cfg.qk_norm else None
        self.gkn = [g64(f"model.layers.{l}.self_attn.k_norm.weight") for l in range(L)] if cfg.qk_norm else None
        self.gao = [g64(f"model.layers.{l}.attn_out_norm.weight") for l in range(L)] if cfg.post_norms else None
        self.gmo = [g64(f"model.layers.{l}.mlp_out_norm.weight") for l in range(L)] if cfg.post_norms else None
        # the embedding multiplier: a float32 product at the lookup (Granite, Gemma's sqrt(hidden))
        self.emb_scale = float(getattr(cfg, "emb_mult", 1.0))
        E = W["model.embed_tokens.weight"]
        lm = lm_weight(W, cfg)
        self.stats = Stats(L)
        self.wsat = 0
        if base is not None and not self.q:
            self.w = base.w
        else:
            self.w = EncodedWeights() if self.q else {}
            for l in range(L):
                for key, (name, ci, co) in LINEARS.items():
                    self.w[(l, key)] = self._enc(W[f"model.layers.{l}.{name}.weight"].T, l, key, ci, co)
            self.w[(L, "lm")] = self._enc(lm.T, L, "lm", "xf", "logits")
        if base is None and hasattr(W, "unread"):
            # every tensor read: one this model does not use is a block feature it does not implement
            ckpt().check_consumed(W, "llm_study.Model", ignore=("lm_head.weight",) if cfg.tied else ())
        if not self.q or self.pol.get("emb") == "float":
            self.emb = E                                  # bf16 values as float32 (host table)
        else:
            self.emb = np.clip(np.round(E.astype(np.float64) * 256.0), I16_LO, I16_HI).astype(np.float32) / 256.0

    # ---- exponents
    def E(self, cls, l):
        if (cls, l) in self.fmt:
            return self.fmt[(cls, l)]
        if cls == "s":        # per head: f_q[h] + f_k[g(h)] - sh
            return self.Eh("q", l, self.cfg.H) + self.Eh("k", l, self.cfg.KV)[self.grp] - self.sh("s", l)
        if cls == "vc":       # the V cache: the v projection's output unless the host re-rounds it
            return self.E("v", l)
        if cls == "pv":       # per channel of [T, H*HD]: f_p[h] + f_vc[g(h), c] - sh[h]
            ph = self.Eh("p", l, self.cfg.H) - self.sh("pv", l)
            v = self.Ev("vc", l, self.cfg.KV * self.cfg.HD).reshape(self.cfg.KV, self.cfg.HD)
            return (ph[:, None] + v[self.grp]).reshape(-1)
        return 8

    def Eh(self, cls, l, n):                  # as a per-head / per-channel vector of length n
        e = self.E(cls, l)
        return np.full(n, e, np.int64) if np.ndim(e) == 0 else np.asarray(e, np.int64)

    def Ev(self, cls, l, n):
        return self.Eh(cls, l, n)

    def sh(self, key, l):
        v = self.fmt.get(("sh", key, l), 8)
        if key in ("s", "pv"):
            return np.full(self.cfg.H, v, np.int64) if np.ndim(v) == 0 else np.asarray(v, np.int64)
        return v

    def _enc(self, Wt, l, key, ci, co):
        Wt = np.ascontiguousarray(Wt, np.float64)
        if not self.q:
            return Wt
        K, N = Wt.shape
        if self.i8 and (key != "lm" or self.i8_head):   # int8, a power-of-two exponent per output column
            wq, fw = i8spec().encode_weights(Wt, axis=1)
            if self.i8_pt and key != "lm" and not self.pol.get("i8_pt_noclamp"):
                # P2 (INT8_PLAN §10.9): ConvKernel8 takes the weight as x, its per-column grid
                # fw - f_out through x's block shift: within 7 of the coarsest; finer columns
                # are encoded coarser
                eo = np.broadcast_to(np.asarray(self.Ev(co, l, N), np.int64), (N,))
                c = fw - eo
                lim = int(c.min()) + i8spec().DELTA_MAX
                over = c > lim
                if over.any():
                    fw = np.where(over, eo + lim, fw)
                    wq = np.where(over[None, :], np.clip(np.rint(Wt * p2(fw)[None, :]), -127, 127),
                                  wq).astype(np.int64)
            return wq, fw
        fa, fo, sh = self.Ev(ci, l, K), self.Ev(co, l, N), self.sh(key, l)
        assert sh == 8
        sc = p2(fo + sh)[None, :] / p2(fa)[:, None]      # 2^fw, fw = f_out + sh - f_in
        if self.pol.get("float_weights"):
            return Wt * sc                              # unrounded (diagnostic)
        r = np.round(Wt * sc)
        self.wsat += int(((r < I16_LO) | (r > I16_HI)).sum())
        return np.clip(r, I16_LO, I16_HI)

    def exact(self, cls):
        return self.fa_diag or (self.qclasses is not None and cls not in self.qclasses)

    # ---- primitives
    def host(self, v, cls, l, e, record=True):
        """host-region write-back of a 2-D [rows, C] tensor: round half to even +
        saturate at 2^-e (e scalar or per channel)."""
        mx = float(np.abs(v).max()) if v.size else 0.0
        if self.record_ch and record and v.size:
            self.stats.add_ch(cls, l, np.abs(v).max(0))
        if not self.q:
            self.stats.add(cls, l, mx, int((np.abs(v) * 256.0 > 32767.5).sum()), v.size)
            return bf16(v) if self.bf else v
        if self.exact(cls):
            self.stats.add(cls, l, mx, 0, v.size)
            return v
        r = np.round(np.nan_to_num(v, nan=0.0) * p2(e))
        sat = int(((r < I16_LO) | (r > I16_HI)).sum())
        self.stats.add(cls, l, mx, sat, v.size)
        return np.clip(r, I16_LO, I16_HI) / p2(e)

    def kmm(self, a_raw, b_raw, fo, sh, co, l):
        """kernel MatMul on raw int16 operands (exact products / sums, ap_fixed<32,16>
        wrap, floor(acc / 2^sh), saturate); returns the value at exponent fo."""
        acc = a_raw @ b_raw                             # exact: integers < 2^53
        amax = float(np.abs(acc).max()) if acc.size else 0.0
        self.stats.add("acc:" + co, l, amax / 65536.0, int((np.abs(acc) >= 2.0 ** 31).sum()), acc.size)
        y = acc / p2(sh) / p2(fo)
        ymax = float(np.abs(y).max()) if y.size else 0.0
        if self.exact(co):
            self.stats.add(co, l, ymax, 0, y.size)
            return y
        if amax >= 2.0 ** 31:                           # ap_fixed<32,16> wraps
            acc = np.mod(acc + 2.0 ** 31, 2.0 ** 32) - 2.0 ** 31
        r = np.floor(acc / p2(sh))                      # AP_TRN
        sat = int(((r < I16_LO) | (r > I16_HI)).sum())
        self.stats.add(co, l, ymax, sat, r.size)
        r = np.clip(r, I16_LO, I16_HI)                  # AP_SAT
        if self.floor_fix and co in HOST_READ:          # the host reads floor(x) + 1/2 LSB
            r = r + 0.5
        return r / p2(fo)

    def fmm(self, a, b, co, l, sl=None, n=None, rec=True):
        """float reference matmul (+ range statistics)."""
        y = a @ b
        if y.size:
            self.stats.add(co, l, float(np.abs(y).max()), int((np.abs(y) * 256.0 >= 32768).sum()), y.size)
            if self.record_ch and rec:
                self.stats.add_ch(co, l, np.abs(y).max(0), sl, n)
        return bf16(y) if self.bf else y

    def lin(self, x, l, key):
        cfg = self.cfg
        ci, co = ("xf", "logits") if key == "lm" else LINEARS[key][1:]
        if not self.q:
            return self.fmm(x, self.w[(l, key)], co, l)
        if self.i8 and (key != "lm" or self.i8_head):
            return self.lin8(x, l, key, ci, co)
        return self.kmm(x * p2(self.E(ci, l)), self.w[(l, key)], self.E(co, l), self.sh(key, l), co, l)

    def acc8(self, acc, co, l):
        """the 8-bit accumulator: its peak (in units of the ACC_BITS range) and overflow count in
        the statistics ("acc8:" + class), then the two's complement wrap."""
        s8 = i8spec()
        lim = 2.0 ** (s8.ACC_BITS - 1)
        amax = float(np.abs(acc).max()) if acc.size else 0.0
        self.stats.add("acc8:" + co, l, amax / lim, int((np.abs(acc) >= lim).sum()), acc.size)
        return s8.wrap(acc)

    def lin8(self, x, l, key, ci, co):
        """The 8-bit kernels' linear (doc/plans/INT8_PLAN.md §6; int8_spec): the input's
        producer rounds its int16 value (at the class's 16-bit exponents f16) to int8 blocks of
        32 at the base exponent f8 = min f16 - 8 — static (d = 0) for the o projection, whose
        input is ConvKernel's P.V output; int8 weights per output channel; the exact
        block-shifted sums; rne + saturation to int16 at the output's exponents (row ops read
        it)."""
        if key == "lm" and x.shape[0] > self.LM8_ROWS:
            # the head in row pieces (the rows are independent, the statistics take maxima and
            # sums): a 1024-row window over Gemma 3's 262144 columns is 2 GiB per temporary
            return np.concatenate([self.lin8(x[i:i + self.LM8_ROWS], l, key, ci, co)
                                   for i in range(0, x.shape[0], self.LM8_ROWS)])
        s8 = i8spec()
        wq, fw = self.w[(l, key)]
        K = wq.shape[0]
        if self.i8_pt and self.phase == "prefill" and key != "lm":
            return self.lin8_pt(x, l, key, ci, co)
        if self.i8_a16 and key != "lm" and not (key == "o" and self.i8_attn and ("pv8", l) in self.fmt
                                                 and not getattr(self, "i8_o16", False)):
            # W8A16 (§10.9): the producer writes int16 at one exponent (a class with several
            # takes its coarsest), the kernel multiplies it as it is (an o projection whose
            # input P.V wrote as int8 reads it as int8: below)
            e16 = int(np.asarray(self.Ev(ci, l, K)).min())
            x16 = np.clip(np.rint(x * p2(e16)), I16_LO, I16_HI).astype(np.int64)
            # the 8-bit kernels read it saturated at W16_HI (INT8_PLAN §11.5)
            acc, g = s8.matmul_w8a16(x16, e16, wq, fw, acc_bits=63, clamp=True)
            return self.out16(acc, g, co, l)
        if key == "lm" and self.i8_head_a16:              # W8A16: the int16 input as it is
            e16 = int(np.asarray(self.Ev(ci, l, K)).min())
            assert (self.Ev(ci, l, K) == e16).all(), "the W8A16 input has one exponent"
            acc, g = s8.matmul_w8a16(np.rint(x * p2(e16)).astype(np.int64), e16, wq, fw, acc_bits=63,
                                     clamp=True)
            return self.out16(acc, g, co, l)
        if key == "o" and self.i8_oblk:
            # blocks at the base pvb: P.V wrote them (attn8_head; the values re-derive the same
            # MatMul exactly), or a 16-bit attention's int16 output rounds to them
            f8 = int(self.fmt[("pvb", l)])
            if self.i8_attn:
                xq, xd = s8.block_round_float(x, f8)
            else:
                e16 = self.Ev(ci, l, K)
                xq, xd = s8.block_round(np.rint(x * p2(e16)[None, :]).astype(np.int64), e16 - f8)
        elif key == "o" and self.i8_attn and ("pv8", l) in self.fmt:    # P.V wrote int8 (attn8_head)
            f8 = int(np.asarray(self.fmt[("pv8", l)]).flat[0])
            xq, xd = np.rint(x * p2(f8)).astype(np.int64), 0
        else:
            e16 = self.Ev(ci, l, K)
            f8 = int(e16.min()) - 8
            if key == "o" and ("pv8", l) in self.fmt:       # a 16-bit P.V (i8lin): static at pv8
                f8 = int(np.asarray(self.fmt[("pv8", l)]).flat[0])
            A = np.rint(x * p2(e16)[None, :]).astype(np.int64)
            pad = (-K) % s8.BLOCK                          # K to whole blocks (SmolVLA's expert: 720)
            if pad:
                A, e16 = np.pad(A, ((0, 0), (0, pad))), np.pad(e16, (0, pad), mode="edge")
                wq = np.pad(wq, ((0, pad), (0, 0)))
            xq, xd = s8.block_round(A, e16 - f8, dmax=0 if key == "o" else s8.DELTA_MAX)
        acc, g = s8.matmul(xq, f8, xd, wq, fw, acc_bits=63)
        return self.out16(acc, g, co, l)

    def lin8_pt(self, x, l, key, ci, co):
        """P2 (INT8_PLAN §10.9): a prefill linear on ConvKernel8 with swapped roles.  The
        producer's int16 (at the class's coarsest exponent) is rounded per token row to int8 in
        [-127, 127] at the row's own exponent (the conv weights, one exponent per output
        channel); the weight's columns (x) carry fw - f_out within 7 of each other (_enc); the
        exact sums, rne + saturation to int16 at the output's exponents."""
        s8 = i8spec()
        wq, fw = self.w[(l, key)]
        K = wq.shape[0]
        e16 = int(np.asarray(self.Ev(ci, l, K)).min())
        A = np.clip(np.rint(x * p2(e16)), I16_LO, I16_HI).astype(np.int64)
        amax = np.abs(A).max(axis=1)
        # the row's shift k >= 0: the smallest with every rne(A / 2^k) within [-127, 127]
        k = np.full(A.shape[0], -1, np.int64)
        for kk in range(0, 10):                         # |A| <= 2^15: k <= 9
            k = np.where((k < 0) & (s8.rne_shr(amax, kk) <= 127), kk, k)
        q = np.clip(s8.rne_shr(A, k[:, None]), -127, 127)
        f_t = e16 - k
        acc = np.rint(q.astype(np.float64) @ wq.astype(np.float64)).astype(np.int64)
        acc = self.acc8(acc, co, l)
        g = f_t[:, None] + np.asarray(fw, np.int64)[None, :]
        eo = self.Ev(co, l, acc.shape[-1])
        r = s8.requant(acc, g, np.asarray(eo)[None, :] if np.ndim(eo) else eo, I16_LO, I16_HI)
        self.stats.add(co, l, float(np.abs(acc * np.exp2(-g.astype(np.float64))).max()) if acc.size else 0.0,
                       int(((r == I16_LO) | (r == I16_HI)).sum()), r.size)
        return r / p2(eo)[None, :]

    def out16(self, acc, g, co, l):
        """An 8-bit kernel's accumulator (value acc * 2^-g) written as int16 at co's exponents:
        the accumulator's wrap (acc8), rne, saturation; the value range in the statistics."""
        acc = self.acc8(acc, co, l)
        eo = self.Ev(co, l, acc.shape[-1])
        r = i8spec().requant(acc, g, eo, I16_LO, I16_HI)
        self.stats.add(co, l, float(np.abs(acc * p2(-g)[None, :]).max()) if acc.size else 0.0,
                       int(((r == I16_LO) | (r == I16_HI)).sum()), r.size)
        return r / p2(eo)[None, :]

    LM8_ROWS = 128        # lin8: the LM head's rows per piece
    P8_BASE = 6           # P's int8 base exponent: 127 * 2^-6 > 1, blocks down to 2^-13
    P8_SRC = 14           # the softmax writes P at 2^-14 (int16) before the block rounding

    def attn8_head(self, qh, Kg, Vg, mask, fq, fk, fs, fv, fpv, l, unit, h=0, g=0):
        """One head of the 8-bit attention (doc/plans/INT8_PLAN.md §6): q int8 static per head,
        the K / V caches int8 per head in [-127, 127] (the packed operand), the scores at their
        int16 exponent (rne), P from the softmax at 2^-14 rounded to int8 blocks of 32 keys at
        base 2^-6, P.V at the o input's int16 exponents.  The caches' int8 values are the
        int16 ones rounded once (rne) — what the writer of the cache stores.  The static
        exponents are the 8-bit calibration's (I8Cal: formats q8 / k8 / vc8 / pv8; else the
        int16 ones - 8); with pv8, P.V writes the o input as int8 at it."""
        s8 = i8spec()
        def f8(cls, i, dflt):
            return int(self.fmt[(cls, l)][i]) if (cls, l) in self.fmt else dflt
        fq8, fk8 = f8("q8", h, int(fq) - 8), f8("k8", g, int(fk) - 8)
        fv8 = np.full(len(fv), f8("vc8", g, 0)) if ("vc8", l) in self.fmt else np.asarray(fv, np.int64) - 8
        q8 = np.clip(np.rint(qh * p2(fq8)), s8.I8_LO, s8.I8_HI).astype(np.int64)
        if self.i8_k16:
            # the int16 K cache at the k class's exponent (ROPE's int16 output) as ConvKernel8's
            # int16 conv weights (fmt b5): w16_operand, products summed exactly, one rounding
            k16 = s8.w16_operand(np.clip(np.rint(Kg * p2(int(fk))), I16_LO, I16_HI))
            acc, g = s8.matmul_w8a16(q8, fq8, k16.T, np.full(Kg.shape[0], int(fk)), acc_bits=63)
        else:
            k8 = np.clip(np.rint(Kg * p2(fk8)), s8.W8_LO, s8.W8_HI).astype(np.int64)
            acc, g = s8.matmul(q8, fq8, 0, k8.T, np.full(Kg.shape[0], fk8), acc_bits=63)
        acc = self.acc8(acc, "s", l)
        s = s8.requant(acc, g, int(fs), I16_LO, I16_HI) / p2(fs)
        p = self.softmax(s, mask, fs, self.P8_SRC, l, unit=unit)
        v8 = np.clip(np.rint(Vg * p2(fv8)[None, :]), s8.W8_LO, s8.W8_HI).astype(np.int64)
        if self.i8_p16:
            # W8A16 on MatmulKernel8: the softmax's int16 P (2^-14) times the int8 V, exact
            A16 = np.rint(p * p2(self.P8_SRC)).astype(np.int64)
            acc, g = s8.matmul_w8a16(A16, self.P8_SRC, v8, fv8, acc_bits=63, clamp=True)
        else:
            pad = (-p.shape[1]) % s8.BLOCK
            A = np.rint(np.pad(p, ((0, 0), (0, pad))) * p2(self.P8_SRC)).astype(np.int64)
            P8, Pd = s8.block_round(A, self.P8_SRC - self.P8_BASE)
            acc, g = s8.matmul(P8, self.P8_BASE, Pd, np.pad(v8, ((0, pad), (0, 0))), fv8, acc_bits=63)
        acc = self.acc8(acc, "pv", l)
        if getattr(self, "i8_o16", False):                 # int16 at the o input's one exponent
            fo = int(np.asarray(self.Ev("pv", l, self.cfg.H * self.cfg.HD)).min())
            return s8.requant(acc, g, fo, I16_LO, I16_HI) / p2(fo)
        if self.i8_oblk:                                   # blocks of 32 along the head's channels
            fo = int(self.fmt[("pvb", l)])
            q, d = s8.requant_blocked(acc, g, fo)
            return s8.block_value(q, fo, d)
        if ("pv8", l) in self.fmt:
            fo = int(np.asarray(self.fmt[("pv8", l)]).flat[0])
            return s8.requant(acc, g, fo) / p2(fo)
        r = s8.requant(acc, g, fpv, I16_LO, I16_HI)
        return r / p2(fpv)[None, :]

    def rms(self, h, gamma, cls, l):
        if self.q and self.pol.get("inorm") and self.pol.get("res_bits") and not self.exact(cls):
            # the row-ops unit's integer RMSNorm on the int32 residual (rowops_spec.rms_norm)
            fr = int(self.pol["res_bits"])
            e = self.E(cls, l)
            y = rowops().rms_norm(np.rint(h * p2(fr)).astype(np.int64), fr, gamma, self.cfg.eps, e)
            self.stats.add(cls, l, float(np.abs(y / p2(e)).max()) if y.size else 0.0,
                           int(((y == I16_LO) | (y == I16_HI)).sum()), y.size)
            return y / p2(e)
        ss = np.cumsum(h * h, axis=-1)[:, -1]           # left to right
        r = 1.0 / np.sqrt(ss / h.shape[1] + self.cfg.eps)
        return self.host((h * r[:, None]) * gamma, cls, l, self.E(cls, l))

    def rms_in(self, x, gamma, cin, cls, l, nh=None):
        """An RMSNorm of a kernel output x [T, C] (cfg.post_norms: o, d; cfg.qk_norm: q0 /
        k0 over each of nh heads, gamma [HD]) -> cls at its per-channel exponents (tiled over
        the heads).  The row-ops unit's integer norm (policy inorm): x widened exactly to
        int32 at the finest of cin's exponents (an ADDX onto zero), then NORM of the int32
        rows (rowops_spec.rms_norm)."""
        T, C = x.shape
        n = C // nh if nh else C
        rows = x.reshape(-1, n)
        if self.q and self.pol.get("inorm") and not self.exact(cls):
            fi = self.Eh(cin, l, C)
            fc = int(fi.max())
            assert fc - int(fi.min()) <= WIDEN_BITS, (cin, l, fi.min(), fc)
            e = self.Eh(cls, l, C)
            assert (e.reshape(-1, n) == e[:n]).all(), (cls, l)    # one exponent per head channel
            y = rowops().rms_norm(np.rint(rows * p2(fc)).astype(np.int64), fc, gamma, self.cfg.eps,
                                  e[:n]).reshape(T, C)
            self.stats.add(cls, l, float(np.abs(y / p2(e)).max()) if y.size else 0.0,
                           int(((y == I16_LO) | (y == I16_HI)).sum()), y.size)
            return y / p2(e)[None, :]
        ss = np.cumsum(rows * rows, axis=-1)[:, -1]
        r = 1.0 / np.sqrt(ss / n + self.cfg.eps)
        return self.host(((rows * r[:, None]) * gamma).reshape(T, C), cls, l, self.E(cls, l))

    def window(self, l):
        """Layer l's sliding window (None: full attention)."""
        lw = getattr(self.cfg, "layer_window", None)
        return lw(l) if lw is not None else None

    def rope_cs(self, l):
        """Layer l's RoPE tables (cos, sin) [positions, HD]."""
        cs = getattr(self, "cs", None)
        return (self.cos, self.sin) if cs is None else cs[weights().rope_kind(self.cfg, l)]

    @property
    def xattn(self):
        """xattn applies to this forward call (policy xattn, or the mixed policy's
        decode steps)."""
        return self.xattn_mode is True or (self.xattn_mode == "decode" and self.phase == "decode")

    def rope(self, x, pos, cls, l):                      # x [T, nh, HD]
        T, nh, HD = x.shape
        cos, sin = self.rope_cs(l)
        c, s = cos[pos][:, None, :], sin[pos][:, None, :]
        half = HD // 2
        rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
        e = self.E(cls, l)
        ir = self.pol.get("irope")                   # True: every step; "prefill": the prefill only
        if (self.q and ir and (ir is True or ir == self.phase) and not self.exact(cls)
                and not ((self.hattn or self.xattn) and cls == "q")):
            # the row-ops unit's integer RoPE (rowops_spec.rope): x on the kernel output's
            # grid (q0 / k0 exponents per head; with head norms qn / kn), int24 cos / sin,
            # one rounding at e
            src = cls + ("n" if getattr(self.cfg, "qk_norm", False) else "0")
            fx = self.Eh(src, l, nh * HD).reshape(nh, HD)              # per channel (pow2 formats)
            if not hasattr(self, "_rope_raw"):
                self._rope_raw = {}
            kind = id(cos)
            if kind not in self._rope_raw:
                self._rope_raw[kind] = rowops().rope_tables_raw(cos, sin)
            cr, sr = self._rope_raw[kind]
            ev = self.Eh(cls, l, nh)
            if self.i8_r1 and cls in ("q", "k") and not (self.i8_k16 and cls == "k"):
                # RowOpsKernel8's K_I8: one rounding at the int8 exponents (I8Cal's q8 / k8,
                # else the int16 ones - 8), saturated to [-127, 127]
                c8 = cls + "8"
                ev = (np.asarray(self.fmt[(c8, l)], np.int64).reshape(-1) if (c8, l) in self.fmt
                      else np.asarray(ev, np.int64) - 8)
                ev = np.broadcast_to(ev, (nh,)).astype(np.int64)
                yr = rowops().sat8(rowops().rope(np.rint(x * p2(fx)[None]).astype(np.int64), fx,
                                                 cr[pos], sr[pos], ev))
                yv = yr / p2(ev)[None, :, None]
                self.stats.add(cls, l, float(np.abs(yv).max()) if yv.size else 0.0,
                               int((np.abs(yr) == 127).sum()), yr.size)
                return yv
            yr = rowops().rope(np.rint(x * p2(fx)[None]).astype(np.int64), fx,
                               cr[pos], sr[pos], ev)
            yv = yr / p2(ev)[None, :, None]
            self.stats.add(cls, l, float(np.abs(yv).max()) if yv.size else 0.0,
                           int(((yr == I16_LO) | (yr == I16_HI)).sum()), yr.size)
            return yv
        e = np.repeat(np.asarray(e, np.int64), HD) if np.ndim(e) else e
        y = (x * c + rot * s).reshape(T, nh * HD)
        if (self.hattn or self.xattn) and cls == "q":   # RoPE(q) stays inside the float attention region
            self.stats.add(cls, l, float(np.abs(y).max()), 0, y.size)
            return y.reshape(T, nh, HD)
        if (self.q and self.i8_r1 and cls in ("q", "k") and not self.exact(cls)
                and not (self.i8_k16 and cls == "k")):
            # the host prep of the 8-bit platform (heads beyond the unit's ROPE: hprep; src/llm_nodes.py
            # LlmAttnPrep i8): the double RoPE rounded once at the int8 exponents, saturated to
            # [-127, 127] as RowOpsKernel8's K_I8
            c8 = cls + "8"
            ev = (np.asarray(self.fmt[(c8, l)], np.int64).reshape(-1) if (c8, l) in self.fmt
                  else np.asarray(self.Eh(cls, l, nh), np.int64) - 8)
            ev = np.repeat(np.broadcast_to(ev, (nh,)).astype(np.int64), HD)
            yr = np.clip(np.rint(y * p2(ev)[None, :]), -127, 127)
            self.stats.add(cls, l, float(np.abs(yr / p2(ev)[None, :]).max()) if yr.size else 0.0,
                           int((np.abs(yr) == 127).sum()), yr.size)
            return (yr / p2(ev)[None, :]).reshape(T, nh, HD)
        return self.host(y, cls, l, e).reshape(T, nh, HD)

    def resadd(self, h, d, l):
        if self.q and self.pol.get("residual") == "q88":   # VectorOP add, saturating
            y = h + d
            sat = int(((y * 256 < I16_LO) | (y * 256 > I16_HI)).sum())
            self.stats.add("h", l, float(np.abs(y).max()), sat, y.size)
            return np.clip(y * 256, I16_LO, I16_HI) / 256
        if self.bf:
            y = bf16(h + d)                                 # bf16 residual (as torch bf16 inference)
            self.stats.add("h", l, float(np.abs(y).max()), 0, y.size)
            return y
        if self.q and self.pol.get("res_bits"):           # int32 residual at 2^-res_bits (HOSTOPS_PLAN)
            return self.res32(h + d, l)
        y = (h + d).astype(np.float32).astype(np.float64)  # float32 host residual
        self.stats.add("h", l, float(np.abs(y).max()), int((np.abs(y) * 256 > 32767.5).sum()), y.size)
        if self.record_ch and not self.q and y.size:     # the residual's range (make_formats: "res")
            self.stats.add_ch("h", 0, np.abs(y).max(0))
        return y

    def res32(self, y, l):
        """The residual stream as int32 at 2^-res_bits (the row-ops unit's DMA
        residual, doc/plans/HOSTOPS_PLAN.md): round half even, saturate; the
        adds are exact whenever every delta exponent is <= res_bits."""
        fr = int(self.pol["res_bits"])
        raw = np.rint(y * p2(fr))
        sat = int(((raw < -2147483648.0) | (raw > 2147483647.0)).sum())
        raw = np.clip(raw, -2147483648.0, 2147483647.0)
        self.stats.add("h", l, float(np.abs(y).max()), sat, y.size)
        return raw / p2(fr)

    def softmax(self, s, mask, fs, fp, l, unit=True):   # one head: s [T, S], mask [T, S]
        """unit False: a sliding layer's — its mask is no valid-length prefix, so the
        host's softmax even where the policy puts the others on VectorOPKernel's unit."""
        vs = self.pol.get("vsmx")
        if self.q and not self.exact("s") and (vs is True or vs == self.phase) and unit:
            # VectorOPKernel's softmax (doc/plans/SOFTMAX_PLAN.md §2.1): the
            # integer specification of inference-scheduler/src/vectorop_smx.py
            raw = np.rint(s * p2(fs)).astype(np.int64)
            cm, cs = vsmx().scale_regs(int(fs), 1.0 / math.sqrt(self.cfg.HD))
            P = vsmx().softmax_raw(raw, mask.sum(-1), cm, cs, int(fp))
            return P * p2(-int(fp))
        return self._softmax_host(s, mask, fs, fp, l)

    def _softmax_host(self, s, mask, fs, fp, l):
        if not self.q or self.exact("s"):
            x = np.where(mask, s * (1.0 / math.sqrt(self.cfg.HD)), -np.inf)
            e = np.exp(x - x.max(-1, keepdims=True))
        else:
            raw = np.rint(s * p2(fs)).astype(np.int64)
            m = np.where(mask, raw, -(1 << 20)).max(-1, keepdims=True)
            k = np.where(mask, m - raw, 0)
            e = np.where(mask, exp_table(int(fs), 1.0 / math.sqrt(self.cfg.HD))[k], 0.0)
        return self.host(e / np.cumsum(e, -1)[..., -1:], "p", l, fp, record=False)

    def silu_mul(self, g, u, l):
        if getattr(self.cfg, "act", "silu") == "gelu_tanh":
            return self.gelu_mul(g, u, l)
        if not self.q or self.exact("g"):
            return self.host(g / (1.0 + np.exp(-g)) * u, "a", l, self.E("a", l))
        fg = self.E("g", l)
        fgv = np.full(g.shape[1], fg, np.int64) if np.ndim(fg) == 0 else np.asarray(fg)
        if self.pol.get("isilu") and not self.floor_fix:
            # the row-ops unit's integer SiLU * up (rowops_spec.silu_mul): the table at
            # 2^-20, an integer product with u on its grid, one rounding at a's exponent
            fu = self.Eh("u", l, g.shape[1])
            fa = self.Eh("a", l, g.shape[1])
            ar = rowops().silu_mul(np.rint(g * p2(fgv)[None, :]).astype(np.int64), fgv,
                                   np.rint(u * p2(fu)[None, :]).astype(np.int64), fu, fa)
            av = ar / p2(fa)[None, :]
            self.stats.add("a", l, float(np.abs(av).max()) if av.size else 0.0,
                           int(((ar == I16_LO) | (ar == I16_HI)).sum()), ar.size)
            return av
        sil = np.empty_like(g)
        for f in np.unique(fgv):                        # one table per distinct exponent
            cols = fgv == f
            idx = np.floor(g[:, cols] * p2(f)).astype(np.int64) + 32768     # the raw int16
            sil[:, cols] = silu_table(int(f), 0.5 if self.floor_fix else 0.0)[idx]
        return self.host(sil * u, "a", l, self.E("a", l))

    def gelu_mul(self, g, u, l):
        """a = gelu_tanh(g) * u (cfg.act gelu_tanh): a table over g's raw int16 per gate
        exponent (gelu_table), written at f_a — the host op LlmGeluMul."""
        if not self.q or self.exact("g"):
            return self.host(gelu_tanh(g) * u, "a", l, self.E("a", l))
        fg = self.E("g", l)
        fgv = np.full(g.shape[1], fg, np.int64) if np.ndim(fg) == 0 else np.asarray(fg)
        gl = np.empty_like(g)
        for f in np.unique(fgv):
            cols = fgv == f
            idx = np.floor(g[:, cols] * p2(f)).astype(np.int64) + 32768     # the raw int16
            gl[:, cols] = gelu_table(int(f), 0.5 if self.floor_fix else 0.0)[idx]
        return self.host(gl * u, "a", l, self.E("a", l))

    def attn(self, q, K, V, n0, l):
        """q [T, H, HD] (this sequence's new rows), K / V [KV, S, HD] incl. the new rows;
        a sliding layer's query at position t sees the keys t - W < j <= t."""
        cfg = self.cfg
        T, S, HD = q.shape[0], K.shape[1], cfg.HD
        tq = n0 + np.arange(T)
        mask = np.arange(S)[None, :] <= tq[:, None]
        w = self.window(l)
        if w is not None:
            mask &= np.arange(S)[None, :] > (tq - w)[:, None]
        out = np.empty((T, cfg.H, HD))
        if self.q and self.xattn:
            # host region with a fixed operation order (the phase-3 C code):
            # see the module docstring (xattn); values double, one write-back
            scale = 1.0 / math.sqrt(HD)
            for h in range(cfg.H):
                g = self.grp[h]
                for t in range(T):
                    n = n0 + t + 1                          # keys 0 .. pos(t)
                    j0 = max(0, n - w) if w is not None else 0
                    s = dot8(q[t, h][None, :] * K[g, j0:n]) * scale
                    e = libm_exp(s - s.max())
                    p = e / np.cumsum(e)[-1]
                    out[t, h] = np.cumsum(p[:, None] * V[g, j0:n], axis=0)[-1]
            return self.host(out.reshape(T, -1), "pv", l, self.E("pv", l)).reshape(T, cfg.H, HD)
        if self.q and self.hattn:
            # host region: s = q.k (exact in double), softmax in double, P.V in double,
            # one round-half-even write-back of the [T, H*HD] output at f_pv
            for h in range(cfg.H):
                g = self.grp[h]
                x = np.where(mask, (q[:, h] @ K[g].T) * (1.0 / math.sqrt(HD)), -np.inf)
                e = np.exp(x - x.max(-1, keepdims=True))
                out[:, h] = (e / np.cumsum(e, -1)[..., -1:]) @ V[g]
            return self.host(out.reshape(T, -1), "pv", l, self.E("pv", l)).reshape(T, cfg.H, HD)
        if self.q:
            fq, fk, fs = self.Eh("q", l, cfg.H), self.Eh("k", l, cfg.KV), self.Eh("s", l, cfg.H)
            fp, fv, fpv = self.Eh("p", l, cfg.H), self.Ev("vc", l, cfg.KV * HD), self.Ev("pv", l, cfg.H * HD)
            shs, shp = self.sh("s", l), self.sh("pv", l)
        for h in range(cfg.H):
            g = self.grp[h]
            if not self.q:
                s = self.fmm(q[:, h], K[g].T, "s", l, rec=False)
                if self.record_ch and s.size:
                    self.stats.add_ch("s", l, np.abs(s).max(), h, cfg.H)
                p = self.softmax(s, mask, 0, 0, l)
                out[:, h] = self.fmm(p, V[g], "pv", l, slice(h * HD, (h + 1) * HD), cfg.H * HD)
                continue
            fvg = fv[g * HD:(g + 1) * HD]
            if self.i8_attn:
                out[:, h] = self.attn8_head(q[:, h], K[g], V[g], mask, fq[h], fk[g], fs[h], fvg,
                                            fpv[h * HD:(h + 1) * HD], l, w is None, h, g)
                continue
            s = self.kmm(q[:, h] * p2(fq[h]), (K[g] * p2(fk[g])).T, fs[h], shs[h], "s", l)
            p = self.softmax(s, mask, fs[h], fp[h], l, unit=w is None)
            out[:, h] = self.kmm(p * p2(fp[h]), V[g] * p2(fvg)[None, :], fpv[h * HD:(h + 1) * HD], shp[h], "pv", l)
        return out

    def embed(self, ids):
        """The residual stream's first rows: embedding-table rows (vlm_study.py
        replaces the image tokens' rows with image features)."""
        h = self.emb_rows(ids)
        if self.q and self.pol.get("res_bits"):           # the stream starts on the int32 grid
            h = self.res32(h, 0)
        return h

    def emb_rows(self, ids):
        """Embedding-table rows times the embedding multiplier, a float32 product (LlmEmbed's
        scale)."""
        if getattr(self, "emb_scale", 1.0) == 1.0:
            return self.emb[ids].astype(np.float64)
        return (self.emb[ids].astype(np.float32) * np.float32(self.emb_scale)).astype(np.float64)

    # ---- position 0 (attention sink) precomputed in float
    def _write_sink(self, s, tok):
        cfg = self.cfg
        if tok not in self._sink:
            ss = Seq(cfg, 1)
            lg = self.sink_model.forward([ss], [np.array([tok])], "all")[0][0]
            self._sink[tok] = ([ss.k[l][:, 0].copy() for l in range(cfg.L)],
                               [ss.v[l][:, 0].copy() for l in range(cfg.L)], lg)
        K0, V0, lg = self._sink[tok]
        for l in range(cfg.L):
            if self.q and not self.exact("k"):
                fk = self.Eh("k", l, cfg.KV)[:, None]
                fv = self.Ev("vc", l, cfg.KV * cfg.HD).reshape(cfg.KV, cfg.HD)
                s.k[l][:, 0] = np.clip(np.round(K0[l] * p2(fk)), I16_LO, I16_HI) / p2(fk)
                s.v[l][:, 0] = np.clip(np.round(V0[l] * p2(fv)), I16_LO, I16_HI) / p2(fv)
            else:
                s.k[l][:, 0], s.v[l][:, 0] = K0[l], V0[l]
        s.n = 1
        return lg

    def forward(self, seqs, toks, want="last", phase="prefill"):
        """Run the new tokens toks[i] of every sequence seqs[i] (prefill: one
        sequence, many tokens; batched decode: many sequences, one token each —
        numerically identical, every row is independent).  Returns per sequence
        the logits of its last position or of all its new positions.
        phase: "prefill" or "decode" — only the mixed policy (xattn "decode")
        computes them differently: p12 attention in prefill, xattn in decode."""
        self.phase = phase
        if not self.sink:
            return self._forward(seqs, toks, want)
        pre, new = [], []
        for s, t in zip(seqs, toks):
            if s.n == 0:
                pre.append(self._write_sink(s, int(t[0])))
                t = t[1:]
            else:
                pre.append(None)
            new.append(t)
        act = [i for i, t in enumerate(new) if len(t)]
        res = [None] * len(seqs)
        if act:
            for i, o in zip(act, self._forward([seqs[i] for i in act], [new[i] for i in act], want)):
                res[i] = o
        for i in range(len(seqs)):
            if pre[i] is not None and (res[i] is None or want == "all"):
                res[i] = pre[i][None] if res[i] is None else np.concatenate([pre[i][None], res[i]])
        return res

    def _forward(self, seqs, toks, want):
        cfg = self.cfg
        L, H, KV, HD = cfg.L, cfg.H, cfg.KV, cfg.HD
        ids = np.concatenate(toks)
        T = len(ids)
        offs = np.cumsum([0] + [len(t) for t in toks])
        pos = np.concatenate([np.arange(s.n, s.n + len(t)) for s, t in zip(seqs, toks)])
        h = self.embed(ids)
        if self.q and self.pol.get("residual") == "q88":
            self.stats.add("h", 0, float(np.abs(h).max()), 0, h.size)
        for l in range(L):
            x = self.rms(h, self.gin[l], "x", l)
            q, k = self.lin(x, l, "q"), self.lin(x, l, "k")
            if cfg.qk_norm:                                 # RMSNorm of every head before RoPE
                q = self.rms_in(q, self.gqn[l], "q0", "qn", l, H)
                k = self.rms_in(k, self.gkn[l], "k0", "kn", l, KV)
            q = self.rope(q.reshape(T, H, HD), pos, "q", l)
            k = self.rope(k.reshape(T, KV, HD), pos, "k", l)
            v = self.lin(x, l, "v")
            if self.q and ("vc", l) in self.fmt and not self.i8_r1:   # host writes the V cache at its own exponent
                # (i8r1: RowOpsKernel8's COPY writes the int8 V cache from v, one rounding at vc8)
                v = self.host(v, "vc", l, self.E("vc", l))
            v = v.reshape(T, KV, HD)
            if self.i8cal is not None:
                self.i8cal.add("q", l, q)
                self.i8cal.add("k", l, k)
                self.i8cal.add("vc", l, v)
            att = np.empty((T, H, HD))
            for i, s in enumerate(seqs):
                a, b = offs[i], offs[i + 1]
                s.k[l][:, s.n:s.n + b - a] = k[a:b].transpose(1, 0, 2)
                s.v[l][:, s.n:s.n + b - a] = v[a:b].transpose(1, 0, 2)
                n1 = s.n + b - a
                att[a:b] = self.attn(q[a:b], s.k[l][:, :n1], s.v[l][:, :n1], s.n, l)
            if self.i8cal is not None:
                self.i8cal.add("pv", l, att.reshape(T, 1, H * HD))
            o = self.lin(att.reshape(T, H * HD), l, "o")
            if cfg.post_norms:                              # the attention output's norm, then the add
                o = self.rms_in(o, self.gao[l], "o", "on", l)
            h = self.resadd(h, o, l)
            x2 = self.rms(h, self.gpost[l], "x2", l)
            d = self.lin(self.silu_mul(self.lin(x2, l, "g"), self.lin(x2, l, "u"), l), l, "d")
            if cfg.post_norms:
                d = self.rms_in(d, self.gmo[l], "d", "dn", l)
            h = self.resadd(h, d, l)
        for s, t in zip(seqs, toks):
            s.n += len(t)
        if want == "last":
            h = h[offs[1:] - 1]
            offs = np.arange(len(seqs) + 1)
        logits = self.lin(self.rms(h, self.gfin, "xf", L), L, "lm")
        return [logits[offs[i]:offs[i + 1]] for i in range(len(seqs))]


def greedy(model, prompts, max_new, eog):
    """Greedy decoding, stop at an end-of-generation token (<|im_end|>; a text
    profile's <s> / </s>).  Prefill per prompt, then batched one-token decode
    steps over the still-active prompts."""
    cfg = model.cfg
    seqs = [Seq(cfg, len(p) + max_new) for p in prompts]
    nxt = [int(np.argmax(model.forward([s], [p])[0][-1])) for s, p in zip(seqs, prompts)]
    out = [[] for _ in prompts]
    active = list(range(len(prompts)))
    while active:
        for i in active:
            out[i].append(nxt[i])
        active = [i for i in active if nxt[i] not in eog and len(out[i]) < max_new]
        if not active:
            break
        lg = model.forward([seqs[i] for i in active], [np.array([nxt[i]]) for i in active],
                           phase="decode")
        for i, x in zip(active, lg):
            nxt[i] = int(np.argmax(x[-1]))
    return out


def teacher_forced(model, seq_ids):
    s = Seq(model.cfg, len(seq_ids))
    return model.forward([s], [seq_ids], want="all")[0]


def log_softmax(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


# ------------------------------------------------------------------ policies
# residual  "q88" = a DDR tensor with VectorOP saturating adds (the BERT partition);
#           "float" = a float32 host tensor, the adds inside the RMSNorm regions
# emb       "q88" = Gather from a Q8.8 table; "float" = from the bf16 table (exact)
# sink      position 0 (<|im_start|>) precomputed in float: its K / V rows are
#           constants of the application, written once into the cache
# fmt       None = every exponent 8 (Q8.8);
#           "fit"  = Q8.8 unless the calibration range needs a coarser exponent
#                    (per channel, per head for q / k / p);
#           "pow2" = as fit, but kernel outputs read by the host (q0, k0, v, o, gate,
#                    up, down, logits) take the finest exponent their range allows, so
#                    the weights (fw = f_out + 8 - f_in) gain those bits;
#           per_tensor: one exponent per tensor instead of per channel
# p_bits    softmax P written at 2^-p_bits; the host re-rounds the V cache (vc) so
#           that P.V still fits int16
# hattn     attention (q.k, softmax, P.V) as one float host region; P never quantised
# in_cap    cap on the exponents of host-written kernel inputs (default 8)
# diagnostics: float_weights (+fw), float_acts (+fa), qclasses (ablate), floor_fix
#           (+ff: the host adds 1/2 LSB to the floored kernel outputs it reads),
#           bf16 (yardstick: float math, bf16 tensors at the same boundaries)
# The recommended policy (doc/plans/CHAT_PLAN.md §9) is pow2+sink+p12.
_RF = dict(residual="float", emb="float")
POLICIES = {
    "float":                 None,
    "bf16":                  dict(bf16=True),
    "q88":                   dict(residual="q88", emb="q88"),
    "res_float":             dict(_RF),
    "res_float+sink":        dict(_RF, sink=True),
    "fit":                   dict(_RF, fmt="fit"),
    "fit+sink":              dict(_RF, sink=True, fmt="fit"),
    "fit_tensor+sink":       dict(_RF, sink=True, fmt="fit", per_tensor=True),
    "fit+sink+fw":           dict(_RF, sink=True, fmt="fit", float_weights=True),
    "fit+sink+fa":           dict(_RF, sink=True, fmt="fit", float_acts=True),
    "fit+sink+ff":           dict(_RF, sink=True, fmt="fit", floor_fix=True),
    "fit+sink+p11":          dict(_RF, sink=True, fmt="fit", p_bits=11),
    "fit+sink+p12":          dict(_RF, sink=True, fmt="fit", p_bits=12),
    "fit+sink+p13":          dict(_RF, sink=True, fmt="fit", p_bits=13),
    "fit+sink+hattn":        dict(_RF, sink=True, fmt="fit", hattn=True),
    "pow2+sink":             dict(_RF, sink=True, fmt="pow2"),
    "pow2+sink+p12":         dict(_RF, sink=True, fmt="pow2", p_bits=12),
    "pow2+sink+p13":         dict(_RF, sink=True, fmt="pow2", p_bits=13),
    "pow2+p12":              dict(_RF, fmt="pow2", p_bits=12),
    "pow2_tensor+sink+p12":  dict(_RF, sink=True, fmt="pow2", p_bits=12, per_tensor=True),
    "pow2+sink+p12+emb_q88": dict(_RF, emb="q88", sink=True, fmt="pow2", p_bits=12),
    "pow2+sink+p12+ff":      dict(_RF, sink=True, fmt="pow2", p_bits=12, floor_fix=True),
    "pow2+sink+p12+in7":     dict(_RF, sink=True, fmt="pow2", p_bits=12, in_cap=7),
    "pow2+sink+p12+in6":     dict(_RF, sink=True, fmt="pow2", p_bits=12, in_cap=6),
    "pow2+sink+p12+fw":      dict(_RF, sink=True, fmt="pow2", p_bits=12, float_weights=True),
    "pow2+sink+hattn":       dict(_RF, sink=True, fmt="pow2", hattn=True),
    # phase 3's shipped policy: the p12 formats, attention as the C-exact host region
    "pow2+sink+p12+xattn":   dict(_RF, sink=True, fmt="pow2", p_bits=12, xattn=True),
    # phase 5 (CHAT_PLAN §16): prefill attention on the FPGA kernels as in pow2+sink+p12
    # (q.K^T and P.V on ConvKernel, P at 2^-12 on the host), decode attention the xattn
    # host region; the same formats and caches
    "pow2+sink+p12+mix":     dict(_RF, sink=True, fmt="pow2", p_bits=12, xattn="decode"),
    # the prefill softmax on VectorOPKernel (doc/plans/SOFTMAX_PLAN.md), decode p12 on the host
    "pow2+sink+p12+vsmx":    dict(_RF, sink=True, fmt="pow2", p_bits=12, vsmx="prefill"),
    # the residual stream as int32 at 2^-N instead of float32 (doc/plans/HOSTOPS_PLAN.md phase 0:
    # the row-ops unit's DMA residual); r15 makes every residual add exact (delta exponents <= 15)
    "pow2+sink+p12+r15":     dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=15),
    "pow2+sink+p12+r14":     dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=14),
    "pow2+sink+p12+r12":     dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=12),
    "pow2+sink+p12+r10":     dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=10),
    # the unit's integer specs (inference-scheduler/src/rowops_spec.py) on top of the int32
    # residual: the norms (rsqrt table + Newton), RoPE with int24 tables, SiLU * up with the
    # table at 2^-20; iops = all three
    "pow2+sink+p12+r15+inorm": dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=15, inorm=True),
    "pow2+sink+p12+r15+irope": dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=15, irope=True),
    "pow2+sink+p12+r15+isilu": dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=15, isilu=True),
    "pow2+sink+p12+r15+iops":  dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=15,
                                    inorm=True, irope=True, isilu=True),
    # the scheduler's rowops option (src/llama.py, HOSTOPS_PLAN phase 2 / phase 4a): the int32
    # residual, the unit's RMSNorms, SiLU * up and — since phase 4a (§10) — the prefill's RoPE
    # (irope: the integer RoPE of rowops_spec.rope on q and k; decode steps keep the host's
    # double RoPE) — with the FPGA attention (+vsmx: its softmax on VectorOPKernel)
    "pow2+sink+p12+rowops":      dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=15,
                                      inorm=True, isilu=True, irope="prefill"),
    "pow2+sink+p12+vsmx+rowops": dict(_RF, sink=True, fmt="pow2", p_bits=12, vsmx="prefill", res_bits=15,
                                      inorm=True, isilu=True, irope="prefill"),
    # RPU_PLAN §13 (track A2): the decode prep on the unit too — every step's RoPE the integer one
    # (src/llama.py drope)
    "pow2+sink+p12+rowops+drope":      dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=15,
                                            inorm=True, isilu=True, irope=True),
    "pow2+sink+p12+vsmx+rowops+drope": dict(_RF, sink=True, fmt="pow2", p_bits=12, vsmx="prefill",
                                            res_bits=15, inorm=True, isilu=True, irope=True),
    # the row ops on the unit with the attention prep (RoPE, the caches, the q image) on the host:
    # heads beyond the unit's ROPE segment (128; Gemma 3's 256), src/llama.py uprep False
    "pow2+sink+p12+rowops+hprep":      dict(_RF, sink=True, fmt="pow2", p_bits=12, res_bits=15,
                                            inorm=True, isilu=True),
    "pow2+sink+p12+vsmx+rowops+hprep": dict(_RF, sink=True, fmt="pow2", p_bits=12, vsmx="prefill",
                                            res_bits=15, inorm=True, isilu=True),
}
# Modifiers after a POLICIES name (policy_spec; CHAT_PLAN §31): the formats' (x / x2 / a / xf
# / q / k / vc + N: that class's exponent cap instead of in_cap, mN: margin N, pN: softmax P
# at 2^-N) and the
# execution's (vsmx, rowops, drope, hprep: as the named policies above; dsmx: the decode softmax
# on the unit as well; i8: the 8-bit
# configuration, doc/plans/INT8_PLAN.md — Model.lin8 / attn8_head), e.g.
# "pow2+sink+p12+xf5+vc6+vsmx+rowops+hprep", "pow2+sink+p12+vsmx+rowops+drope+i8".
_CAP = re.compile(r"(x|x2|a|xf|q|k|vc)(\d+)$")
_MODS = {"i8": dict(i8=True),
         "i8lin": dict(i8=True, i8_attn=False),        # ablations: the attention at 16 bits,
         "i8h16": dict(i8=True, i8_head=False),        # the LM head at 16 bits
         "i8ob": dict(i8=True, i8_oblk=True),          # the o input blocked (P.V writes blocks)
         "i8hw": dict(i8=True, i8_head_a16=True),      # the LM head W8A16 (int16 input, int8 weights)
         # INT8_PLAN §10.9: every linear W8A16 (the producers' int16 read as it is) ...
         "i8a16": dict(i8=True, i8_a16=True, i8_head_a16=True),
         # ... or the prefill linears as ConvKernel8 runs them with swapped roles (P2): each
         # token row int8 at its own exponent, the weights' per-feature exponents (less the
         # output's) within 7 of the coarsest; the decode linears and the LM head W8A16
         "i8pt": dict(i8=True, i8_pt=True, i8_a16=True, i8_head_a16=True),
         "i8pta": dict(i8=True, i8_pt=True, i8_pt_noclamp=True, i8_a16=True, i8_head_a16=True),  # ablation
         # INT8_PLAN §11 step 3: the attention as the 8-bit kernels compute it — q / k rounded once
         # by the row-ops unit (i8r1), P.V as W8A16 with the int16 P (i8p16)
         "i8r1": dict(i8_r1=True),
         "i8p16": dict(i8_p16=True),
         "i8o16": dict(i8_o16=True),               # §11.9: P.V's o int16 at one exponent
         "i8k16": dict(i8_k16=True),               # the K cache int16 (ConvKernel8's fmt b5 weights)
         "vsmx": dict(vsmx="prefill"),
         # the decode softmax on the unit too (its narrow column mode on the BCU-1525,
         # doc/plans/CONV8_WIDE_PLAN.md §9)
         "dsmx": dict(vsmx=True),
         "rowops": dict(res_bits=15, inorm=True, isilu=True, irope="prefill"),
         "drope": dict(irope=True),
         "hprep": dict(irope=None)}


I8_MODS = ("i8", "i8lin", "i8ob")


def spec_with_mods(table, name, mods=I8_MODS):
    """A policy dict from ``table`` (name -> dict or None): the entry, or the longest prefix
    in the table followed by _MODS modifiers among ``mods`` (the vision / video / VLA studies'
    8-bit modifiers)."""
    if name in table:
        return table[name]
    parts = name.split("+")
    for k in range(len(parts) - 1, 0, -1):
        base = "+".join(parts[:k])
        if table.get(base) is not None:
            break
    else:
        raise KeyError(f"policy {name!r}: no known base")
    pol = dict(table[base])
    for mod in parts[k:]:
        if mod not in mods:
            raise KeyError(f"policy {name!r}: unknown modifier {mod!r}")
        pol.update(_MODS[mod])
    return pol


def policy_spec(name):
    """The policy dict of ``name``: a POLICIES entry, or the longest POLICIES prefix
    followed by modifiers (_CAP, mN, _MODS)."""
    if name in POLICIES:
        return POLICIES[name]
    parts = name.split("+")
    for k in range(len(parts) - 1, 0, -1):
        base = "+".join(parts[:k])
        if base in POLICIES and POLICIES[base] is not None:
            break
    else:
        raise KeyError(f"policy {name!r}: no known base (POLICIES)")
    pol = dict(POLICIES[base])
    for mod in parts[k:]:
        cm = _CAP.match(mod)
        if cm:
            pol["in_caps"] = dict(pol.get("in_caps") or {}, **{cm.group(1): int(cm.group(2))})
        elif re.fullmatch(r"m\d+", mod):
            pol["margin"] = float(mod[1:])
        elif re.fullmatch(r"p\d+", mod):
            pol["p_bits"] = int(mod[1:])
        elif mod in _MODS:
            pol.update(_MODS[mod])
            if pol.get("irope") is None:
                pol.pop("irope", None)
        else:
            raise KeyError(f"policy {name!r}: unknown modifier {mod!r}")
    if pol.get("irope") and not pol.get("res_bits"):
        raise KeyError(f"policy {name!r}: drope needs rowops")
    return pol


DEFAULT_POLICIES = ("bf16,q88,res_float,res_float+sink,fit+sink,pow2+sink,pow2+sink+p12,pow2+sink+hattn,"
                    "pow2+p12,pow2_tensor+sink+p12,pow2+sink+p12+emb_q88,pow2+sink+p12+fw")
MARGIN = 2.0          # calibrated formats keep one bit of headroom over the calibration max


def fbits(mx, margin=MARGIN, lo=-8, hi=15):
    return _fbits(mx, margin, lo, hi)


def _fbits(mx, margin=MARGIN, lo=-8, hi=15):
    """largest f with mx * margin * 2^f <= 32767 (int16 raw), elementwise."""
    mx = np.asarray(mx, np.float64)
    with np.errstate(divide="ignore"):
        f = np.floor(np.log2(32767.0 / np.maximum(mx * margin, 1e-30)))
    return np.clip(f, lo, hi).astype(np.int64)


def _vec_or_scalar(v):
    v = np.asarray(v, np.int64)
    return int(v.flat[0]) if v.size and (v == v.flat[0]).all() else v


def make_formats(pol, ch, W, cfg):
    """Exponents from the float calibration maxima ch[(cls, l)] (per channel;
    "s" per head)."""
    if not pol or not pol.get("fmt"):
        return {}
    W = weights().prepare(cfg, W)
    kind, per_tensor = pol["fmt"], pol.get("per_tensor", False)
    margin = float(pol.get("margin", MARGIN))   # headroom over the calibration maxima
    fbits = lambda mx: _fbits(mx, margin)
    L, H, KV, HD = cfg.L, cfg.H, cfg.KV, cfg.HD
    grp = np.arange(H) // (H // KV)
    fmt = {}

    def rng(cls, l, cap):
        m = ch[(cls, l)]
        if per_tensor:
            m = np.full_like(m, m.max())
        f = fbits(m)
        return np.minimum(f, cap) if cap is not None else f

    def heads(cls, l, n, cap):
        m = ch[(cls, l)].reshape(n, -1).max(1)
        if per_tensor:
            m = np.full_like(m, m.max())
        f = fbits(m)
        return np.minimum(f, cap) if cap is not None else f

    out_cap = 8 if kind == "fit" else None      # kernel outputs: fit caps at Q8.8, pow2 uses the range
    in_cap = pol.get("in_cap", 8)               # host-written kernel inputs (x, x2, a, xf, q, k, V cache)
    caps = dict(pol.get("in_caps") or {})       # per class (x, x2, a, xf, q, k, vc): instead of in_cap
    cap = lambda cls: caps.get(cls, in_cap)
    for l in list(range(L)) + [L]:
        if l == L:
            fmt[("xf", L)] = rng("xf", L, cap("xf"))
            fmt[("logits", L)] = rng("logits", L, out_cap)
            continue
        for cls in ("x", "x2", "a"):
            fmt[(cls, l)] = rng(cls, l, cap(cls))
        for cls in ("q0", "k0", "v", "o", "g", "u", "d"):
            fmt[(cls, l)] = rng(cls, l, out_cap)
        if getattr(cfg, "act", "silu") == "silu":       # the unit's SiLU * up takes gates <= 2^-G_BITS
            fmt[("g", l)] = np.minimum(fmt[("g", l)], rowops().G_BITS)
        if cfg.qk_norm:                 # the head norms' outputs (RoPE's input): per head channel
            for cls, nh in (("qn", H), ("kn", KV)):
                m = ch[(cls, l)].reshape(nh, HD).max(0)
                fmt[(cls, l)] = np.tile(fbits(np.full_like(m, m.max()) if per_tensor else m), nh)
        if cfg.post_norms:              # the attention / MLP output norms (the residual's deltas)
            for cls in ("on", "dn"):
                fmt[(cls, l)] = rng(cls, l, None)
        fq, fk = heads("q", l, H, cap("q")), heads("k", l, KV, cap("k"))
        if pol.get("hattn"):
            fmt[("q", l)], fmt[("k", l)] = fq, fk
            fmt[("pv", l)] = rng("pv", l, cap("pv"))
            continue
        # scores q.k must fit int16 at f_q + f_k - 8: lower f_q (per head)
        smax = ch[("s", l)] if not per_tensor else np.full(H, ch[("s", l)].max())
        fq = np.minimum(fq, fbits(smax) + 8 - fk[grp])
        fv = fmt[("v", l)] if np.ndim(fmt[("v", l)]) else np.full(KV * HD, fmt[("v", l)])
        pvm = ch[("pv", l)] if not per_tensor else np.full(H * HD, ch[("pv", l)].max())
        fpv_max = fbits(pvm).reshape(H, HD)
        if pol.get("p_bits"):
            # P at p_bits; the host re-rounds the V cache so that P.V (f_p + f_vc - 8) still fits
            fp = np.full(H, pol["p_bits"])
            lim = (fpv_max + 8 - fp[:, None]).reshape(KV, H // KV, HD).min(1).reshape(-1)
            fmt[("vc", l)] = np.minimum(np.minimum(fbits(ch[("v", l)]), cap("vc")), lim)
        else:
            fp = np.minimum(15 if kind == "pow2" else 8, (fpv_max - fv.reshape(KV, HD)[grp] + 8).min(1))
        fmt[("q", l)], fmt[("k", l)], fmt[("p", l)] = fq, fk, fp
    # every weight must fit int16 at fw[i][j] = f_out[j] + 8 - f_in[i]: lower f_out[j] where not
    # (LINEARS order: v is capped before o reads it)
    for l in range(L + 1):
        for key, (name, ci, co) in (LINEARS.items() if l < L else [("lm", (None, "xf", "logits"))]):
            Wt = (W[f"model.layers.{l}.{name}.weight"] if l < L else lm_weight(W, cfg)).T
            if ci == "pv" and ("pv", l) not in fmt:
                fvc = np.asarray(fmt.get(("vc", l), fmt[("v", l)]))
                fvc = np.full(KV * HD, fvc) if fvc.ndim == 0 else fvc
                fa = (np.asarray(fmt[("p", l)])[:, None] + fvc.reshape(KV, HD)[grp] - 8).reshape(-1)
            else:
                fa = np.broadcast_to(np.asarray(fmt[(ci, l)]), (Wt.shape[0],))
            with np.errstate(divide="ignore"):
                lim = np.floor(np.log2(32767.0 / np.maximum(np.abs(Wt), 1e-30)))
            fo_max = (lim + fa[:, None] - 8).min(0).astype(np.int64)
            fmt[(co, l)] = np.minimum(np.broadcast_to(np.asarray(fmt[(co, l)]), fo_max.shape), fo_max)
    # the int32 residual (the row-ops unit) at 2^-15 unless the calibrated residual needs a coarser
    # exponent (Gemma's reaches 1e5: "res"); the deltas it adds exactly then take none finer
    if ("h", 0) in ch:
        hmax = float(np.max(ch[("h", 0)])) * margin
        res = int(np.floor(np.log2(2147483647.0 / max(hmax, 1e-30))))
        if res < RES_BITS:
            fmt[("res", L)] = res
            for l in range(L):
                for cls in (("on", "dn") if cfg.post_norms else ("o", "d")):
                    fmt[(cls, l)] = np.minimum(np.asarray(fmt[(cls, l)], np.int64), res)
    # a kernel output an RMSNorm reads is widened to int32 at its finest exponent (the unit's
    # integer norm sums the squares of raw values on one grid): at most WIDEN_BITS finer than
    # its coarsest (lowering an exponent keeps the range and the weights' fit)
    for l in range(L):
        for cls in NORMED_INPUTS(cfg):
            f = np.asarray(fmt[(cls, l)], np.int64)
            fmt[(cls, l)] = np.minimum(f, int(f.min()) + WIDEN_BITS)
    return {k: (_vec_or_scalar(v) if k[0] != "sh" else v) for k, v in fmt.items()}


WIDEN_BITS = 16       # int16 widened to int32 by a left shift of at most 16 (32767 << 16 < 2^31)
RES_BITS = 15         # the int32 residual's exponent (src/graph_builder.py RES_BITS) unless "res"


def NORMED_INPUTS(cfg):
    """The kernel outputs an RMSNorm reads: q0 / k0 (head norms), o / d (output norms)."""
    return (("q0", "k0") if cfg.qk_norm else ()) + (("o", "d") if cfg.post_norms else ())


# ------------------------------------------------------------------ study
def load_all(assets):
    """(Cfg, the checkpoint's tensors) — a read-recording view: the first float
    Model checks that it used every tensor."""
    cfg = Cfg(assets)
    return cfg, weights().prepare(cfg, ckpt().Tracked(load_safetensors(assets)))


def build_data(assets, tok, quick, prof=None, nwin=None):
    """Chat prompts (a text profile: story beginnings); held-out windows and the
    calibration text start with the sink token (<|im_start|> / <s>: position 0 of
    every sequence) followed by plain text, so every sequence has the same
    position-0 token.  CTX tokens of calibration text either way (a
    text profile's shorter context: several windows).  nwin: held-out windows (default the
    profile's; at most what the held-out text holds)."""
    prof = prof or Profile(assets)
    prompts = [(name, prof.prompt_ids(tok, m)) for name, m in prof.prompts]
    ids = prof.heldout_ids(tok, assets, prof.texts[0])
    win = min(256, prof.ctx) if quick else prof.ctx
    nwin = 1 if quick else (nwin or prof.windows)
    assert len(ids) >= (win - 1) * nwin, len(ids)
    held = [np.concatenate([[prof.sink], ids[i * (win - 1):(i + 1) * (win - 1)]]) for i in range(nwin)]
    cids = prof.heldout_ids(tok, assets, prof.texts[1])
    w = prof.ctx - 1
    calib = [np.concatenate([[prof.sink], cids[i * w:(i + 1) * w]]) for i in range(CTX // prof.ctx)]
    calib += [prof.prompt_ids(tok, m) for m in (CALIB_PROMPTS if prof.chat else STORY_CALIB)]
    if quick:
        prompts = prompts[:4]
    return prompts, held, calib


def run_policy(name, model, prompts, held, ref, max_new, log, do_greedy=True, *, eog):
    """Evaluate one model.  ref None -> this is the float reference: returns it."""
    t0 = time.time()
    res = dict(policy=name)
    # greedy generations
    gens = greedy(model, [p for _, p in prompts], max_new, eog) if do_greedy else None
    res["gens"] = gens
    if do_greedy:
        log(f"  [{name}] greedy {sum(len(g) for g in gens)} tokens  {time.time() - t0:.0f}s")
    # teacher-forced: prompt + float continuation, then held-out windows
    tf_seqs = [np.concatenate([p, np.array((ref or res)["gens"][i], np.int64)]) for i, (_, p) in enumerate(prompts)]
    top1, lps = [], []
    agree = collections.Counter()
    for i, sq in enumerate(tf_seqs):
        lg = teacher_forced(model, sq)
        am = lg.argmax(-1)
        lp = log_softmax(lg).astype(np.float32)
        top1.append(am)
        if ref is not None:
            fam = ref["tf_top1"][i]
            # position 0 (<|im_start|>, the sink) is excluded everywhere
            resp = np.arange(len(sq)) >= len(prompts[i][1]) - 1        # positions that generate the answer
            eq = (am == fam)[1:]
            agree["tf_all"] += int(eq.sum()); agree["tf_all_n"] += len(sq) - 1
            agree["tf_resp"] += int((am == fam)[resp].sum()); agree["tf_resp_n"] += int(resp.sum())
            top5 = np.argpartition(-lg, 5, axis=-1)[1:, :5]
            agree["tf_top5"] += int((top5 == fam[1:, None]).any(-1).sum())
            flp = ref["tf_lp"][i][1:].astype(np.float64)
            agree["tf_kl"] += float((np.exp(flp) * (flp - lp[1:])).sum())
        else:
            lps.append(lp)
    log(f"  [{name}] prompt set teacher-forced  {time.time() - t0:.0f}s")
    h_top1, h_lps, nll, n_nll = [], [], 0.0, 0
    for i, w in enumerate(held):
        lg = teacher_forced(model, w)
        am = lg.argmax(-1)
        lp = log_softmax(lg)
        nll -= float(lp[np.arange(1, len(w) - 1), w[2:]].sum()); n_nll += len(w) - 2   # positions >= 1
        h_top1.append(am)
        if ref is not None:
            fam = ref["h_top1"][i]
            agree["h_all"] += int((am == fam)[1:].sum()); agree["h_all_n"] += len(w) - 1
            top5 = np.argpartition(-lg, 5, axis=-1)[1:, :5]
            agree["h_top5"] += int((top5 == fam[1:, None]).any(-1).sum())
            flp = ref["h_lp"][i][1:].astype(np.float64)
            agree["h_kl"] += float((np.exp(flp) * (flp - lp[1:])).sum())
        else:
            h_lps.append(lp.astype(np.float32))
    log(f"  [{name}] held-out  {time.time() - t0:.0f}s")
    res["ppl"] = math.exp(nll / n_nll)
    if ref is None:
        res.update(tf_top1=top1, tf_lp=lps, h_top1=h_top1, h_lp=h_lps)
    else:
        res["agree"] = dict(agree)
    if ref is not None and gens is not None:
        match = []
        for g, fg in zip(gens, ref["gens"]):
            n = 0
            while n < min(len(g), len(fg)) and g[n] == fg[n]:
                n += 1
            match.append(n)
        res["match"] = match
        res["identical"] = sum(int(g == fg) for g, fg in zip(gens, ref["gens"]))
    res["stats"] = model.stats.summary()
    res["seconds"] = time.time() - t0
    return res


CLASS_DOC = [
    ("h", "residual stream (after each add)"), ("x", "RMSNorm (input) out"), ("q0", "q = x.Wq"),
    ("k0", "k = x.Wk"), ("qn", "RMSNorm(q) per head"), ("kn", "RMSNorm(k) per head"),
    ("v", "v = x.Wv (V cache)"), ("q", "RoPE(q)"), ("k", "RoPE(k) (K cache)"),
    ("s", "scores q.k (raw, before 1/8)"), ("p", "softmax P"), ("pv", "P.V"), ("o", "o_proj out"),
    ("on", "RMSNorm(o) (post-attn)"), ("x2", "RMSNorm (pre-MLP) out"), ("g", "gate = x2.Wg"),
    ("u", "up = x2.Wu"), ("a", "act(gate)*up"), ("d", "down_proj out"), ("dn", "RMSNorm(d) (post-MLP)"),
    ("xf", "final RMSNorm out"), ("logits", "LM head")]


def cmd_study(args):
    assets = args.assets
    out_dir = args.out or study_dir(assets)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "study.log"), "a")

    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()

    t0 = time.time()
    cfg, W = load_all(assets)
    tok = Tok(assets)
    prof = Profile(assets)
    prompts, held, calib = build_data(assets, tok, args.quick, prof, args.windows)
    max_new = 32 if args.quick else args.max_new
    cs = rope_sets(cfg, 2 * CTX)
    log(f"study {time.strftime('%Y-%m-%d %H:%M:%S')}  {prof.kind} profile, context {prof.ctx}, prompts {len(prompts)} "
        f"(tokens {[len(p) for _, p in prompts]}), held-out {len(held)} x {len(held[0])}, max_new {max_new}")
    pols = args.policies.split(",")
    # float reference (always) + calibration
    fm = Model(W, cfg, None, cos_sin=cs)
    fm0 = Model(W, cfg, None, cos_sin=cs, base=fm)          # computes the position-0 sink
    if args.ref_assets:                                     # a fine-tuned model against the original
        cfg_r, W_r = load_all(args.ref_assets)
        log(f"  float reference: {args.ref_assets}")
        ref = run_policy("float", Model(W_r, cfg_r, None, cos_sin=cs), prompts, held, None, max_new, log,
                         eog=prof.eog)
        del W_r
    else:
        ref = run_policy("float", fm, prompts, held, None, max_new, log, eog=prof.eog)
    ref_stats = ref["stats"]
    cal = {}
    for sink in (False, True):                              # per-channel calibration maxima
        cm = Model(W, cfg, None, cos_sin=cs, base=fm, sink=sink, sink_model=fm0, record_ch=True)
        for c in calib:
            teacher_forced(cm, c)
        cal[sink] = cm.stats.ch
        del cm
    i8fmt = {}
    if any(name != "float" and policy_spec(name) and policy_spec(name).get("i8") for name in pols):
        cm = Model(W, cfg, None, cos_sin=cs, base=fm, sink=True, sink_model=fm0)
        cm.i8cal = I8Cal(cal[True], cfg)
        for c in calib:
            teacher_forced(cm, c)
        i8fmt = cm.i8cal.formats()
        del cm
    log(f"  calibration {time.time() - t0:.0f}s")
    results = {"float": {k: v for k, v in ref.items() if k not in ("tf_lp", "h_lp", "tf_top1", "h_top1")}}
    for name in pols:
        if name == "float":
            continue
        pol = policy_spec(name)
        fmt = make_formats(pol, cal[bool(pol.get("sink"))], W, cfg)
        if pol.get("i8"):
            fmt.update(i8fmt)
        m = Model(W, cfg, pol, fmt, cos_sin=cs, sink_model=fm0)
        r = run_policy(name, m, prompts, held, ref, max_new, log, do_greedy=not args.nogreedy,
                       eog=prof.eog)
        r["formats"] = {"@".join(str(x) for x in k): v for k, v in fmt.items()}
        r["weights_saturated"] = m.wsat
        results[name] = r
        del m
        a = r["agree"]
        log(f"  [{name}] top1 tf {a['tf_all'] / a['tf_all_n']:.4f} resp {a['tf_resp'] / a['tf_resp_n']:.4f} "
            f"held {a['h_all'] / a['h_all_n']:.4f}  KL tf {a['tf_kl'] / a['tf_all_n']:.4f} held {a['h_kl'] / a['h_all_n']:.4f}  "
            f"ppl {r['ppl']:.3f} (float {ref['ppl']:.3f})  identical {r.get('identical')}/{len(prompts)}  match {r.get('match')}")
    json.dump(dict(results=results, prompts=[n for n, _ in prompts],
                   prompt_tokens=[int(len(p)) for _, p in prompts],
                   heldout=[len(w) for w in held], max_new=max_new,
                   texts={name: [tok.decode(g) for g in r["gens"]] for name, r in results.items() if r.get("gens")}),
              open(os.path.join(out_dir, "results.json"), "w"), indent=1,
              default=lambda o: o.tolist() if isinstance(o, np.ndarray) else int(o))
    report(results, prompts, tok, ref_stats, out_dir, log)
    log(f"total {time.time() - t0:.0f} s")


RANGE_POLICIES = ("q88", "res_float+sink", "pow2+sink+p12")


def report(results, prompts, tok, ref_stats, out_dir, log):
    names = [n for n in results if n != "float"]
    ref = results["float"]
    log("\n== metrics (vs the numpy float64 reference) ==")
    log(f"{'policy':20s} {'top1 all':>8s} {'top1 resp':>9s} {'top1 held':>9s} {'top5 held':>9s} "
        f"{'KL held':>8s} {'ppl':>7s} {'ident':>5s} {'match (of 12 gens)':s}")
    log(f"{'float':20s} {'':8s} {'':9s} {'':9s} {'':9s} {'':8s} {ref['ppl']:7.3f}")
    for n in names:
        r = results[n]; a = r["agree"]
        log(f"{n:20s} {a['tf_all'] / a['tf_all_n']:8.4f} {a['tf_resp'] / a['tf_resp_n']:9.4f} "
            f"{a['h_all'] / a['h_all_n']:9.4f} {a['h_top5'] / a['h_all_n']:9.4f} {a['h_kl'] / a['h_all_n']:8.4f} "
            f"{r['ppl']:7.3f} {str(r.get('identical', '-')):>5s} {r.get('match', '')}")
    log("\n== ranges: max |x| before quantisation (layer of max), saturated fraction ==")
    hdr = f"{'class':8s} {'float max':>16s} {'>=128':>9s}"
    rnames = [n for n in names if n in RANGE_POLICIES] or names[:4]
    for n in rnames:
        hdr += f" | {n[:18]:>18s} max    sat%"
    log(hdr)
    for cls, doc in CLASS_DOC:
        if cls not in ref_stats:
            continue
        s = ref_stats[cls]
        line = f"{cls:8s} {s['max']:10.2f} (L{s['argmax_layer']:2d}) {100 * s['sat'] / max(s['n'], 1):8.4f}%"
        for n in rnames:
            t = results[n]["stats"].get(cls)
            line += f" | {t['max']:18.2f} {100 * t['sat'] / max(t['n'], 1):7.4f}" if t else " |" + " " * 30
        log(line + "   " + doc)
    log("\n== exponents used (f: value = int16 * 2^-f; 8 = Q8.8) ==")
    for n in names:
        fm = results[n].get("formats", {})
        if not fm:
            log(f"  [{n}] all 8"); continue
        byc = collections.defaultdict(collections.Counter)
        for k, v in fm.items():
            byc[k.split("@")[0] + ("@" + k.split("@")[1] if k.startswith("sh@") else "")].update(np.atleast_1d(v).tolist())
        log(f"  [{n}] weights saturated {results[n]['weights_saturated']}; " +
            "; ".join(f"{c}: " + ",".join(f"{e}x{cnt}" for e, cnt in sorted(ct.items())) for c, ct in sorted(byc.items())))
    for n in names:
        accs = {k: v for k, v in results[n]["stats"].items() if k.startswith("acc:")}
        if accs:
            log(f"  [{n}] max |acc| (Q16.16 units, wraps at 32768): " +
                ", ".join(f"{k[4:]} {v['max']:.1f}" for k, v in accs.items()) +
                f"; wrapped elements {sum(v['sat'] for v in accs.values())}")
    log("\n== residual stream max |h| per layer (float) ==")
    log(" ".join(f"{x:.0f}" for x in ref_stats["h"]["per_layer_max"][:-1]))
    # side by side
    with open(os.path.join(out_dir, "generations.txt"), "w") as f:
        for i, (pname, p) in enumerate(prompts):
            f.write(f"\n==== [{i}] {pname}  (prompt {len(p)} tokens)\n")
            f.write(tok.t.decode([int(x) for x in p], skip_special_tokens=False) + "\n")
            f.write(f"-- float ({len(ref['gens'][i])} tokens):\n{tok.decode(ref['gens'][i])}\n")
            for n in names:
                r = results[n]
                if not r.get("gens"):
                    continue
                f.write(f"-- {n} (match {r['match'][i]} / {len(r['gens'][i])} tokens):\n{tok.decode(r['gens'][i])}\n")
    log(f"\nside-by-side generations: {os.path.join(out_dir, 'generations.txt')}")


ABLATE_GROUPS = [("x",), ("q0", "k0"), ("qn", "kn"), ("q", "k"), ("s",), ("p",), ("v",), ("pv",), ("o",),
                 ("on",), ("x2",), ("g", "u"), ("a",), ("d",), ("dn",), ("xf",), ("logits",)]


def cmd_ablate(args):
    """Where does the error come from?  Starting from a policy's formats, quantise
    one tensor class at a time (float weights, every other class exact), then
    the weights alone, the activations alone, and everything; teacher-forced
    metrics on the prompt set and the first held-out window."""
    assets = args.assets
    out_dir = args.out or study_dir(assets)
    os.makedirs(out_dir, exist_ok=True)
    cfg, W = load_all(assets)
    tok = Tok(assets)
    prof = Profile(assets)
    prompts, held, calib = build_data(assets, tok, args.quick, prof)
    held = held[:1]
    cs = rope_sets(cfg, 2 * CTX)
    say = lambda m: print(m, flush=True)
    fm = Model(W, cfg, None, cos_sin=cs)
    fm0 = Model(W, cfg, None, cos_sin=cs, base=fm)
    ref = run_policy("float", fm, prompts, held, None, args.max_new, lambda m: None, eog=prof.eog)
    base = dict(policy_spec(args.base))
    cm = Model(W, cfg, None, cos_sin=cs, base=fm, sink=bool(base.get("sink")), sink_model=fm0, record_ch=True)
    for c in calib:
        teacher_forced(cm, c)
    fmt = make_formats(base, cm.stats.ch, W, cfg)
    del cm
    variants = [("everything", {}), ("weights only", dict(qclasses=())), ("activations only", dict(float_weights=True))]
    variants += [("only " + "+".join(g), dict(qclasses=g, float_weights=True)) for g in ABLATE_GROUPS]
    say(f"ablation of {args.base}: prompt set (teacher-forced on float's answers) + held-out window 1 x {len(held[0])}")
    say(f"{'variant':24s} {'top1 tf':>8s} {'top1 held':>9s} {'KL tf':>8s} {'KL held':>8s} {'ppl':>7s}   (float ppl {ref['ppl']:.3f})")
    for name, extra in variants:
        m = Model(W, cfg, dict(base, **extra), fmt, cos_sin=cs, sink_model=fm0)
        r = run_policy(name, m, prompts, held, ref, args.max_new, lambda m: None, do_greedy=False,
                       eog=prof.eog)
        a = r["agree"]
        say(f"{name:24s} {a['tf_all'] / a['tf_all_n']:8.4f} {a['h_all'] / a['h_all_n']:9.4f} "
            f"{a['tf_kl'] / a['tf_all_n']:8.4f} {a['h_kl'] / a['h_all_n']:8.4f} {r['ppl']:7.3f}")
        del m


def cmd_formats(args):
    """Write a policy's calibrated exponents (and the position-0 sink K / V at the
    cache exponents) as JSON — the input the phase-3 scheduler needs to reproduce
    the emulation.  Keys "<class>@<layer>" (layer 30 = final norm / LM head);
    values an int or a per-channel list (per head for q, k, p).  Weight exponents
    are implied: fw[i][j] = f_out[j] + 8 - f_in[i] (an i8 policy: int8_spec.encode_weights'
    per output channel; its 8-bit classes from I8Cal are in the same table)."""
    cfg, W = load_all(args.assets)
    tok = Tok(args.assets)
    _, _, calib = build_data(args.assets, tok, False)
    pol = policy_spec(args.base)
    fm = Model(W, cfg, None)
    cm = Model(W, cfg, None, base=fm, sink=bool(pol.get("sink")), sink_model=fm, record_ch=True)
    for c in calib:
        teacher_forced(cm, c)
    fmt = make_formats(pol, cm.stats.ch, W, cfg)
    if pol.get("i8"):                       # the 8-bit classes (I8Cal: q8 / k8 / vc8 / pv8, pvb, x / x2 / a / xf)
        c8 = Model(W, cfg, None, base=fm, sink=True, sink_model=fm)
        c8.i8cal = I8Cal(cm.stats.ch, cfg)
        for c in calib:
            teacher_forced(c8, c)
        fmt.update(c8.i8cal.formats())
    out = {"policy": args.base, "spec": pol, "margin": float(pol.get("margin", MARGIN)),
           "exponents": {f"{k[0]}@{k[1]}": np.asarray(v).tolist() for k, v in fmt.items()}}
    if pol.get("sink"):
        m = Model(W, cfg, pol, fmt, sink_model=fm)
        s = Seq(cfg, 1)
        sink = Profile(args.assets).sink
        m._write_sink(s, sink)
        out["sink_token"] = sink
        out["sink_k_raw"] = [np.rint(s.k[l][:, 0] * p2(m.Eh("k", l, cfg.KV))[:, None]).astype(int).tolist() for l in range(cfg.L)]
        out["sink_v_raw"] = [np.rint(s.v[l][:, 0] * p2(m.Ev("vc", l, cfg.KV * cfg.HD).reshape(cfg.KV, cfg.HD))).astype(int).tolist()
                             for l in range(cfg.L)]
    path = args.out or os.path.join(study_dir(args.assets), f"formats_{args.base}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"))
    print(f"{path}: {len(fmt)} exponent entries")


# ------------------------------------------------------------------ validation vs torch
def cmd_validate(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(os.cpu_count())
    assets = args.assets
    cfg, W = load_all(assets)
    tok = Tok(assets)
    prof = Profile(assets)
    htok = AutoTokenizer.from_pretrained(assets)
    ok = 0
    if prof.chat:
        convs = [m for _, m in PROMPTS] + CALIB_PROMPTS
        for msgs in convs:
            r = htok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
            r = r["input_ids"] if not isinstance(r, list) else r
            ok += int(list(r) == prof.prompt_ids(tok, msgs).tolist())
        n = len(convs)
        print(f"chat template + tokenizer: {ok}/{n} prompts identical to HF apply_chat_template")
    else:
        texts = [t for _, t in STORY_PROMPTS] + STORY_CALIB + [LONG_STORY + "\n\n\"Yes!\" 3 + 4 = 7. Ünïcödé ok."]
        ok = sum(int(list(htok(t)["input_ids"]) == prof.prompt_ids(tok, t).tolist()) for t in texts)
        n = len(texts)
        print(f"tokenizer: {ok}/{n} texts identical to HF AutoTokenizer")
    if ok != n:
        # the prompts, the calibration and the gates would run on other ids than HF's
        raise SystemExit(f"validate: {n - ok} of {n} prompts tokenize differently from Hugging Face")
    hf = AutoModelForCausalLM.from_pretrained(assets, dtype=torch.float32, attn_implementation="eager").eval()
    fm = Model(W, cfg, None)
    prompts = [prof.prompt_ids(tok, m) for _, m in prof.prompts]
    if prof.chat:
        text = open(os.path.join(assets, "heldout_wikitext2_test.txt"), encoding="utf-8").read()
        held = tok.plain(text)[:CTX]
    else:
        held = np.concatenate([[prof.sink], prof.heldout_ids(tok, assets, prof.texts[0])[:prof.ctx - 1]])
    worst = 0.0
    for name, ids in [("prompt0", prompts[0]), ("prompt4", prompts[4]), (f"heldout{len(held)}", held)]:
        with torch.no_grad():
            tl = hf(torch.tensor(ids[None])).logits[0].double().numpy()
        nl = teacher_forced(fm, ids)
        d = np.abs(tl - nl).max()
        worst = max(worst, d)
        print(f"{name:12s} T={len(ids):4d}  logits max|torch f32 - numpy f64| {d:.2e}  (max|logit| {np.abs(nl).max():.1f})"
              f"  argmax agree {(tl.argmax(-1) == nl.argmax(-1)).mean():.4f}")
    n_new = args.max_new
    t0 = time.time()
    ng = greedy(fm, prompts, n_new, prof.eog)
    same = 0
    for i, ids in enumerate(prompts):
        with torch.no_grad():
            o = hf.generate(torch.tensor(ids[None]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                            max_new_tokens=n_new, do_sample=False, eos_token_id=list(prof.eog),
                            pad_token_id=prof.eog[-1])
        tg = o[0, len(ids):].tolist()
        same += int(tg == ng[i])
        if tg != ng[i]:
            k = next((j for j in range(min(len(tg), len(ng[i]))) if tg[j] != ng[i][j]), min(len(tg), len(ng[i])))
            print(f"  greedy differs, prompt {i}: first difference at token {k} of {len(tg)} / {len(ng[i])}")
    print(f"greedy {n_new} tokens: torch == numpy float64 on {same}/{len(prompts)} prompts ({time.time() - t0:.0f} s)")
    print(f"max |logit diff| {worst:.2e}")


# ------------------------------------------------------------------ the blocks vs transformers
# Tiny random checkpoints of every block llm_arch.py / llm_weights.py / rope.py implement:
# (transformers config class, its extra keys).  `validate-arch` saves each with
# transformers and compares this study's float model with transformers' own.
TINY_ARCH = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                 num_key_value_heads=2, vocab_size=96, max_position_embeddings=2048, rms_norm_eps=1e-5,
                 rope_theta=10000.0, initializer_range=0.2)        # logits far from uniform
ARCH_CASES = {
    "llama":            ("LlamaConfig", {}),
    "llama-tied":       ("LlamaConfig", {"tie_word_embeddings": True}),
    "llama-linear":     ("LlamaConfig", {"rope_scaling": {"rope_type": "linear", "factor": 4.0}}),
    "llama-llama3":     ("LlamaConfig", {"rope_scaling": {"rope_type": "llama3", "factor": 8.0,
                                                          "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                                                          "original_max_position_embeddings": 64}}),
    "llama-dynamic":    ("LlamaConfig", {"rope_scaling": {"rope_type": "dynamic", "factor": 2.0}}),
    "llama-yarn":       ("LlamaConfig", {"rope_scaling": {"rope_type": "yarn", "factor": 4.0,
                                                          "original_max_position_embeddings": 512}}),
    "mistral":          ("MistralConfig", {"sliding_window": 4096, "head_dim": 16}),
    "granite":          ("GraniteConfig", {"embedding_multiplier": 12.0, "residual_multiplier": 0.22,
                                           "attention_multiplier": 0.05, "logits_scaling": 8.0}),
    "phi3":             ("Phi3Config", {"pad_token_id": 0}),
    "phi3-partial-longrope": ("Phi3Config", {
        "pad_token_id": 0, "partial_rotary_factor": 0.75, "original_max_position_embeddings": 512,
        "rope_scaling": {"type": "longrope", "short_factor": [1.0, 1.1, 1.3, 1.6, 2.0, 2.5],
                         "long_factor": [2.0] * 6}}),
    # new numerics (CHAT_PLAN §31): (1 + w) norms, sqrt(hidden) embedding, q / k head norms,
    # output norms, GELU tanh, a window of 8 on the sliding layers (the 96-token sequence cuts it)
    "gemma3":           ("Gemma3TextConfig", {"head_dim": 16, "query_pre_attn_scalar": 16,
                                              "sliding_window": 8, "layer_types": ["sliding_attention",
                                                                                   "full_attention"],
                                              "rope_local_base_freq": 100.0, "pad_token_id": 0}),
    "gemma3-qpas":      ("Gemma3TextConfig", {"head_dim": 16, "query_pre_attn_scalar": 24,
                                              "sliding_window": 1024, "rope_parameters": {
                                                  "full_attention": {"rope_type": "linear", "factor": 2.0,
                                                                     "rope_theta": 50000.0},
                                                  "sliding_attention": {"rope_type": "default",
                                                                        "rope_theta": 300.0}},
                                              "layer_types": ["full_attention", "sliding_attention"],
                                              "pad_token_id": 0}),
    "qwen3":            ("Qwen3Config", {"head_dim": 16}),
}


def cmd_validate_arch(args):
    """Every ARCH_CASES block: a tiny random checkpoint saved by transformers,
    parsed by llm_arch (no problem), read whole by llm_weights (check_consumed),
    this study's float64 model's logits against transformers' float32 ones on
    a random sequence; exit 1 on a mismatch."""
    import tempfile
    import torch
    import transformers
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    names = args.cases.split(",") if args.cases else list(ARCH_CASES)
    bad = []
    with tempfile.TemporaryDirectory() as td:
        for name in names:
            cls, extra = ARCH_CASES[name]
            conf = getattr(transformers, cls)(**{**TINY_ARCH, **extra})
            torch.manual_seed(0)
            hf = transformers.AutoModelForCausalLM.from_config(conf, attn_implementation="eager").float().eval()
            with torch.no_grad():                      # norms off 1, so a wrong norm shows
                for n_, p_ in hf.named_parameters():
                    if n_.endswith("norm.weight"):
                        p_.add_(torch.randn_like(p_) * 0.2)
            d = os.path.join(td, name)
            hf.save_pretrained(d)
            try:
                cfg, W = load_all(d)
                fm = Model(W, cfg, None)
            except Exception as e:                     # noqa: BLE001  (the guard, an unread tensor)
                print(f"{name:24s} REFUSED: {e}")
                bad.append(name)
                continue
            ids = np.random.default_rng(1).integers(0, cfg.V, 96)
            with torch.no_grad():
                tl = hf(torch.tensor(ids[None])).logits[0].double().numpy()
            nl = teacher_forced(fm, ids)
            d_max = float(np.abs(tl - nl).max())
            agree = float((tl.argmax(-1) == nl.argmax(-1)).mean())
            ok = d_max < 1e-4 * max(1.0, float(np.abs(tl).max())) and agree == 1.0
            print(f"{name:24s} logits max|torch f32 - numpy f64| {d_max:.2e} (max|logit| "
                  f"{np.abs(tl).max():.2f}), argmax agree {agree:.3f}  {'ok' if ok else 'MISMATCH'}")
            if not ok:
                bad.append(name)
    if bad:
        raise SystemExit(f"validate-arch: {', '.join(bad)} differ from transformers")
    print(f"validate-arch: {len(names)}/{len(names)} blocks equal transformers")


# ------------------------------------------------------------------ cost model
def cmd_costs(args):
    cfg = Cfg(args.assets)
    D, F, L, V, KV, HD, H = cfg.D, cfg.F, cfg.L, cfg.V, cfg.KV, cfg.HD, cfg.H
    per_layer = 2 * D * H * HD + 2 * D * KV * HD + 3 * D * F
    lin = L * per_layer
    emb = V * D
    print(f"parameters: layers {lin / 1e6:.2f} M ({per_layer / 1e6:.3f} M/layer), embedding / LM head {emb / 1e6:.2f} M (tied), total {(lin + emb) / 1e6:.2f} M")
    print(f"weights at 16 bit: {2 * (lin + emb) / 1e6:.1f} MB; + a second (packed-B LM head) copy of the embedding {2 * emb / 1e6:.1f} MB")
    kv_tok = 2 * L * KV * HD * 2
    ctx = Profile(args.assets).ctx
    print(f"KV cache: {kv_tok} B/token ({kv_tok / 1024:.1f} KiB), context {ctx}: {kv_tok * ctx / 2**20:.1f} MiB")
    bw = 1.5e9
    for ctx in (64, 256, 512, 1024):
        mac = lin + emb + L * H * HD * ctx * 2
        byt = 2 * (lin + emb) + kv_tok * ctx
        print(f"decode @ ctx {ctx:4d}: {mac / 1e6:7.1f} M MAC, {byt / 1e6:6.1f} MB read -> {1e3 * byt / bw:5.0f} ms at 1.5 GB/s"
              f" (+ calls / host ops)")
    calls = L * (3 + KV * 2 + 1 + 3)   # q,k,v | per KV group QK^T + PV | o | gate, up, down
    print(f"decode kernel calls per token: {calls + 1} (q, k, v, {KV} x QK^T, {KV} x P.V, o, gate, up, down per layer + LM head); "
          f"host ops: {L * 5 + 2} (2 RMSNorm, RoPE, softmax, SiLU*up per layer + final norm + Gather)")
    for P in (64, 128, 256, 512):
        mac = P * lin + L * H * HD * P * P * 2 + emb     # LM head on the last position only
        print(f"prefill P={P:4d}: {mac / 1e9:6.2f} GMAC (linears {P * lin / 1e9:.2f}, attention {L * H * HD * P * P * 2 / 1e9:.2f} full square) "
              f"-> {mac / 40e9:5.2f} s at 40 GMAC/s (ConvKernel), {mac / 2.3e9:5.1f} s at 2.3 GMAC/s (MatmulKernel)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["fetch", "validate", "validate-arch", "study", "ablate", "formats",
                                    "costs"])
    ap.add_argument("--cases", default=None, help="validate-arch: comma-separated ARCH_CASES (default all)")
    ap.add_argument("--base", default="pow2+sink+p12",
                    help="ablate: the policy whose formats are ablated; formats: the policy to export")
    ap.add_argument("--assets", default=default_assets())
    ap.add_argument("--policies", default=DEFAULT_POLICIES)
    ap.add_argument("--max-new", type=int, default=MAX_NEW)
    ap.add_argument("--quick", action="store_true", help="4 prompts, 32 new tokens, one 256-token held-out window")
    ap.add_argument("--out", default=None)
    ap.add_argument("--windows", type=int, default=None,
                    help="held-out windows of the context's length (default: the profile's, 3 x 1024 "
                         "tokens; at most what the held-out text holds — 12 for SmolLM2's)")
    ap.add_argument("--nogreedy", action="store_true", help="skip the policies' greedy generations")
    ap.add_argument("--ref-assets", default=None,
                    help="study: the float reference (its answers, log-probabilities, ppl) from this "
                         "checkpoint, e.g. the original of a fine-tuned --assets; the formats and the "
                         "sink stay --assets'")
    args = ap.parse_args()
    {"fetch": cmd_fetch, "validate": cmd_validate, "validate-arch": cmd_validate_arch, "study": cmd_study,
     "ablate": cmd_ablate, "formats": cmd_formats, "costs": cmd_costs}[args.cmd](args)


if __name__ == "__main__":
    main()
