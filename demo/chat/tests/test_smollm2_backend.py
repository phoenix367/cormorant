# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""The smollm2 backend (smollm2_backend.py) against fakes of libsmollm2.so
(doc/plans/CHAT_PLAN.md §11): tests/fake_llm.py's ScriptedEngine (Python) and
tests/fake_libsmollm2.c through the real ctypes binding (LibLlmEngine).
Streaming schema, multi-turn prefix-cache reuse (only new tokens are
prefilled; the sink never is), stop strings split across tokens, max_tokens,
cancellation, context-full handling and trimming, UTF-8 across tokens,
sampling parameters and seeds, library errors, what the backend takes from
the library and the tokenizer (a padded vocabulary, the context before the
model is opened, the end-of-generation ids), the backends' cma_mb
fallbacks, and lazy loading / eviction between bert-squad and smollm2
(--resident)."""

import json
import os
import tempfile
import threading
import time
import unittest

from _util import CHAT, LOG, RunningServer, fake_llm_lib, http_request_bytes, sampler_lib, sse_events, wait_until

import chatml
from chat_backend import BackendError, Cancelled, CancelToken, ChatRequest, Delta, Finish
from fake_llm import GEN_PROMPT, IM_END, FakeLibraryError, ScriptedEngine
from sampler import SamplerParams
from smollm2_backend import DRY_BREAKERS, LibLlmEngine, LlmLibraryError, Smollm2Backend, loop_period
from smollm2_tokenizer import Tokenizer
from test_protocol import SchemaMixin

TOKENIZER = os.path.join(CHAT, "assets", "smollm2-135m-instruct", "tokenizer.json")
HAVE = os.path.exists(TOKENIZER)
GEMMA_TOKENIZER = os.path.join(CHAT, "assets", "gemma-3-270m-it", "tokenizer.json")
MID = "smollm2-135m-instruct"
_TOK = []


def tok():
    if not _TOK:
        _TOK.append(Tokenizer(TOKENIZER))
    return _TOK[0]


def backend(engine, **kw):
    kw.setdefault("defaults", SamplerParams(temperature=0.0))
    kw.setdefault("loop_guard", False)          # scripted replies repeat on purpose; TestLoopGuard turns it on
    b = Smollm2Backend(engine, TOKENIZER, sampler_lib=sampler_lib() or "/nonexistent", **kw)
    b.load_host()
    b.load()
    return b


def req(messages, **kw):
    ms = [{"role": r, "content": c} for r, c in messages] if messages and isinstance(messages[0], tuple) \
        else messages
    return ChatRequest(model=MID, messages=ms, **kw)


def run(b, request, cancel=None):
    job = b.prepare(request)
    events = list(b.generate(job, cancel or CancelToken()))
    assert isinstance(events[-1], Finish) and all(isinstance(e, Delta) for e in events[:-1]), events
    return [e.text for e in events[:-1]], events[-1]


@unittest.skipUnless(HAVE, "demo/chat/assets/smollm2-135m-instruct/tokenizer.json not present")
class TestGenerate(unittest.TestCase):

    def test_basic(self):
        reply = "The capital of France is Paris."
        eng = ScriptedEngine(tok().encode(reply))
        b = backend(eng)
        r = req([("user", "What is the capital of France?")])
        pieces, fin = run(b, r)
        prompt = tok().encode(chatml.render(r.messages))
        self.assertEqual("".join(pieces), reply)
        self.assertEqual(len(pieces), len(tok().encode(reply)))            # one Delta per token
        self.assertEqual((fin.reason, fin.prompt_tokens, fin.completion_tokens),
                         ("stop", len(prompt), len(tok().encode(reply))))
        self.assertEqual(eng.prefills, [prompt[1:]])                       # the sink is never passed
        self.assertEqual(eng.decodes, tok().encode(reply))
        self.assertEqual(eng.truncates, [1])
        i = fin.info
        self.assertEqual((i["finish"], i["cached_tokens"], i["prefill_tokens"], i["decode_tokens"]),
                         ("eos", 1, len(prompt) - 1, len(tok().encode(reply))))
        for k in ("prefill_ms", "ttft_ms", "decode_tok_s", "seed", "sampler", "log"):
            self.assertIn(k, i)
        self.assertEqual(eng.position(), 1 + len(prompt) - 1 + len(tok().encode(reply)))

    def test_multi_turn_prefix_reuse(self):
        t = tok()
        a1, a2 = "Hello! How can I help?", "Pack warm clothes and water."
        eng = ScriptedEngine(t.encode(a1))
        b = backend(eng)
        m1 = [{"role": "user", "content": "Hi"}]
        run(b, req(m1))
        p1 = t.encode(chatml.render(m1))
        eng.reply = t.encode(a2)
        m2 = m1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": "What should I pack?"}]
        pieces, fin = run(b, req(m2))
        p2 = t.encode(chatml.render(m2))
        self.assertEqual("".join(pieces), a2)
        cached = len(p1) + len(t.encode(a1))                                # sink + prompt + answer fed
        self.assertEqual(p2[:cached], p1 + t.encode(a1))
        self.assertEqual(eng.prefills[1], p2[cached:])                      # only the new tokens
        self.assertEqual(eng.truncates[-1], cached)
        self.assertEqual(fin.info["cached_tokens"], cached)
        self.assertEqual(fin.info["prefill_tokens"], len(p2) - cached)
        # the same request again: everything cached, the last token re-run for its logits
        pieces, fin = run(b, req(m2))
        self.assertEqual("".join(pieces), a2)
        self.assertEqual(eng.prefills[-1], p2[-1:])
        # an edited history: truncated to the common prefix
        m3 = [{"role": "user", "content": "Hi there"}]
        run(b, req(m3))
        p3 = t.encode(chatml.render(m3))
        common = next(i for i in range(len(p3)) if p3[i] != p2[i])
        self.assertEqual(eng.truncates[-1], common)
        self.assertEqual(eng.prefills[-1], p3[common:])
        self.assertEqual(b.health()["cached_tokens"], eng.position())

    def test_stop_string_across_tokens(self):
        t = tok()
        reply = "Hello world. The END of the story."
        ids = t.encode(reply)
        eng = ScriptedEngine(ids)
        b = backend(eng)
        stop = "ld. The EN"                                               # spans several tokens
        self.assertGreater(len(t.encode(stop)), 2)
        pieces, fin = run(b, req([("user", "x")], stop=[stop, "never"]))
        self.assertEqual("".join(pieces), "Hello wor")
        for p in pieces:
            self.assertNotIn("ld", p)                                     # held back, never sent
        self.assertEqual((fin.reason, fin.info["finish"]), ("stop", "stop_string"))
        n_through = next(k for k in range(1, len(ids) + 1) if stop in t.decode(ids[:k]))
        self.assertEqual(fin.completion_tokens, n_through)
        # a partial match at the very end is released at EOS
        eng.reply = t.encode("abc EN")
        pieces, fin = run(b, req([("user", "y")], stop=["END"]))
        self.assertEqual(("".join(pieces), fin.info["finish"]), ("abc EN", "eos"))

    def test_max_tokens(self):
        t = tok()
        ids = t.encode("one two three four five six")
        eng = ScriptedEngine(ids)
        b = backend(eng)
        pieces, fin = run(b, req([("user", "count")], max_tokens=3))
        self.assertEqual("".join(pieces), t.decode(ids[:3]))
        self.assertEqual((fin.reason, fin.completion_tokens, fin.info["finish"]), ("length", 3, "max_tokens"))
        self.assertEqual(len(eng.decodes), 2)                             # the 3rd token is not fed

    def test_context_full(self):
        t = tok()
        eng = ScriptedEngine(t.encode("word " * 200), context_size=64)
        b = backend(eng, reserve=16)
        self.assertEqual(b.ctx, 64)
        r = req([("user", "go")])
        prompt = t.encode(chatml.render(r.messages))
        pieces, fin = run(b, r)
        self.assertEqual((fin.reason, fin.info["finish"]), ("length", "context_full"))
        self.assertEqual(eng.position(), 64)
        self.assertEqual(fin.completion_tokens, 64 - len(prompt) + 1)
        # a message that cannot fit
        with self.assertRaises(BackendError) as cm:
            b.prepare(req([("user", "long " * 100)]))
        self.assertEqual((cm.exception.status, cm.exception.code), (400, "context_length_exceeded"))

    def test_trimming(self):
        t = tok()
        eng = ScriptedEngine(t.encode("ok"), context_size=160)
        b = backend(eng, reserve=64)
        m = [{"role": "system", "content": "Be brief."}]
        for i in range(6):
            m += [{"role": "user", "content": f"question {i} " + "blah " * 8},
                  {"role": "assistant", "content": f"answer {i} " + "blah " * 8}]
        m.append({"role": "user", "content": "last"})
        job = b.prepare(req(m))
        self.assertGreater(job.dropped, 0)
        self.assertLessEqual(len(job.ids), 160 - 64)
        pieces, fin = run(b, req(m))
        self.assertEqual(fin.info["trimmed_messages"], job.dropped)
        self.assertEqual("".join(pieces), "ok")
        # max_tokens smaller than the reserve leaves more history
        self.assertLess(b.prepare(req(m, max_tokens=4)).dropped, job.dropped)

    def test_utf8_across_tokens(self):
        t = tok()
        reply = "Emoji 😀👍🏽 and 中文 — naïve"
        eng = ScriptedEngine(t.encode(reply))
        b = backend(eng)
        pieces, fin = run(b, req([("user", "x")]))
        self.assertEqual("".join(pieces), reply)
        self.assertGreater(len(t.encode(reply)), len(pieces))              # some tokens held back
        for p in pieces:
            self.assertNotIn("�", p)

    def test_cancel_mid_generation(self):
        t = tok()
        eng = ScriptedEngine(t.encode("word " * 100), delay=0.002)
        b = backend(eng)
        cancel = CancelToken()
        job = b.prepare(req([("user", "go")]))
        got = []
        with self.assertRaises(Cancelled):
            for ev in b.generate(job, cancel):
                got.append(ev)
                if len(got) == 5:
                    cancel.cancel()
        self.assertEqual(len(got), 5)
        self.assertEqual(len(eng.decodes), 4)                              # stopped before the 5th decode
        self.assertEqual(eng.position(), 1 + len(job.ids) - 1 + 4)
        # the cache stays consistent: the next request reuses it
        eng.reply = t.encode("fine")
        pieces, fin = run(b, req([("user", "go")]))
        self.assertEqual("".join(pieces), "fine")
        self.assertEqual(fin.info["cached_tokens"], len(job.ids) - 1)

    def test_library_error_invalidates_cache(self):
        t = tok()
        fail = {"on": True}
        eng = ScriptedEngine(t.encode("a b c d e"),
                             fail_on=lambda seq, toks: fail["on"] and len(toks) == 1 and len(seq) > 30)
        b = backend(eng)
        job = b.prepare(req([("user", "q")]))
        with self.assertRaises(FakeLibraryError):
            list(b.generate(job, CancelToken()))
        self.assertIsNone(b._cached)
        fail["on"] = False
        pieces, fin = run(b, req([("user", "q")]))
        self.assertEqual("".join(pieces), "a b c d e")
        self.assertEqual((eng.truncates[-1], fin.info["cached_tokens"]), (1, 1))   # a full prefill

    def test_sampling_parameters_and_seed(self):
        t = tok()
        flat = [0.0] * 49152
        for i in range(1000, 1400):
            flat[i] = 1.0                                                 # 400 equally likely tokens
        eng = ScriptedEngine(logits_fn=lambda seq: flat)
        b = backend(eng)
        base = dict(max_tokens=8, temperature=1.0, top_p=1.0, raw={"top_k": 0})

        def gen(**kw):
            a = dict(base)
            a.update(kw)
            pieces, fin = run(b, req([("user", "x")], **a))
            return "".join(pieces), fin
        a, fa = gen(seed=7)
        b_, _ = gen(seed=7)
        c, _ = gen(seed=8)
        self.assertEqual(a, b_)
        self.assertNotEqual(a, c)
        self.assertEqual(fa.info["seed"], 7)
        txt, fr = gen()                                                  # a random seed, reported
        self.assertEqual(gen(seed=fr.info["seed"])[0], txt)
        # greedy: the first of the tied maxima every time
        g, _ = gen(temperature=0.0)
        self.assertEqual(g, t.decode([1000] * 8))
        # top_k = 1 is greedy as well; the request's extras reach the sampler
        _, fk = gen(raw={"top_k": 1, "repetition_penalty": 1.5, "repeat_last_n": 16})
        self.assertEqual((fk.info["sampler"]["top_k"], fk.info["sampler"]["repetition_penalty"],
                          fk.info["sampler"]["repeat_last_n"]), (1, 1.5, 16))
        # a repetition penalty spreads the greedy choice over the tied tokens
        gen(temperature=0.0, raw={"repetition_penalty": 2.0})
        self.assertEqual(len(set(eng.decodes[-7:])), 7)
        for bad in ({"top_k": -1}, {"top_k": 1.5}, {"repetition_penalty": "x"},
                    {"repetition_penalty": 0}, {"presence_penalty": 3}, {"repeat_last_n": -2}):
            with self.assertRaises(BackendError, msg=bad):
                b.prepare(req([("user", "x")], raw=bad))

    def test_min_tokens(self):
        """min_tokens (vLLM's extra field): no end-of-generation token before
        that many answer tokens — the scripted reply ends at once."""
        hi = tok().encode("Hi")[0]

        def logits(seq):
            v = [0.0] * 49152
            v[IM_END], v[hi] = 30.0, 20.0
            return v
        b = backend(ScriptedEngine(logits_fn=logits))
        for n in (0, 4):
            pieces, fin = run(b, req([("user", "Say nothing.")], raw={"min_tokens": n} if n else {}))
            self.assertEqual((fin.completion_tokens, fin.info["finish"]), (n, "eos"))
        with self.assertRaises(BackendError):
            b.prepare(req([("user", "x")], raw={"min_tokens": -1}))

    def test_defaults_apply(self):
        eng = ScriptedEngine(tok().encode("x"))
        b = backend(eng, defaults=SamplerParams(temperature=0.2, top_p=0.9, top_k=50))
        p = b.sampler_params(req([("user", "x")]))
        self.assertEqual((p.temperature, p.top_p, p.top_k, p.repetition_penalty), (0.2, 0.9, 50, 1.0))
        p = b.sampler_params(req([("user", "x")], temperature=0.0, top_p=0.5))
        self.assertEqual((p.temperature, p.top_p), (0.0, 0.5))

    def test_developer_role_is_system(self):
        eng = ScriptedEngine(tok().encode("x"))
        b = backend(eng)
        job = b.prepare(req([("developer", "Be terse."), ("user", "hi")]))
        self.assertEqual(job.ids, tok().encode(chatml.render([{"role": "system", "content": "Be terse."},
                                                              {"role": "user", "content": "hi"}])))


    def test_template_kwargs(self):
        """The model's template variables by default (the descriptor's template_kwargs),
        a request's chat_template_kwargs over them; invalid ones are a 400."""
        eng = ScriptedEngine(tok().encode("x"))
        b = backend(eng, template_kwargs={"enable_thinking": False})
        seen, fit = [], b.builder.fit
        b.builder.fit = lambda msgs, budget, **kw: seen.append(kw) or fit(msgs, budget, **kw)
        b.prepare(req([("user", "x")]))
        b.prepare(req([("user", "x")], raw={"chat_template_kwargs": {"enable_thinking": True, "x": 1}}))
        self.assertEqual(seen, [{"enable_thinking": False}, {"enable_thinking": True, "x": 1}])
        for bad in ([1], {"messages": []}, {"bos_token": "x"}, {"a": [1]}, {"a": "x" * 257}, {"1a": 1},
                    {f"k{i}": 1 for i in range(17)}):
            with self.subTest(bad=bad), self.assertRaises(BackendError) as cm:
                b.prepare(req([("user", "x")], raw={"chat_template_kwargs": bad}))
            self.assertEqual(cm.exception.param, "chat_template_kwargs")
        with self.assertRaises(BackendError):
            backend(eng, template_kwargs={"add_generation_prompt": False})


class Unsized(ScriptedEngine):
    """An engine that reports its sizes only once open."""

    def sizes(self):
        return 0, 0


@unittest.skipUnless(HAVE, "demo/chat/assets/smollm2-135m-instruct/tokenizer.json not present")
class TestLibraryChecks(unittest.TestCase):
    """What the backend takes from the library and the tokenizer: a padded
    vocabulary (more rows than tokens) never sampled or reported, a smaller
    one refused, the context known before the model is opened, the
    end-of-generation ids."""

    def padded(self, reply, pad=64):
        V = tok().vocab_size
        eng = ScriptedEngine(reply, vocab_size=V + pad)

        def logits(seq):                                # a padded row above every real one
            v = [0.0] * (V + pad)
            v[eng._script(seq)], v[V + 10] = 30.0, 50.0
            return v
        eng.logits_fn = logits
        return eng

    def test_padded_vocabulary(self):
        t = tok()
        reply = "Padded rows are never sampled."
        for lib in (sampler_lib(), "/nonexistent"):    # libsampler.so (when cc builds it) and Python
            if lib is None:
                continue
            eng = self.padded(t.encode(reply))
            b = Smollm2Backend(eng, TOKENIZER, sampler_lib=lib, loop_guard=False,
                               defaults=SamplerParams(temperature=0.0))
            b.load_host()
            b.load()
            self.assertEqual((b.sampler.n, b.health()["vocab_size"]), (t.vocab_size, t.vocab_size + 64))
            for kw in ({}, {"temperature": 1.0, "seed": 3, "raw": {"top_k": 0, "min_tokens": 2}}):
                pieces, fin = run(b, req([("user", "hi")], **kw))
                self.assertEqual(("".join(pieces), fin.info["finish"]), (reply, "eos"), (lib, kw))
            _, fin = run(b, req([("user", "hi")], raw={"logprobs": True, "top_logprobs": 3}))
            ents = fin.info["logprobs"]["content"]
            self.assertEqual(b"".join(bytes(e["bytes"]) for e in ents).decode(), reply)
            for e in ents:                              # the distribution over the tokenizer's rows
                self.assertAlmostEqual(e["logprob"], 0.0, places=3)
                self.assertEqual(e["top_logprobs"][0]["token"], e["token"])

    def test_smaller_vocabulary_is_an_error(self):
        V = tok().vocab_size
        b = Smollm2Backend(ScriptedEngine(vocab_size=V - 1), TOKENIZER, sampler_lib="/nonexistent")
        with self.assertRaises(RuntimeError) as cm:     # known before open: at startup
            b.load_host()
        self.assertIn(f"vocabulary ({V - 1}) is smaller than the tokenizer's ({V})", str(cm.exception))
        self.assertIsNone(b.tok)
        eng = Unsized(vocab_size=V - 1)
        b = Smollm2Backend(eng, TOKENIZER, sampler_lib="/nonexistent")
        b.load_host()
        with self.assertRaises(RuntimeError):           # known once open: the library is closed again
            b.load()
        self.assertEqual((eng.is_open, eng.close_count), (False, 1))

    @unittest.skipUnless(os.path.exists(GEMMA_TOKENIZER), "demo/chat/assets/gemma-3-270m-it not fetched")
    def test_fewer_rows_by_special_tokens(self):
        """Gemma 3's tokenizer has one added token past the model's 262 144 rows
        (<image_soft_token>): served — the sampler over the library's rows — and a
        prompt that holds the token refused."""
        import hf_tokenizer
        t = hf_tokenizer.Tokenizer(GEMMA_TOKENIZER)
        V = 262144
        self.assertEqual(t.vocab_size, V + 1)
        eng = ScriptedEngine(t.encode("Hi"), vocab_size=V)
        b = Smollm2Backend(eng, GEMMA_TOKENIZER, sampler_lib="/nonexistent")
        b.load_host()
        b.load()
        self.assertEqual((b.n_vocab, b.sampler.n), (V, V))
        with self.assertRaises(BackendError) as cm:
            b.prepare(req([("user", "look: <image_soft_token>")]))
        self.assertIn("262144", str(cm.exception))
        b.prepare(req([("user", "hi")]))

    def test_context_before_open(self):
        t = tok()
        eng = ScriptedEngine(t.encode("ok"), context_size=96)
        b = Smollm2Backend(eng, TOKENIZER, sampler_lib="/nonexistent", context_size=1024, reserve=32)
        self.assertEqual((b.ctx, eng.is_open), (96, False))
        m = [{"role": "user", "content": f"question {i} " + "blah " * 8} for i in range(8)]
        job = b.prepare(req(m))                         # trimmed for 96 before any load
        self.assertGreater(job.dropped, 0)
        self.assertLessEqual(len(job.ids), 96 - 32)
        self.assertEqual(b.health()["context_size"], 96)
        # an engine that cannot tell before it opens: context_size until load()
        b = Smollm2Backend(Unsized(context_size=96), TOKENIZER, sampler_lib="/nonexistent", context_size=1024)
        self.assertEqual(b.ctx, 1024)
        b.load()
        self.assertEqual(b.ctx, 96)

    def test_end_of_generation_ids(self):
        """The stop ids are the tokenizer directory's (llm_profile.Profile.stop_ids):
        SmolLM2's <|im_end|> and every special token its tokenizer_config.json
        names; a directory that names no end token is refused, not served with
        answers that end only at max_tokens."""
        t = tok()
        b = backend(ScriptedEngine(t.encode("x")))
        self.assertEqual(b.eog, {t.special[n] for n in ("<|im_end|>", "<|endoftext|>", "<|im_start|>")})
        self.assertEqual(b.bos, t.special["<|im_start|>"])
        import shutil
        import llm_profile
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(TOKENIZER, d)
            tcfg = json.load(open(os.path.join(os.path.dirname(TOKENIZER), "tokenizer_config.json")))
            with open(os.path.join(d, "tokenizer_config.json"), "w") as f:
                json.dump({"chat_template": tcfg["chat_template"]}, f)
            b = Smollm2Backend(ScriptedEngine(), os.path.join(d, "tokenizer.json"), sampler_lib="/nonexistent")
            with self.assertRaises(llm_profile.ProfileError) as cm:
                b.load_host()
            self.assertIn("no end-of-generation token", str(cm.exception))
            self.assertIsNone(b.tok)


@unittest.skipUnless(HAVE, "demo/chat/assets/smollm2-135m-instruct/tokenizer.json not present")
class TestDry(unittest.TestCase):
    """DRY in the backend: request fields, breaker tokens from the tokenizer,
    the default, per-request breakers, and a scripted repetition loop."""

    CYCLE_TEXT = " the old man lives in a big house"

    def cycle_engine(self, margin=4.0):
        cyc = tok().encode(self.CYCLE_TEXT)
        V = tok().vocab_size

        def logits(seq):
            vals = [0.0] * V
            last = seq[-1]
            nxt = cyc[(cyc.index(last) + 1) % len(cyc)] if last in cyc else cyc[0]
            vals[nxt] = margin                               # never <|im_end|>: loops until max_tokens
            return vals
        return ScriptedEngine(logits_fn=logits), cyc

    def test_request_fields(self):
        b = backend(ScriptedEngine(tok().encode("ok")))
        good = b.prepare(req([("user", "hi")], raw={"dry_multiplier": 1.5, "dry_base": 2.0,
                                                    "dry_allowed_length": 3, "dry_penalty_last_n": 128,
                                                    "dry_sequence_breakers": ["\n", "."]}))
        self.assertEqual((good.params.dry_multiplier, good.params.dry_base, good.params.dry_allowed_length),
                         (1.5, 2.0, 3))
        self.assertEqual((good.dry_last_n, good.breakers), (128, ("\n", ".")))
        for bad in ({"dry_multiplier": -1}, {"dry_multiplier": "a"}, {"dry_base": 0.5},
                    {"dry_allowed_length": 0}, {"dry_allowed_length": 1.5}, {"dry_penalty_last_n": -2},
                    {"dry_sequence_breakers": "x"}, {"dry_sequence_breakers": [""]},
                    {"dry_sequence_breakers": ["a"] * 33}, {"dry_sequence_breakers": [1]}):
            with self.assertRaises(BackendError, msg=bad):
                b.prepare(req([("user", "hi")], raw=bad))

    def test_breaker_ids(self):
        b = backend(ScriptedEngine(tok().encode("ok")))
        t = tok()
        ids = set(b.breaker_ids(DRY_BREAKERS))
        for text in ("\n", "\n\n", ":", "*", "**", '"', ".\n", "):"):
            for i in t.encode(text, special=False):
                if any(x.encode() in t.token_bytes(i) for x in DRY_BREAKERS):
                    self.assertIn(i, ids, (text, i, t.token_bytes(i)))
        self.assertTrue(t.special_ids <= ids)
        for text in (" cat", " the", "Paris", ".", "\n", "\n\n"):
            for i in t.encode(text, special=False):
                self.assertNotIn(i, ids, (text, i))
        self.assertEqual(ids, set(i for i in range(t.vocab_size)
                                  if t.is_special(i) or any(x.encode() in t.token_bytes(i)
                                                            for x in DRY_BREAKERS)))
        self.assertIn(t.encode(":", special=False)[0], ids)

    def test_dry_breaks_the_loop(self):
        eng, cyc = self.cycle_engine()
        off = backend(eng, defaults=SamplerParams(temperature=0.0))
        text_off, fin_off = run(off, req([("user", "tell me")], max_tokens=60))
        self.assertEqual(fin_off.reason, "length")
        self.assertGreaterEqual("".join(text_off).count(self.CYCLE_TEXT.strip()), 4)     # a loop

        eng2, _ = self.cycle_engine()
        on = backend(eng2, defaults=SamplerParams(temperature=0.0, dry_multiplier=0.8))
        text_on, fin_on = run(on, req([("user", "tell me")], max_tokens=60))
        joined = "".join(text_on)
        self.assertLess(joined.count(self.CYCLE_TEXT.strip()), 2, joined)
        smp = fin_on.info["sampler"]
        self.assertEqual((smp["dry_multiplier"], smp["dry_penalty_last_n"]), (0.8, -1))
        self.assertEqual(smp["dry_sequence_breakers"], list(DRY_BREAKERS))
        # per request: DRY off again -> the loop
        eng3, _ = self.cycle_engine()
        on3 = backend(eng3, defaults=SamplerParams(temperature=0.0, dry_multiplier=0.8))
        text_req, _ = run(on3, req([("user", "tell me")], max_tokens=60,
                                   raw={"dry_multiplier": 0, "loop_guard": False}))
        self.assertEqual(text_req, text_off)

    def test_per_request_breakers_and_restore(self):
        b = backend(ScriptedEngine(tok().encode("ok")), defaults=SamplerParams(temperature=0.0,
                                                                                dry_multiplier=0.8))
        run(b, req([("user", "hi")], raw={"dry_sequence_breakers": [" cat"]}))
        self.assertEqual(b._breakers_set, (" cat",))
        run(b, req([("user", "hi")]))
        self.assertEqual(b._breakers_set, DRY_BREAKERS)

    def test_server_default_is_on(self):
        b = Smollm2Backend(ScriptedEngine(tok().encode("ok")), TOKENIZER,
                           sampler_lib=sampler_lib() or "/nonexistent")
        self.assertEqual((b.defaults.dry_multiplier, b.defaults.dry_base, b.defaults.dry_allowed_length,
                          b.defaults.repetition_penalty), (0.8, 1.75, 2, 1.1))
        self.assertEqual((b.dry_last_n, b.dry_breakers, b.loop_guard), (-1, (":", "\"", "*"), True))


@unittest.skipUnless(HAVE, "demo/chat/assets/smollm2-135m-instruct/tokenizer.json not present")
class TestLoopGuard(unittest.TestCase):

    def test_loop_period(self):
        self.assertEqual(loop_period([1, 2, 3] * 8), 3)                 # 24 tokens, period 3
        self.assertEqual(loop_period([7] * 24), 1)
        self.assertEqual(loop_period([7] * 23), 0)                      # shorter than 24
        self.assertEqual(loop_period(list(range(40)) + list(range(10, 30)) * 2), 0)   # 2 repeats of 20: no
        blk = list(range(100, 116))                                     # 16 tokens x 3 = 48
        self.assertEqual(loop_period([5, 6] + blk * 3), 16)
        self.assertEqual(loop_period([5, 6] + blk * 2 + blk[:-1]), 0)   # not complete yet
        self.assertEqual(loop_period(list(range(200))), 0)
        self.assertEqual(loop_period(list(range(500, 700)) * 3), 0)     # period 200 > 128: not checked

    def test_backend_stops_a_loop(self):
        cyc = tok().encode(" the old man lives in a big house")
        V = tok().vocab_size

        def logits(seq):
            vals = [0.0] * V
            vals[cyc[(cyc.index(seq[-1]) + 1) % len(cyc)] if seq[-1] in cyc else cyc[0]] = 30.0
            return vals
        # sampling cannot break it (margin 30), the guard must
        b = backend(ScriptedEngine(logits_fn=logits), loop_guard=True,
                    defaults=SamplerParams(temperature=0.0))
        text, fin = run(b, req([("user", "go")], max_tokens=200))
        self.assertEqual((fin.reason, fin.info["finish"], fin.info["loop_period"]), ("stop", "loop", len(cyc)))
        self.assertLess(fin.completion_tokens, 60)
        self.assertEqual("".join(text).count("old man"), 3)
        # per request off -> runs to max_tokens
        text, fin = run(b, req([("user", "go")], max_tokens=80, raw={"loop_guard": False}))
        self.assertEqual((fin.reason, fin.info["finish"]), ("length", "max_tokens"))
        with self.assertRaises(BackendError):
            b.prepare(req([("user", "go")], raw={"loop_guard": "yes"}))

    def test_normal_text_is_not_a_loop(self):
        t = tok()
        for text in ("1. **Read**: read a lot.\n2. **Write**: write a lot.\n3. **Talk**: talk a lot.\n",
                     "def f(x):\n    return x\n\ndef g(x):\n    return x\n\ndef h(x):\n    return x\n",
                     "Paris is the capital of France. " * 2):
            self.assertEqual(loop_period(t.encode(text, special=False)), 0, text)


@unittest.skipUnless(HAVE, "demo/chat/assets/smollm2-135m-instruct/tokenizer.json not present")
class TestHTTP(SchemaMixin, unittest.TestCase):

    def setUp(self):
        LOG.clear()
        self.reply = "Paris is the capital of France. 😀"
        self.eng = ScriptedEngine(tok().encode(self.reply))
        self.b = backend(self.eng)
        self.s = RunningServer({MID: self.b})

    def tearDown(self):
        self.s.close()

    def body(self, **kw):
        b = {"model": MID, "messages": [{"role": "user", "content": "What is the capital of France?"}]}
        b.update(kw)
        return b

    def test_non_stream(self):
        st, _, out = self.s.post(self.body())
        self.assertEqual(st, 200, out)
        obj = json.loads(out)
        self.assert_completion(obj, model=MID)
        self.assertEqual(obj["choices"][0]["message"]["content"], self.reply)
        self.assertEqual(obj["choices"][0]["finish_reason"], "stop")
        self.assertEqual(obj["usage"]["completion_tokens"], len(tok().encode(self.reply)))
        self.assertEqual(obj["kv260"]["finish"], "eos")
        self.assertNotIn("log", obj["kv260"])
        self.assertTrue(wait_until(lambda: any("reuse=" in x and "prefill=" in x for x in LOG)))   # the log line follows the response

    def test_stream(self):
        st, h, out = self.s.post(self.body(stream=True, stream_options={"include_usage": True}))
        self.assertEqual(st, 200)
        ev = sse_events(out)
        content, finish, usage, extra = self.assert_stream(ev, model=MID, include_usage=True)
        self.assertEqual((content, finish), (self.reply, "stop"))
        self.assertEqual(usage["prompt_tokens"], len(tok().encode(chatml.render(self.body()["messages"]))))
        self.assertGreater(len(ev), len(tok().encode(self.reply)) // 2)      # streamed token by token
        self.assertEqual(extra["finish"], "eos")

    def test_logprobs(self):
        """OpenAI's logprobs / top_logprobs (non-streaming): one entry per generated
        token, the model's distribution — the scripted engine puts each token 30
        above the rest."""
        st, _, out = self.s.post(self.body(logprobs=True, top_logprobs=3, temperature=0))
        self.assertEqual(st, 200, out)
        obj = json.loads(out)
        ch = obj["choices"][0]
        ents = ch["logprobs"]["content"]
        self.assertEqual(len(ents), obj["usage"]["completion_tokens"])
        self.assertEqual(b"".join(bytes(e["bytes"]) for e in ents).decode(), ch["message"]["content"])
        for e in ents:
            self.assertAlmostEqual(e["logprob"], 0.0, places=3)
            self.assertEqual(len(e["top_logprobs"]), 3)
            self.assertEqual(e["top_logprobs"][0]["token"], e["token"])
            self.assertLess(e["top_logprobs"][1]["logprob"], -25.0)
        self.assertNotIn("logprobs", obj["kv260"])
        st, _, out = self.s.post(self.body(logprobs=True))
        self.assertEqual(json.loads(out)["choices"][0]["logprobs"]["content"][0]["top_logprobs"], [])
        self.assertIsNone(json.loads(self.s.post(self.body())[2])["choices"][0]["logprobs"])
        for kw, param in (({"logprobs": "yes"}, "logprobs"), ({"logprobs": True, "top_logprobs": 21}, "top_logprobs"),
                          ({"top_logprobs": 2}, "top_logprobs"), ({"logprobs": True, "stream": True}, "logprobs")):
            st, _, out = self.s.post(self.body(**kw))
            self.assertEqual((st, json.loads(out)["error"]["param"]), (400, param), kw)

    def test_stream_equals_non_stream_and_length(self):
        for kw in ({}, {"max_tokens": 4}, {"stop": ["capital"]}, {"stop": "😀"}):
            _, _, a = self.s.post(self.body(**kw))
            _, _, b = self.s.post(self.body(stream=True, **kw))
            a = json.loads(a)
            content, finish, _, _ = self.assert_stream(sse_events(b), model=MID)
            self.assertEqual((content, finish), (a["choices"][0]["message"]["content"],
                                                 a["choices"][0]["finish_reason"]), kw)
        _, _, a = self.s.post(self.body(max_tokens=4))
        self.assertEqual(json.loads(a)["choices"][0]["finish_reason"], "length")

    def test_context_errors(self):
        st, _, out = self.s.post(self.body(messages=[{"role": "user", "content": "word " * 3000}]))
        self.assertEqual(st, 400)
        e = json.loads(out)["error"]
        self.assertEqual((e["code"], e["param"]), ("context_length_exceeded", "messages"))
        st, _, out = self.s.post(self.body(top_k="many"))
        self.assertEqual((st, json.loads(out)["error"]["param"]), (400, "top_k"))

    def test_library_error_mid_stream(self):
        self.eng.fail_on = lambda seq, toks: len(toks) == 1 and seq[-1] == self.eng.reply[2]
        st, _, out = self.s.post(self.body(stream=True))
        ev = sse_events(out)
        self.assertEqual(st, 200)
        self.assertEqual(ev[-1], "[DONE]")
        self.assertIn("error", ev[-2])
        st, _, out = self.s.post(self.body())
        self.assertEqual(st, 500)
        self.eng.fail_on = None
        st, _, out = self.s.post(self.body())
        self.assertEqual((st, json.loads(out)["choices"][0]["message"]["content"]), (200, self.reply))

    def test_disconnect_cancels(self):
        self.eng.reply = tok().encode("word " * 300)
        self.eng.delay = 0.01
        sock = self.s.raw_socket()
        sock.sendall(http_request_bytes(self.s.port, self.body(stream=True)))
        got = b""
        while got.count(b"word") < 3:
            got += sock.recv(4096)
        sock.close()
        self.assertTrue(wait_until(lambda: not self.s.srv.fpga.busy, 5.0))
        self.assertLess(len(self.eng.decodes), 100)
        self.assertTrue(wait_until(lambda: any("cancelled" in x for x in LOG)))
        self.eng.delay = 0.0
        self.eng.reply = tok().encode("again")
        st, _, out = self.s.post(self.body())
        self.assertEqual(json.loads(out)["choices"][0]["message"]["content"], "again")


@unittest.skipUnless(HAVE and fake_llm_lib(), "tokenizer or C compiler missing")
class TestCtypesEngine(unittest.TestCase):
    """LibLlmEngine (the real ctypes binding) over tests/fake_libsmollm2.c."""

    def test_sink_and_policy_exports(self):
        """llm_sink_token() must be the tokenizer's first prompt token (a library
        of another checkpoint is refused); llm_policy() names the fingerprint."""
        b = Smollm2Backend(LibLlmEngine(fake_llm_lib(sink=1), self.dir), TOKENIZER,
                           sampler_lib="/nonexistent")
        b.load_host()
        self.assertEqual((b.lib_sink, b.bos, b.fingerprint), (1, 1, "kv260-smollm2-135m-fake"))
        b = Smollm2Backend(LibLlmEngine(fake_llm_lib(sink=7), self.dir), TOKENIZER,
                           sampler_lib="/nonexistent")
        with self.assertRaises(RuntimeError) as cm:
            b.load_host()
        self.assertIn("sink token is 7", str(cm.exception))
        b = Smollm2Backend(LibLlmEngine(fake_llm_lib(), self.dir), TOKENIZER,   # a library from before
                           sampler_lib="/nonexistent")                          # the export
        self.assertEqual((b.lib_sink, b.fingerprint), (None, "kv260-smollm2-135m-pow2+sink+p12"))

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="fakellm_")
        self.reply = "Hi from the C fake."

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, True)

    def write(self, reply_ids):
        with open(os.path.join(self.dir, "script.txt"), "w") as f:
            f.write(" ".join(map(str, GEN_PROMPT)) + "\n" + " ".join(map(str, reply_ids)) + "\n")

    def test_generate_and_reuse(self):
        import ctypes
        t = tok()
        self.write(t.encode(self.reply))
        eng = LibLlmEngine(fake_llm_lib(), self.dir)
        b = backend(eng)
        try:
            eng.lib.fake_llm_counters.restype = ctypes.POINTER(ctypes.c_long)
            counters = eng.lib.fake_llm_counters()
            before = counters[1]
            m1 = [{"role": "user", "content": "hello"}]
            pieces, fin = run(b, req(m1))
            self.assertEqual("".join(pieces), self.reply)
            p1 = t.encode(chatml.render(m1))
            self.assertEqual(counters[1] - before, len(p1) - 1)
            m2 = m1 + [{"role": "assistant", "content": self.reply}, {"role": "user", "content": "more"}]
            before = counters[1]
            pieces, fin = run(b, req(m2))
            p2 = t.encode(chatml.render(m2))
            self.assertEqual(counters[1] - before, len(p2) - len(p1) - len(t.encode(self.reply)))
            self.assertEqual(eng.position(), len(p2) + len(t.encode(self.reply)))
            with self.assertRaises(LlmLibraryError) as cm:
                eng.truncate(0)
            self.assertIn("llm_truncate(0)", str(cm.exception))
        finally:
            b.close()

    def test_open_errors_and_context(self):
        eng = LibLlmEngine(fake_llm_lib(), os.path.join(self.dir, "missing"))
        with self.assertRaises(LlmLibraryError) as cm:
            eng.open()
        self.assertIn("cannot open", str(cm.exception))
        self.assertFalse(eng.is_open)
        self.write(tok().encode("x " * 200))
        eng = LibLlmEngine(fake_llm_lib(context=48), self.dir)
        b = backend(eng, reserve=8)
        try:
            self.assertEqual((eng.context_size, b.ctx), (48, 48))
            pieces, fin = run(b, req([("user", "go")]))
            self.assertEqual(fin.info["finish"], "context_full")
            self.assertEqual(eng.position(), 48)
        finally:
            b.close()

    def test_sizes_before_open(self):
        """llm_vocab_size() / llm_context_size() before llm_open(): the backend's
        context is the library's from the start (the server's --llm-context
        1024 stands in only when it cannot tell)."""
        from _util import server_mod
        self.write(tok().encode(self.reply))
        lib = fake_llm_lib(context=48)
        eng = LibLlmEngine(lib, self.dir)
        self.assertEqual((eng.sizes(), eng.is_open), ((49152, 48), False))
        args = server_mod.parse_args(["--backend", "smollm2", "--llm-lib", lib, "--llm-weights", self.dir,
                                      "--llm-tokenizer", TOKENIZER, "--llm-sampler-lib", "/nonexistent",
                                      "--llm-reserve", "16"])
        b = server_mod.build_backends(args)[MID]
        self.assertEqual((args.llm_context, b.ctx, b.engine.is_open), (1024, 48, False))
        self.assertEqual(b.health()["context_size"], 48)
        self.assertLessEqual(len(b.prepare(req([("user", "hi")])).ids), 48 - 16)
        with self.assertRaises(BackendError) as cm:     # 48 - 16 before the model is loaded, not 1024 - 16
            b.prepare(req([("user", "word " * 60)]))
        self.assertIn("context is 48 tokens", cm.exception.message)
        missing = Smollm2Backend(LibLlmEngine(os.path.join(self.dir, "none.so")), TOKENIZER, context_size=512)
        self.assertEqual(missing.ctx, 512)              # no library to ask: load() will say why

    def test_padded_library(self):
        """A library with 64 more vocabulary rows than the tokenizer (ctypes
        logits of 49216 floats, the sampler over the first 49152)."""
        t = tok()
        self.write(t.encode(self.reply))
        eng = LibLlmEngine(fake_llm_lib(vocab=t.vocab_size + 64), self.dir)
        b = backend(eng)
        try:
            self.assertEqual((eng.vocab_size, len(eng.logits)), (t.vocab_size + 64,) * 2)
            pieces, fin = run(b, req([("user", "hello")]))
            self.assertEqual(("".join(pieces), fin.info["finish"]), (self.reply, "eos"))
            pieces, _ = run(b, req([("user", "hello")], temperature=0.8, seed=1, raw={"top_k": 0}))
            self.assertEqual("".join(pieces), self.reply)
        finally:
            b.close()


# ── smollm2 + smollm2-360m: two libraries with the same C API ───────────────

@unittest.skipUnless(HAVE, "demo/chat/assets/smollm2-135m-instruct/tokenizer.json not present")
class TestTwoSizes(unittest.TestCase):
    """The smollm2 (libsmollm2.so) and smollm2-360m (libsmollm2_360m.so)
    backends side by side in one server process: both libraries export the
    same llm_* symbols (ctypes loads each RTLD_LOCAL), each keeps its own
    state and serves the model id it reports."""

    A, B = "smollm2-135m-instruct", "smollm2-360m-instruct"

    def setUp(self):
        import shutil
        self.libs = fake_llm_lib(self.A), fake_llm_lib(self.B)
        if self.libs[0] is None:
            self.skipTest("no C compiler")
        self.dirs = [tempfile.mkdtemp(prefix="fakellm_") for _ in range(2)]
        self.addCleanup(lambda: [shutil.rmtree(d, True) for d in self.dirs])
        self.replies = ("Small model here.", "The larger model answers.")
        for d, reply in zip(self.dirs, self.replies):
            with open(os.path.join(d, "script.txt"), "w") as f:
                f.write(" ".join(map(str, GEN_PROMPT)) + "\n"
                        + " ".join(map(str, tok().encode(reply))) + "\n")

    def args(self, *argv, fake=True):
        from _util import server_mod
        return server_mod.parse_args(
            ["--llm-tokenizer", TOKENIZER, "--llm-360m-tokenizer", TOKENIZER,
             "--llm-sampler-lib", sampler_lib() or "/nonexistent", "--llm-temperature", "0",
             "--llm-no-loop-guard", *(["--llm-fake", "scripted"] if fake else []), *argv])

    def test_libraries_side_by_side(self):
        import ctypes
        engines = [LibLlmEngine(lib, d) for lib, d in zip(self.libs, self.dirs)]
        small, large = (backend(e) for e in engines)
        try:
            self.assertEqual((small.model_id, large.model_id), (self.A, self.B))
            counters = []
            for e in engines:
                e.lib.fake_llm_counters.restype = ctypes.POINTER(ctypes.c_long)
                counters.append(e.lib.fake_llm_counters())
            m = [{"role": "user", "content": "hello"}]
            for _ in range(2):                              # interleaved turns
                self.assertEqual("".join(run(small, req(m))[0]), self.replies[0])
                self.assertEqual("".join(run(large, req(m))[0]), self.replies[1])
            p = len(tok().encode(chatml.render(m)))
            self.assertEqual([e.position() for e in engines],
                             [p + len(tok().encode(r)) for r in self.replies])
            self.assertEqual([c[0] for c in counters], [1, 1])      # one llm_open each
            small.unload()
            self.assertEqual("".join(run(large, req(m))[0]), self.replies[1])
        finally:
            small.close()
            large.close()

    def test_server_builds_both(self):
        from _util import server_mod
        bs = server_mod.build_backends(self.args("--backend", "smollm2-360m", "--backend", "smollm2",
                                                 "--llm-lib", self.libs[0],
                                                 "--llm-360m-lib", self.libs[1],
                                                 "--llm-weights", self.dirs[0],
                                                 "--llm-360m-weights", self.dirs[1], fake=False))
        self.assertEqual(list(bs), [self.B, self.A])          # the first is the default model
        self.assertEqual([b.engine.lib_path for b in bs.values()], [self.libs[1], self.libs[0]])
        self.assertEqual([b.cma_mb for b in bs.values()], [775.0, 330.0])
        self.assertEqual(bs[self.B].fingerprint, "kv260-smollm2-360m-pow2+sink+p12")

    def test_default_ids_and_overrides(self):
        from _util import server_mod
        bs = server_mod.build_backends(self.args("--backend", "smollm2", "--backend", "smollm2-360m"))
        self.assertEqual(list(bs), [self.A, self.B])       # fakes report no name: the defaults
        bs = server_mod.build_backends(self.args("--backend", "smollm2-360m-instruct",
                                                 "--llm-360m-model-id", "big", "--llm-360m-cma-mb", "700"))
        self.assertEqual(list(bs), ["big"])
        self.assertEqual(bs["big"].cma_mb, 700.0)

    def test_one_model_twice_is_an_error(self):
        from _util import server_mod
        with self.assertRaises(SystemExit) as cm:        # both libraries report smollm2-360m-instruct
            server_mod.build_backends(self.args("--backend", "smollm2", "--backend", "smollm2-360m",
                                                "--llm-lib", self.libs[1],
                                                "--llm-360m-lib", self.libs[1], fake=False))
        self.assertIn("smollm2-360m-instruct", str(cm.exception))
        with self.assertRaises(SystemExit):
            server_mod.build_backends(self.args("--backend", "smollm2", "--backend", "smollm2-135m"))


class TestCmaDefaults(unittest.TestCase):

    def test_fallbacks_are_the_server_defaults(self):
        """A backend's own cma_mb (when the server passes none) is the server's
        flag default for its model (deploy.py's and the example config's are
        facts.yaml's chat.cma_mb); SmolLM2-360M has no class of its own, the
        server always passes --llm-360m-cma-mb."""
        import inspect
        from _util import server_mod
        from moonshine_backend import MoonshineBackend
        from piper_backend import PiperBackend
        from smolvlm_backend import SmolvlmBackend
        from stories_backend import StoriesBackend
        a = server_mod.parse_args([])
        self.assertEqual((Smollm2Backend.cma_mb, SmolvlmBackend.cma_mb, StoriesBackend.cma_mb),
                         (a.llm_cma_mb, a.vlm_cma_mb, a.stories_cma_mb))
        for cls, flag in ((PiperBackend, a.tts_cma_mb), (MoonshineBackend, a.asr_cma_mb)):
            self.assertEqual(inspect.signature(cls.__init__).parameters["cma_mb"].default, flag, cls)


# ── residency: lazy loading and eviction between bert-squad and smollm2 ──────

class FakeBertEngine:
    seq = 256

    def __init__(self, cma):
        self.cma, self.opened, self.opens, self.closes = cma, False, 0, 0

    def open(self):
        if self.cma is not None:
            self.cma.alloc("bert", 224)
        self.opened = True
        self.opens += 1

    def close(self):
        if self.opened:
            if self.cma is not None:
                self.cma.free("bert")
            self.opened = False
            self.closes += 1

    def run(self, ids, seg, mask):
        return [-1280] * self.seq, [-1280] * self.seq


class FakeCma:
    """CmaFree bookkeeping; alloc beyond the total raises like a failed BO.
    `cache`: page cache in free CMA pages — CmaFree does not count it, an
    allocation moves it, reclaim() drops it."""

    def __init__(self, total, report=True):
        self.total, self.used, self.report = total, {}, report
        self.cache, self.reclaims = 0, 0

    def reclaim(self):
        self.cache, self.reclaims = 0, self.reclaims + 1
        return True

    def alloc(self, who, mb):
        if sum(self.used.values()) + mb > self.total:
            raise MemoryError(f"{who}: CMA exhausted")
        self.used[who] = mb

    def free(self, who):
        self.used.pop(who, None)

    def free_mb(self):
        return (self.total - sum(self.used.values()) - self.cache) if self.report else None


class CmaScripted(ScriptedEngine):
    def __init__(self, cma, *a, **kw):
        super().__init__(*a, **kw)
        self.cma = cma

    def open(self):
        if not self.opened and self.cma is not None:
            self.cma.alloc("llm", 360)
        super().open()

    def close(self):
        if self.opened and self.cma is not None:
            self.cma.free("llm")
        super().close()


VOCAB_TXT = os.path.join(CHAT, "..", "bert_squad", "assets", "vocab.txt")


@unittest.skipUnless(HAVE and os.path.exists(VOCAB_TXT), "tokenizer or BERT vocab.txt missing")
class TestResidency(unittest.TestCase):

    def make(self, resident, cma):
        from bert_squad_backend import BertSquadBackend
        self.bert_eng = FakeBertEngine(cma)
        bert = BertSquadBackend(self.bert_eng, VOCAB_TXT)
        self.llm_eng = CmaScripted(cma, tok().encode("Generated."))
        llm = Smollm2Backend(self.llm_eng, TOKENIZER, sampler_lib=sampler_lib() or "/nonexistent",
                             defaults=SamplerParams(temperature=0.0), cma_mb=360)   # what CmaScripted takes
        backends = {"bert-squad": bert, MID: llm}
        for b in backends.values():
            b.load_host()
        s = RunningServer(backends, resident=resident, cma_free=cma.free_mb if cma else lambda: None,
                          cma_reclaim=cma.reclaim if cma else lambda: False)
        s.srv.load_startup()
        return s

    def ask(self, s, model):
        msgs = ([{"role": "system", "content": "Denver won the game."}, {"role": "user", "content": "Who won?"}]
                if model == "bert-squad" else [{"role": "user", "content": "hi"}])
        st, _, out = s.post({"model": model, "messages": msgs})
        return st, json.loads(out)

    def health(self, s):
        return {m["id"]: m["loaded"] for m in json.loads(s.request("GET", "/health")[2])["models"]}

    def test_one(self):
        LOG.clear()
        s = self.make("one", FakeCma(1000))
        try:
            self.assertEqual(self.health(s), {"bert-squad": True, MID: False})
            st, obj = self.ask(s, MID)
            self.assertEqual((st, obj["choices"][0]["message"]["content"]), (200, "Generated."))
            self.assertEqual(self.health(s), {"bert-squad": False, MID: True})
            self.assertEqual((self.bert_eng.opens, self.bert_eng.closes), (1, 1))
            self.assertTrue(wait_until(lambda: any("load=" in x and MID in x for x in LOG)))   # the log line follows the response
            st, _ = self.ask(s, "bert-squad")
            self.assertEqual(st, 200)
            self.assertEqual(self.health(s), {"bert-squad": True, MID: False})
            self.assertEqual((self.llm_eng.open_count, self.llm_eng.close_count), (1, 1))
            # after the reload the prefix cache starts over (the library state is gone)
            st, obj = self.ask(s, MID)
            self.assertEqual(obj["kv260"]["cached_tokens"], 1)
            self.assertEqual(json.loads(s.request("GET", "/health")[2])["unloads"], 3)
        finally:
            s.close()

    def test_auto_fits_both(self):
        cma = FakeCma(1000)
        s = self.make("auto", cma)
        try:
            self.assertEqual(self.health(s), {"bert-squad": True, MID: True})   # 224 + 360 + margins fit
            self.assertEqual(self.ask(s, MID)[0], 200)
            self.assertEqual(self.ask(s, "bert-squad")[0], 200)
            self.assertEqual((self.bert_eng.closes, self.llm_eng.close_count), (0, 0))
        finally:
            s.close()

    def test_auto_reclaims_page_cache_at_startup(self):
        cma = FakeCma(1000)
        cma.cache = 500                                # page cache in the free CMA pages
        s = self.make("auto", cma)
        try:
            self.assertEqual(self.health(s), {"bert-squad": True, MID: True})    # 276 "free" < 392: reclaimed
            self.assertEqual(cma.reclaims, 1)
        finally:
            s.close()
        cma = FakeCma(500)                             # MID does not fit beside BERT even after the drop
        cma.cache = 100
        s = self.make("auto", cma)
        try:
            self.assertEqual((self.health(s), cma.reclaims), ({"bert-squad": True, MID: False}, 1))
        finally:
            s.close()

    def test_auto_reclaims_page_cache_before_evicting(self):
        cma = FakeCma(1000)
        s = self.make("auto", cma)
        try:
            s.srv.unload_model(MID)
            cma.cache = 500                            # the page cache fills the CMA again
            self.assertEqual(self.ask(s, MID)[0], 200)
            self.assertEqual(self.health(s), {"bert-squad": True, MID: True})    # reclaimed, nothing evicted
            self.assertEqual((cma.reclaims, self.bert_eng.closes), (1, 0))
        finally:
            s.close()

    def test_auto_evicts_by_cma(self):
        cma = FakeCma(600)                             # 224 + 360 = 584 fits the pool, not the margins
        s = self.make("auto", cma)
        try:
            self.assertEqual(self.health(s), {"bert-squad": True, MID: False})   # 376 free < 392
            st, obj = self.ask(s, MID)
            self.assertEqual((st, obj["choices"][0]["message"]["content"]), (200, "Generated."))
            self.assertEqual(self.health(s), {"bert-squad": False, MID: True})
            st, _ = self.ask(s, "bert-squad")                                  # 240 free < 256
            self.assertEqual(st, 200)
            self.assertEqual(self.health(s), {"bert-squad": True, MID: False})
        finally:
            s.close()

    def test_auto_retries_after_failed_load(self):
        cma = FakeCma(500, report=False)               # no CmaFree: find out by failing
        s = self.make("auto", cma)
        try:
            self.assertEqual(self.health(s), {"bert-squad": True, MID: False})
            st, obj = self.ask(s, MID)                 # 224 + 360 > 500: fails, evicts, retries
            self.assertEqual(st, 200)
            self.assertEqual(self.health(s), {"bert-squad": False, MID: True})
        finally:
            s.close()

    def test_load_failure_is_503_then_recovers(self):
        cma = FakeCma(300)                             # smollm2 (360) cannot load at all
        s = self.make("one", cma)
        try:
            st, obj = self.ask(s, MID)
            self.assertEqual((st, obj["error"]["code"]), (503, "model_not_loaded"))
            h = json.loads(s.request("GET", "/health")[2])
            self.assertEqual(h["status"], "error")
            cma.total = 1000
            st, obj = self.ask(s, MID)
            self.assertEqual(st, 200)
            self.assertEqual(json.loads(s.request("GET", "/health")[2])["status"], "ok")
        finally:
            s.close()

    def test_all(self):
        s = self.make("all", FakeCma(10_000))
        try:
            self.assertEqual(self.health(s), {"bert-squad": True, MID: True})
            for m in (MID, "bert-squad", MID):
                self.assertEqual(self.ask(s, m)[0], 200)
            self.assertEqual((self.bert_eng.closes, self.llm_eng.close_count), (0, 0))
        finally:
            s.close()


if __name__ == "__main__":
    unittest.main()
