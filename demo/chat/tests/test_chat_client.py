# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""chat.py's audio: /v1/audio/speech streamed into a player (a recording
stand-in reading stdin, {rate} substituted), --say, -q --audio,
--audio-out, the REPL's /audio, /audio save and /say, the WAV fallback
without a player, and the text sent for speech."""

import contextlib
import io
import json
import os
import shlex
import sys
import tempfile
import unittest
import wave
from unittest import mock

from _util import LOG, RunningServer, server_mod, wait_until

import chat
from test_speech import FakeSpeechJob, expected_pcm

RECORDER = ("import sys, shutil; open(sys.argv[2], 'w').write(sys.argv[3]); "
            "shutil.copyfileobj(sys.stdin.buffer, open(sys.argv[1], 'wb'))")


def wav_frames(path):
    with wave.open(path) as w:
        return w.getframerate(), w.readframes(w.getnframes())


class ChatClientAudio(unittest.TestCase):
    def setUp(self):
        self.tts = FakeSpeechJob()
        self.srv = RunningServer({"echo": server_mod.EchoBackend(), "fake-tts": self.tts})
        self.url = f"http://127.0.0.1:{self.srv.port}/v1"
        self.dir = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.dir.name, "played.pcm")
        self.rate = os.path.join(self.dir.name, "rate.txt")
        self.player = " ".join(shlex.quote(a) for a in (sys.executable, "-c", RECORDER, self.out, self.rate)) \
            + " {rate}"

    def tearDown(self):
        self.srv.close()
        self.dir.cleanup()

    def run_chat(self, argv, stdin=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(sys, "stdin", io.StringIO(stdin or "")):
            rc = chat.main(["--url", self.url] + argv)
        return rc, out.getvalue()

    def played(self):
        with open(self.out, "rb") as f:
            return f.read()

    def test_say_streams_into_the_player(self):
        rc, _ = self.run_chat(["--say", "one two three", "--player", self.player])
        self.assertEqual(rc, 0)
        self.assertEqual(self.played(), expected_pcm(3))
        with open(self.rate) as f:
            self.assertEqual(f.read(), "16000")
        req = self.tts.jobs[-1]
        self.assertEqual((req.model, req.response_format, req.input), ("fake-tts", "pcm", "one two three."))

    def test_audio_out_without_playing(self):
        wav = os.path.join(self.dir.name, "a.wav")
        rc, _ = self.run_chat(["--say", "a b", "--player", "none", "--audio-out", wav, "--speed", "1.5"])
        self.assertEqual(rc, 0)
        self.assertEqual(wav_frames(wav), (16000, expected_pcm(2)))
        self.assertFalse(os.path.exists(self.out))
        self.assertEqual(self.tts.jobs[-1].speed, 1.5)

    def test_question_read_aloud(self):
        rc, text = self.run_chat(["--model", "echo", "-q", "hello there world", "--audio",
                                  "--player", self.player])
        self.assertEqual(rc, 0)
        self.assertIn("hello there world", text)
        self.assertEqual(self.played(), expected_pcm(3))

    def test_repl_commands(self):
        wav = os.path.join(self.dir.name, "said.wav")
        script = (f"/say one two\n/audio save {wav}\n/audio\nfour five six seven\n/audio off\n"
                  "eight nine\n/say\n/audio bogus\n/quit\n")
        rc, text = self.run_chat(["--model", "echo", "--player", self.player, "-v"], script)
        self.assertEqual(rc, 0, text)
        self.assertEqual(wav_frames(wav), (16000, expected_pcm(2)))
        self.assertIn("answers read aloud: tts-1 via", text)
        self.assertIn("answers not read aloud", text)
        self.assertIn("usage: /audio", text)
        # spoken: "one two", the answer "four five six seven", then /say = the last answer "eight nine"
        self.assertEqual([r.input for r in self.tts.jobs], ["one two.", "four five six seven.", "eight nine."])
        self.assertEqual(self.played(), expected_pcm(2))
        self.assertEqual(text.count("[audio "), 3)

    def test_no_speech_model(self):
        srv = RunningServer({"echo": server_mod.EchoBackend()})
        try:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = chat.main(["--url", f"http://127.0.0.1:{srv.port}/v1", "--say", "hi", "--player", "none"])
            self.assertEqual(rc, 1)
            self.assertIn("404", err.getvalue())
        finally:
            srv.close()

    def test_without_a_player_a_wav_is_saved(self):
        with mock.patch.object(chat.shutil, "which", return_value=None), \
                mock.patch.object(chat.sys, "platform", "linux"):
            rc, text = self.run_chat(["--say", "a b c"])
        self.assertEqual(rc, 0)
        path = text.split("saved ")[1].split(")")[0]
        try:
            self.assertEqual(wav_frames(path), (16000, expected_pcm(3)))
        finally:
            os.unlink(path)


class ChatClientModels(unittest.TestCase):
    """The models' kinds (the kv260 extension of /v1/models): the default chat
    model skips speech and speech-to-text models; --model / /model with one of
    them makes it the voice or the transcriber and keeps a chat model for the
    answers (2026-10-17: a chat request went to moonshine-base); /listen only
    transcribes — nothing goes to the chat model; a server without a chat
    model."""

    def setUp(self):
        import numpy  # noqa: F401  (the fake speech-to-text backend reads WAV with numpy)
        from test_transcription import asr_backend, wav_bytes
        self.tts = FakeSpeechJob()
        self.asr = asr_backend()
        self.srv = RunningServer({"fake-tts": self.tts, "moonshine-base": self.asr,
                                  "echo": server_mod.EchoBackend()})
        self.url = f"http://127.0.0.1:{self.srv.port}/v1"
        self.dir = tempfile.TemporaryDirectory()
        self.wav = os.path.join(self.dir.name, "speech.wav")
        with open(self.wav, "wb") as f:
            f.write(wav_bytes(numpy.zeros(16000, numpy.int16)))   # 1 s: one part, ids [163]

    def tearDown(self):
        self.srv.close()
        self.dir.cleanup()

    def run_chat(self, argv, stdin=""):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(sys, "stdin", io.StringIO(stdin)):
            rc = chat.main(["--url", self.url, "--player", "none"] + argv)
        return rc, out.getvalue()

    def test_default_model_is_a_chat_model(self):
        rc, text = self.run_chat(["-q", "hello there"])
        self.assertEqual(rc, 0, text)
        self.assertIn("hello there", text)                     # echo answered

    def test_listen_only_transcribes(self):
        LOG.clear()
        rc, text = self.run_chat(["--model", "moonshine-base", "--no-banner"],
                                 f"/listen {self.wav}\nhello\n/quit\n")
        self.assertEqual(rc, 0, text)
        self.assertIn("moonshine-base is a speech-to-text model: /listen uses it; answers come from echo", text)
        self.assertNotIn("error", text)
        self.assertEqual(text.count("w163"), 1)                # printed, not sent to the chat model
        self.assertTrue(wait_until(lambda: sum("POST /v1/chat/completions" in ln for ln in LOG) == 1), LOG)
        self.assertTrue(any("POST /v1/audio/transcriptions 200" in ln for ln in LOG), LOG)
        chat_line = next(ln for ln in LOG if "POST /v1/chat/completions" in ln)
        self.assertIn("prompt=", chat_line)                    # the typed message only: one user turn

    def test_model_command_routes_by_kind(self):
        rc, text = self.run_chat(["--no-banner"], "/model fake-tts\n/model moonshine-base\n/model\n"
                                                  f"/listen {self.wav}\n/say hi\n/quit\n")
        self.assertEqual(rc, 0, text)
        self.assertIn("fake-tts is a text-to-speech model: /say and /audio use it; answers come from echo", text)
        self.assertIn("models: fake-tts (text to speech), moonshine-base (speech to text), echo; "
                      "chatting with echo", text)
        self.assertEqual(self.tts.jobs[-1].model, "fake-tts")
        self.assertNotIn("error", text)

    def test_transcribe(self):
        rc, text = self.run_chat(["--transcribe", self.wav])
        self.assertEqual((rc, text.strip()), (0, "w163"))


class ChatClientBaseModel(unittest.TestCase):
    """A base model (kv260 "completions": stories15m) is a chat model to the
    client; switching to it, or starting with it, prints how to use it."""

    def setUp(self):
        class Story(server_mod.EchoBackend):
            model_id = "stories-fake"
            completions = True
        self.srv = RunningServer({"echo": server_mod.EchoBackend(), "stories-fake": Story()})
        self.url = f"http://127.0.0.1:{self.srv.port}/v1"

    def tearDown(self):
        self.srv.close()

    def run_chat(self, argv, stdin=""):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(sys, "stdin", io.StringIO(stdin)):
            rc = chat.main(["--url", self.url, "--player", "none", "--no-banner"] + argv)
        return rc, out.getvalue()

    def test_note(self):
        note = "stories-fake writes children's stories: type how one begins"
        rc, text = self.run_chat([], "/model stories-fake\nLily found a ball.\n/quit\n")
        self.assertEqual(rc, 0, text)
        self.assertEqual(text.count(note), 1)
        self.assertIn("chatting with stories-fake", text)
        self.assertIn("Lily found a ball.", text.split(note)[1])             # the fake echoes the message
        rc, text = self.run_chat(["--model", "stories-fake"], "/quit\n")
        self.assertEqual(text.count(note), 1)
        rc, text = self.run_chat(["--model", "echo"], "/model echo\n/quit\n")
        self.assertNotIn(note, text)


class ChatClientNoChatModel(unittest.TestCase):
    def test_listen_only_transcribes(self):
        import numpy
        from test_transcription import asr_backend, wav_bytes
        srv = RunningServer({"moonshine-base": asr_backend()})
        with tempfile.TemporaryDirectory() as d:
            wav = os.path.join(d, "a.wav")
            with open(wav, "wb") as f:
                f.write(wav_bytes(numpy.zeros(16000, numpy.int16)))
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out), \
                        mock.patch.object(sys, "stdin", io.StringIO(f"/listen {wav}\nhello\n/quit\n")):
                    rc = chat.main(["--url", f"http://127.0.0.1:{srv.port}/v1", "--no-banner"])
                with contextlib.redirect_stderr(io.StringIO()):
                    rc_q = chat.main(["--url", f"http://127.0.0.1:{srv.port}/v1", "-q", "hi"])
            finally:
                srv.close()
        text = out.getvalue()
        self.assertEqual((rc, rc_q), (0, 1))
        self.assertIn("model (no chat model)", text)
        self.assertIn("w163", text)
        self.assertIn("the server serves no chat model; /listen FILE transcribes", text)
        self.assertNotIn("error", text)


class ChatClientThinking(unittest.TestCase):
    """--thinking / --no-thinking and /thinking send a reasoning model's
    chat_template_kwargs (Qwen3's enable_thinking; nothing by default); its
    reasoning between <think> and </think> prints dimmed, a tag split across
    stream pieces too, the terminal never left dimmed; it is neither spoken
    nor sent back in the history (an answer cut off while thinking: empty)."""

    REPLY = "<think>\nhm\n</think>\n\nSix."

    def run_chat(self, argv, stdin=""):
        bodies = []

        def fake_call(args, path, body=None):
            if path == "/models":
                return io.BytesIO(json.dumps({"data": [{"id": "qwen3-fake"}]}).encode())
            bodies.append(body)
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": self.REPLY},
                                                       "finish_reason": "stop"}]}).encode())
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(sys, "stdin", io.StringIO(stdin)), \
                mock.patch.object(chat, "call", fake_call):
            rc = chat.main(["--no-stream", "--no-banner", "--player", "none"] + argv)
        self.bodies = bodies
        return rc, out.getvalue(), [b.get("chat_template_kwargs") for b in bodies]

    def test_options(self):
        for flag, want in (([], None), (["--thinking"], {"enable_thinking": True}),
                           (["--no-thinking"], {"enable_thinking": False})):
            rc, text, sent = self.run_chat(flag + ["-q", "3 + 5 - 2 apples?"])
            self.assertEqual((rc, sent), (0, [want]), (flag, text))
            self.assertIn(self.REPLY, text)

    def test_repl_command(self):
        rc, text, sent = self.run_chat([], "a\n/thinking\nb\n/thinking off\nc\n/thinking on\nd\n"
                                           "/thinking maybe\n/quit\n")
        self.assertEqual(rc, 0, text)
        self.assertEqual(sent, [None, {"enable_thinking": True}, {"enable_thinking": False},
                                {"enable_thinking": True}])
        self.assertIn("usage: /thinking [on|off]", text)

    def test_history_without_reasoning(self):
        for reply, kept in ((self.REPLY, "Six."), ("<think>\ncut off by the context", "")):
            self.REPLY = reply
            rc, text, _ = self.run_chat(["--thinking"], "a\nb\n/quit\n")
            self.assertEqual(rc, 0, text)
            self.assertEqual(self.bodies[1]["messages"][1], {"role": "assistant", "content": kept})

    def test_reasoning_dimmed(self):
        def printed(pieces):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), mock.patch.object(chat, "DIM", "<D>"), \
                    mock.patch.object(chat, "RST", "<R>"):
                a = chat.Answer()
                for p in pieces:
                    a.write(p)
                a.close()
            return out.getvalue()
        self.assertEqual(printed(["Hi <th", "ink>\nhm\n</thi", "nk>\n\nSix <", " 7"]),
                         "Hi <D><think>\nhm\n</think><R>\n\nSix < 7")
        self.assertEqual(printed(["<think>still going"]), "<D><think>still going<R>")   # cut off: reset
        self.assertEqual(printed(["no reasoning <"]), "no reasoning <")

    def test_reasoning_not_spoken(self):
        self.assertEqual(chat.speech_text(self.REPLY), "Six.")
        self.assertEqual(chat.speech_text("<think>\nstill going"), "")


class SpeechText(unittest.TestCase):
    def test_markdown_and_pauses(self):
        t = "# Title\nHere is **bold** and `code`.\n- item one\n- item two\n```py\nx = 1\n```\nDone!"
        self.assertEqual(chat.speech_text(t), "Title. Here is bold and code. item one. item two. Done!")
        self.assertEqual(chat.speech_text("  \n "), "")

    def test_length_limit(self):
        s = chat.speech_text("A short sentence here. " * 400)
        self.assertLessEqual(len(s), chat.MAX_SPEECH)
        self.assertTrue(s.endswith("."))


if __name__ == "__main__":
    unittest.main()
