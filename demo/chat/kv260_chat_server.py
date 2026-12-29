#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
kv260_chat_server.py — OpenAI-compatible chat server for the KV260
(Python 3.8+ standard library only; runs on the board).

Endpoints
  GET  /health                  status, models, queue (no API key needed)
  GET  /v1/models               {"object": "list", "data": [model, ...]}; each model
                                with "kv260": {"type": chat | speech | transcription}
  GET  /v1/models/{id}          one model
  POST /v1/chat/completions     stream false -> one chat.completion JSON;
                                stream true  -> SSE "data: {chat.completion.chunk}"
                                lines, then "data: [DONE]"
  POST /v1/completions          a base model's text completion (stories15m;
                                OpenAI's legacy completions): {"model", "prompt",
                                "max_tokens" (default 16), "echo", ...} -> one
                                text_completion JSON, or SSE text_completion
                                chunks with stream true
  POST /v1/audio/speech         text to speech: {"model", "input", "voice",
                                "response_format", "speed", "stream_format",
                                "seed"} -> the audio, streamed chunk by chunk
                                as it is synthesized (wav / pcm directly with a
                                Content-Length; mp3 / opus / aac / flac through
                                ffmpeg; stream_format "sse": speech.audio.delta
                                events); model aliases tts-1, tts-1-hd,
                                gpt-4o-mini-tts; any voice name is accepted
  POST /v1/audio/transcriptions speech to text: multipart/form-data with
                                "file" (WAV read here, any rate / channels;
                                mp3 / flac / ogg / m4a / webm through ffmpeg),
                                "model", "language" (en), "response_format"
                                (json | text | srt | vtt | verbose_json),
                                "stream" (transcript.text.delta SSE events);
                                model aliases whisper-1, gpt-4o-transcribe,
                                gpt-4o-mini-transcribe
  (the same paths without the /v1 prefix are accepted too)

Backends (chat_backend.Backend; one model id each)
  bert-squad   extractive question answering over a document with BERT-base
               SQuAD on the FPGA (bert_squad_backend.py, libbert_squad.so)
  smollm2      model id smollm2-135m-instruct: generative chat with
               SmolLM2-135M-Instruct on the FPGA (smollm2_backend.py,
               libsmollm2.so; tokenizer, template and sampling on the host)
  smollm2-360m model id smollm2-360m-instruct: the same with SmolLM2-360M-
               Instruct (libsmollm2_360m.so; the --llm-* sampling defaults
               apply, --llm-360m-* give its library, weights and tokenizer)
  smolvlm      model id smolvlm-256m-instruct: chat about images with
               SmolVLM-256M-Instruct on the FPGA (smolvlm_backend.py,
               libsmolvlm_256m.so; image_url parts as base64 data URLs,
               resized on the host with Pillow)
  piper        model id piper-lessac-medium: text to speech with Piper (VITS)
               on the FPGA (piper_backend.py, libpiper_tts.so: the text
               encoder on the FPGA, the duration predictor in C; espeak-ng
               phonemes, the length regulator and the noise on the host;
               22050 Hz mono)
  moonshine    model id moonshine-base (the library's size: libmoonshine_base.so
               or libmoonshine_tiny.so): speech to text with Moonshine on the
               FPGA (moonshine_backend.py; the audio at 16 kHz in parts of at
               most 24.6 s split at quiet points, greedy decoding, the
               transcript decoded on the host; English)
  stories15m   model id stories15m: story writing with Karpathy's llama2.c
               stories15M (trained on TinyStories) on the FPGA
               (stories_backend.py, libstories15m.so; a base model:
               /v1/completions continues the prompt; on /v1/chat/completions
               a message starts a new story, "write a story about X" one from
               an opening made of it, "continue" goes on with the last one)
  echo         repeats the last user message word by word; no FPGA — for
               trying clients against the protocol

Residency (--resident): which FPGA models are loaded (the CMA pool is tight:
BERT holds ~224 MB, SmolLM2-135M ~330 MB, SmolLM2-360M ~775 MB, SmolVLM
~550 MB, Piper ~55 MB, Moonshine base ~200 MB, stories15m ~50 MB
of the 1400 MB cma=; idle CmaFree ~1390 MB).
  auto (default)  the first backend loads at startup, the others too while
                  CmaFree allows (the page cache dropped first when it does
                  not), else when first requested; before a load, the page cache is dropped and
                  memory compacted when CmaFree < the new model's cma_mb +
                  --cma-margin-mb (free CMA pages hold page cache), then models
                  are evicted (least recently used first) while it still is,
                  and once more if the load fails anyway — so models stay
                  resident while they fit, else they swap
  one             at most one FPGA model at a time: switching models unloads
                  the current one (a swap costs a load, seconds)
  all             everything loads at startup and stays (the old behaviour)
Loads and evictions happen under the FPGA lock, between requests.  A backend
whose host side (tokenizer, ...) or startup load fails is dropped, its
traceback logged: /v1/models leaves it out, /health lists it under
"unavailable", a request for it gets 503 model_not_loaded, and the others are
served (exit 1 only when none is left).

Request parameters honoured: model, messages, stream, stream_options
.include_usage, max_tokens / max_completion_tokens, temperature, top_p, stop,
seed, n (= 1 only), logprobs / top_logprobs (SmolLM2, not streaming); on
/v1/completions prompt (a string, or an array of one) and echo instead of
messages — suffix, logprobs and best_of > 1 are refused; other fields are
ignored.  Invalid values get
OpenAI-style JSON errors ({"error": {"message", "type", "param", "code"}}):
400 bad request, 401 API key, 404 unknown model / URL, 413 body too large,
503 busy (queue full or timed out) or model not loaded.

One FPGA: requests run one at a time in arrival order; a request waits up to
--queue-timeout seconds (then 503).  A chat answer lends the FPGA between two
tokens to a waiting speech or speech-to-text request on a model already
loaded, which runs at once and gives it back (a voice client speaks the first
sentence while the answer goes on; --no-interleave: not).  A client that disconnects — while queued
or while its answer is computed — cancels its request at the next step (a
BERT window, a decoder token).  One log line per request on stderr.

usage:
  kv260_chat_server.py [--host 0.0.0.0] [--port 8000]
                       [--api-key KEY | --api-key-file FILE]
                       [--backend bert-squad] [--backend smollm2] [--backend smollm2-360m]
                       [--backend smolvlm] [--backend piper] [--backend moonshine]
                       [--backend stories15m] [--backend echo] ...
                       [--resident auto|one|all] [--cma-margin-mb 32] [--no-interleave]
                       [--bert-lib lib/libbert_squad.so] [--bert-weights DIR]
                       [--vocab vocab.txt] [--max-windows 8] [--doc-stride 128] [--bert-cma-mb 224]
                       [--llm-lib lib/libsmollm2.so] [--llm-weights DIR]
                       [--llm-tokenizer tokenizer.json] [--llm-* sampling defaults]
                       [--llm-360m-lib lib/libsmollm2_360m.so] [--llm-360m-weights DIR]
                       [--llm-360m-tokenizer tokenizer.json]
                       [--stories-lib lib/libstories15m.so] [--stories-weights DIR]
                       [--stories-tokenizer tokenizer.json]
                       [--vlm-lib lib/libsmolvlm_256m.so] [--vlm-weights DIR]
                       [--tts-lib lib/libpiper_tts.so] [--tts-weights DIR] [--ffmpeg PATH]
                       [--asr-lib lib/libmoonshine_base.so] [--asr-weights DIR]
                       [--asr-tokenizer tokenizer.json] [--asr-max-seconds 600]
                       [--queue-timeout 120] [--max-queue 16]
"""

from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import hmac
import json
import os
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "bert_squad", "scripts")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from chat_backend import (Backend, BackendError, Cancelled, CancelToken,  # noqa: E402
                          ChatRequest, Delta, Finish, Segment, SpeechRequest, TranscriptionRequest,
                          apply_stop)

VERSION = "1.0"
MAX_BODY = 4 << 20           # bytes; documents go into the messages
ROLES = ("system", "developer", "user", "assistant", "tool", "function")
SPEECH_TYPES = {"wav": "audio/wav", "pcm": "audio/pcm", "mp3": "audio/mpeg", "opus": "audio/ogg",
                "aac": "audio/aac", "flac": "audio/flac"}
FFMPEG_ARGS = {"mp3": ["-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3"],
               "opus": ["-c:a", "libopus", "-b:a", "32k", "-f", "ogg"],
               "aac": ["-c:a", "aac", "-b:a", "64k", "-f", "adts"],
               "flac": ["-c:a", "flac", "-f", "flac"]}
SPEECH_ALIASES = ("tts-1", "tts-1-hd", "gpt-4o-mini-tts")
MAX_SPEECH_INPUT = 4096       # characters, as OpenAI
TRANSCRIPTION_ALIASES = ("whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe")
TRANSCRIPTION_FORMATS = ("json", "text", "srt", "vtt", "verbose_json")
MAX_UPLOAD = 32 << 20         # request body limit when a speech-to-text model is served (OpenAI: 25 MB files)


_LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    """One line on stderr, written whole (a lent FPGA runs two requests' threads at once)."""
    with _LOG_LOCK:
        sys.stderr.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        sys.stderr.flush()


def sd_notify(state: str) -> None:
    """Tell systemd the server's state (READY=1: the models are loaded) when it
    runs as a Type=notify unit (deploy.py's kv260-chat); nothing otherwise."""
    addr = os.environ.get("NOTIFY_SOCKET", "")
    if not addr:
        return
    if addr.startswith("@"):                                   # abstract namespace
        addr = "\0" + addr[1:]
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            s.connect(addr)
            s.sendall(state.encode())
    except OSError as e:
        log(f"warning: sd_notify({state}) failed: {e}")


# ── request validation ───────────────────────────────────────────────────────

def _type_name(v: Any) -> str:
    return {bool: "a boolean", int: "an integer", float: "a number", str: "a string",
            list: "an array", dict: "an object", type(None): "null"}.get(type(v), type(v).__name__)


def _number(body: dict, key: str, lo: float, hi: Optional[float], integer: bool = False):
    v = body.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or (integer and not isinstance(v, int)):
        raise BackendError(f"Invalid type for '{key}': expected {'an integer' if integer else 'a number'},"
                           f" but got {_type_name(v)} instead.", key, code="invalid_type")
    if v < lo:
        raise BackendError(f"Invalid '{key}': expected a value >= {lo}, but got {v} instead.", key,
                           code="invalid_value")
    if hi is not None and v > hi:
        raise BackendError(f"Invalid '{key}': expected a value <= {hi}, but got {v} instead.", key,
                           code="invalid_value")
    return v


def _content(m: dict, i: int):
    """(text, parts): the content as text (text parts joined by "\\n"), and the
    parts in order when there is an image — [{"type": "text", "text"} |
    {"type": "image", "url"}] — else None."""
    c = m.get("content")
    if c is None:
        return "", None
    if isinstance(c, str):
        return c, None
    if isinstance(c, list):
        texts, parts, images = [], [], 0
        for j, p in enumerate(c):
            if isinstance(p, str):
                texts.append(p)
                parts.append({"type": "text", "text": p})
            elif isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                texts.append(str(p.get("text") or ""))
                parts.append({"type": "text", "text": texts[-1]})
            elif isinstance(p, dict) and p.get("type") in ("image_url", "input_image"):
                u = p.get("image_url")
                url = u.get("url") if isinstance(u, dict) else u
                if not isinstance(url, str) or not url:
                    raise BackendError(f"Invalid image part in messages[{i}].content[{j}]: expected "
                                       f"image_url.url (a data URL).", f"messages.[{i}].content.[{j}]")
                parts.append({"type": "image", "url": url})
                images += 1
            else:
                raise BackendError(f"Invalid content part in messages[{i}].content[{j}]: only text "
                                   f"and image_url parts are supported.",
                                   f"messages.[{i}].content.[{j}]")
        return "\n".join(texts), (parts if images else None)
    raise BackendError(f"Invalid type for 'messages[{i}].content': expected a string or an array "
                       f"of text parts, but got {_type_name(c)} instead.", f"messages.[{i}].content")


def parse_chat_request(body: Any, default_model: str) -> ChatRequest:
    """Validate a /v1/chat/completions body (unknown fields are ignored)."""
    if not isinstance(body, dict):
        raise BackendError("The request body must be a JSON object.")
    model = body.get("model", default_model)
    if not isinstance(model, str) or not model:
        raise BackendError("Invalid 'model': expected a non-empty string.", "model")
    msgs = body.get("messages")
    if msgs is None:
        raise BackendError("Missing required parameter: 'messages'.", "messages",
                           code="missing_required_parameter")
    if not isinstance(msgs, list) or not msgs:
        raise BackendError("Invalid 'messages': expected a non-empty array of messages.", "messages")
    messages = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            raise BackendError(f"Invalid type for 'messages[{i}]': expected an object.", f"messages.[{i}]")
        role = m.get("role")
        if role not in ROLES:
            raise BackendError(f"Invalid value for 'messages[{i}].role': '{role}'. Supported values "
                               f"are: {', '.join(repr(r) for r in ROLES)}.", f"messages.[{i}].role")
        text, parts = _content(m, i)
        messages.append({"role": role, "content": text} | ({"parts": parts} if parts else {}))
    max_tokens = _number(body, "max_completion_tokens", 1, None, integer=True)
    if max_tokens is None:
        max_tokens = _number(body, "max_tokens", 1, None, integer=True)
    return ChatRequest(model=model, messages=messages, max_tokens=max_tokens, raw=body,
                       **_generation_fields(body))


def _generation_fields(body: dict) -> Dict[str, Any]:
    """stream, stop, seed, temperature, top_p of a chat or text completion
    body (and n, which must be 1)."""
    stream = body.get("stream", False)
    if stream is None:
        stream = False
    if not isinstance(stream, bool):
        raise BackendError(f"Invalid type for 'stream': expected a boolean, but got "
                           f"{_type_name(stream)} instead.", "stream")
    n = _number(body, "n", 1, None, integer=True)
    if n not in (None, 1):
        raise BackendError("Invalid 'n': this server generates one choice per request (n = 1).", "n")
    stop = body.get("stop")
    if stop is None:
        stop = []
    elif isinstance(stop, str):
        stop = [stop]
    elif isinstance(stop, list) and all(isinstance(s, str) for s in stop):
        if len(stop) > 4:
            raise BackendError("Invalid 'stop': at most 4 stop sequences are allowed.", "stop")
    else:
        raise BackendError("Invalid 'stop': expected a string or an array of strings.", "stop")
    seed = _number(body, "seed", -2 ** 63, 2 ** 63 - 1, integer=True)
    return dict(stream=stream, stop=stop, seed=seed, temperature=_number(body, "temperature", 0, 2),
                top_p=_number(body, "top_p", 0, 1))


COMPLETION_MAX_TOKENS = 16              # OpenAI's default for /v1/completions


def parse_completion_request(body: Any, default_model: str) -> ChatRequest:
    """Validate a /v1/completions body (OpenAI's legacy completions; unknown
    fields are ignored): a ChatRequest with `prompt` and no messages."""
    if not isinstance(body, dict):
        raise BackendError("The request body must be a JSON object.")
    model = body.get("model", default_model)
    if not isinstance(model, str) or not model:
        raise BackendError("Invalid 'model': expected a non-empty string.", "model")
    prompt = body.get("prompt")
    if prompt is None:
        raise BackendError("Missing required parameter: 'prompt'.", "prompt",
                           code="missing_required_parameter")
    if isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
        prompt = prompt[0]
    if not isinstance(prompt, str):
        raise BackendError("Invalid 'prompt': this server takes one string (or an array of one "
                           "string); token arrays and batches are not supported.", "prompt")
    for key in ("suffix", "logprobs"):
        if body.get(key) is not None and body.get(key) != "":
            raise BackendError(f"'{key}' is not supported on /v1/completions by this server.", key,
                               code="unsupported_parameter")
    best_of = _number(body, "best_of", 1, None, integer=True)
    if best_of not in (None, 1):
        raise BackendError("Invalid 'best_of': this server generates one choice per request "
                           "(best_of = 1).", "best_of")
    echo = body.get("echo", False)
    if echo is not None and not isinstance(echo, bool):
        raise BackendError(f"Invalid type for 'echo': expected a boolean, but got "
                           f"{_type_name(echo)} instead.", "echo")
    max_tokens = _number(body, "max_tokens", 1, None, integer=True)
    return ChatRequest(model=model, messages=[], prompt=prompt, raw=body,
                       max_tokens=COMPLETION_MAX_TOKENS if max_tokens is None else max_tokens,
                       **_generation_fields(body))


def parse_speech_request(body: Any, default_model: Optional[str]) -> SpeechRequest:
    """Validate a /v1/audio/speech body (unknown fields — instructions — are
    ignored).  response_format defaults to wav (OpenAI's default is mp3)."""
    if not isinstance(body, dict):
        raise BackendError("The request body must be a JSON object.")
    model = body.get("model", default_model)
    if not isinstance(model, str) or not model:
        raise BackendError("Invalid 'model': expected a non-empty string.", "model")
    text = body.get("input")
    if text is None:
        raise BackendError("Missing required parameter: 'input'.", "input",
                           code="missing_required_parameter")
    if not isinstance(text, str):
        raise BackendError(f"Invalid type for 'input': expected a string, but got "
                           f"{_type_name(text)} instead.", "input", code="invalid_type")
    if not text.strip():
        raise BackendError("Invalid 'input': expected a non-empty string.", "input")
    if len(text) > MAX_SPEECH_INPUT:
        raise BackendError(f"Invalid 'input': string too long. Expected a string with maximum length "
                           f"{MAX_SPEECH_INPUT}, but got a string with length {len(text)} instead.",
                           "input", code="string_above_max_length")
    voice = body.get("voice")
    if isinstance(voice, dict):                                # {"id": ...} custom voices
        voice = voice.get("id")
    if voice is not None and not isinstance(voice, str):
        raise BackendError("Invalid 'voice': expected a string.", "voice")
    fmt = body.get("response_format") or "wav"
    if fmt not in SPEECH_TYPES:
        raise BackendError(f"Invalid value for 'response_format': '{fmt}'. Supported values are: "
                           f"{', '.join(repr(f) for f in SPEECH_TYPES)}.", "response_format")
    sfmt = body.get("stream_format") or "audio"
    if sfmt not in ("audio", "sse"):
        raise BackendError(f"Invalid value for 'stream_format': '{sfmt}'. Supported values are: "
                           f"'audio', 'sse'.", "stream_format")
    speed = _number(body, "speed", 0.25, 4.0)
    seed = _number(body, "seed", -2 ** 63, 2 ** 63 - 1, integer=True)
    return SpeechRequest(model=model, input=text, voice=voice, response_format=fmt,
                         speed=1.0 if speed is None else float(speed), stream_format=sfmt,
                         seed=seed, raw=body)


def parse_multipart(content_type: str, body: bytes) -> Dict[str, Any]:
    """multipart/form-data -> {name: str | (bytes, filename)} (a part with a
    filename is a file; repeated names: the last one wins).  The body is split
    at the boundary directly (the payloads stay slices: a 25 MB upload costs a
    few copies, not a parse); each part's headers go through the stdlib's
    email parser (quoting, RFC 2231 names)."""
    import email.parser
    import email.policy
    hp = email.parser.BytesHeaderParser(policy=email.policy.HTTP)
    ct = hp.parsebytes(b"Content-Type: " + content_type.encode("latin-1", "replace") + b"\r\n\r\n")
    boundary = ct.get_param("boundary")
    if ct.get_content_type() != "multipart/form-data" or not boundary:
        raise BackendError("Expected a multipart/form-data body (with a boundary) carrying the audio "
                           "as 'file'.")
    delim = b"--" + str(boundary).encode("latin-1")

    def delimiter(at: int) -> int:
        """The next delimiter line at or after `at` (RFC 2046: the boundary, then
        "--" or optional blanks and CRLF), or -1."""
        while True:
            i = body.find(b"\r\n" + delim, at)
            if i < 0:
                return -1
            j = i + 2 + len(delim)
            k = j
            while body[k:k + 1] in (b" ", b"\t"):
                k += 1
            if body[j:j + 2] == b"--" or body[k:k + 2] == b"\r\n":
                return i
            at = i + 1

    pos = 0 if body.startswith(delim) else delimiter(0) + 2
    if pos < 2 and not body.startswith(delim):
        raise BackendError("Could not parse the multipart/form-data body: no boundary in it.")
    out: Dict[str, Any] = {}
    pos += len(delim)
    while body[pos:pos + 2] != b"--":
        eol = body.find(b"\r\n", pos)                         # the rest of the delimiter line
        hend = body.find(b"\r\n\r\n", eol) if eol >= 0 else -1
        nxt = delimiter(hend + 2) if hend >= 0 else -1
        if nxt < 0:
            raise BackendError("Could not parse the multipart/form-data body: a part is not terminated.")
        h = hp.parsebytes(body[eol + 2:hend + 2] + b"\r\n")
        name = h.get_param("name", header="content-disposition")
        if name:
            data = body[hend + 4:nxt]
            fname = h.get_filename()
            out[str(name)] = (data, fname) if fname is not None else data.decode("utf-8", "replace")
        pos = nxt + 2 + len(delim)
    return out


def parse_transcription_request(fields: Dict[str, Any], default_model: Optional[str]) -> TranscriptionRequest:
    """Validate a /v1/audio/transcriptions form (unknown fields — prompt,
    timestamp_granularities[], chunking_strategy, include[] — are kept in raw
    and ignored)."""
    f = fields.get("file")
    if f is None:
        raise BackendError("Missing required parameter: 'file'.", "file", code="missing_required_parameter")
    if not isinstance(f, tuple):
        raise BackendError("Invalid 'file': expected an uploaded file (a form part with a filename).",
                           "file")
    model = fields.get("model", default_model)
    if not isinstance(model, str) or not model.strip():
        raise BackendError("Missing required parameter: 'model'.", "model", code="missing_required_parameter")
    fmt = fields.get("response_format") or "json"
    if fmt not in TRANSCRIPTION_FORMATS:
        raise BackendError(f"Invalid value for 'response_format': '{fmt}'. Supported values are: "
                           f"{', '.join(repr(x) for x in TRANSCRIPTION_FORMATS)}.", "response_format")
    stream = str(fields.get("stream", "false")).strip().lower()
    if stream not in ("true", "false", "1", "0", ""):
        raise BackendError(f"Invalid value for 'stream': '{stream}'. Expected true or false.", "stream")
    temperature = fields.get("temperature")
    if temperature not in (None, ""):
        try:
            temperature = float(temperature)
        except ValueError:
            raise BackendError(f"Invalid type for 'temperature': expected a number, but got "
                               f"'{temperature}' instead.", "temperature", code="invalid_type") from None
        if not 0.0 <= temperature <= 1.0:
            raise BackendError(f"Invalid 'temperature': expected a value between 0 and 1, but got "
                               f"{temperature} instead.", "temperature", code="invalid_value")
    else:
        temperature = None
    language = fields.get("language") or None
    if language is not None and not isinstance(language, str):
        raise BackendError("Invalid 'language': expected a string.", "language")
    prompt = fields.get("prompt")
    return TranscriptionRequest(model=model.strip(), audio=f[0], filename=f[1], language=language,
                                prompt=prompt if isinstance(prompt, str) else None, response_format=fmt,
                                temperature=temperature, stream=stream in ("true", "1"),
                                raw={k: v for k, v in fields.items() if k != "file"})


def _timestamp(t: float, sep: str) -> str:
    ms = int(round(t * 1000.0))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d}{sep}{ms % 1000:03d}"


def transcript_body(fmt: str, text: str, segments, audio_s: float, info: Dict[str, Any]):
    """(content type, body bytes) of a finished transcription in `fmt`."""
    usage = {"type": "duration", "seconds": int(-(-audio_s // 1))}
    if fmt == "text":
        return "text/plain; charset=utf-8", (text + "\n").encode()
    if fmt in ("srt", "vtt"):
        cues = []
        for i, sg in enumerate(segments, 1):
            if not sg.text:
                continue
            span = (f"{_timestamp(sg.start, ',' if fmt == 'srt' else '.')} --> "
                    f"{_timestamp(sg.end, ',' if fmt == 'srt' else '.')}")
            cues.append((f"{i}\n" if fmt == "srt" else "") + f"{span}\n{sg.text}\n")
        body = ("WEBVTT\n\n" if fmt == "vtt" else "") + "\n".join(cues)
        return ("text/vtt" if fmt == "vtt" else "application/x-subrip") + "; charset=utf-8", body.encode()
    obj: Dict[str, Any] = {"text": text}
    if fmt == "verbose_json":
        obj = {"task": "transcribe", "language": "english", "duration": round(audio_s, 3), "text": text,
               "segments": [{"id": i, "seek": int(round(sg.start * 100)), "start": round(sg.start, 3),
                             "end": round(sg.end, 3), "text": sg.text, "tokens": sg.tokens,
                             "temperature": 0.0} for i, sg in enumerate(segments)]}
    obj["usage"] = usage
    if info:
        obj["kv260"] = info
    return "application/json", json.dumps(obj).encode()


def wav_header(samples: Optional[int], rate: int) -> bytes:
    """A 44-byte PCM WAV header, 16-bit mono; samples None = unknown length
    (the sizes say 0xFFFFFFFF, as streaming servers write them)."""
    data = 0xFFFFFFFF if samples is None else 2 * samples
    riff = 0xFFFFFFFF if samples is None else 36 + data
    return struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", riff, b"WAVE", b"fmt ", 16, 1, 1, rate,
                       2 * rate, 2, 16, b"data", data)


# ── the FPGA queue ───────────────────────────────────────────────────────────

class _Ticket:
    __slots__ = ("tag", "lent")

    def __init__(self, tag):
        self.tag, self.lent = tag, False


class FifoLock:
    """A mutex granted in arrival order.  acquire() gives up after `timeout`
    seconds, when `max_waiting` requests already wait, or when
    `cancelled()` turns true (polled every `poll` seconds).

    The holder may lend() it between two steps of its work: the first waiter
    whose tag (the model it asked for) passes `eligible` runs at once, out
    of turn, and its release() gives the lock back to the holder — not to
    the queue.  A borrower does not lend."""

    def __init__(self, max_waiting: int = 16):
        self.max_waiting = max_waiting
        self._cv = threading.Condition()
        self._queue: "collections.deque[_Ticket]" = collections.deque()
        self._busy = False
        self._lent: Optional[_Ticket] = None

    @property
    def busy(self) -> bool:
        return self._busy

    @property
    def waiting(self) -> int:
        return len(self._queue)

    def acquire(self, timeout: float, cancelled=lambda: False, poll: float = 0.25, tag=None) -> str:
        """'ok', 'full', 'timeout' or 'cancelled'; `tag`: what lend() looks at."""
        with self._cv:
            if not self._busy and not self._queue:
                self._busy = True
                return "ok"
            if len(self._queue) >= self.max_waiting:
                return "full"
            ticket = _Ticket(tag)
            self._queue.append(ticket)
            deadline = time.monotonic() + timeout
            try:
                while not ticket.lent and (self._busy or self._queue[0] is not ticket):
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return "timeout"
                    if cancelled():
                        return "cancelled"
                    self._cv.wait(min(left, poll))
                if not ticket.lent:
                    self._busy = True
                return "ok"
            finally:
                self._queue.remove(ticket)
                self._cv.notify_all()

    def lend(self, eligible) -> bool:
        """The holder, between two steps: run the first waiter whose tag passes
        eligible(tag) and return once it has released; False when no waiter
        does (or the caller is a borrower)."""
        with self._cv:
            if self._lent is not None:
                return False
            t = next((t for t in self._queue if t.tag is not None and eligible(t.tag)), None)
            if t is None:
                return False
            t.lent, self._lent = True, t
            self._cv.notify_all()
            while self._lent is t:
                self._cv.wait()
            return True

    def release(self) -> None:
        with self._cv:
            if self._lent is not None:          # the borrower: back to the holder
                self._lent = None
            else:
                self._busy = False
            self._cv.notify_all()


# ── the echo backend (no FPGA) ───────────────────────────────────────────────

class EchoBackend(Backend):
    """Repeats the last user message word by word (one Delta per word) —
    a stand-in model for trying clients and the protocol without the FPGA."""

    model_id = "echo"
    fingerprint = "kv260-echo"
    uses_fpga = False

    def __init__(self, delay: float = 0.0):
        self.delay = delay

    def generate(self, req: ChatRequest, cancel: CancelToken):
        last = next((m["content"] for m in reversed(req.messages) if m["role"] == "user"), "")
        words = last.split() or ["(nothing", "to", "echo)"]
        prompt = sum(len(m["content"].split()) for m in req.messages)
        text, n = "", 0
        for i, w in enumerate(words):
            if req.max_tokens is not None and n >= req.max_tokens:
                yield Finish("length", prompt, n)
                return
            cancel.check()
            if self.delay:
                time.sleep(self.delay)
            piece = ("" if i == 0 else " ") + w
            cut, stopped = apply_stop(text + piece, req.stop)
            if stopped:
                if len(cut) > len(text):
                    yield Delta(cut[len(text):])
                yield Finish("stop", prompt, n)
                return
            text += piece
            n += 1
            yield Delta(piece)
        yield Finish("stop", prompt, n)


# ── residency (CMA) ──────────────────────────────────────────────────────────

def read_cma_free_mb(path: str = "/proc/meminfo") -> Optional[float]:
    """CmaFree in MB (None where the kernel has no CMA, e.g. a host PC)."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("CmaFree:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None


def reclaim_cma() -> bool:
    """Drop the clean page cache and compact memory, so CmaFree counts what a pool
    may take: free CMA pages hold page cache and movable process memory, which
    the kernel would move for an allocation anyway (src/remote/cma.py, from the
    host).  False where it is not allowed (not root, no /proc/sys/vm)."""
    try:
        os.sync()
        for path, val in (("/proc/sys/vm/drop_caches", "3"), ("/proc/sys/vm/compact_memory", "1")):
            with open(path, "w") as f:
                f.write(val)
        return True
    except OSError:
        return False


# ── HTTP ─────────────────────────────────────────────────────────────────────

def model_kind(b: Backend) -> Dict[str, Any]:
    """What a backend serves (its model object's "kv260"): {"type": chat,
    speech or transcription}, with "completions": true for a base model."""
    kind = "speech" if b.speech else "transcription" if b.transcription else "chat"
    return {"type": kind} | ({"completions": True} if b.completions else {})


class ChatServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 32

    def __init__(self, addr, backends: Dict[str, Backend], *, api_key: Optional[str] = None,
                 queue_timeout: float = 120.0, max_queue: int = 16, max_body: int = MAX_BODY,
                 resident: str = "all", cma_margin_mb: float = 32.0, cma_free=read_cma_free_mb,
                 ffmpeg: Optional[str] = None, interleave: bool = True, cma_reclaim=reclaim_cma):
        super().__init__(addr, ChatHandler)
        if resident not in ("all", "one", "auto"):
            raise ValueError(f"resident: {resident!r}")
        self.backends = backends
        self.unavailable: Dict[str, Dict[str, Any]] = {}      # dropped at startup: id -> {type, ..., error}
        self._index()
        self.ffmpeg = ffmpeg
        self.api_key = api_key or None
        self.queue_timeout = queue_timeout
        self.max_body = max_body
        self.fpga = FifoLock(max_queue)
        self.interleave = interleave            # a chat answer lends the FPGA to speech / transcription
        self.started = time.time()
        self.n_requests = 0
        self.count_lock = threading.Lock()
        self.load_errors: Dict[str, str] = {}
        self.resident = resident
        self.cma_margin_mb = cma_margin_mb
        self.cma_free = cma_free
        self.cma_reclaim = cma_reclaim
        self.loaded: Dict[str, bool] = {m: False for m in backends}
        self.last_used: Dict[str, float] = {}
        self.n_loads = self.n_unloads = 0

    def handle_error(self, request, client_address) -> None:
        """A client that went away before its answer (a broken pipe or a reset) is no
        error: no traceback.  The socket listens from __init__ on, so the requests that
        arrive while the models load wait in the backlog; a client that gives up meanwhile
        (deploy.py's /health polls) is answered on a closed connection once the server
        serves.  Any other exception keeps socketserver's report."""
        if isinstance(sys.exc_info()[1], ConnectionError):
            return
        super().handle_error(request, client_address)

    def _index(self) -> None:
        """The served models of each kind and the defaults: the first chat
        backend (else the first backend), base model, speech backend and
        speech-to-text backend served — a kind whose backends were all
        dropped defaults to its first dropped one, whose requests get the 503
        that says why."""
        bs = self.backends

        def first(models, key, value):
            return next(iter(models), None) or next(
                (m for m, u in self.unavailable.items() if u.get(key) == value), None)
        self.speech_models = [m for m, b in bs.items() if b.speech]
        self.transcription_models = [m for m, b in bs.items() if b.transcription]
        chat = [m for m, b in bs.items() if not (b.speech or b.transcription)]
        self.default_model = first(chat, "type", "chat") or next(iter(bs), None)
        self.default_completion_model = first([m for m, b in bs.items() if b.completions], "completions", True)
        self.default_speech_model = first(self.speech_models, "type", "speech")
        self.default_transcription_model = first(self.transcription_models, "type", "transcription")

    def drop(self, mid: str, why: str) -> None:
        """Stop serving `mid` (its host side or its startup load failed): out of
        the model list and the residency (never loaded or evicted again),
        closed; a request for it gets 503 model_not_loaded with `why`."""
        b = self.backends.pop(mid)
        self.loaded.pop(mid, None)
        self.last_used.pop(mid, None)
        self.load_errors.pop(mid, None)
        with contextlib.suppress(Exception):
            b.close()
        self.unavailable[mid] = dict(model_kind(b), error=why)
        self._index()

    def load_hosts(self) -> None:
        """Every backend's host side (load_host()), at startup; a backend whose
        host side fails is dropped (logged with its traceback)."""
        for mid, b in list(self.backends.items()):
            t0 = time.monotonic()
            try:
                b.load_host()
            except Exception as e:                             # noqa: BLE001
                traceback.print_exc()
                log(f"error: '{mid}': host side failed ({e}); serving without it")
                self.drop(mid, f"its host side failed at startup ({e})")
                continue
            if time.monotonic() - t0 > 0.05:
                log(f"'{mid}': host side ready in {time.monotonic() - t0:.1f} s")

    # Loads and unloads run at startup / shutdown or under the FPGA lock.

    def load_model(self, mid: str, evict: bool = True) -> float:
        """Make `mid` resident (evicting others per --resident); returns the
        seconds spent (0 if it already was).  Raises what load() raises.
        With --resident auto a failed load is retried once after evicting the
        other FPGA models (CmaFree may be unknown or the estimate short) —
        not when the library itself cannot be opened (OSError from dlopen)."""
        b = self.backends[mid]
        if self.loaded[mid]:
            return 0.0
        t0 = time.monotonic()
        others = [m for m, on in self.loaded.items()
                  if on and m != mid and self.backends[m].uses_fpga]
        if b.uses_fpga and others and self.resident == "one":
            for m in others:
                self.unload_model(m, "one model at a time")
        elif b.uses_fpga and others and self.resident == "auto":
            need = b.cma_mb + self.cma_margin_mb
            free = self.cma_free()
            if free is not None and free < need and self.cma_reclaim():      # page cache in CMA: not a reason to evict
                log(f"CmaFree {free:.0f} MB < {need:.0f} MB for '{mid}': page cache dropped, memory compacted "
                    f"(CmaFree {self.cma_free() or 0:.0f} MB)")
            for m in sorted(others, key=lambda m: self.last_used.get(m, 0.0)):
                free = self.cma_free()
                if free is None or free >= need:
                    break
                self.unload_model(m, f"CmaFree {free:.0f} MB < {need:.0f} MB for '{mid}'")
        try:
            b.load()
        except Exception as e:                                 # noqa: BLE001
            still = [m for m, on in self.loaded.items()
                     if on and m != mid and self.backends[m].uses_fpga]
            if not (evict and b.uses_fpga and still and self.resident == "auto") \
                    or isinstance(e, OSError):
                raise
            log(f"loading '{mid}' failed ({e}); unloading {', '.join(still)} and retrying")
            with contextlib.suppress(Exception):
                b.unload()
            for m in still:
                self.unload_model(m, f"'{mid}' did not load beside it")
            b.load()
        self.loaded[mid] = True
        self.load_errors.pop(mid, None)
        self.n_loads += 1
        dt = time.monotonic() - t0
        free = self.cma_free()
        log(f"loaded '{mid}' in {dt:.1f} s" + (f" (CmaFree {free:.0f} MB)" if free is not None else ""))
        return dt

    def unload_model(self, mid: str, why: str = "") -> None:
        if not self.loaded.get(mid):
            return
        try:
            self.backends[mid].unload()
        finally:
            self.loaded[mid] = False
            self.n_unloads += 1
        log(f"unloaded '{mid}'" + (f": {why}" if why else ""))

    def startup_models(self) -> list:
        """The models to load before listening: all (resident all), else the
        first FPGA model and the non-FPGA ones; with auto, further FPGA
        models while CmaFree allows (the rest load on first request)."""
        if self.resident == "all":
            return list(self.backends)
        first = next((m for m, b in self.backends.items() if b.uses_fpga), None)
        return [m for m, b in self.backends.items() if not b.uses_fpga or m == first]

    def load_startup(self) -> None:
        """The startup loads; a model of startup_models() that does not load is
        dropped (logged with its traceback) and the list is taken again (the
        next FPGA model may be the first now)."""
        while True:
            mid = next((m for m in self.startup_models() if not self.loaded[m]), None)
            if mid is None:
                break
            try:
                self.load_model(mid)
            except Exception as e:                             # noqa: BLE001
                traceback.print_exc()
                with contextlib.suppress(Exception):
                    self.backends[mid].unload()
                log(f"error: '{mid}' did not load at startup ({e}); serving without it")
                self.drop(mid, f"it did not load at startup ({e})")
        if self.resident == "auto":
            fresh = False                      # nothing loaded since the last page-cache drop
            for mid, b in self.backends.items():
                if self.loaded[mid]:
                    continue
                need = b.cma_mb + self.cma_margin_mb
                free = self.cma_free()
                if free is not None and free < need and not fresh and self.cma_reclaim():   # the weights just
                    fresh = True                                                             # read sit in CMA
                    log(f"CmaFree {free:.0f} MB < {need:.0f} MB for '{mid}': page cache dropped, memory "
                        f"compacted (CmaFree {self.cma_free() or 0:.0f} MB)")
                    free = self.cma_free()
                if free is not None and free >= need:
                    try:
                        self.load_model(mid, evict=False)
                        fresh = False
                    except Exception as e:                     # noqa: BLE001
                        with contextlib.suppress(Exception):
                            b.unload()
                        log(f"'{mid}' did not load at startup ({e}); it loads on first request")

    def close_models(self) -> None:
        for mid, b in self.backends.items():
            try:
                b.close()
            except Exception as e:                             # noqa: BLE001
                log(f"closing '{mid}': {e}")
            self.loaded[mid] = False

    def model_obj(self, mid: str) -> dict:
        """An OpenAI model object, with the non-standard "kv260": {"type"} — chat,
        speech (/v1/audio/speech) or transcription (/v1/audio/transcriptions) — so
        clients can tell which endpoint a model serves; "completions": true for a
        chat model that also serves /v1/completions (a base model)."""
        b = self.backends[mid]
        return {"id": mid, "object": "model", "created": int(self.started), "owned_by": b.owned_by,
                "kv260": model_kind(b)}


class ChatHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "kv260-chat/" + VERSION
    sys_version = ""
    server: ChatServer

    timeout = 600                              # idle keep-alive connections

    def log_message(self, format, *args):      # noqa: A002 — per-request lines are ours
        pass

    def log_error(self, format, *args):        # noqa: A002
        log(f"{self.client_address[0]} " + (format % args))

    # ── plumbing ──

    def _path(self) -> str:
        p = urlsplit(self.path).path.rstrip("/") or "/"
        return p[3:] if p.startswith("/v1/") or p == "/v1" else p

    def _send_json(self, status: int, obj: Any, headers: Optional[Dict[str, str]] = None) -> None:
        data = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str, type_: str = "invalid_request_error",
               param: Optional[str] = None, code: Optional[str] = None,
               headers: Optional[Dict[str, str]] = None) -> None:
        self._status = status
        self._send_json(status, {"error": {"message": message, "type": type_,
                                           "param": param, "code": code}}, headers)

    def _backend_error(self, e: BackendError) -> None:
        self._error(e.status, e.message, e.type, e.param, e.code)

    def _no_model(self, mid: str) -> None:
        """404 for an unknown model; 503 for one dropped at startup, with why."""
        gone = self.server.unavailable.get(mid)
        if gone is not None:
            return self._error(503, f"The model '{mid}' is not available: {gone['error']}.",
                               "server_error", param="model", code="model_not_loaded")
        self._error(404, f"The model '{mid}' does not exist or you do not have access to it.",
                    param="model", code="model_not_found")

    def _auth(self) -> bool:
        key = self.server.api_key
        if not key:
            return True
        h = self.headers.get("Authorization", "")
        tok = h[7:].strip() if h[:7].lower() == "bearer " else (
            self.headers.get("api-key") or self.headers.get("x-api-key"))
        if tok and hmac.compare_digest(tok.encode(), key.encode()):
            return True
        self._error(401, "Incorrect API key provided." if tok else
                    "You didn't provide an API key. Send it as 'Authorization: Bearer <key>'.",
                    param=None, code="invalid_api_key")
        return False

    def _read_body(self) -> bytes:
        limit = self.server.max_body
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            out = bytearray()
            while True:
                size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                        pass
                    return bytes(out)
                if len(out) + size > limit:
                    self.close_connection = True
                    raise BackendError(f"Request body too large (limit {limit} bytes).", status=413)
                out += self.rfile.read(size)
                self.rfile.readline()
        n = self.headers.get("Content-Length")
        if n is None:
            self.close_connection = True
            raise BackendError("Missing Content-Length.", status=411)
        n = int(n)
        if n > limit:
            self.close_connection = True
            raise BackendError(f"Request body too large ({n} bytes, limit {limit}).", status=413)
        return self.rfile.read(n)

    def _peer_gone(self) -> bool:
        """Non-blocking: has the client closed its end of the connection?"""
        sock = self.connection
        try:
            r, _, _ = select.select([sock], [], [], 0)
            if not r:
                return False
            return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True

    # ── routes ──

    def do_GET(self):                                          # noqa: N802
        self._status = 200
        path = self._path()
        if path == "/health":
            return self._health()
        if path == "/models":
            if self._auth():
                self._send_json(200, {"object": "list", "data": [
                    self.server.model_obj(m) for m in self.server.backends]})
            return
        if path.startswith("/models/"):
            if self._auth():
                mid = path[len("/models/"):]
                if mid in self.server.backends:
                    self._send_json(200, self.server.model_obj(mid))
                else:
                    self._no_model(mid)
            return
        self._error(404, f"Unknown request URL: GET {urlsplit(self.path).path}.",
                    code="unknown_url")

    def do_POST(self):                                         # noqa: N802
        self._status = 200
        if self._path() == "/chat/completions":
            return self._chat()
        if self._path() == "/completions":
            return self._chat(completion=True)
        if self._path() == "/audio/speech":
            return self._speech()
        if self._path() == "/audio/transcriptions":
            return self._transcription()
        self.close_connection = True                           # body left unread
        self._error(404, f"Unknown request URL: POST {urlsplit(self.path).path}.",
                    code="unknown_url")

    def _health(self) -> None:
        srv = self.server
        models = []
        for mid, b in srv.backends.items():
            m = {"id": mid, "ready": mid not in srv.load_errors, "loaded": srv.loaded.get(mid, False),
                 **model_kind(b)}
            if mid in srv.load_errors:
                m["error"] = srv.load_errors[mid]
            try:
                m.update(b.health())
            except Exception as e:                             # noqa: BLE001
                m["health_error"] = str(e)
            models.append(m)
        ok = all(m["ready"] for m in models)
        free = srv.cma_free()
        self._send_json(200 if ok else 503, {
            "status": "ok" if ok else "error", "version": VERSION, "models": models,
            "unavailable": [{"id": m, **u} for m, u in srv.unavailable.items()],
            "resident": srv.resident, "cma_free_mb": None if free is None else round(free, 1),
            "loads": srv.n_loads, "unloads": srv.n_unloads,
            "busy": srv.fpga.busy, "waiting": srv.fpga.waiting,
            "requests": srv.n_requests, "uptime_s": round(time.time() - srv.started, 1)})

    # ── chat completions (and a base model's text completions) ──

    def _chat(self, completion: bool = False) -> None:
        """POST /v1/chat/completions, or with `completion` /v1/completions."""
        srv = self.server
        t0 = time.monotonic()
        rec: Dict[str, Any] = {"model": "-", "stream": "-"}
        try:
            try:
                raw = self._read_body()
            except BackendError as e:
                return self._backend_error(e)
            if not self._auth():
                return
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return self._error(400, "We could not parse the JSON body of your request. "
                                   "(HINT: This likely means you aren't using your HTTP library "
                                   "correctly. The API expects a JSON payload.)")
            try:
                if completion:                                 # default: the first base model
                    req = parse_completion_request(body, srv.default_completion_model or srv.default_model)
                else:
                    req = parse_chat_request(body, srv.default_model)
            except BackendError as e:
                return self._backend_error(e)
            rec.update(model=req.model, stream=int(req.stream))
            backend = srv.backends.get(req.model)
            if backend is None:
                return self._no_model(req.model)
            if backend.speech:
                return self._error(400, f"The model '{req.model}' is a text-to-speech model: send "
                                   f"its input to /v1/audio/speech.", param="model",
                                   code="model_not_supported")
            if backend.transcription:
                return self._error(400, f"The model '{req.model}' is a speech-to-text model: send "
                                   f"audio to /v1/audio/transcriptions.", param="model",
                                   code="model_not_supported")
            if completion and not backend.completions:
                bases = [m for m, b in srv.backends.items() if b.completions]
                return self._error(400, f"The model '{req.model}' is a chat model: send its messages "
                                   f"to /v1/chat/completions ("
                                   + (f"/v1/completions serves {', '.join(bases)})." if bases else
                                      "no model served here takes /v1/completions)."),
                                   param="model", code="model_not_supported")
            if not getattr(backend, "accepts_images", False) and any(
                    m.get("parts") for m in req.messages):
                vlms = [m for m, b in srv.backends.items() if getattr(b, "accepts_images", False)]
                hint = (f"send them to {', '.join(vlms)}" if vlms else "no image model is served")
                i, j = next((i, j) for i, m in enumerate(req.messages)
                            for j, p in enumerate(m.get("parts") or []) if p["type"] == "image")
                return self._error(400, f"Invalid content part in messages[{i}].content[{j}]: the "
                                   f"model '{req.model}' does not accept images; {hint}.",
                                   param=f"messages.[{i}].content.[{j}]",
                                   code="images_not_supported")
            try:
                job = backend.prepare(req)
            except BackendError as e:
                return self._backend_error(e)
            except Exception as e:                             # noqa: BLE001
                traceback.print_exc()
                return self._error(500, f"Internal error in the '{req.model}' backend: {e}",
                                   "server_error", code="backend_error")
            cancel = CancelToken(self._peer_gone)
            if not self._acquire(cancel, rec, t0, req.model):
                return
            try:
                if not self._ensure_loaded(req.model, rec):
                    return
                gen = backend.generate(job, cancel)
                if req.stream:
                    self._stream(req, backend, gen, cancel, rec, t0)
                else:
                    self._complete(req, backend, gen, rec, t0)
            finally:
                srv.fpga.release()
        except (BrokenPipeError, ConnectionResetError):
            self._cancelled(rec, "client disconnected")
        finally:
            with srv.count_lock:
                srv.n_requests += 1
            self._log_request(rec, t0)

    def _acquire(self, cancel: CancelToken, rec: Dict[str, Any], t0: float, model: Optional[str] = None) -> bool:
        """Wait for the FPGA; False (and the response sent) when the request
        was cancelled, timed out or found the queue full.  `model`: the
        request's, for a chat answer's lend (_lend)."""
        srv = self.server
        got = srv.fpga.acquire(srv.queue_timeout, cancel.cancelled, tag=model)
        rec["queue_ms"] = (time.monotonic() - t0) * 1000.0
        if got == "cancelled":
            self._cancelled(rec, "cancelled while queued")
            return False
        if got != "ok":
            why = ("the queue is full" if got == "full" else
                   f"the request waited {srv.queue_timeout:.0f} s")
            self._error(503, f"The server is busy: the FPGA runs one request at a "
                        f"time and {why}. Retry later.", "server_error",
                        code="server_busy", headers={"Retry-After": "5"})
            return False
        return True

    def _ensure_loaded(self, mid: str, rec: Dict[str, Any]) -> bool:
        """Under the FPGA lock: make `mid` resident; False (503 sent) if it
        does not load."""
        srv = self.server
        srv.last_used[mid] = time.monotonic()
        if not srv.loaded.get(mid):
            try:
                rec["load_ms"] = srv.load_model(mid) * 1000.0
            except Exception as e:                             # noqa: BLE001
                log(f"error: loading '{mid}' failed: {e}")
                srv.load_errors[mid] = str(e)
                self._error(503, f"The model '{mid}' is not available: {e}",
                            "server_error", code="model_not_loaded")
                return False
        return True

    def _next(self, gen):
        try:
            return next(gen)
        except StopIteration:
            return Finish("stop")

    def _lend(self, mid: str, rec: Dict[str, Any]) -> None:
        """Between two tokens of a chat answer: the FPGA to a waiting speech or
        speech-to-text request on another model already loaded (so a client
        can speak the first sentence while the answer goes on), back to this
        answer when it is done.  Not to chat requests (an answer would stall
        for another's), nor to a model that must load first (a load may evict
        this one)."""
        srv = self.server
        if not srv.interleave or not srv.fpga.waiting:
            return

        def eligible(m):
            b = srv.backends.get(m)
            return m != mid and b is not None and (b.speech or b.transcription) and bool(srv.loaded.get(m))
        t = time.monotonic()
        if srv.fpga.lend(eligible):
            rec["lent"] = rec.get("lent", 0) + 1
            rec["lent_ms"] = rec.get("lent_ms", 0.0) + (time.monotonic() - t) * 1000.0

    def _base(self, req: ChatRequest, backend: Backend, obj: str) -> Dict[str, Any]:
        return {"id": self._cid, "object": obj, "created": self._created, "model": req.model,
                "system_fingerprint": backend.fingerprint}

    @staticmethod
    def _usage(fin: Finish) -> Dict[str, int]:
        return {"prompt_tokens": fin.prompt_tokens, "completion_tokens": fin.completion_tokens,
                "total_tokens": fin.prompt_tokens + fin.completion_tokens}

    @staticmethod
    def _info(fin: Finish) -> Dict[str, Any]:
        return {k: v for k, v in fin.info.items() if k not in ("log", "logprobs")}

    def _new_ids(self, req=None) -> None:
        self._cid = ("cmpl-" if req is not None and req.prompt is not None else "chatcmpl-") + \
            uuid.uuid4().hex[:24]
        self._created = int(time.time())

    def _complete(self, req, backend, gen, rec, t0) -> None:
        self._new_ids(req)
        parts, fin = [], None
        try:
            while fin is None:
                ev = self._next(gen)
                if isinstance(ev, Delta):
                    if "ttft_ms" not in rec:
                        rec["ttft_ms"] = (time.monotonic() - t0) * 1000.0
                    parts.append(ev.text)
                    self._lend(req.model, rec)
                else:
                    fin = ev
        except Cancelled:
            return self._cancelled(rec, "cancelled (client disconnected)")
        except BackendError as e:
            return self._backend_error(e)
        except Exception as e:                                 # noqa: BLE001
            traceback.print_exc()
            return self._error(500, f"Internal error in the '{req.model}' backend: {e}",
                               "server_error", code="backend_error")
        finally:
            gen.close()
        rec["fin"] = fin
        if req.prompt is not None:                             # /v1/completions
            resp = self._base(req, backend, "text_completion")
            text = (req.prompt if req.raw.get("echo") else "") + "".join(parts)
            resp["choices"] = [{"text": text, "index": 0, "logprobs": None,
                                "finish_reason": fin.reason}]
        else:
            resp = self._base(req, backend, "chat.completion")
            resp["choices"] = [{"index": 0,
                                "message": {"role": "assistant", "content": "".join(parts),
                                            "refusal": None},
                                "logprobs": fin.info.get("logprobs"), "finish_reason": fin.reason}]
        resp["usage"] = self._usage(fin)
        if fin.info:
            resp["kv260"] = self._info(fin)
        self._send_json(200, resp)

    def _write(self, data: bytes) -> None:
        if self._chunked:
            self.wfile.write(b"%X\r\n%s\r\n" % (len(data), data))
        else:
            self.wfile.write(data)
        self.wfile.flush()

    def _sse(self, obj: Any) -> None:
        self._write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")

    def _stream(self, req, backend, gen, cancel, rec, t0) -> None:
        self._new_ids(req)
        include_usage = bool(isinstance(req.raw.get("stream_options"), dict)
                             and req.raw["stream_options"].get("include_usage"))
        text_mode = req.prompt is not None                     # /v1/completions
        base = self._base(req, backend, "text_completion" if text_mode else "chat.completion.chunk")

        def chunk(delta, finish=None):
            if text_mode:                                      # delta: {"content": text} or {}
                ch = {"text": delta.get("content", ""), "index": 0, "logprobs": None,
                      "finish_reason": finish}
            else:
                ch = {"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}
            c = dict(base, choices=[ch])
            if include_usage:
                c["usage"] = None
            return c

        # the first event decides between an HTTP error and a 200 stream
        try:
            ev = self._next(gen)
        except Cancelled:
            gen.close()
            return self._cancelled(rec, "cancelled (client disconnected)")
        except BackendError as e:
            gen.close()
            return self._backend_error(e)
        except Exception as e:                                 # noqa: BLE001
            gen.close()
            traceback.print_exc()
            return self._error(500, f"Internal error in the '{req.model}' backend: {e}",
                               "server_error", code="backend_error")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self._chunked = self.request_version == "HTTP/1.1"
        if self._chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        fin = None
        try:
            if not text_mode:
                self._sse(chunk({"role": "assistant", "content": ""}))
            elif req.raw.get("echo") and req.prompt:
                self._sse(chunk({"content": req.prompt}))
            while True:
                if isinstance(ev, Finish):
                    fin = ev
                    break
                if ev.text:
                    if "ttft_ms" not in rec:
                        rec["ttft_ms"] = (time.monotonic() - t0) * 1000.0
                    self._sse(chunk({"content": ev.text}))
                self._lend(req.model, rec)
                ev = self._next(gen)
        except (BrokenPipeError, ConnectionResetError):
            cancel.cancel()
            return self._cancelled(rec, "cancelled (client disconnected)")
        except Cancelled:
            return self._cancelled(rec, "cancelled (client disconnected)")
        except Exception as e:                                 # noqa: BLE001
            traceback.print_exc()
            rec["result"] = f"error mid-stream: {e}"
            self._sse({"error": {"message": f"Internal error in the '{req.model}' backend: {e}",
                                 "type": "server_error", "param": None, "code": "backend_error"}})
            self._write(b"data: [DONE]\n\n")
            if self._chunked:
                self.wfile.write(b"0\r\n\r\n")
            return
        finally:
            gen.close()
        rec["fin"] = fin
        last = chunk({}, fin.reason)
        if fin.info:
            last["kv260"] = self._info(fin)
        self._sse(last)
        if include_usage:
            self._sse(dict(base, choices=[], usage=self._usage(fin)))
        self._write(b"data: [DONE]\n\n")
        if self._chunked:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    # ── text to speech ──

    def _speech(self) -> None:
        srv = self.server
        t0 = time.monotonic()
        rec: Dict[str, Any] = {"model": "-", "stream": "-"}
        try:
            try:
                raw = self._read_body()
            except BackendError as e:
                return self._backend_error(e)
            if not self._auth():
                return
            try:
                body = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return self._error(400, "We could not parse the JSON body of your request. "
                                   "(HINT: This likely means you aren't using your HTTP library "
                                   "correctly. The API expects a JSON payload.)")
            try:
                req = parse_speech_request(body, srv.default_speech_model)
            except BackendError as e:
                return self._backend_error(e)
            if req.model not in srv.backends and req.model in SPEECH_ALIASES and srv.default_speech_model:
                req.model = srv.default_speech_model
            rec.update(model=req.model, stream=f"{req.response_format}/{req.stream_format}")
            backend = srv.backends.get(req.model)
            if backend is None:
                return self._no_model(req.model)
            if not backend.speech:
                hint = (f"speech models: {', '.join(srv.speech_models)}" if srv.speech_models
                        else "no speech model is served")
                return self._error(400, f"The model '{req.model}' does not synthesize speech; "
                                   f"{hint}.", param="model", code="model_not_supported")
            if req.response_format in FFMPEG_ARGS and not srv.ffmpeg:
                return self._error(400, f"response_format '{req.response_format}' needs ffmpeg on "
                                   f"the server, which is not installed; use 'wav' or 'pcm'.",
                                   param="response_format", code="unsupported_format")
            try:
                job = backend.prepare_speech(req)
            except BackendError as e:
                return self._backend_error(e)
            except Exception as e:                             # noqa: BLE001
                traceback.print_exc()
                return self._error(500, f"Internal error in the '{req.model}' backend: {e}",
                                   "server_error", code="backend_error")
            cancel = CancelToken(self._peer_gone)
            if not self._acquire(cancel, rec, t0, req.model):
                return
            try:
                if not self._ensure_loaded(req.model, rec):
                    return
                self._speak(req, backend, job, cancel, rec, t0)
            finally:
                srv.fpga.release()
        except (BrokenPipeError, ConnectionResetError):
            self._cancelled(rec, "client disconnected")
        finally:
            with srv.count_lock:
                srv.n_requests += 1
            self._log_request(rec, t0)

    def _speak(self, req: SpeechRequest, backend: Backend, job: Any, cancel: CancelToken,
               rec: Dict[str, Any], t0: float) -> None:
        """Stream the synthesized audio: PCM pieces from backend.synthesize()
        -> (WAV header +) PCM, or ffmpeg's encoding; as the raw body or as
        speech.audio.delta SSE events."""
        gen = backend.synthesize(job, cancel)
        try:
            ev = self._next(gen)                  # early errors are still HTTP errors
        except Cancelled:
            gen.close()
            return self._cancelled(rec, "cancelled (client disconnected)")
        except BackendError as e:
            gen.close()
            return self._backend_error(e)
        except Exception as e:                                 # noqa: BLE001
            gen.close()
            traceback.print_exc()
            return self._error(500, f"Internal error in the '{req.model}' backend: {e}",
                               "server_error", code="backend_error")
        fmt, sse = req.response_format, req.stream_format == "sse"
        samples = getattr(job, "samples", None)
        rate = backend.sample_rate
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8" if sse else SPEECH_TYPES[fmt])
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Sample-Rate", str(rate))
        self._chunked = False
        if not sse and fmt in ("wav", "pcm") and samples is not None:
            self.send_header("Content-Length", str(2 * samples + (44 if fmt == "wav" else 0)))
        elif self.request_version == "HTTP/1.1":
            self._chunked = True
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        wlock = threading.Lock()

        def out(data: bytes) -> None:
            if not data:
                return
            with wlock:
                if "ttfa_ms" not in rec:
                    rec["ttfa_ms"] = (time.monotonic() - t0) * 1000.0
                if sse:
                    self._sse({"type": "speech.audio.delta", "audio": base64.b64encode(data).decode()})
                else:
                    self._write(data)

        enc = _Encoder(self.server.ffmpeg, fmt, rate, out) if fmt in FFMPEG_ARGS else None
        fin, n = None, 0
        try:
            if fmt == "wav":
                out(wav_header(samples, rate))
            while True:
                if isinstance(ev, Finish):
                    fin = ev
                    break
                n += len(ev) // 2
                if enc:
                    enc.feed(ev)
                else:
                    out(ev)
                ev = self._next(gen)
            if enc:
                enc.finish()
        except (BrokenPipeError, ConnectionResetError):
            cancel.cancel()
            return self._cancelled(rec, "cancelled (client disconnected)")
        except Cancelled:
            return self._cancelled(rec, "cancelled (client disconnected)")
        except Exception as e:                                 # noqa: BLE001
            traceback.print_exc()
            rec["result"] = f"error mid-stream: {e}"
            self.close_connection = True
            if sse:
                self._sse({"type": "error", "error": {
                    "message": f"Internal error in the '{req.model}' backend: {e}",
                    "type": "server_error", "param": None, "code": "backend_error"}})
            if self._chunked:
                self.wfile.write(b"0\r\n\r\n")
            return
        finally:
            gen.close()
            if enc:
                enc.close()
        rec["fin"] = fin
        rec["audio_s"] = n / rate if rate else 0.0
        if sse:
            self._sse({"type": "speech.audio.done", "usage": {
                "input_tokens": fin.prompt_tokens, "output_tokens": fin.completion_tokens,
                "total_tokens": fin.prompt_tokens + fin.completion_tokens}})
        if self._chunked:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    # ── speech to text ──

    def _transcription(self) -> None:
        srv = self.server
        t0 = time.monotonic()
        rec: Dict[str, Any] = {"model": "-", "stream": "-"}
        try:
            try:
                raw = self._read_body()
            except BackendError as e:
                return self._backend_error(e)
            if not self._auth():
                return
            try:
                req = parse_transcription_request(
                    parse_multipart(self.headers.get("Content-Type", ""), raw), srv.default_transcription_model)
            except BackendError as e:
                return self._backend_error(e)
            if (req.model not in srv.backends and req.model in TRANSCRIPTION_ALIASES
                    and srv.default_transcription_model):
                req.model = srv.default_transcription_model
            rec.update(model=req.model, stream=f"{req.response_format}/{int(req.stream)}")
            backend = srv.backends.get(req.model)
            if backend is None:
                return self._no_model(req.model)
            if not backend.transcription:
                hint = (f"speech-to-text models: {', '.join(srv.transcription_models)}"
                        if srv.transcription_models else "no speech-to-text model is served")
                return self._error(400, f"The model '{req.model}' does not transcribe audio; {hint}.",
                                   param="model", code="model_not_supported")
            try:
                job = backend.prepare_transcription(req)
            except BackendError as e:
                return self._backend_error(e)
            except Exception as e:                             # noqa: BLE001
                traceback.print_exc()
                return self._error(500, f"Internal error in the '{req.model}' backend: {e}",
                                   "server_error", code="backend_error")
            cancel = CancelToken(self._peer_gone)
            if not self._acquire(cancel, rec, t0, req.model):
                return
            try:
                if not self._ensure_loaded(req.model, rec):
                    return
                self._transcript(req, backend, job, cancel, rec, t0)
            finally:
                srv.fpga.release()
        except (BrokenPipeError, ConnectionResetError):
            self._cancelled(rec, "client disconnected")
        finally:
            with srv.count_lock:
                srv.n_requests += 1
            self._log_request(rec, t0)

    def _transcript(self, req: TranscriptionRequest, backend: Backend, job: Any, cancel: CancelToken,
                    rec: Dict[str, Any], t0: float) -> None:
        """Segments from backend.transcribe() -> the transcript in the requested
        format, or transcript.text.delta SSE events as they come."""
        gen = backend.transcribe(job, cancel)
        try:
            ev = self._next(gen)                  # early errors are still HTTP errors
        except Cancelled:
            gen.close()
            return self._cancelled(rec, "cancelled (client disconnected)")
        except BackendError as e:
            gen.close()
            return self._backend_error(e)
        except Exception as e:                                 # noqa: BLE001
            gen.close()
            traceback.print_exc()
            return self._error(500, f"Internal error in the '{req.model}' backend: {e}",
                               "server_error", code="backend_error")
        segments, fin = [], None
        if req.stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self._chunked = self.request_version == "HTTP/1.1"
            if self._chunked:
                self.send_header("Transfer-Encoding", "chunked")
            else:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
        try:
            while not isinstance(ev, Finish):
                if isinstance(ev, Segment):
                    segments.append(ev)
                    if req.stream and ev.text:
                        if "ttft_ms" not in rec:
                            rec["ttft_ms"] = (time.monotonic() - t0) * 1000.0
                        delta = ev.text if len([s for s in segments if s.text]) == 1 else " " + ev.text
                        self._sse({"type": "transcript.text.delta", "delta": delta})
                ev = self._next(gen)
            fin = ev
        except (BrokenPipeError, ConnectionResetError):
            cancel.cancel()
            return self._cancelled(rec, "cancelled (client disconnected)")
        except Cancelled:
            return self._cancelled(rec, "cancelled (client disconnected)")
        except Exception as e:                                 # noqa: BLE001
            traceback.print_exc()
            rec["result"] = f"error mid-transcription: {e}"
            if not req.stream:
                return self._error(500, f"Internal error in the '{req.model}' backend: {e}",
                                   "server_error", code="backend_error")
            self.close_connection = True
            self._sse({"type": "error", "error": {
                "message": f"Internal error in the '{req.model}' backend: {e}",
                "type": "server_error", "param": None, "code": "backend_error"}})
            if self._chunked:
                self.wfile.write(b"0\r\n\r\n")
            return
        finally:
            gen.close()
        rec["fin"] = fin
        audio_s = float(fin.info.get("audio_s", getattr(job, "audio_s", 0.0)) or 0.0)
        rec["audio_s"] = audio_s
        text = fin.info.get("text")
        if text is None:
            text = " ".join(s.text for s in segments if s.text)
        info = {k: v for k, v in fin.info.items() if k not in ("log", "text")}
        if req.stream:
            self._sse({"type": "transcript.text.done", "text": text,
                       "usage": {"type": "duration", "seconds": int(-(-audio_s // 1))}})
            if self._chunked:
                self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        ctype, body = transcript_body(req.response_format, text, segments, audio_s, info)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _log_request(self, rec: Dict[str, Any], t0: float) -> None:
        total = (time.monotonic() - t0) * 1000.0
        fin: Optional[Finish] = rec.get("fin")
        parts = [f"{self.client_address[0]} POST {urlsplit(self.path).path}",
                 str(getattr(self, "_status", 200)), f"model={rec['model']}", f"stream={rec['stream']}"]
        if fin is not None:
            parts += [f"prompt={fin.prompt_tokens}", f"completion={fin.completion_tokens}"]
            parts += [f"{k}={v}" for k, v in (fin.info.get("log") or {}).items()]
        if "queue_ms" in rec:
            parts.append(f"queue={rec['queue_ms']:.0f}ms")
        if "load_ms" in rec:
            parts.append(f"load={rec['load_ms']:.0f}ms")
        if "ttfa_ms" in rec:
            parts.append(f"ttfa={rec['ttfa_ms']:.0f}ms")
        if "audio_s" in rec:
            parts.append(f"audio={rec['audio_s']:.2f}s")
        if "ttft_ms" in rec:
            parts.append(f"ttft={rec['ttft_ms']:.0f}ms")
            gen_ms = total - rec["ttft_ms"] - rec.get("lent_ms", 0.0)      # the FPGA lent out is not generation
            if fin is not None and fin.completion_tokens > 1 and gen_ms > 0:
                parts.append(f"tok/s={(fin.completion_tokens - 1) / (gen_ms / 1000.0):.1f}")
        if rec.get("lent"):
            parts.append(f"lent={rec['lent']}/{rec['lent_ms']:.0f}ms")
        parts.append(f"total={total:.0f}ms")
        if fin is not None:
            parts.append(f"finish={fin.reason}")
        if rec.get("result"):
            parts.append(f"[{rec['result']}]")
        log(" ".join(parts))

    def _cancelled(self, rec: Dict[str, Any], what: str) -> None:
        rec["result"] = what
        self._status = 499                    # logged like nginx: client closed the request
        self.close_connection = True


# ── main ─────────────────────────────────────────────────────────────────────

class _Encoder:
    """ffmpeg as a pipe: s16le mono PCM in (feed() from the request thread),
    the encoded stream out (a reader thread hands it to `out`)."""

    def __init__(self, ffmpeg: str, fmt: str, rate: int, out):
        self.p = subprocess.Popen(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1",
             "-i", "pipe:0", *FFMPEG_ARGS[fmt], "pipe:1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.out, self.error = out, None
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self) -> None:
        try:
            while True:
                data = self.p.stdout.read1(65536)
                if not data:
                    return
                self.out(data)
        except Exception as e:                                 # noqa: BLE001  (client gone)
            self.error = e
            with contextlib.suppress(Exception):
                self.p.kill()

    def feed(self, pcm: bytes) -> None:
        if self.error:
            raise self.error
        try:
            self.p.stdin.write(pcm)
            self.p.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise self.error or RuntimeError(f"ffmpeg: {e}") from e

    def finish(self) -> None:
        self.p.stdin.close()
        self.t.join()
        rc = self.p.wait()
        if self.error:
            raise self.error
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with {rc}: {self.p.stderr.read().decode(errors='replace')[-300:]}")

    def close(self) -> None:
        if self.p.poll() is None:
            with contextlib.suppress(Exception):
                self.p.kill()
            self.p.wait()
        self.t.join(5)
        for f in (self.p.stdin, self.p.stdout, self.p.stderr):
            with contextlib.suppress(Exception):
                f.close()


def llm_engine(args, lib: str, weights: Optional[str]):
    """A SmolLM2 library (libsmollm2.so, libsmollm2_360m.so), or with
    --llm-fake a stand-in from tests/fake_llm.py (development without the
    FPGA: 'float' = the float reference model of SmolLM2-135M, exact and
    slow, needs numpy + the safetensors weights; 'scripted' = a fixed reply)."""
    if args.llm_fake:
        sys.path.insert(0, os.path.join(HERE, "tests"))
        import fake_llm
        if args.llm_fake == "float":
            return fake_llm.FloatModelEngine(context_size=args.llm_context)
        from hf_tokenizer import Tokenizer
        reply = Tokenizer(args.llm_tokenizer).encode(
            "This is the scripted fake of libsmollm2.so (kv260_chat_server.py --llm-fake scripted).")
        return fake_llm.ScriptedEngine(reply, context_size=args.llm_context, delay=args.echo_delay)
    from smollm2_backend import LibLlmEngine
    return LibLlmEngine(lib, weights)


def sampler_defaults(args):
    from sampler import SamplerParams
    return SamplerParams(temperature=args.llm_temperature, top_p=args.llm_top_p,
                         top_k=args.llm_top_k, repetition_penalty=args.llm_repetition_penalty,
                         dry_multiplier=args.llm_dry_multiplier, dry_base=args.llm_dry_base,
                         dry_allowed_length=args.llm_dry_allowed_length)


SMOLLM2_135M = ("smollm2", "smollm2-135m", "smollm2-135m-instruct")
SMOLLM2_360M = ("smollm2-360m", "smollm2-360m-instruct")
STORIES = ("stories15m",)
SMOLVLM = ("smolvlm", "smolvlm-256m-instruct")
MOONSHINE = ("moonshine", "moonshine-base", "moonshine-tiny")


# A served LLM (generate_llm_project.py's library) as a descriptor — deploy.py writes one
# per model (<dir>/models/<name>.json, --llm-model NAME=PATH); the legacy --llm-* /
# --llm-360m-* / --stories-* / --vlm-* groups make the same from their flags:
#   kind      "chat" (a chat template: Smollm2Backend), "text" (a base model:
#             StoriesBackend, /v1/completions), "vlm" (SmolvlmBackend)
#   lib, weights, tokenizer (its directory holds the template, llm_profile.py's files),
#   model_id (default: the library's llm_model_name()), cma_mb, reserve,
#   sampling (overrides of the --llm-* sampling defaults; a text model's own defaults),
#   template_kwargs (a chat model's template variables by default, e.g. Qwen3's
#             {"enable_thinking": false}; a request's chat_template_kwargs override them)
TEXT_SAMPLING = {"temperature": 0.8, "top_p": 0.9, "top_k": 0, "repetition_penalty": 1.0,
                 "dry_multiplier": 0.0}


def llm_backend(args, desc: dict, default_model_id: Optional[str] = None) -> Backend:
    """The backend of a descriptor (see above)."""
    from sampler import SamplerParams
    kind = desc.get("kind", "chat")
    if kind not in ("chat", "text", "vlm"):
        raise SystemExit(f"llm model kind {kind!r}: chat, text or vlm")
    common = dict(sampler_lib=args.llm_sampler_lib, loop_guard=not args.llm_no_loop_guard,
                  cma_mb=desc.get("cma_mb"), model_id=desc.get("model_id"))
    if kind == "text":
        from stories_backend import StoriesBackend
        return StoriesBackend(llm_engine(args, desc["lib"], desc.get("weights")), desc["tokenizer"],
                              defaults=SamplerParams(**{**TEXT_SAMPLING, **(desc.get("sampling") or {})}),
                              reserve=desc.get("reserve") or 128, **common)
    base = sampler_defaults(args)
    defaults = SamplerParams(**{**{k: getattr(base, k) for k in ("temperature", "top_p", "top_k",
                                                                 "repetition_penalty", "dry_multiplier",
                                                                 "dry_base", "dry_allowed_length")},
                                **(desc.get("sampling") or {})})
    kw = dict(common, defaults=defaults, dry_penalty_last_n=args.llm_dry_penalty_last_n,
              dry_sequence_breakers=tuple(json.loads(args.llm_dry_sequence_breakers)),
              context_size=args.llm_context, reserve=desc.get("reserve") or args.llm_reserve,
              repeat_last_n=args.llm_repeat_last_n, prefill_chunk=args.llm_prefill_chunk)
    if kind == "vlm":
        from smolvlm_backend import LibVlmEngine, SmolvlmBackend
        return SmolvlmBackend(LibVlmEngine(desc["lib"], desc.get("weights")), desc["tokenizer"], **kw)
    from smollm2_backend import Smollm2Backend
    return Smollm2Backend(llm_engine(args, desc["lib"], desc.get("weights")), desc["tokenizer"],
                          default_model_id=default_model_id, template_kwargs=desc.get("template_kwargs"), **kw)


def legacy_llm(args, name: str) -> Optional[Tuple[dict, Optional[str]]]:
    """(descriptor, default model id) of a backend name the flag groups define."""
    if name in SMOLLM2_135M:
        return (dict(kind="chat", lib=args.llm_lib, weights=args.llm_weights, tokenizer=args.llm_tokenizer,
                     cma_mb=args.llm_cma_mb, model_id=args.llm_model_id), None)
    if name in SMOLLM2_360M:
        return (dict(kind="chat", lib=args.llm_360m_lib, weights=args.llm_360m_weights,
                     tokenizer=args.llm_360m_tokenizer, cma_mb=args.llm_360m_cma_mb,
                     model_id=args.llm_360m_model_id), "smollm2-360m-instruct")
    if name in STORIES:
        return (dict(kind="text", lib=args.stories_lib, weights=args.stories_weights,
                     tokenizer=args.stories_tokenizer, cma_mb=args.stories_cma_mb,
                     model_id=args.stories_model_id, reserve=args.stories_reserve,
                     sampling={"temperature": args.stories_temperature, "top_p": args.stories_top_p}), None)
    if name in SMOLVLM:
        return (dict(kind="vlm", lib=args.vlm_lib, weights=args.vlm_weights, tokenizer=args.vlm_tokenizer,
                     cma_mb=args.vlm_cma_mb, model_id=args.vlm_model_id), None)
    return None


def llm_models(args) -> Dict[str, dict]:
    """--llm-model NAME=DESCRIPTOR.json -> {name: descriptor}."""
    out = {}
    for spec in args.llm_model or []:
        name, sep, path = spec.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--llm-model {spec!r}: NAME=DESCRIPTOR.json")
        with open(path) as f:
            out[name] = json.load(f)
    return out


def build_backends(args) -> Dict[str, Backend]:
    out: Dict[str, Backend] = {}
    described = llm_models(args)
    for name in args.backend or ["bert-squad"]:
        legacy = None if name in described else legacy_llm(args, name)
        if name in described:
            b = llm_backend(args, described[name])
        elif legacy is not None:
            b = llm_backend(args, *legacy)
        elif name == "echo":
            b: Backend = EchoBackend(delay=args.echo_delay)
        elif name == "bert-squad":
            from bert_squad_backend import BertSquadBackend, LibBertEngine
            b = BertSquadBackend(LibBertEngine(args.bert_lib, args.bert_weights), args.vocab,
                                 max_windows=args.max_windows, doc_stride=args.doc_stride,
                                 cma_mb=args.bert_cma_mb)
        elif name in ("piper", "piper-lessac-medium"):
            from piper_backend import LibTtsEngine, PiperBackend
            b = PiperBackend(LibTtsEngine(args.tts_lib, args.tts_weights), args.tts_weights,
                             cma_mb=args.tts_cma_mb, model_id=args.tts_model_id,
                             espeak_data=args.tts_espeak_data)
        elif name in MOONSHINE:
            from moonshine_backend import LibAsrEngine, MoonshineBackend
            b = MoonshineBackend(LibAsrEngine(args.asr_lib, args.asr_weights), args.asr_tokenizer,
                                 cma_mb=args.asr_cma_mb, model_id=args.asr_model_id,
                                 ffmpeg=args.ffmpeg or None, max_seconds=args.asr_max_seconds)
        else:
            raise SystemExit(f"unknown backend '{name}' (known: bert-squad, smollm2, "
                             f"smollm2-360m, smolvlm, piper, moonshine, stories15m, echo, and the "
                             f"--llm-model names)")
        if b.model_id in out:
            raise SystemExit(f"backend '{name}' serves model id '{b.model_id}', which another "
                             f"backend already serves (check the --llm-lib / --llm-360m-lib "
                             f"libraries and --*-model-id)")
        out[b.model_id] = b
    return out


def _first_existing(*paths: str) -> str:
    return next((p for p in paths if os.path.exists(p)), paths[0])


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--api-key", default=os.environ.get("KV260_CHAT_API_KEY"),
                    help="require 'Authorization: Bearer KEY' on /v1/* (env KV260_CHAT_API_KEY)")
    ap.add_argument("--api-key-file", default=None, help="read the API key from a file")
    ap.add_argument("--backend", action="append",
                    help="backend(s) to serve (default: bert-squad): bert-squad, smollm2, smollm2-360m, "
                         "smolvlm, stories15m, piper, moonshine, echo or a --llm-model name; the first "
                         "chat backend is the "
                         "default model of /v1/chat/completions, the first speech backend that of "
                         "/v1/audio/speech, the first speech-to-text backend that of "
                         "/v1/audio/transcriptions")
    ap.add_argument("--resident", choices=("auto", "one", "all"), default="auto",
                    help="which FPGA models stay loaded (see above; default auto)")
    ap.add_argument("--cma-margin-mb", type=float, default=32.0,
                    help="--resident auto: CmaFree to keep beyond a model's own need")
    ap.add_argument("--no-interleave", dest="interleave", action="store_false",
                    help="a chat answer keeps the FPGA to its end (by default it lends it between two "
                         "tokens to a waiting speech or speech-to-text request on a loaded model)")
    ap.add_argument("--bert-lib", default=os.path.join(HERE, "lib", "libbert_squad.so"))
    ap.add_argument("--bert-weights", default=None,
                    help="weights directory (holds weights/*.dat); default: the one the library was built for")
    ap.add_argument("--vocab", default=next((p for p in (
        os.path.join(HERE, "vocab.txt"),
        os.path.join(HERE, "..", "bert_squad", "assets", "vocab.txt")) if os.path.exists(p)),
        os.path.join(HERE, "vocab.txt")))
    ap.add_argument("--max-windows", type=int, default=8,
                    help="256-token windows per question at most (latency cap, ~0.3 s each)")
    ap.add_argument("--doc-stride", type=int, default=128)
    ap.add_argument("--bert-cma-mb", type=float, default=224.0,
                    help="CMA the BERT library holds (MB); deploy.py derives it from the generated "
                         "project's pool (int16 243, 8-bit 158)")
    ap.add_argument("--llm-model", action="append", metavar="NAME=DESCRIPTOR.json",
                    help="an LLM library to serve as backend NAME (list it in --backend too): a JSON "
                         "descriptor {kind: chat | text | vlm, lib, tokenizer, weights, model_id, "
                         "cma_mb, reserve, sampling} (deploy.py writes them; see llm_backend)")
    g = ap.add_argument_group("smollm2 (generative chat with SmolLM2-135M; the sampling and "
                              "context options apply to every chat / vlm model)")
    g.add_argument("--llm-lib", default=os.path.join(HERE, "lib", "libsmollm2.so"))
    g.add_argument("--llm-model-id", default=None,
                   help="model id to serve (default: the library's llm_model_name(), else "
                        "smollm2-135m-instruct)")
    g.add_argument("--llm-weights", default=None,
                   help="weights directory for llm_open(); default: the one the library was built for")
    g.add_argument("--llm-tokenizer", default=_first_existing(
        os.path.join(HERE, "smollm2", "tokenizer.json"),
        os.path.join(HERE, "assets", "smollm2-135m-instruct", "tokenizer.json")))
    g.add_argument("--llm-sampler-lib", default=None,
                   help="libsampler.so (default lib/libsampler.so; pure Python if it is missing)")
    g.add_argument("--llm-context", type=int, default=1024,
                   help="context size for trimming when the engine cannot report its own before it "
                        "is opened (--llm-fake's; the libraries report theirs: llm_context_size())")
    g.add_argument("--llm-reserve", type=int, default=256,
                   help="answer tokens to keep free when trimming the history (max_tokens if smaller)")
    g.add_argument("--llm-temperature", type=float, default=0.2, help="default temperature (0: greedy)")
    g.add_argument("--llm-top-p", type=float, default=0.9, help="default top_p")
    g.add_argument("--llm-top-k", type=int, default=50, help="default top_k (0: off)")
    g.add_argument("--llm-repetition-penalty", type=float, default=1.1, help="default (1: off)")
    g.add_argument("--llm-dry-multiplier", type=float, default=0.8,
                   help="default DRY multiplier (0: off) — penalises extending an already repeated run")
    g.add_argument("--llm-dry-base", type=float, default=1.75, help="default DRY base (growth per matched token)")
    g.add_argument("--llm-dry-allowed-length", type=int, default=2,
                   help="default DRY allowed length (repeats shorter than this are free)")
    g.add_argument("--llm-dry-penalty-last-n", type=int, default=-1,
                   help="DRY window in tokens of prompt + answer (-1: the whole context, 0: off)")
    g.add_argument("--llm-dry-sequence-breakers", default=json.dumps([":", "\"", "*"]),
                   help="JSON list of strings; a token containing one cuts a DRY match")
    g.add_argument("--llm-no-loop-guard", action="store_true",
                   help="do not stop answers that end in a verbatim repeated block")
    g.add_argument("--llm-repeat-last-n", type=int, default=64,
                   help="penalty window in tokens (0: off, -1: the whole context)")
    g.add_argument("--llm-prefill-chunk", type=int, default=0,
                   help="split prefills into calls of at most N tokens (cancellable between them); 0: one call")
    g.add_argument("--llm-cma-mb", type=float, default=330.0,
                   help="CMA the loaded model holds (MB), for --resident auto")
    g.add_argument("--llm-fake", choices=("float", "scripted"), default=None,
                   help="development without the FPGA: tests/fake_llm.py instead of the SmolLM2 "
                        "libraries")
    g = ap.add_argument_group("smollm2-360m (generative chat with SmolLM2-360M)")
    g.add_argument("--llm-360m-lib", default=os.path.join(HERE, "lib", "libsmollm2_360m.so"))
    g.add_argument("--llm-360m-model-id", default=None,
                   help="model id to serve (default: the library's llm_model_name(), else "
                        "smollm2-360m-instruct)")
    g.add_argument("--llm-360m-weights", default=None,
                   help="weights directory for llm_open(); default: the one the library was built for")
    g.add_argument("--llm-360m-tokenizer", default=_first_existing(
        os.path.join(HERE, "smollm2_360m", "tokenizer.json"),
        os.path.join(HERE, "assets", "smollm2-360m-instruct", "tokenizer.json")))
    g.add_argument("--llm-360m-cma-mb", type=float, default=775.0,
                   help="CMA the loaded model holds (MB), for --resident auto")
    g = ap.add_argument_group("stories15m (story writing with stories15M, a base model; its own "
                              "sampling defaults, the --llm-sampler-lib and loop guard apply)")
    g.add_argument("--stories-lib", default=os.path.join(HERE, "lib", "libstories15m.so"))
    g.add_argument("--stories-model-id", default=None,
                   help="model id to serve (default: the library's llm_model_name(), else stories15m)")
    g.add_argument("--stories-weights", default=None,
                   help="weights directory for llm_open(); default: the one the library was built for")
    g.add_argument("--stories-tokenizer", default=_first_existing(
        os.path.join(HERE, "stories15m", "tokenizer.json"),
        os.path.join(HERE, "assets", "stories15m", "tokenizer.json")))
    g.add_argument("--stories-temperature", type=float, default=0.8,
                   help="default temperature (0: greedy)")
    g.add_argument("--stories-top-p", type=float, default=0.9, help="default top_p")
    g.add_argument("--stories-reserve", type=int, default=128,
                   help="tokens of the 256-token context kept free for the continuation when a long "
                        "story is trimmed (max_tokens if smaller)")
    g.add_argument("--stories-cma-mb", type=float, default=50.0,
                   help="CMA the loaded model holds (MB), for --resident auto")
    g = ap.add_argument_group("smolvlm (chat about images; the llm sampling defaults apply)")
    g.add_argument("--vlm-lib", default=os.path.join(HERE, "lib", "libsmolvlm_256m.so"))
    g.add_argument("--vlm-weights", default=None,
                   help="weights directory for llm_open(); default: the one the library was built for")
    g.add_argument("--vlm-tokenizer", default=_first_existing(
        os.path.join(HERE, "smolvlm", "tokenizer.json"),
        os.path.join(HERE, "assets", "smolvlm-256m-instruct", "tokenizer.json")))
    g.add_argument("--vlm-model-id", default=None)
    g.add_argument("--vlm-cma-mb", type=float, default=550.0,
                   help="CMA the loaded model holds (MB), for --resident auto")
    g = ap.add_argument_group("piper (text to speech)")
    g.add_argument("--tts-lib", default=os.path.join(HERE, "lib", "libpiper_tts.so"))
    g.add_argument("--tts-weights", default="/root/piper_weights",
                   help="the voice directory: weights/*.dat of the library (with dp.dat), voice.json")
    g.add_argument("--tts-model-id", default=None, help="default: voice.json model (piper-lessac-medium)")
    g.add_argument("--tts-cma-mb", type=float, default=55.0, help="CMA the Piper library holds (MB)")
    g.add_argument("--tts-espeak-data", default=None, help="espeak-ng-data directory (default: the system's)")
    g.add_argument("--ffmpeg", default=shutil.which("ffmpeg"),
                   help="ffmpeg for mp3 / opus / aac / flac speech and for transcribing formats other "
                        "than WAV (default: from PATH; '' = none)")
    g = ap.add_argument_group("moonshine (speech to text)")
    g.add_argument("--asr-lib", default=os.path.join(HERE, "lib", "libmoonshine_base.so"),
                   help="libmoonshine_base.so (or libmoonshine_tiny.so)")
    g.add_argument("--asr-weights", default=None,
                   help="weights directory for asr_open(); default: the one the library was built for")
    g.add_argument("--asr-tokenizer", default=_first_existing(
        os.path.join(HERE, "moonshine", "tokenizer.json"),
        os.path.join(HERE, "..", "asr", "assets", "moonshine-base", "tokenizer.json")))
    g.add_argument("--asr-model-id", default=None,
                   help="default: from the library's name (libmoonshine_base.so -> moonshine-base)")
    g.add_argument("--asr-cma-mb", type=float, default=200.0, help="CMA the Moonshine library holds (MB)")
    g.add_argument("--asr-max-seconds", type=float, default=600.0,
                   help="the longest audio a request may send (seconds)")
    ap.add_argument("--max-body-mb", type=float, default=None,
                    help="request body limit (default 4 MB; 32 MB when an image or speech-to-text model "
                         "is served)")
    ap.add_argument("--queue-timeout", type=float, default=120.0,
                    help="seconds a request may wait for the FPGA before a 503")
    ap.add_argument("--max-queue", type=int, default=16, help="requests waiting at most")
    ap.add_argument("--echo-delay", type=float, default=0.0, help="seconds per echo word")
    args = ap.parse_args(argv)
    if args.api_key_file:
        with open(args.api_key_file) as f:
            args.api_key = f.read().strip()
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    backends = build_backends(args)
    max_body = (int(args.max_body_mb * (1 << 20)) if args.max_body_mb else
                MAX_UPLOAD if any(getattr(b, "accepts_images", False) or b.transcription
                                  for b in backends.values())
                else MAX_BODY)
    srv = ChatServer((args.host, args.port), backends, api_key=args.api_key,
                     queue_timeout=args.queue_timeout, max_queue=args.max_queue,
                     resident=args.resident, cma_margin_mb=args.cma_margin_mb, max_body=max_body,
                     ffmpeg=args.ffmpeg or None, interleave=args.interleave)
    try:
        srv.load_hosts()                       # a backend that fails here or in its startup
        srv.load_startup()                     # load is dropped; the others are served
    except Exception as e:                                     # noqa: BLE001
        traceback.print_exc()
        log(f"error: loading failed: {e}")
        srv.close_models()
        srv.server_close()
        return 1
    if not srv.backends:
        log(f"error: no model left to serve ({', '.join(srv.unavailable)} did not start)")
        srv.server_close()
        return 1

    # A handler runs in the main thread between any two bytecodes, also inside another
    # handler: a second SIGTERM (deploy.py --stop's pkill hit the server and its sudo,
    # which relays it) re-entered log() under its lock and hung the server.  The handler
    # takes no lock: it wakes a thread that logs and shuts the server down.
    stop_r, stop_w = os.pipe()

    def stopper():
        signum = os.read(stop_r, 1)[0]
        log(f"signal {signum}: shutting down")
        srv.shutdown()

    def stop(signum, _frame):
        os.write(stop_w, bytes([signum]))

    threading.Thread(target=stopper, name="stop", daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log(f"kv260-chat {VERSION} listening on http://{args.host}:{args.port}/v1  "
        f"models: {', '.join(m + ('' if srv.loaded[m] else ' (loads on request)') for m in srv.backends)}"
        + (f"  not available: {', '.join(srv.unavailable)}" if srv.unavailable else "")
        + f"  resident: {args.resident}  api key: {'required' if args.api_key else 'none'}")
    sd_notify("READY=1")
    try:
        srv.serve_forever(poll_interval=0.5)
    finally:
        sd_notify("STOPPING=1")
        srv.server_close()
        # let a running request finish before the model goes away
        if srv.fpga.acquire(60.0) != "ok":
            log("warning: a request is still running; closing anyway")
        srv.close_models()
        log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
