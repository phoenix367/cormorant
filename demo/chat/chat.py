#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
chat.py — a small OpenAI-compatible chat client (Python standard library
only) for the KV260 chat server; runs on a laptop or on the board.

  chat.py [--url http://kv260:8000/v1] [--api-key KEY] [--model M]
          [--doc FILE | --system TEXT] [--image FILE] [-q QUESTION] [--no-stream]
          [--max-tokens N] [--temperature T] [--timeout S] [--thinking | --no-thinking]
          [--audio] [--say TEXT] [--audio-out FILE.wav] [--player CMD|none]
          [--tts-model tts-1] [--voice V] [--speed S] [--no-banner]
          [--transcribe FILE] [--asr-model whisper-1]

An interactive session in a terminal opens with the CORMORANT banner and a
box naming the server and the model (--no-banner, or a terminal narrower
than 60 columns: one line instead).  Colors follow NO_COLOR.

Interactive commands:
  /doc FILE      use FILE as the document (the system message; bert-squad)
  /system TEXT   set the system message (/system alone clears it)
  /image FILE    attach an image (JPEG / PNG ...) to your next message (an
                 image model, e.g. smolvlm-256m-instruct); or end a message
                 with it: "What is in this image? /image photo.jpg"
  /model [M]     list the server's models / switch to M (the history is kept); a
                 text-to-speech model becomes the voice of /say and /audio, a
                 speech-to-text model the one /listen uses
  /audio [on|off]   read the answers aloud (text to speech on the server,
                 POST /v1/audio/speech; /audio alone toggles)
  /audio save FILE.wav   save the last audio
  /say [TEXT]    speak TEXT, or the last answer again (Ctrl-C stops the audio)
  /listen FILE   transcribe a recording and print the text (speech to text on
                 the server, POST /v1/audio/transcriptions: WAV, or mp3 / flac
                 / ... where the server has ffmpeg); nothing goes to the chat
  /thinking [on|off]   a reasoning model's thinking mode (qwen3-0.6b): it
                 reasons first, shown dimmed (/thinking alone toggles)
  /reset         forget the conversation (keeps the system message)
  /help, /quit

With -q the question is asked once and the answer printed (exit code 1 on
an error); with --audio it is also spoken.  --say TEXT only speaks TEXT;
--transcribe FILE only prints the transcript of FILE.
Environment: KV260_CHAT_URL, KV260_CHAT_API_KEY (or OPENAI_API_KEY),
KV260_CHAT_PLAYER.

Audio plays as it streams in: raw 16-bit PCM from the server piped into
the first player found — pw-play, paplay, aplay, ffplay or sox's play —
or --player "CMD" (reading raw s16le mono from stdin; {rate} is replaced
by the sample rate).  Without one it is played whole (afplay on macOS,
winsound on Windows) or saved to a WAV file whose path is printed;
--player none never plays.
"""

import argparse
import base64
import http.client
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave

try:
    import readline  # noqa: F401 — line editing and history for input()
except ImportError:                                           # pragma: no cover
    pass

COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
DIM, RST = ("\033[2m", "\033[0m") if COLOR else ("", "")

LOGO = (" ████  ███  ████  ██   ██  ███  ████   ███  ██  ██ ██████",
        "██    ██ ██ ██ ██ ███ ███ ██ ██ ██ ██ ██ ██ ███ ██   ██  ",
        "██    ██ ██ ████  ██ █ ██ ██ ██ ████  █████ ██ ███   ██  ",
        "██    ██ ██ ██ ██ ██   ██ ██ ██ ██ ██ ██ ██ ██  ██   ██  ",
        " ████  ███  ██ ██ ██   ██  ███  ██ ██ ██ ██ ██  ██   ██  ")
TAGLINE = "Cormorant chat · language models on the Kria KV260 FPGA"


def _rgb(r: int, g: int, b: int) -> str:
    """The foreground color escape: 24-bit where the terminal says so, else the 256-color cube."""
    if os.environ.get("COLORTERM", "") in ("truecolor", "24bit"):
        return f"\033[38;2;{r};{g};{b}m"
    return f"\033[38;5;{16 + 36 * round(r / 51) + 6 * round(g / 51) + round(b / 51)}m"


def _gradient(t: float):
    """teal -> blue -> violet, t in [0, 1]."""
    stops = ((45, 212, 191), (59, 130, 246), (139, 92, 246))
    i = min(int(t * 2), 1)
    f = t * 2 - i
    return tuple(round(a + (b - a) * f) for a, b in zip(stops[i], stops[i + 1], strict=True))


def print_banner(info, plain: str) -> None:
    """The CORMORANT logo and a box of ``info`` lines; ``plain`` (one line)
    when the terminal is narrower than the logo."""
    cols = shutil.get_terminal_size((80, 24)).columns
    width = len(LOGO[0])
    if cols < width + 3:
        print(f"{DIM}{plain}{RST}")
        return
    print()
    for row in LOGO:
        line = "".join((_rgb(*_gradient(x / (width - 1))) + ch if COLOR and ch != " " else ch)
                       for x, ch in enumerate(row))
        print(f"  {line}{RST}")
    inner = min(max(width, *(len(s) for s in info), len(TAGLINE) + 2), cols - 6)
    edge = _rgb(*_gradient(0.5)) if COLOR else ""
    clip = lambda s: s if len(s) <= inner else s[:inner - 1] + "…"         # noqa: E731
    print(f"  {edge}╭{'─' * (inner + 2)}╮{RST}")
    print(f"  {edge}│{RST} {clip('◆ ' + TAGLINE).ljust(inner)} {edge}│{RST}")
    for s in info:
        print(f"  {edge}│{RST} {DIM}{clip(s).ljust(inner)}{RST} {edge}│{RST}")
    print(f"  {edge}╰{'─' * (inner + 2)}╯{RST}")


class ApiError(Exception):
    pass


def call(args, path, body=None):
    """GET (body None) or POST JSON; returns the open response."""
    req = urllib.request.Request(args.url.rstrip("/") + path,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Accept": "text/event-stream, application/json"})
    if args.api_key:
        req.add_header("Authorization", f"Bearer {args.api_key}")
    try:
        return urllib.request.urlopen(req, timeout=args.timeout)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode())["error"]["message"]
        except Exception:                                      # noqa: BLE001
            msg = e.reason
        raise ApiError(f"HTTP {e.code}: {msg}") from None
    except urllib.error.URLError as e:
        raise ApiError(f"cannot reach {args.url}: {e.reason}") from None


def transcribe(args, path):
    """The transcript of an audio file (POST /audio/transcriptions, multipart)."""
    with open(os.path.expanduser(path), "rb") as f:
        data = f.read()
    boundary = "kv260-" + os.urandom(12).hex()
    head = "".join(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n"
                   for k, v in (("model", args.asr_model), ("response_format", "json")))
    name = os.path.basename(path).replace('"', "%22")
    body = (head + f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(args.url.rstrip("/") + "/audio/transcriptions", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    if args.api_key:
        req.add_header("Authorization", f"Bearer {args.api_key}")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            obj = json.load(r)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode())["error"]["message"]
        except Exception:                                      # noqa: BLE001
            msg = e.reason
        raise ApiError(f"HTTP {e.code}: {msg}") from None
    except urllib.error.URLError as e:
        raise ApiError(f"cannot reach {args.url}: {e.reason}") from None
    if args.verbose or sys.stdout.isatty():
        k = obj.get("kv260") or {}
        info = [f"{time.monotonic() - t0:.1f} s"]
        if k.get("audio_s"):
            info.append(f"{k['audio_s']:.1f} s of audio")
        if k.get("parts", 1) > 1:
            info.append(f"{k['parts']} parts")
        if k.get("rtf"):
            info.append(f"RTF {k['rtf']:.2f}")
        print(f"{DIM}[transcribed: {' · '.join(info)}]{RST}", file=sys.stderr)
    return obj.get("text", "")


def model_types(args):
    """{id: "chat" | "speech" | "transcription"} of the server's models, in its
    order (the kv260 extension of /v1/models; a server without it: every
    model a chat model).  The base models among them (kv260 "completions":
    stories15m) go to args.base_models."""
    with call(args, "/models") as r:
        data = json.load(r)["data"]
    args.base_models = {m["id"] for m in data if (m.get("kv260") or {}).get("completions")}
    return {m["id"]: (m.get("kv260") or {}).get("type", "chat") for m in data}


def base_model_note(name):
    return (f"{name} writes children's stories: type how one begins (\"Lily found a red ball.\") "
            f"or ask for one (\"Write a story about a cat\"); each message starts a new story, "
            f"\"continue\" goes on with the last one")


def models(args):
    return list(model_types(args))


KIND = {"speech": "text to speech", "transcription": "speech to text"}


def use_model(args, name, types):
    """Make `name` the model for what it does: a chat model answers, a speech
    model reads aloud (--tts-model), a speech-to-text model transcribes
    (--asr-model).  Returns a note for the user, or None."""
    kind = types.get(name, "chat")
    if kind == "speech":
        args.tts_model = name
        return (f"{name} is a text-to-speech model: /say and /audio use it"
                + (f"; answers come from {args.model}" if args.model else ""))
    if kind == "transcription":
        args.asr_model = name
        return (f"{name} is a speech-to-text model: /listen uses it"
                + (f"; answers come from {args.model}" if args.model else ""))
    args.model = name
    return base_model_note(name) if name in getattr(args, "base_models", ()) else None


def model_list(types, current):
    return ", ".join(m + (f" ({KIND[t]})" if t in KIND else "") for m, t in types.items()) + \
        f"; chatting with {current or '(no chat model)'}"


THINK, THOUGHT = "<think>", "</think>"


def without_reasoning(text):
    """An answer without a reasoning model's thinking: what goes back into the
    history (Qwen3's template drops it from earlier turns anyway, but not from
    an answer cut off while thinking, which would fill the context)."""
    return re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S).lstrip()


class Answer:
    """Prints an answer as it arrives, a reasoning model's thinking
    (<think> ... </think>: Qwen3) dimmed.  The end of a piece that may begin
    a tag waits for the next piece."""

    def __init__(self):
        self.inside, self.held = False, ""

    def write(self, piece):
        s, out, self.held = self.held + piece, [], ""
        while s:
            tag = THOUGHT if self.inside else THINK
            i = s.find(tag)
            if i < 0:
                k = next((k for k in range(min(len(tag) - 1, len(s)), 0, -1) if tag.startswith(s[-k:])), 0)
                out.append(s[:len(s) - k])
                self.held = s[len(s) - k:]
                break
            out.append(s[:i] + (tag + RST if self.inside else DIM + tag))
            self.inside, s = not self.inside, s[i + len(tag):]
        print("".join(out), end="", flush=True)

    def close(self):
        print(self.held + (RST if self.inside else ""), end="", flush=True)
        self.inside, self.held = False, ""


def ask(args, messages):
    """One completion; prints the answer as it arrives, returns its text."""
    body = {"model": args.model, "messages": messages, "stream": not args.no_stream}
    if args.max_tokens:
        body["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        body["temperature"] = args.temperature
    if args.thinking is not None:               # the chat template's variable (Qwen3; others ignore it)
        body["chat_template_kwargs"] = {"enable_thinking": args.thinking}
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}
    t0 = time.monotonic()
    text, extra, usage, finish = "", {}, {}, None
    out = Answer()
    try:
        with call(args, "/chat/completions", body) as r:
            if not body["stream"]:
                obj = json.load(r)
                ch = obj["choices"][0]
                text, finish = ch["message"]["content"] or "", ch["finish_reason"]
                extra, usage = obj.get("kv260") or {}, obj.get("usage") or {}
                out.write(text)
            else:
                for line in r:
                    line = line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise ApiError(chunk["error"]["message"])
                    for ch in chunk.get("choices") or []:
                        piece = (ch.get("delta") or {}).get("content")
                        if piece:
                            text += piece
                            out.write(piece)
                        finish = ch.get("finish_reason") or finish
                    extra = chunk.get("kv260") or extra
                    usage = chunk.get("usage") or usage
    finally:
        out.close()                             # never leave the terminal dimmed
    print()
    if args.verbose or sys.stdout.isatty():
        info = [f"{time.monotonic() - t0:.1f} s"]
        if "windows" in extra:
            info.append(f"{extra['windows']}/{extra.get('windows_total', extra['windows'])} window(s)")
        if extra.get("truncated"):
            info.append("document truncated: the server's --max-windows")
        if "confidence" in extra:
            info.append(f"confidence {extra['confidence']:.2f}")
        if extra.get("decode_tokens"):
            info.append(f"first token {extra.get('ttft_ms', 0) / 1000:.1f} s, {extra.get('decode_tok_s', 0):.1f} tok/s")
        if extra.get("trimmed_messages"):
            info.append(f"{extra['trimmed_messages']} oldest messages trimmed to fit the context")
        if usage:
            info.append(f"{usage.get('prompt_tokens')} + {usage.get('completion_tokens')} tokens")
        if finish and finish != "stop":
            info.append(f"finish {finish}")
        print(f"{DIM}[{' · '.join(info)}]{RST}")
    return text


# ── audio ────────────────────────────────────────────────────────────────────

# Players that take raw s16le mono PCM on stdin and start at the first byte.
PLAYERS = (("pw-play", "pw-play --rate {rate} --channels 1 --format s16 -"),
           ("paplay", "paplay --raw --rate={rate} --channels=1 --format=s16le"),
           ("aplay", "aplay -q -t raw -f S16_LE -r {rate} -c 1 -"),
           ("ffplay", "ffplay -nodisp -autoexit -loglevel quiet -f s16le -ar {rate} -ac 1 -i -"),
           ("play", "play -q -t raw -r {rate} -e signed -b 16 -c 1 -"))
MAX_SPEECH = 4096                           # characters per request (OpenAI's limit)


class Audio:
    """What was last spoken, for /audio save and /say."""

    def __init__(self):
        self.pcm, self.rate = b"", 0


def player_command(args, rate):
    """argv of the streaming player, or None (play whole / save instead)."""
    if args.player == "none":
        return None
    if args.player:
        return shlex.split(args.player.replace("{rate}", str(rate)))
    for name, tmpl in PLAYERS:
        if shutil.which(name):
            return shlex.split(tmpl.format(rate=rate))
    return None


def player_name(args):
    if args.player:
        return args.player.split()[0]
    return next((n for n, _ in PLAYERS if shutil.which(n)), None) or (
        "afplay" if shutil.which("afplay") else "winsound" if sys.platform == "win32" else "a WAV file")


def speech_text(text):
    """An answer as plain text to speak: a reasoning model's thinking, code
    blocks and markdown marks out, a period after a line without one (a
    heading, a list item: a pause), whitespace collapsed, at most MAX_SPEECH
    characters (cut at a sentence)."""
    text = re.sub(r"```.*?(```|$)", " ", without_reasoning(text), flags=re.S)
    text = re.sub(r"^[ \t]{0,3}(#{1,6}|>|[-*+]|\d+[.)])[ \t]+", "", text, flags=re.M)
    text = re.sub(r"(\*\*|__|\*|`|~~)", "", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    text = " ".join(ln if ln[-1] in ".!?:;,\"')" else ln + "." for ln in lines)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > MAX_SPEECH:
        cut = text[:MAX_SPEECH]
        end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        text = cut[:end + 1] if end > MAX_SPEECH // 2 else cut
    return text


def wav_bytes(pcm, rate):
    import io
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return b.getvalue()


def save_wav(path, pcm, rate):
    with open(os.path.expanduser(path), "wb") as f:
        f.write(wav_bytes(pcm, rate))


def play_whole(args, pcm, rate):
    """No streaming player: afplay (macOS), winsound (Windows), else a WAV
    file whose path is printed."""
    if args.player == "none":
        return
    if sys.platform == "win32":
        import winsound
        winsound.PlaySound(wav_bytes(pcm, rate), winsound.SND_MEMORY)
        return
    fd, path = tempfile.mkstemp(prefix="kv260_chat_", suffix=".wav")
    os.close(fd)
    save_wav(path, pcm, rate)
    if shutil.which("afplay"):
        try:
            subprocess.run(["afplay", path], check=False)
        finally:
            os.unlink(path)
    else:
        print(f"{DIM}(no audio player found — pw-play, paplay, aplay, ffplay, play; saved {path}){RST}")


def speak(args, text, audio):
    """Synthesize text on the server (POST /audio/speech, raw PCM) and play
    it while it streams in.  Ctrl-C stops it.  Keeps the audio in `audio`."""
    text = speech_text(text)
    if not text:
        return
    body = {"model": args.tts_model, "input": text, "voice": args.voice, "response_format": "pcm"}
    if args.speed:
        body["speed"] = args.speed
    t0 = time.monotonic()
    proc, pcm, first, rate, stopped, streamed = None, bytearray(), None, 24000, False, False
    try:
        r = call(args, "/audio/speech", body)
        rate = int(r.headers.get("X-Sample-Rate") or 24000)      # OpenAI's pcm: 24 kHz
        cmd = player_command(args, rate)
        if cmd:
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL)
                streamed = True
            except OSError as e:
                print(f"{DIM}(cannot start {cmd[0]}: {e}){RST}")
        with r:
            while True:
                data = r.read1(65536)
                if not data:
                    break
                if first is None:
                    first = time.monotonic() - t0
                pcm += data
                if proc:
                    try:
                        proc.stdin.write(data)
                        proc.stdin.flush()
                    except OSError:                   # the player quit: keep downloading
                        proc.kill()
                        proc.wait()
                        proc = None
        if proc:
            proc.stdin.close()
            proc.wait()                               # until it has played everything
        elif not streamed:
            play_whole(args, bytes(pcm), rate)
    except KeyboardInterrupt:
        stopped = True
        if proc:
            proc.kill()
            proc.wait()
    audio.pcm, audio.rate = bytes(pcm), rate
    if args.audio_out and pcm:
        save_wav(args.audio_out, audio.pcm, rate)
    if stopped:
        print(f"{DIM}(audio stopped){RST}")
    elif args.verbose or sys.stdout.isatty():
        info = [f"audio {len(pcm) / 2 / rate:.1f} s"]
        if first is not None:
            info.append(f"first sound {first:.1f} s")
        info.append(f"{time.monotonic() - t0:.1f} s")
        if args.audio_out:
            info.append(f"saved {args.audio_out}")
        print(f"{DIM}[{' · '.join(info)}]{RST}")


def read_file(path):
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        return f.read().strip()


IMAGE_TYPES = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".gif": "gif", ".webp": "webp",
               ".bmp": "bmp"}


def image_part(path):
    """An OpenAI image_url content part holding the file as a data URL."""
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return {"type": "image_url",
            "image_url": {"url": f"data:image/{IMAGE_TYPES.get(ext, 'jpeg')};base64,{data}"}}


def image_path(arg):
    """A path typed after /image: quotes stripped, ~ expanded (spaces kept)."""
    arg = arg.strip()
    if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in "'\"":
        arg = arg[1:-1]
    return os.path.expanduser(arg)


def split_image(line):
    """(text, path or None, error): a message ending in "/image PATH"."""
    i = line.rfind("/image ")
    if i < 0 or (i and not line[i - 1].isspace()):
        return line, None, None
    path = image_path(line[i + len("/image "):])
    if not os.path.isfile(path):
        return line, None, f"no such file: {path!r}"
    return line[:i].rstrip(), path, None


def user_message(text, image=None):
    if not image:
        return {"role": "user", "content": text}
    return {"role": "user", "content": [image_part(image), {"type": "text", "text": text}]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("KV260_CHAT_URL", "http://localhost:8000/v1"))
    ap.add_argument("--api-key", default=os.environ.get("KV260_CHAT_API_KEY")
                    or os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--model", default=None, help="default: the server's first model")
    ap.add_argument("--doc", help="document file (sent as the system message)")
    ap.add_argument("--system", help="system message")
    ap.add_argument("--image", help="an image for the first question (an image model)")
    ap.add_argument("-q", "--question", help="ask once and exit")
    ap.add_argument("--no-stream", action="store_true")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None,
                    help="a reasoning model's thinking mode (qwen3-0.6b): it reasons first, shown dimmed; "
                         "--no-thinking: off (default: the server's, off)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print timing / token info")
    g = ap.add_argument_group("audio (text to speech on the server)")
    g.add_argument("--audio", action="store_true", help="read the answers aloud (/audio)")
    g.add_argument("--say", metavar="TEXT", help="speak TEXT and exit (no chat)")
    g.add_argument("--audio-out", metavar="FILE.wav", help="also save the (last) audio as a WAV file")
    g.add_argument("--player", default=os.environ.get("KV260_CHAT_PLAYER"),
                   help='command playing raw s16le mono PCM from stdin, {rate} = the sample rate '
                        '(default: pw-play, paplay, aplay, ffplay or play); "none": never play')
    g.add_argument("--tts-model", default="tts-1", help="speech model (default tts-1: the server's)")
    g.add_argument("--voice", default="alloy", help="voice name (the server may have only one)")
    g.add_argument("--speed", type=float, help="speech speed, 0.25 .. 4")
    g = ap.add_argument_group("speech to text on the server")
    g.add_argument("--transcribe", metavar="FILE", help="print the transcript of an audio file and exit")
    g.add_argument("--asr-model", default="whisper-1",
                   help="speech-to-text model (default whisper-1: the server's)")
    ap.add_argument("--no-banner", action="store_true",
                    help="no CORMORANT banner at the start of an interactive session")
    args = ap.parse_args(argv)
    audio = Audio()

    if args.transcribe is not None:
        try:
            print(transcribe(args, args.transcribe))
            return 0
        except (ApiError, OSError, http.client.HTTPException, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    if args.say is not None:
        try:
            speak(args, args.say, audio)
            return 0
        except (ApiError, OSError, http.client.HTTPException, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    try:
        system = read_file(args.doc) if args.doc else args.system
        try:
            types = model_types(args)
        except ApiError:
            if not args.model:
                raise
            types = {}                          # --model given: start without the list
    except (ApiError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    chat_models = [m for m, t in types.items() if t == "chat"]
    note = None
    if args.model and types.get(args.model, "chat") != "chat":
        wanted, args.model = args.model, (chat_models[0] if chat_models else None)
        note = use_model(args, wanted, types)
    elif not args.model:
        args.model = chat_models[0] if chat_models else None
    if note is None and args.model in getattr(args, "base_models", ()):
        note = base_model_note(args.model)
    history = []

    def convo():
        return ([{"role": "system", "content": system}] if system else []) + history

    if args.question:
        if not args.model:
            print("error: the server serves no chat model", file=sys.stderr)
            return 1
        try:
            answer = ask(args, convo() + [user_message(args.question, args.image)])
            if args.audio or args.audio_out:
                speak(args, answer, audio)
            return 0
        except (ApiError, OSError, http.client.HTTPException, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    pending_image = args.image
    tty = sys.stdin.isatty()
    plain = (f"{args.url} · model {args.model or '(no chat model)'}"
             f"{' · document ' + str(len(system.split())) + ' words' if system else ''}"
             f"{' · answers read aloud' if args.audio else ''}"
             f"{'' if args.thinking is None else ' · thinking ' + ('on' if args.thinking else 'off')}"
             f" · /help for commands")
    if tty and sys.stdout.isatty() and not args.no_banner:
        print_banner([f"server  {args.url}", f"model   {args.model or '(no chat model)'}"]
                     + ([f"doc     {len(system.split())} words"] if system else [])
                     + (["audio   answers read aloud"] if args.audio else [])
                     + ([] if args.thinking is None else [f"think   {'on' if args.thinking else 'off'}"])
                     + ["", "/help for commands · /quit to exit"], plain)
    else:
        print(f"{DIM}{plain}{RST}")
    if note:
        print(f"{DIM}({note}){RST}")
    while True:
        try:
            line = input("> " if tty else "").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not tty and line:
            print(f"> {line}")                  # scripted session: echo the input
        if not line:
            continue
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()
        try:
            if cmd in ("/quit", "/exit"):
                return 0
            elif cmd == "/help":
                print(__doc__[__doc__.index("Interactive"):__doc__.index("With -q")].rstrip())
            elif cmd == "/reset":
                history.clear()
                print(f"{DIM}(conversation cleared){RST}")
            elif cmd == "/system":
                system = arg or None
                print(f"{DIM}(system message {'set' if system else 'cleared'}){RST}")
            elif cmd == "/doc":
                system = read_file(arg)
                history.clear()
                print(f"{DIM}(document: {arg}, {len(system.split())} words; conversation cleared){RST}")
            elif cmd == "/image":
                path = image_path(arg)
                if not os.path.isfile(path):
                    print(f"{DIM}no such file: {path!r}{RST}")
                else:
                    pending_image = path
                    print(f"{DIM}(image {path} goes with your next message){RST}")
            elif cmd == "/model":
                types = model_types(args)
                if arg:
                    note = use_model(args, arg, types)
                    if note:
                        print(f"{DIM}({note}){RST}")
                print(f"{DIM}models: {model_list(types, args.model)}{RST}")
            elif cmd == "/audio":
                sub, _, rest = arg.partition(" ")
                if sub == "save":
                    if not audio.pcm:
                        print(f"{DIM}no audio yet (/say or /audio on){RST}")
                    elif not rest.strip():
                        print(f"{DIM}usage: /audio save FILE.wav{RST}")
                    else:
                        save_wav(image_path(rest), audio.pcm, audio.rate)
                        print(f"{DIM}(saved {len(audio.pcm) / 2 / audio.rate:.1f} s to "
                              f"{image_path(rest)}){RST}")
                    continue
                if sub not in ("", "on", "off"):
                    print(f"{DIM}usage: /audio [on|off] | /audio save FILE.wav{RST}")
                    continue
                args.audio = (not args.audio) if not sub else sub == "on"
                print(f"{DIM}(answers {'read aloud: ' + args.tts_model + ' via ' + player_name(args) if args.audio else 'not read aloud'}){RST}")
            elif cmd == "/thinking":
                if arg not in ("", "on", "off"):
                    print(f"{DIM}usage: /thinking [on|off]{RST}")
                    continue
                args.thinking = (not args.thinking) if not arg else arg == "on"
                state = "on: a reasoning model (qwen3-0.6b) reasons first, shown dimmed" if args.thinking else "off"
                print(f"{DIM}(thinking {state}){RST}")
            elif cmd == "/say":
                text = arg or next((m["content"] for m in reversed(history)
                                    if m["role"] == "assistant"), "")
                if not text:
                    print(f"{DIM}nothing to say yet (/say TEXT){RST}")
                else:
                    speak(args, text, audio)
            elif cmd == "/listen":
                path = image_path(arg)
                if not arg:
                    print(f"{DIM}usage: /listen FILE (a recording to transcribe){RST}")
                    continue
                if not os.path.isfile(path):
                    print(f"{DIM}no such file: {path!r}{RST}")
                    continue
                text = transcribe(args, path).strip()
                print(text if text else f"{DIM}(nothing heard in {path}){RST}")
            elif cmd.startswith("/"):
                print(f"{DIM}unknown command {cmd} (/help){RST}")
            else:
                text, path, err = split_image(line)
                if err:
                    print(f"{DIM}{err} (nothing sent){RST}")
                    continue
                if path:
                    pending_image = path
                    if not text:
                        print(f"{DIM}(image {path} goes with your next message){RST}")
                        continue
                if not args.model:
                    print(f"{DIM}(the server serves no chat model; /listen FILE transcribes, "
                          f"/say TEXT speaks){RST}")
                    continue
                history.append(user_message(text, pending_image))
                pending_image = None
                history.append({"role": "assistant", "content": without_reasoning(ask(args, convo()))})
                if args.audio:
                    try:
                        speak(args, history[-1]["content"], audio)
                    except ApiError as e:            # the answer stays in the history
                        print(f"{DIM}(audio: {e}){RST}")
        except ApiError as e:
            if history and history[-1]["role"] == "user":
                history.pop()
            print(f"error: {e}")
        except (OSError, http.client.HTTPException, ValueError) as e:
            if history and history[-1]["role"] == "user":
                history.pop()
            print(f"error: {e!r}")


if __name__ == "__main__":
    sys.exit(main())
