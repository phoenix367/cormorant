#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
deploy.py — install and start the KV260 chat server on the board (run on the
host with inference-scheduler/.venv/bin/python).

  project  -> demo/bert_squad/scripts/generate_project.py (only when the
              generated project is missing or predates libbert_squad.so;
              --regenerate forces it)
  weights  -> remote weights_dir: only files whose size or SHA-1 changed
  build    -> project sources to <dir>/project, cmake + make bert_squad,
              <dir>/lib/libbert_squad.so (skipped when the sources and the
              cmake options are unchanged since the last build)
  vocab    -> BERT's vocab.txt (the BERT config's inputs.vocab), downloaded
              first when missing (demo/bert_squad/scripts/fetch_assets.py)
  server   -> kv260_chat_server.py, chat_backend.py, bert_squad_backend.py,
              squad_text.py, chat.py, vocab.txt, and the LLM side
              (smollm2_backend.py, stories_backend.py, smolvlm_backend.py,
              hf_tokenizer.py, chat_template.py, llm_profile.py, sampler.py,
              src/sampler.{c,h}; each served model's tokenizer.json and the
              files beside it -> <dir>/<tag>/, its descriptor ->
              <dir>/models/<name>.json; moonshine's tokenizer -> <dir>/moonshine/), the piper
              side (piper_backend.py, piper_phonemize.py, piper_vits.py) and the
              moonshine side (moonshine_backend.py, speech_input.py) to <dir>
  sampler  -> cc -O2 -shared -fPIC src/sampler.c -> <dir>/lib/libsampler.so
              (skipped when unchanged; without it the server samples in Python)
  fpga     -> the bitstream the board runs, as a bundle the unit can load by
              itself (fpga_load.py; inference-scheduler/src/bitstream/bundle.py:
              the .bin, the overlay, the xclbin, the port widths) from
              fpga.bitstream_config (default
              inference-scheduler/bitstream_config_kv260.json) -> <dir>/fpga;
              stops when that config names another bitstream than the board
              runs; skipped when the board's bundle is that bitstream's
  rpu      -> with rpu.enabled (or --rpu BSP_DIR): the Cortex-R5 firmware built
              against the bitstream's BSP (inference-scheduler/rpu_board.py,
              tools/rpu/), uploaded with its two overlays and its start / stop
              scripts to <dir>/rpu; the unit starts it before the server
              (remoteproc): the libraries the server loads then attach by
              themselves and each entry follows its INFERENCE_RPU_RECOMMENDED
              (doc/plans/RPU_PLAN.md §9).  The firmware stops with the server.
  unit     -> /etc/systemd/system/kv260-chat.service, not enabled: the server
              never starts at boot, only by hand — `systemctl start kv260-chat`
              on the board or `deploy.py --start` (logs: journalctl -u
              kv260-chat).  Before the server it runs fpga_load.py (the FPGA
              must be free; the bundle's bitstream is loaded unless it runs —
              after a boot the board runs the starter-kit design), the R5
              firmware's start and the CMA clean-up; the server tells systemd
              when its models are loaded (Type=notify)
  start    -> systemctl start kv260-chat (or, with server.launcher = "nohup", a
              detached process); then waits for GET /health from the host

After a boot the board runs the starter-kit design: a deploy first loads the
last deploy's bundle (fpga_load.py), so its preflight finds the kernels.

The generative backends need their libraries on the board, built by
scripts/llm_board.py (not by this script): smollm2 (SmolLM2-135M) at
smollm2.lib (default <dir>/lib/libsmollm2.so), smollm2-360m at
smollm2_360m.lib (default <dir>/lib/libsmollm2_360m.so), smolvlm at
smolvlm.lib (default <dir>/lib/libsmolvlm_256m.so), stories15m at
stories15m.lib (default <dir>/lib/libstories15m.so); preflight reports whether
they are there.  The smollm2 block's sampling defaults apply to the first
three; the stories15m block has its own (temperature 0.8, top_p 0.9, reserve
128 of its 256-token context).
The piper backend (text to speech, POST /v1/audio/speech) needs
libpiper_tts.so (piper.lib, default <dir>/lib/libpiper_tts.so) and its voice
directory (piper.weights_dir, default /root/piper_weights: weights/*.dat,
voice.json), both installed by demo/tts/scripts/tts_board.py
--install-only, plus numpy and libespeak-ng1 on the board (ffmpeg for mp3 /
opus / aac / flac).  The moonshine backend (speech to text, POST
/v1/audio/transcriptions) needs libmoonshine_base.so (moonshine.lib, default
<dir>/lib/libmoonshine_base.so) and its weights (moonshine.weights_dir,
default /root/moonshine_base_weights), both installed by
demo/asr/scripts/asr_board.py --install-only, the tokenizer.json of the
checkpoint on the host (moonshine.tokenizer), numpy on the board (ffmpeg for
audio other than WAV).

The board lock (flock on board_lock) is held while deploying and by
--start.  The running server owns the FPGA: other board jobs must wait until
`deploy.py --stop`.  A start on the board (systemctl) takes no lock; the unit
then refuses to start while another process holds the FPGA.  With --hold,
deploy.py keeps the lock after starting, follows the server log and stops the
server (releasing the lock) on Ctrl-C / SIGTERM.  --no-start installs
everything but leaves the server stopped; --uninstall stops it and removes
the unit (the files in <dir> stay).

usage:  deploy.py [--config chat_config.json] [--regenerate] [--rebuild]
                  [--hold | --no-start] [--no-lock] [--board-lock FILE]
                  [--check-only] [-v]
        deploy.py --start | --stop | --status | --uninstall
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shlex
import signal
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional

CHAT = Path(__file__).resolve().parent
CPU_PD_RULE = CHAT.parent.parent / "board" / "kv260" / "kv260-no-cpu-powerdown.conf"   # CHAT_PLAN §18
DEMO = CHAT.parent
BERT_SCRIPTS = DEMO / "bert_squad" / "scripts"
if str(BERT_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(BERT_SCRIPTS))

import _common as bert_common                                   # noqa: E402  (+ scheduler path)
from deploy_and_run import board_lock, lock_path, sync_weights  # noqa: E402
from src.remote import (RemoteSession, _bold, _dim, _green, _red,  # noqa: E402
                        _yellow, check_prerequisites)

CONFIG = CHAT / "chat_config.json"
EXAMPLE = CHAT / "chat_config.json.example"
UNIT = "kv260-chat"
RPU_MARK = "/run/kv260-chat-rpu"           # rpu_up.sh started the R5 firmware (tmpfs: gone after a boot)
SERVER_FILES = [CHAT / "kv260_chat_server.py", CHAT / "chat_backend.py",
                CHAT / "bert_squad_backend.py", CHAT / "chat.py", BERT_SCRIPTS / "squad_text.py",
                CHAT / "smollm2_backend.py",
                CHAT / "chat_template.py", CHAT / "llm_profile.py", CHAT / "hf_tokenizer.py",
                CHAT / "sampler.py", CHAT / "smolvlm_backend.py", CHAT / "idefics3.py",
                CHAT / "vlm_image.py", CHAT / "piper_backend.py", CHAT / "piper_phonemize.py",
                DEMO / "tts" / "scripts" / "piper_vits.py", CHAT / "moonshine_backend.py",
                CHAT / "speech_input.py", CHAT / "fpga_load.py", CHAT / "stories_backend.py"]
SAMPLER_SRC = [CHAT / "src" / "sampler.c", CHAT / "src" / "sampler.h"]


def step(name: str, ok: bool, t0: float, msg: str = "") -> bool:
    tag = _green("OK") if ok else _red("FAIL")
    print(f"  {name:<8} -> {tag:<13} {time.monotonic() - t0:6.1f}s" + (f"  {msg}" if msg else ""),
          flush=True)
    return ok


def tail(text: str, n: int = 25) -> None:
    lines = (text or "").rstrip().splitlines()
    for ln in (["..."] + lines[-n:]) if len(lines) > n else lines:
        print(_dim(f"      {ln}"))


# ── configuration ────────────────────────────────────────────────────────────

def chat_path(value: str) -> Path:
    p = Path(os.path.expanduser(value))
    return p if p.is_absolute() else CHAT / p


def load_config(path: Optional[str]) -> dict:
    p = Path(path) if path else CONFIG
    if not p.exists():
        print(f"\nERROR: {p} not found.\n\n  cp '{EXAMPLE}' '{p}'\n  $EDITOR '{p}'\n\n"
              f"The BERT-SQuAD demo config it points at (bert_squad_config) supplies ssh, the\n"
              f"UIO devices, the weights directory and the board lock; see {CHAT / 'doc' / 'DEPLOY.md'}.\n",
              file=sys.stderr)
        sys.exit(2)
    cfg = json.loads(p.read_text())
    # the BERT project, its config's platform block and the scheduler follow the server's platform
    bert_common.set_platform(cfg.get("platform") or "kv260")
    bpath = chat_path(cfg.get("bert_squad_config", "../bert_squad/bert_squad_config.json"))
    cfg["_bert_path"] = str(bpath)
    bcfg = bert_common.load_config(str(bpath))
    cfg["_bert"] = bcfg
    cfg["ssh"] = cfg.get("ssh") or bcfg["ssh"]
    rem = cfg.setdefault("remote", {})
    rem.setdefault("dir", "/root/kv260_chat")
    rem["weights_dir"] = rem.get("weights_dir") or bcfg["remote"]["weights_dir"]
    srv = cfg.setdefault("server", {})
    for k, v in (("host", "0.0.0.0"), ("port", 8000), ("api_key", None), ("backends", ["bert-squad"]),
                 ("max_windows", 8), ("doc_stride", 128), ("queue_timeout", 120), ("max_queue", 16),
                 ("launcher", "systemd"), ("env", {}), ("resident", "auto"), ("bert_cma_mb", None)):
        srv.setdefault(k, v)
    # the platform of the bitstream the server runs (platforms/<name>.json): kv260 (int16) or
    # kv260_i8 (the 8-bit configuration, doc/plans/INT8_PLAN.md); it names the kernels the
    # preflight looks for, and every served library must be built for it
    cfg.setdefault("platform", "kv260")
    fpga = cfg.setdefault("fpga", {})
    fpga.setdefault("bitstream_config", "../../inference-scheduler/bitstream_config_kv260.json")
    if fpga["bitstream_config"]:
        fpga["bitstream_config"] = str(chat_path(fpga["bitstream_config"]))
    rpu = cfg.setdefault("rpu", {})
    for k, v in (("enabled", False), ("bsp_dir", None), ("firmware", "rpu_firmware.elf")):
        rpu.setdefault(k, v)
    if rpu.get("bsp_dir"):
        rpu["bsp_dir"] = str(chat_path(rpu["bsp_dir"]))
    llm = cfg.setdefault("smollm2", {})
    for k, v in (("lib", None), ("weights_dir", None),
                 ("tokenizer", "assets/smollm2-135m-instruct/tokenizer.json"), ("context", 1024),
                 ("reserve", 256), ("temperature", 0.2), ("top_p", 0.9), ("top_k", 50),
                 ("repetition_penalty", 1.1), ("cma_mb", 330), ("dry_multiplier", 0.8),
                 ("dry_base", 1.75), ("dry_allowed_length", 2), ("dry_penalty_last_n", -1),
                 ("dry_sequence_breakers", [":", "\"", "*"]), ("loop_guard", True)):
        if llm.get(k) is None:
            llm[k] = v
    if not llm["lib"]:
        llm["lib"] = f"{rem['dir']}/lib/libsmollm2.so"
    l360 = cfg.setdefault("smollm2_360m", {})
    for k, v in (("lib", None), ("weights_dir", None), ("model_id", None), ("cma_mb", 775),
                 ("tokenizer", "assets/smollm2-360m-instruct/tokenizer.json")):
        if l360.get(k) is None:
            l360[k] = v
    if not l360["lib"]:
        l360["lib"] = f"{rem['dir']}/lib/libsmollm2_360m.so"
    vlm = cfg.setdefault("smolvlm", {})
    for k, v in (("lib", None), ("weights_dir", None), ("model_id", None), ("cma_mb", 550),
                 ("tokenizer", "assets/smolvlm-256m-instruct/tokenizer.json")):
        if vlm.get(k) is None:
            vlm[k] = v
    if not vlm["lib"]:
        vlm["lib"] = f"{rem['dir']}/lib/libsmolvlm_256m.so"
    sto = cfg.setdefault("stories15m", {})
    for k, v in (("lib", None), ("weights_dir", None), ("model_id", None), ("cma_mb", 50),
                 ("tokenizer", "assets/stories15m/tokenizer.json"), ("temperature", 0.8),
                 ("top_p", 0.9), ("reserve", 128)):
        if sto.get(k) is None:
            sto[k] = v
    if not sto["lib"]:
        sto["lib"] = f"{rem['dir']}/lib/libstories15m.so"
    tts = cfg.setdefault("piper", {})
    for k, v in (("lib", None), ("weights_dir", "/root/piper_weights"), ("model_id", None), ("cma_mb", 55)):
        if tts.get(k) is None:
            tts[k] = v
    if not tts["lib"]:
        tts["lib"] = f"{rem['dir']}/lib/libpiper_tts.so"
    asr = cfg.setdefault("moonshine", {})
    for k, v in (("lib", None), ("weights_dir", "/root/moonshine_base_weights"), ("model_id", None),
                 ("tokenizer", "../asr/assets/moonshine-base/tokenizer.json"), ("cma_mb", 200),
                 ("max_seconds", 600)):
        if asr.get(k) is None:
            asr[k] = v
    if not asr["lib"]:
        asr["lib"] = f"{rem['dir']}/lib/libmoonshine_base.so"
    cfg.setdefault("build", {}).setdefault("jobs", 4)
    cfg["build"].setdefault("timeout", 1800)
    cfg["board_lock"] = cfg.get("board_lock") or bcfg.get("board_lock")
    cfg.setdefault("health_timeout", 180)
    return cfg


SMOLLM2_135M = ("smollm2", "smollm2-135m", "smollm2-135m-instruct")    # kv260_chat_server.py
SMOLLM2_360M = ("smollm2-360m", "smollm2-360m-instruct")
STORIES = ("stories15m",)
SMOLVLM = ("smolvlm", "smolvlm-256m-instruct")
# The served LLMs' legacy config blocks: backend names -> (block, kind, board subdirectory,
# the install command llm_board.py needs)
LEGACY_LLM = ((SMOLLM2_135M, "smollm2", "chat", "smollm2", "llm_board.py --install-only"),
              (SMOLLM2_360M, "smollm2_360m", "chat", "smollm2_360m",
               "llm_board.py --project build/llm_project_smollm2_360m --install-only (CHAT_PLAN §20)"),
              (STORIES, "stories15m", "text", "stories15m",
               "llm_board.py --project build/llm_project_stories15m --install-only (CHAT_PLAN §27)"),
              (SMOLVLM, "smolvlm", "vlm", "smolvlm", "llm_board.py --install-only (CHAT_PLAN §23)"))


def cma_mb_of(pool_bytes: int) -> int:
    """A model's cma_mb from its pool: the pool, buffers and a margin (the shipped
    models' values follow it within a few tens of MB: 299 MiB -> 330, 35 -> 50)."""
    return int(round(pool_bytes / 2**20 * 1.05 + 16))


def _llm_model_entry(cfg: dict, name: str, spec: dict) -> dict:
    """llm_models.<name> of the config -> a served model: everything not given is
    derived — its checkpoint directory (assets/<name>), the kind from it
    (llm_profile.py: a chat template or not; a vision tower: vlm), the library
    and the board names from the name (scripts/llm_model.py), cma_mb from the
    generated project's pool (project.json)."""
    sys.path.insert(0, str(CHAT / "scripts"))
    import llm_model
    assets = chat_path(spec.get("assets") or f"assets/{name}")
    project = chat_path(spec["project"]) if spec.get("project") else Path(llm_model.project_dir(name))
    kind = spec.get("kind")
    if kind is None and (assets / "config.json").exists():
        conf = json.loads((assets / "config.json").read_text())
        kind = ("vlm" if "vision_config" in conf
                else "chat" if llm_model.chat_template(str(assets)) else "text")
    cma = spec.get("cma_mb")
    if cma is None and (project / "project.json").exists():
        cma = cma_mb_of(json.loads((project / "project.json").read_text())["pool_bytes"])
    return {"backend": name, "kind": kind or "chat", "sub": llm_model.tag(name),
            "lib": spec.get("lib") or llm_model.board_paths(name, cfg["remote"]["dir"])["lib"],
            "weights_dir": spec.get("weights_dir"), "model_id": spec.get("model_id"),
            "tokenizer": str(chat_path(spec["tokenizer"]) if spec.get("tokenizer") else assets / "tokenizer.json"),
            "cma_mb": cma, "reserve": spec.get("reserve"), "sampling": spec.get("sampling") or {},
            "template_kwargs": spec.get("template_kwargs") or {},
            "install": f"llm_board.py --project {os.path.relpath(project, CHAT)} --install-only"}


def llm_entries(cfg: dict) -> List[dict]:
    """The served LLMs, in server.backends order: llm_models.<name> entries (any
    model generate_llm_project.py built) and the legacy blocks (smollm2,
    smollm2_360m, stories15m, smolvlm)."""
    out, models = [], cfg.get("llm_models") or {}
    for b in cfg["server"]["backends"]:
        if b in models:
            out.append(_llm_model_entry(cfg, b, models[b]))
            continue
        for names, key, kind, sub, install in LEGACY_LLM:
            if b in names:
                blk = cfg.get(key, {})
                sampling = ({k: blk[k] for k in ("temperature", "top_p") if blk.get(k) is not None}
                            if kind == "text" else {})
                out.append({"backend": b, "kind": kind, "sub": sub, "lib": blk.get("lib"),
                            "weights_dir": blk.get("weights_dir"), "model_id": blk.get("model_id"),
                            "tokenizer": str(chat_path(blk["tokenizer"])) if blk.get("tokenizer") else None,
                            "cma_mb": blk.get("cma_mb"), "sampling": sampling,
                            "reserve": blk.get("reserve") if kind == "text" else None, "install": install})
    return out


def llm_descriptor(cfg: dict, e: dict) -> dict:
    """The descriptor kv260_chat_server.py --llm-model reads (llm_backend)."""
    d = cfg["remote"]["dir"]
    out = {"kind": e["kind"], "lib": e["lib"], "weights": e["weights_dir"],
           "tokenizer": f"{d}/{e['sub']}/tokenizer.json", "model_id": e["model_id"],
           "cma_mb": e["cma_mb"], "reserve": e["reserve"], "sampling": e["sampling"]}
    if e.get("template_kwargs"):          # the chat template's variables (Qwen3: enable_thinking)
        out["template_kwargs"] = e["template_kwargs"]
    return out


def uses_vlm(cfg: dict) -> bool:
    return any(e["kind"] == "vlm" for e in llm_entries(cfg))


def uses_tts(cfg: dict) -> bool:
    return any(b in ("piper", "piper-lessac-medium") for b in cfg["server"]["backends"])


MOONSHINE = ("moonshine", "moonshine-base", "moonshine-tiny")       # kv260_chat_server.py


def uses_asr(cfg: dict) -> bool:
    return any(b in MOONSHINE for b in cfg["server"]["backends"])


def uses_bert(cfg: dict) -> bool:
    """BERT-SQuAD served (load_config's default backends): its project, weights and
    libbert_squad.so are deployed only then."""
    return "bert-squad" in cfg.get("server", {}).get("backends", ["bert-squad"])


def bert_cma_mb(cfg: dict) -> Optional[int]:
    """BERT's cma_mb: the config's server.bert_cma_mb, else cma_mb_of() the pool of the
    platform's generated project (demo/bert_squad/build*/project: int16 216.3 MiB -> 243,
    8-bit 135.6 MiB -> 158); None before it is generated (the server's default, 224)."""
    v = cfg["server"].get("bert_cma_mb")
    if v is not None:
        return v
    n = bert_common.pool_bytes()
    return cma_mb_of(n) if n else None


def platform_checks_cfg(cfg: dict) -> dict:
    """The BERT config's prerequisites with the UIO devices of the platform's kernels
    only (kernels.registry: the 8-bit configuration has no MatmulKernel)."""
    from src import kernels, platform_config
    present = set(kernels.registry(platform_config.config(cfg["platform"])))
    present.add("PoolingKernel")                     # run_remote_perf.py's name for PoolKernel
    bcfg = json.loads(json.dumps(cfg["_bert"]))
    uio = bcfg["remote"].get("uio_devices")
    if uio:
        bcfg["remote"]["uio_devices"] = {k: v for k, v in uio.items() if k in present}
    return bcfg


def sudo(cfg: dict) -> str:
    return "sudo -n " if cfg["_bert"].get("run", {}).get("use_sudo", True) else ""


# ── host side: the generated project ─────────────────────────────────────────

def ensure_project(cfg: dict, regenerate: bool, plan: bool = False) -> dict:
    summary = bert_common.PROJECT_SUMMARY
    fresh = False
    if summary.exists():
        s = json.loads(summary.read_text())
        proj = Path(s["project_dir"])
        fresh = ("bert_squad" in s.get("targets", []) and (proj / "test" / "bert_api.c").exists()
                 and (proj / "CMakeLists.txt").exists())
    if regenerate or not fresh:
        print(_bold("\nGenerating the BERT project") + _dim(" (demo/bert_squad/scripts/generate_project.py)"))
        import generate_project
        rc = generate_project.main(["--config", cfg["_bert_path"]] + (["--plan"] if plan else []))
        if rc != 0:
            sys.exit(rc)
    s = json.loads(summary.read_text())
    if s.get("missing"):
        print(_red(f"driver files missing in the project: {s['missing']}"))
        sys.exit(1)
    return s


def project_files(proj: Path) -> List[Path]:
    return [p for p in sorted(proj.rglob("*"))
            if p.is_file() and p.relative_to(proj).parts[0] not in ("weights", "build")]


def build_defs(cfg: dict, active: List[str]) -> str:
    uio = cfg["_bert"]["remote"].get("uio_devices", {})
    defs = [f"-DINFERENCE_{k.upper()}_INSTANCE=\\\"{uio[k]}\\\"" for k in active if k in uio]
    return (f"-DCMAKE_BUILD_TYPE=Release -DINFERENCE_TARGET=LINUX "
            f"-DINFERENCE_WEIGHTS_DIR={shlex.quote(cfg['remote']['weights_dir'])} "
            f"-DINFERENCE_PROFILING=OFF -DINFERENCE_BUILD_TEST=OFF "
            f"{' '.join(defs)} {' '.join(cfg['_bert']['remote'].get('cmake_args', []))}").strip()


def build_stamp(files: List[Path], proj: Path, defs: str) -> str:
    h = hashlib.sha1(defs.encode())
    for p in files:
        h.update(str(p.relative_to(proj)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


# ── board side ───────────────────────────────────────────────────────────────

def preflight(session: RemoteSession, cfg: dict) -> bool:
    print(_bold("\nPreflight (remote)"))
    ok = check_prerequisites(session, platform_checks_cfg(cfg), label_width=36)
    out, _, rc = session.exec("python3 -c 'import sys; print(sys.version.split()[0]); "
                              "sys.exit(sys.version_info < (3, 8))'", timeout=15)
    good = rc == 0
    print(f"    {_green('OK     ') if good else _red('MISSING')} {'python3 >= 3.8':<36} {_dim(out.strip())}")
    ok &= good
    out, _, _ = session.exec("command -v systemctl || echo none", timeout=15)
    print(f"    {_dim('info   ')} {'systemctl':<36} {_dim(out.strip())}")
    out, _, _ = session.exec("grep -E 'CmaFree|CmaTotal' /proc/meminfo | tr -s ' ' | tr '\\n' ' '",
                             timeout=15)
    bert_mb = bert_cma_mb(cfg) if uses_bert(cfg) else None
    print(f"    {_dim('info   ')} {'CMA':<36} {_dim(out.strip())}"
          + (f"  (BERT holds ~{bert_mb} MB)" if bert_mb else ""))
    # A core in the PSCI core power-down idle state can be parked forever by a
    # lost TF-A / PMU firmware handshake (doc/plans/CHAT_PLAN.md §18): every task
    # queued on it stalls, then all-CPU cross-calls hang the board.  Keep the
    # cores out of it: install board/kv260/kv260-no-cpu-powerdown.conf as a
    # tmpfiles.d rule (applied at every boot) and apply it now.
    rule = CPU_PD_RULE.read_text()
    dst = f"/etc/tmpfiles.d/{CPU_PD_RULE.name}"
    out, _, _ = session.exec(f"cat {dst} 2>/dev/null", timeout=15)
    installed = out == rule
    if not installed:
        session.exec(f"printf %s {shlex.quote(rule)} | {sudo(cfg)}tee {dst} > /dev/null", timeout=15)
    out, _, _ = session.exec(
        "n=0; for f in /sys/devices/system/cpu/cpu*/cpuidle/state1/disable; do "
        "[ -f \"$f\" ] && [ \"$(cat $f)\" != 1 ] && n=$((n + 1)); done; "
        f"{sudo(cfg)}systemd-tmpfiles --create {dst} > /dev/null 2>&1; "
        "m=0; for f in /sys/devices/system/cpu/cpu*/cpuidle/state1/disable; do "
        "[ -f \"$f\" ] && [ \"$(cat $f)\" != 1 ] && m=$((m + 1)); done; echo $n $m", timeout=15)
    was_on, still_on = (out.split() + ["?", "?"])[:2]
    good = still_on == "0"
    note = ("already off" if installed and was_on == "0" else
            f"{'installed ' + dst + ', ' if not installed else ''}disabled on {was_on} cores (CHAT_PLAN §18)")
    print(f"    {(_green('OK     ') if installed and was_on == '0' else _yellow('FIXED  ')) if good else _red('FAILED ')} "
          f"{'cpuidle core power-down off':<36} {_dim(note if good else f'{still_on} cores still enabled')}")
    out, _, rc = session.exec("command -v cc || command -v gcc", timeout=15)
    print(f"    {_dim('info   ') if rc == 0 else _yellow('MISSING')} {'C compiler (libsampler.so)':<36} "
          f"{_dim(out.strip() or 'none: the server samples in Python (slower)')}")
    for e in llm_entries(cfg):
        lib = e["lib"]
        _, _, rc = session.exec(f"test -f {shlex.quote(lib)}", timeout=15)
        good = rc == 0
        label = f"{os.path.basename(lib)} ({e['backend']})"
        print(f"    {_green('OK     ') if good else _red('MISSING')} {label:<36} "
              f"{_dim(lib if good else lib + ' - ' + e['install'])}")
        ok &= good
        good = bool(e["tokenizer"]) and Path(e["tokenizer"]).exists()
        print(f"    {_green('OK     ') if good else _red('MISSING')} {'  tokenizer.json (host)':<36} "
              f"{_dim(str(e['tokenizer']))}")
        ok &= good
        good = e["cma_mb"] is not None
        if not good:
            print(f"    {_red('MISSING')} {'  cma_mb':<36} "
                  f"{_dim('llm_models.' + e['backend'] + '.cma_mb, or generate its project first')}")
        ok &= good
    if uses_vlm(cfg):
        out, _, rc = session.exec("python3 -c 'import PIL; print(PIL.__version__)'", timeout=30)
        good = rc == 0
        print(f"    {_green('OK     ') if good else _red('MISSING')} {'Pillow (image decoding)':<36} "
              f"{_dim(out.strip() if good else 'apt install python3-pil')}")
        ok &= good
    if uses_tts(cfg):
        tts, how = cfg["piper"], "demo/tts/scripts/tts_board.py --install-only (TTS_PLAN §5)"
        for label, path in (("libpiper_tts.so (piper)", tts["lib"]),
                            ("  weights/dp.dat", f"{tts['weights_dir']}/weights/dp.dat"),
                            ("  voice.json", f"{tts['weights_dir']}/voice.json")):
            _, _, rc = session.exec(f"test -f {shlex.quote(path)}", timeout=15)
            good = rc == 0
            print(f"    {_green('OK     ') if good else _red('MISSING')} {label:<36} "
                  f"{_dim(path if good else path + ' - ' + how)}")
            ok &= good
        for label, cmd, fix in (
                ("  numpy", "python3 -c 'import numpy; print(numpy.__version__)'", "apt install python3-numpy"),
                ("  libespeak-ng (phonemes)",
                 "python3 -c 'import ctypes, ctypes.util; p = ctypes.util.find_library(\"espeak-ng\"); "
                 "ctypes.CDLL(p); print(p)'", "apt install libespeak-ng1 espeak-ng-data")):
            out, _, rc = session.exec(cmd, timeout=30)
            good = rc == 0
            print(f"    {_green('OK     ') if good else _red('MISSING')} {label:<36} "
                  f"{_dim(out.strip() if good else fix)}")
            ok &= good
        out, _, rc = session.exec("command -v ffmpeg", timeout=15)
        print(f"    {_dim('info   ') if rc == 0 else _yellow('MISSING')} {'  ffmpeg (mp3 / opus / aac / flac)':<36} "
              f"{_dim(out.strip() or 'none: speech as wav / pcm only')}")
    if uses_asr(cfg):
        asr, how = cfg["moonshine"], "demo/asr/scripts/asr_board.py --install-only (ASR_PLAN §7)"
        for label, path in (("libmoonshine (moonshine)", asr["lib"]),
                            ("  weights", f"{asr['weights_dir']}/weights/MANIFEST.json")):
            _, _, rc = session.exec(f"test -f {shlex.quote(path)}", timeout=15)
            good = rc == 0
            print(f"    {_green('OK     ') if good else _red('MISSING')} {label:<36} "
                  f"{_dim(path if good else path + ' - ' + how)}")
            ok &= good
        tok = chat_path(asr["tokenizer"])
        good = tok.exists()
        print(f"    {_green('OK     ') if good else _red('MISSING')} {'  tokenizer.json (host)':<36} "
              f"{_dim(str(tok) if good else str(tok) + ' - demo/asr/scripts/asr_study.py fetch')}")
        ok &= good
        out, _, rc = session.exec("python3 -c 'import numpy; print(numpy.__version__)'", timeout=30)
        good = rc == 0
        print(f"    {_green('OK     ') if good else _red('MISSING')} {'  numpy':<36} "
              f"{_dim(out.strip() if good else 'apt install python3-numpy')}")
        ok &= good
        out, _, rc = session.exec("command -v ffmpeg", timeout=15)
        print(f"    {_dim('info   ') if rc == 0 else _yellow('MISSING')} {'  ffmpeg (audio other than WAV)':<36} "
              f"{_dim(out.strip() or 'none: WAV uploads only')}")
    return ok


def board_bitstream(session: RemoteSession, overlay: str) -> Optional[str]:
    """The id of the bitstream the board runs (its /lib/firmware/<overlay>.bin,
    as every board tool reads it), None when the overlay is not applied."""
    out, _, _ = session.exec(f"cat /sys/kernel/config/device-tree/overlays/{overlay}/status 2>/dev/null; "
                             f"sha256sum /lib/firmware/{overlay}.bin 2>/dev/null", timeout=30)
    lines = out.split()
    return lines[1][:12] if len(lines) >= 2 and lines[0] == "applied" else None


def load_staged_bitstream(session: RemoteSession, cfg: dict) -> None:
    """After a boot the board runs the starter-kit design, and the preflight
    would find no kernels: load the last deploy's bundle (<dir>/fpga) with the
    host's fpga_load.py, as the unit would.  Nothing when the board runs a
    bitstream of ours — the bundle's or a newer one the deploy is about to stage
    (stage_fpga checks it against the config) — or there is no bundle yet (the
    first deploy)."""
    d = cfg["remote"]["dir"]
    out, _, rc = session.exec(f"cat {d}/fpga/load.json", timeout=15)
    if rc != 0:
        return
    try:
        overlay = json.loads(out)["overlay"]
    except (ValueError, KeyError):
        overlay = None
    if overlay and board_bitstream(session, overlay):
        return
    sftp = session._client.open_sftp()                          # noqa: SLF001
    try:
        sftp.put(str(CHAT / "fpga_load.py"), f"{d}/fpga_load.py")
    finally:
        sftp.close()
    _, _, rc = session.exec(f"{sudo(cfg)}python3 {d}/fpga_load.py --check {d}/fpga", timeout=30)
    if rc == 0:
        return
    t0 = time.monotonic()
    out, err, rc = session.exec(f"{sudo(cfg)}python3 {d}/fpga_load.py {d}/fpga", timeout=180)
    lines = (out + err).strip().splitlines()
    step("fpga", rc == 0, t0, (lines[-1] if lines else "") + ("" if rc == 0 else
         " (the preflight below finds no kernels)"))


def stage_fpga(session: RemoteSession, cfg: dict) -> bool:
    """<dir>/fpga: the bundle fpga_load.py loads after a boot — the bitstream the
    board runs now, built from fpga.bitstream_config (which must name it)."""
    from src.bitstream.bundle import BUNDLE_FILES, make_bundle, resolve_bitstream_config
    from src.perf_calls import bitstream_id
    t0 = time.monotonic()
    bcfg = cfg["fpga"]["bitstream_config"]
    try:
        bs = resolve_bitstream_config(Path(bcfg))
    except (OSError, ValueError) as e:
        return step("fpga", False, t0, f"fpga.bitstream_config: {e}")
    want = bitstream_id(bs["bit"])
    have = board_bitstream(session, bs["overlay_name"])
    if have != want:
        return step("fpga", False, t0,
                    f"the board runs {have or 'no bitstream of ours'} (overlay '{bs['overlay_name']}'), "
                    f"{bcfg} names {want} ({bs['bit']}): load that one (upload_bitstream.py) or point "
                    f"fpga.bitstream_config at the files of the bitstream the server is deployed on")
    d = f"{cfg['remote']['dir']}/fpga"
    out, _, _ = session.exec(f"cat {d}/load.json 2>/dev/null", timeout=15)
    try:
        staged = json.loads(out).get("id")
    except ValueError:
        staged = None
    ls, _, _ = session.exec(f"ls {d} 2>/dev/null", timeout=15)
    if staged == want and all(f in ls.split() for f in BUNDLE_FILES):
        return step("fpga", True, t0, f"bitstream {want}: the bundle in {d} is unchanged")
    try:
        files = make_bundle(**bs)
    except (OSError, RuntimeError) as e:
        return step("fpga", False, t0, f"bundle of {want}: {e}")
    session.exec_checked(f"mkdir -p {d} && rm -f {d}/load.json", timeout=15)
    sftp = session._client.open_sftp()                          # noqa: SLF001
    try:
        for name in BUNDLE_FILES:                               # load.json last: it marks the bundle complete
            with sftp.open(f"{d}/{name}", "wb") as f:
                f.write(files[name])
    finally:
        sftp.close()
    return step("fpga", True, t0, f"bitstream {want} -> {d} (the unit loads it when the board does not run it)")


def stage_rpu(session: RemoteSession, cfg: dict) -> bool:
    """The Cortex-R5 firmware for the server's libraries: built against the BSP,
    uploaded with its overlays to <dir>/rpu with rpu_up.sh (rpu_board.py's
    start: the overlays once, remoteproc (re)started; fails unless it runs)
    and rpu_down.sh, which the unit runs before and after the server."""
    import subprocess
    import tempfile
    import rpu_board                                           # inference-scheduler/
    t0 = time.monotonic()
    r = cfg["rpu"]
    if not r.get("bsp_dir"):
        return step("rpu", False, t0, "rpu.enabled needs rpu.bsp_dir (tools/rpu/make_r5_bsp.py)")
    work = f"{cfg['remote']['dir']}/rpu"
    with tempfile.TemporaryDirectory(prefix="chat_rpu_") as td:
        tdp = Path(td)
        with open(tdp / "build.log", "w") as log:
            try:
                elf, dtbo, dtbo_ipi = rpu_board.build_artifacts(Path(r["bsp_dir"]), tdp, log)
            except (subprocess.CalledProcessError, RuntimeError) as e:
                return step("rpu", False, t0, f"firmware build failed: {e}\n"
                            + (tdp / "build.log").read_text()[-2000:])
        stage = tdp / "stage"
        stage.mkdir()
        for f, name in ((elf, r["firmware"]), (dtbo, "rpu.dtbo"), (dtbo_ipi, "rpu-ipi.dtbo")):
            (stage / name).write_bytes(Path(f).read_bytes())
        # rpu_down.sh stops only a firmware rpu_up.sh started: the unit runs it after a
        # failed start too, and fpga_load.py may have refused because a board job runs its own
        (stage / "rpu_up.sh").write_text(rpu_board.firmware_up_script(work, r["firmware"])
                                         + f'[ "$(cat $R/state)" = running ]\ntouch {RPU_MARK}\n')
        (stage / "rpu_down.sh").write_text(f"[ -e {RPU_MARK} ] || exit 0\nrm -f {RPU_MARK}\n"
                                           + rpu_board.FIRMWARE_STOP + "\n")
        session.exec(f"mkdir -p {work}", timeout=30)
        session.upload_dir(stage, work)
    return step("rpu", True, t0, f"firmware {r['firmware']} + overlays + rpu_up.sh / rpu_down.sh -> {work}")


def start_rpu(session: RemoteSession, cfg: dict) -> bool:
    """Run the staged rpu_up.sh (the nohup launcher; the unit runs it itself)."""
    t0 = time.monotonic()
    out, err, rc = session.exec(f"{sudo(cfg)}bash {cfg['remote']['dir']}/rpu/rpu_up.sh", timeout=90)
    door = next((ln for ln in out.splitlines() if ln.startswith("doorbell:")), "doorbell: ?")
    return step("rpu", rc == 0, t0, f"firmware running, {door}" if rc == 0 else out + err)


def stop_rpu(session: RemoteSession, cfg: dict) -> None:
    import rpu_board                                           # inference-scheduler/
    session.exec(f"{sudo(cfg)}bash -c {shlex.quote(rpu_board.FIRMWARE_STOP)}", timeout=30)


def nohup_stop(cfg: dict) -> str:
    """One SIGTERM to the server in server.pid (the nohup launcher's), then wait, as
    systemd does, up to TimeoutStopSec for it to exit; a pid that is no longer the
    server is left alone."""
    pid, su = f"{cfg['remote']['dir']}/server.pid", sudo(cfg)
    alive = "grep -qa kv260_chat_server.py /proc/$p/cmdline 2>/dev/null"
    return (f"if [ -f {pid} ]; then p=$(cat {pid}); if {alive}; then {su}kill $p; "
            f"for i in $(seq 900); do {alive} || break; sleep 0.1; done; fi; rm -f {pid}; fi")


def stop_server(session: RemoteSession, cfg: dict, quiet: bool = False) -> str:
    su = sudo(cfg)
    session.exec(f"{su}systemctl stop {UNIT} 2>/dev/null; {su}systemctl reset-failed {UNIT} 2>/dev/null; "
                 + nohup_stop(cfg), timeout=120)
    # anything else still running the server file (the [k] keeps pkill off this shell)
    session.exec(f"{su}pkill -f '[k]v260_chat_server.py' 2>/dev/null; sleep 0.5", timeout=30)
    out, _, _ = session.exec("pgrep -fa '[k]v260_chat_server.py' || echo none", timeout=15)
    state = out.strip()
    stop_rpu(session, cfg)          # the R5 firmware belongs to the server: no other job finds it running
    if not quiet:
        print(f"  server stopped" if state == "none" else _yellow(f"  still running: {state}"))
    return state


def upload_and_build(session: RemoteSession, cfg: dict, summary: dict, force: bool,
                     verbose: bool) -> bool:
    proj = Path(summary["project_dir"])
    d = cfg["remote"]["dir"]
    rproj = f"{d}/project"
    files = project_files(proj)
    defs = build_defs(cfg, summary["active"])
    stamp = build_stamp(files, proj, defs)
    out, _, _ = session.exec(f"cat {d}/lib/BUILD_STAMP 2>/dev/null; test -f {d}/lib/libbert_squad.so "
                             f"&& echo have-lib", timeout=15)
    if not force and stamp in out and "have-lib" in out:
        t0 = time.monotonic()
        return step("build", True, t0, "unchanged since the last build (lib/libbert_squad.so kept)")
    t0 = time.monotonic()
    session.exec_checked(f"rm -rf {rproj} && mkdir -p {rproj} {d}/lib", timeout=60)
    sftp = session._client.open_sftp()                          # noqa: SLF001
    try:
        dirs = set()
        for p in files:
            rel = p.relative_to(proj)
            for parent in list(rel.parents)[::-1][1:]:
                if parent not in dirs:
                    dirs.add(parent)
                    with contextlib.suppress(OSError):
                        sftp.mkdir(f"{rproj}/{parent.as_posix()}")
            sftp.put(str(p), f"{rproj}/{rel.as_posix()}")
    finally:
        sftp.close()
    step("upload", True, t0, f"{len(files)} project files -> {rproj}")
    t0 = time.monotonic()
    cmd = f"cmake -S {rproj} -B {rproj}/build {defs} 2>&1"
    out, _, rc = session.exec(cmd, timeout=cfg["build"]["timeout"])
    if not step("cmake", rc == 0, t0):
        tail(f"$ {cmd}\n{out}")
        return False
    if verbose:
        tail(out, 10)
    t0 = time.monotonic()
    cmd = (f"make -C {rproj}/build -j{cfg['build']['jobs']} bert_squad 2>&1 && "
           f"install -m 755 {rproj}/build/libbert_squad.so {d}/lib/libbert_squad.so && "
           f"echo {stamp} > {d}/lib/BUILD_STAMP && "
           f"nm -D --defined-only {d}/lib/libbert_squad.so | awk '{{print $3}}' | grep -c '^bert_'")
    out, _, rc = session.exec(cmd, timeout=cfg["build"]["timeout"])
    ok = rc == 0
    step("make", ok, t0, f"libbert_squad.so ({out.strip().splitlines()[-1]} bert_* symbols exported)"
         if ok else "")
    if not ok or verbose:
        tail(out)
    return ok


def vocab_path(cfg: dict) -> Path:
    """BERT's WordPiece vocabulary (the BERT config's inputs.vocab), which the
    server loads."""
    return bert_common.demo_path(cfg["_bert"].get("inputs", {}).get("vocab", "assets/vocab.txt"))


def ensure_vocab(cfg: dict) -> Path:
    """vocab_path(cfg), downloaded first when missing (231 KB, md5-checked,
    demo/bert_squad/scripts/fetch_assets.py); exits with the error when the
    download fails."""
    return bert_common.ensure_asset("vocab", vocab_path(cfg))


# Uploaded beside tokenizer.json when the checkpoint has them: the chat template and
# the special tokens it is rendered with (chat_template.py), what llm_profile.py reads —
# the end-of-generation ids, the BOS, the context
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "chat_template.jinja", "chat_template.json", "generation_config.json",
                   "config.json")


def upload_tokenizer(sftp, tokenizer: Path, dest: str) -> int:
    """tokenizer.json and the TOKENIZER_FILES beside it -> dest/; the number uploaded."""
    n = 0
    for name in TOKENIZER_FILES:
        src = tokenizer if name == "tokenizer.json" else tokenizer.parent / name
        if src.exists():
            sftp.put(str(src), f"{dest}/{name}")
            n += 1
    return n


def upload_server(session: RemoteSession, cfg: dict) -> bool:
    t0 = time.monotonic()
    d = cfg["remote"]["dir"]
    vocab = vocab_path(cfg)
    session.exec_checked(f"mkdir -p {d}", timeout=15)
    sftp = session._client.open_sftp()                          # noqa: SLF001
    try:
        for p in SERVER_FILES + [vocab]:
            sftp.put(str(p), f"{d}/{p.name}")
        key = cfg["server"].get("api_key")
        if key:
            with sftp.open(f"{d}/api_key", "w") as f:
                f.write(key + "\n")
            sftp.chmod(f"{d}/api_key", 0o600)
        else:
            with contextlib.suppress(OSError):
                sftp.remove(f"{d}/api_key")
    finally:
        sftp.close()
    session.exec(f"chmod +x {d}/kv260_chat_server.py {d}/chat.py", timeout=15)
    extra = ""
    session.exec_checked(f"mkdir -p {d}/src {d}/lib", timeout=15)
    sftp = session._client.open_sftp()                          # noqa: SLF001
    try:
        for p in SAMPLER_SRC:
            sftp.put(str(p), f"{d}/src/{p.name}")
        entries = llm_entries(cfg)
        if entries:
            session.exec_checked(f"mkdir -p {d}/models", timeout=15)
        for e in entries:
            session.exec_checked(f"mkdir -p {d}/{e['sub']}", timeout=15)
            n = upload_tokenizer(sftp, Path(e["tokenizer"]), f"{d}/{e['sub']}")
            with sftp.open(f"{d}/models/{e['backend']}.json", "w") as f:
                f.write(json.dumps(llm_descriptor(cfg, e), indent=1))
            extra += f" + {e['sub']}/tokenizer.json" + (f" (+{n - 1})" if n > 1 else "") + \
                f" + models/{e['backend']}.json"
        if uses_asr(cfg):
            session.exec_checked(f"mkdir -p {d}/moonshine", timeout=15)
            n = upload_tokenizer(sftp, chat_path(cfg["moonshine"]["tokenizer"]), f"{d}/moonshine")
            extra += " + moonshine/tokenizer.json" + (f" (+{n - 1})" if n > 1 else "")
    finally:
        sftp.close()
    return step("server", True, t0, f"{len(SERVER_FILES)} files + vocab.txt + src/sampler.[ch]{extra} -> {d}")


def build_sampler(session: RemoteSession, cfg: dict) -> bool:
    """lib/libsampler.so from src/sampler.c (a second; skipped when unchanged).
    Not fatal: without it the server samples in pure Python."""
    t0 = time.monotonic()
    d = cfg["remote"]["dir"]
    stamp = hashlib.sha1(b"".join(p.read_bytes() for p in SAMPLER_SRC)).hexdigest()
    out, _, _ = session.exec(f"cat {d}/lib/SAMPLER_STAMP 2>/dev/null; test -f {d}/lib/libsampler.so "
                             f"&& echo have-lib", timeout=15)
    if stamp in out and "have-lib" in out:
        return step("sampler", True, t0, "unchanged (lib/libsampler.so kept)")
    cmd = (f"cc -O2 -shared -fPIC -o {d}/lib/libsampler.so {d}/src/sampler.c -lm 2>&1 && "
           f"echo {stamp} > {d}/lib/SAMPLER_STAMP")
    out, _, rc = session.exec(cmd, timeout=120)
    if rc != 0:
        step("sampler", True, t0, _yellow("cc failed - the server will sample in Python"))
        tail(out)
        return False
    return step("sampler", True, t0, "lib/libsampler.so")


def server_argv(cfg: dict) -> List[str]:
    d, s = cfg["remote"]["dir"], cfg["server"]
    argv = ["/usr/bin/python3", "-u", f"{d}/kv260_chat_server.py", "--host", str(s["host"]),
            "--port", str(s["port"]), "--bert-lib", f"{d}/lib/libbert_squad.so",
            "--bert-weights", cfg["remote"]["weights_dir"], "--vocab", f"{d}/vocab.txt",
            "--max-windows", str(s["max_windows"]), "--doc-stride", str(s["doc_stride"]),
            "--queue-timeout", str(s["queue_timeout"]), "--max-queue", str(s["max_queue"])]
    for b in s["backends"]:
        argv += ["--backend", b]
    argv += ["--resident", str(s["resident"])]
    bert_mb = bert_cma_mb(cfg) if uses_bert(cfg) else None
    if bert_mb is not None:
        argv += ["--bert-cma-mb", str(bert_mb)]
    # every served LLM through its descriptor (llm_descriptor, uploaded with its tokenizer);
    # the smollm2 block's sampling and context options are the chat models' defaults, the
    # sampler library and the loop guard serve every LLM
    entries = llm_entries(cfg)
    if entries:
        llm = cfg.get("smollm2", {})
        argv += ["--llm-sampler-lib", f"{d}/lib/libsampler.so"]
        for flag, key in (("--llm-context", "context"), ("--llm-reserve", "reserve"),
                          ("--llm-temperature", "temperature"), ("--llm-top-p", "top_p"),
                          ("--llm-top-k", "top_k"), ("--llm-repetition-penalty", "repetition_penalty"),
                          ("--llm-dry-multiplier", "dry_multiplier"), ("--llm-dry-base", "dry_base"),
                          ("--llm-dry-allowed-length", "dry_allowed_length"),
                          ("--llm-dry-penalty-last-n", "dry_penalty_last_n")):
            if llm.get(key) is not None:
                argv += [flag, str(llm[key])]
        if llm.get("dry_sequence_breakers") is not None:
            argv += ["--llm-dry-sequence-breakers", json.dumps(llm["dry_sequence_breakers"])]
        if llm.get("loop_guard") is False:
            argv += ["--llm-no-loop-guard"]
        for e in entries:
            argv += ["--llm-model", f"{e['backend']}={d}/models/{e['backend']}.json"]
    if uses_tts(cfg):
        tts = cfg["piper"]
        argv += ["--tts-lib", tts["lib"], "--tts-weights", tts["weights_dir"],
                 "--tts-cma-mb", str(tts["cma_mb"])]
        if tts.get("model_id"):
            argv += ["--tts-model-id", tts["model_id"]]
    if uses_asr(cfg):
        asr = cfg["moonshine"]
        argv += ["--asr-lib", asr["lib"], "--asr-weights", asr["weights_dir"],
                 "--asr-tokenizer", f"{d}/moonshine/tokenizer.json", "--asr-cma-mb", str(asr["cma_mb"]),
                 "--asr-max-seconds", str(asr["max_seconds"])]
        if asr.get("model_id"):
            argv += ["--asr-model-id", asr["model_id"]]
    if s.get("api_key"):
        argv += ["--api-key-file", f"{d}/api_key"]
    return argv


def systemd_word(arg: str, env: bool = False) -> str:
    """``arg`` as one word of a unit file's command line, or (``env``) an
    Environment= assignment: quoted with C escapes when it is not plain, the
    specifier % doubled, and on command lines the variable sign $ too
    (systemd.service(5), "Command lines")."""
    if re.fullmatch(r"[A-Za-z0-9_@+=:,./-]+", arg):
        return arg
    q = arg.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("%", "%%")
    return '"' + (q if env else q.replace("$", "$$")) + '"'


def exec_line(argv: List[str]) -> str:
    return " ".join(systemd_word(a) for a in argv)


def chat_unit(cfg: dict) -> str:
    """kv260-chat.service: before the server fpga_load.py (the FPGA free, the
    bundle's bitstream loaded), the R5 firmware's start and the CMA clean-up
    (page-cache pages left in the CMA area by uploads and builds can make the
    largest pool's contiguous allocation fail although CmaFree is enough —
    2026-09-30: 776 MB for SmolLM2-360M with 834 MB free, TTS_PLAN §5;
    inference-scheduler/src/remote/cma.py).  Never enabled by deploy.py."""
    from src.remote.cma import CLEAN_CMD
    d, s = cfg["remote"]["dir"], cfg["server"]
    env = {k: str(v) for k, v in s.get("env", {}).items() if not k.startswith("_")}
    pre = []
    if cfg["fpga"]["bitstream_config"]:
        pre.append(exec_line(["/usr/bin/python3", f"{d}/fpga_load.py", f"{d}/fpga"]))
    if cfg["rpu"]["enabled"]:
        pre.append(exec_line(["/bin/bash", f"{d}/rpu/rpu_up.sh"]))
    pre.append("-" + exec_line(["/bin/sh", "-c", CLEAN_CMD]))
    post = ["-" + exec_line(["/bin/sh", f"{d}/rpu/rpu_down.sh"])] if cfg["rpu"]["enabled"] else []
    return "\n".join([
        "# Installed by demo/chat/deploy.py (demo/chat/doc/DEPLOY.md).  Not enabled: the",
        f"# server starts only by hand (systemctl start {UNIT}, or deploy.py --start).",
        "[Unit]",
        "Description=KV260 OpenAI-compatible chat server",
        "After=network.target",
        "",
        "[Service]",
        "Type=notify",
        f"WorkingDirectory={d}",
        *(f"Environment={systemd_word(f'{k}={v}', env=True)}" for k, v in env.items()),
        *(f"ExecStartPre={p}" for p in pre),
        f"ExecStart={exec_line(server_argv(cfg))}",
        *(f"ExecStopPost={p}" for p in post),
        "KillSignal=SIGTERM",
        f"TimeoutStartSec={cfg['health_timeout'] + 120}",
        "TimeoutStopSec=90",
        "",
        "[Install]",
        "WantedBy=multi-user.target",
        ""])


def install_unit(session: RemoteSession, cfg: dict, name: str, text: str) -> bool:
    """/etc/systemd/system/<name>.service = text (systemd reloaded when it
    changed).  Never enabled here: it stays off at boot unless someone runs
    systemctl enable."""
    t0 = time.monotonic()
    su = sudo(cfg)
    path = f"/etc/systemd/system/{name}.service"
    have, _, _ = session.exec(f"cat {path} 2>/dev/null", timeout=15)
    if have != text:
        out, err, rc = session.exec(f"printf %s {shlex.quote(text)} | {su}tee {path} > /dev/null && "
                                    f"{su}systemctl daemon-reload", timeout=60)
        if rc != 0:
            return step("unit", False, t0, (out + err).strip())
    out, _, _ = session.exec(f"systemctl is-enabled {name} 2>/dev/null", timeout=15)
    state = out.strip() or "?"
    note = ("not started at boot" if state == "disabled"
            else _yellow(f"starts at boot: systemctl disable {name} turns that off"))
    return step("unit", True, t0, f"{path} {'unchanged' if have == text else 'installed'} ({state}: {note})")


def uninstall_unit(session: RemoteSession, cfg: dict, name: str) -> None:
    su = sudo(cfg)
    session.exec(f"{su}systemctl disable {name} 2>/dev/null; {su}rm -f /etc/systemd/system/{name}.service; "
                 f"{su}systemctl daemon-reload; {su}systemctl reset-failed {name} 2>/dev/null", timeout=60)
    print(f"  /etc/systemd/system/{name}.service removed")


def unit_installed(session: RemoteSession, name: str) -> bool:
    return session.exec(f"test -f /etc/systemd/system/{name}.service", timeout=15)[2] == 0


def launcher(session: RemoteSession, cfg: dict) -> str:
    """server.launcher, "nohup" when the board has no systemctl."""
    if cfg["server"].get("launcher", "systemd") == "systemd":
        if session.exec("command -v systemctl", timeout=15)[2] == 0:
            return "systemd"
        print(_yellow("  systemctl not found; using nohup"))
    return "nohup"


def nohup_start(cfg: dict) -> str:
    """The server detached, with every output in server.log: the background job is the
    sudo command alone, so nothing holds the SSH channel (a backgrounded `cd && sudo`
    list did, and the start timed out).  server.pid gets the server's own pid, written
    by the shell that execs it, so the stop signals the server itself, not a parent."""
    d = cfg["remote"]["dir"]
    pid = f"{d}/server.pid"
    argv = " ".join(shlex.quote(a) for a in server_argv(cfg))
    env = {k: str(v) for k, v in cfg["server"].get("env", {}).items() if not k.startswith("_")}
    envs = " ".join(shlex.quote(f"{k}={v}") for k, v in env.items())
    return (f"cd {d} && rm -f {pid} && "
            f"{{ {sudo(cfg)}env {envs} setsid sh -c 'echo $$ > \"$1\"; shift; exec nohup \"$@\"' sh {pid} "
            f"{argv} > {d}/server.log 2>&1 < /dev/null & }} && "
            f"for i in $(seq 50); do [ -s {pid} ] && break; sleep 0.1; done; [ -s {pid} ]")


def start_server(session: RemoteSession, cfg: dict, how: str) -> bool:
    """systemctl start (the unit loads the FPGA, starts the R5 firmware, cleans
    the CMA area) or, with nohup, the server as a detached process."""
    t0 = time.monotonic()
    from src.remote.cma import clean_cma, describe
    cma = clean_cma(session, sudo(cfg))["after"]
    if how == "systemd":
        cmd = f"{sudo(cfg)}systemctl start --no-block {UNIT}"
    else:
        if cfg["rpu"]["enabled"] and not start_rpu(session, cfg):
            return False
        cmd = nohup_start(cfg)
    out, err, rc = session.exec(cmd, timeout=60)
    return step("start", rc == 0, t0, (f"{how}: {UNIT} (CMA cleaned: {describe(cma)})"
                                       if rc == 0 else (out + err).strip()))


def server_log(session: RemoteSession, cfg: dict, n: int = 40) -> str:
    d = cfg["remote"]["dir"]
    out, _, _ = session.exec(f"{sudo(cfg)}journalctl -u {UNIT} -n {n} --no-pager -o cat 2>/dev/null; "
                             f"[ -f {d}/server.log ] && tail -n {n} {d}/server.log", timeout=30)
    return out


def health_url(cfg: dict) -> str:
    return f"http://{cfg['ssh']['host']}:{cfg['server']['port']}"


def get_health(cfg: dict, timeout: float = 3.0) -> Optional[dict]:
    try:
        with urllib.request.urlopen(health_url(cfg) + "/health", timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        with contextlib.suppress(Exception):
            return json.loads(e.read())
        return None
    except (OSError, ValueError):
        return None


def wait_health(session: RemoteSession, cfg: dict) -> Optional[dict]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < cfg["health_timeout"]:
        h = get_health(cfg)
        if h and h.get("status") == "ok":
            gone = [m["id"] for m in h.get("unavailable") or ()]
            step("health", True, t0, f"{health_url(cfg)}/health: models "
                 f"{', '.join(m['id'] for m in h['models'])}"
                 + (_yellow(f"; not available: {', '.join(gone)} (see the server log)") if gone else ""))
            return h
        out, _, _ = session.exec(f"systemctl is-active {UNIT} 2>/dev/null || "
                                 f"(test -f {cfg['remote']['dir']}/server.pid && "
                                 f"kill -0 $(cat {cfg['remote']['dir']}/server.pid) && echo active)",
                                 timeout=15)
        if "active" not in out.split() and "activating" not in out.split():
            break
        time.sleep(1.0)
    step("health", False, t0, "the server did not come up")
    tail(server_log(session, cfg))
    return None


def follow(session: RemoteSession, cfg: dict) -> None:
    """Print the server log until Ctrl-C / SIGTERM."""
    cmd = (f"{sudo(cfg)}journalctl -fu {UNIT} -o cat -n 0" if cfg["server"]["launcher"] == "systemd"
           else f"tail -n 0 -f {cfg['remote']['dir']}/server.log")
    chan = session._client.get_transport().open_session()      # noqa: SLF001
    chan.exec_command(cmd)
    try:
        while True:
            if chan.recv_ready():
                sys.stdout.write(chan.recv(65536).decode("utf-8", "replace"))
                sys.stdout.flush()
            elif chan.exit_status_ready():
                break
            else:
                time.sleep(0.2)
    finally:
        chan.close()


def connect(cfg: dict) -> RemoteSession:
    s = RemoteSession(cfg["ssh"])
    print(f"{_bold('Connecting')} to {cfg['ssh']['user']}@{cfg['ssh']['host']}:{cfg['ssh'].get('port', 22)} ...")
    s.connect()
    return s


def print_ready(cfg: dict, h: dict) -> None:
    url = health_url(cfg) + "/v1"
    key = cfg["server"].get("api_key") or "none"
    print(_bold("\n  KV260 chat server is up"))
    print(f"    OpenAI base URL   {url}")
    print(f"    models            {', '.join(m['id'] for m in h['models'])}")
    print(f"    API key           {key}")
    print(f"    try               python3 demo/chat/chat.py --url {url} --doc some.txt")
    for m in h["models"]:
        if m.get("completions"):                      # a base model: text completion
            print(f"                      curl {url}/completions -H 'Content-Type: application/json' "
                  f"-d '{{\"model\": \"{m['id']}\", \"prompt\": \"Once upon a time\", "
                  f"\"max_tokens\": 200}}'")
        elif m.get("type") == "chat" and m["id"] != "bert-squad":
            print(f"                      python3 demo/chat/chat.py --url {url} --model {m['id']}")
        if m.get("type") == "speech":
            print(f"                      curl {url}/audio/speech -H 'Content-Type: application/json' "
                  f"-d '{{\"model\": \"{m['id']}\", \"input\": \"Hello from the FPGA.\"}}' -o hello.wav")
    logs = (f"journalctl -fu {UNIT}" if cfg["server"]["launcher"] == "systemd"
            else f"tail -f {cfg['remote']['dir']}/server.log")
    print(f"    logs              ssh {cfg['ssh']['user']}@{cfg['ssh']['host']} {logs}")
    print(f"    stop              demo/chat/deploy.py --stop   (the server owns the FPGA until then)\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--regenerate", action="store_true", help="regenerate the BERT project first")
    ap.add_argument("--plan", action="store_true",
                    help="with --regenerate: plan the BERT project from the bitstream's performance "
                         "model (doc/plans/TACTICS_PLAN.md; or \"plan\": true in the BERT config)")
    ap.add_argument("--rebuild", action="store_true", help="rebuild libbert_squad.so even if unchanged")
    ap.add_argument("--hold", action="store_true",
                    help="keep the board lock, follow the log, stop the server on Ctrl-C / SIGTERM")
    ap.add_argument("--no-lock", action="store_true", help="do not take the board lock (caller holds it)")
    ap.add_argument("--board-lock", default=None, help="override the board lock file")
    ap.add_argument("--start", action="store_true",
                    help="start the installed unit (no deploy) and wait for /health")
    ap.add_argument("--no-start", action="store_true", help="deploy and install the unit, leave the server stopped")
    ap.add_argument("--stop", action="store_true", help="stop the server")
    ap.add_argument("--status", action="store_true", help="show whether the server runs and its /health")
    ap.add_argument("--uninstall", action="store_true",
                    help="stop the server and remove its unit (the files in remote.dir stay)")
    ap.add_argument("--check-only", action="store_true", help="remote preflight only")
    ap.add_argument("--rpu", metavar="BSP_DIR", default=None,
                    help="start the Cortex-R5 firmware (built against this BSP) with the server: the "
                         "libraries' policy puts large entries on the R5 (rpu.enabled / rpu.bsp_dir)")
    ap.add_argument("--no-rpu", action="store_true", help="no R5 firmware this time (rpu.enabled off)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.hold and args.no_start:
        ap.error("--hold and --no-start exclude each other")
    cfg = load_config(args.config)
    if args.board_lock:
        cfg["board_lock"] = args.board_lock
    if args.rpu:
        cfg["rpu"].update(enabled=True, bsp_dir=str(Path(args.rpu).resolve()))
    if args.no_rpu:
        cfg["rpu"]["enabled"] = False

    if args.stop or args.status or args.uninstall:
        session = connect(cfg)
        try:
            if args.stop or args.uninstall:
                state = stop_server(session, cfg)
                tail(server_log(session, cfg, 6), 6)
                if args.uninstall:
                    uninstall_unit(session, cfg, UNIT)
                return 0 if state == "none" else 1
            out, _, _ = session.exec(f"systemctl is-active {UNIT} 2>/dev/null; "
                                     f"pgrep -fa '[k]v260_chat_server.py' || true", timeout=15)
            print(f"  {UNIT}: {out.strip() or 'not running'}")
            if unit_installed(session, UNIT):
                out, _, _ = session.exec(f"systemctl is-enabled {UNIT} 2>/dev/null", timeout=15)
                state = out.strip() or "?"
                print(f"  unit: /etc/systemd/system/{UNIT}.service, {state}"
                      + (" (not started at boot)" if state == "disabled" else ""))
            else:
                print("  unit: not installed")
            h = get_health(cfg)
            print(f"  {health_url(cfg)}/health: {json.dumps(h) if h else 'no answer'}")
            return 0 if h and h.get("status") == "ok" else 1
        finally:
            session.close()

    if not args.check_only and not args.start:
        ensure_vocab(cfg)                       # before the board work: a download error stops here
    summary = (ensure_project(cfg, args.regenerate, args.plan)
               if uses_bert(cfg) and not (args.check_only or args.start) else None)
    lock = None if args.no_lock else lock_path(cfg)
    stop_on_exit = started = False
    with board_lock(lock):
        session = connect(cfg)
        try:
            if args.start:
                how = launcher(session, cfg)
                if how != "systemd" or not unit_installed(session, UNIT):
                    print(_red(f"  no {UNIT} unit on the board: deploy first (deploy.py; server.launcher "
                               f"systemd)"))
                    return 1
            else:
                if not args.check_only and cfg["fpga"]["bitstream_config"]:
                    load_staged_bitstream(session, cfg)
                if not preflight(session, cfg):
                    print(_red("\npreflight: remote prerequisites missing"))
                    return 1
                if args.check_only:
                    print(_green("\npreflight: all checks passed"))
                    return 0
                print(_bold("\nDeploy"))
                # the bundle first: a config naming another bitstream stops before the server does
                if cfg["fpga"]["bitstream_config"] and not stage_fpga(session, cfg):
                    return 1
                stop_server(session, cfg, quiet=True)
                t0 = time.monotonic()
                if summary is None:
                    step("bert", True, t0, "not served: no BERT project, weights or libbert_squad.so")
                else:
                    w = sync_weights(session, Path(summary["project_dir"]) / "weights",
                                     cfg["remote"]["weights_dir"])
                    if not step("weights", w.ok, t0, w.output):
                        return 1
                    if not upload_and_build(session, cfg, summary, args.rebuild, args.verbose):
                        return 1
                upload_server(session, cfg)
                build_sampler(session, cfg)
                if cfg["rpu"]["enabled"] and not stage_rpu(session, cfg):
                    return 1
                how = launcher(session, cfg)
                if how == "systemd" and not install_unit(session, cfg, UNIT, chat_unit(cfg)):
                    return 1
                if args.no_start:
                    print(_bold("\n  KV260 chat server installed, not started") + "\n    start             "
                          + (f"systemctl start {UNIT} (on the board), or demo/chat/deploy.py --start\n"
                             if how == "systemd" else "demo/chat/deploy.py (server.launcher nohup)\n"))
                    return 0
            if not start_server(session, cfg, how):
                return 1
            h = wait_health(session, cfg)
            if h is None:
                stop_server(session, cfg)
                return 1
            if cfg["rpu"]["enabled"] and how == "systemd":
                out, _, _ = session.exec("cat /sys/class/remoteproc/remoteproc*/state 2>/dev/null", timeout=15)
                step("rpu", out.split()[:1] == ["running"], time.monotonic(),
                     f"R5 firmware {out.strip() or 'absent'}")
            print_ready(cfg, h)
            started = True
            if args.hold:
                stop_on_exit = True

                def _term(signum, _frame):
                    raise KeyboardInterrupt
                signal.signal(signal.SIGTERM, _term)
                print(_dim(f"holding the board lock ({lock or 'none'}); Ctrl-C or SIGTERM stops "
                           f"the server\n"), flush=True)
                try:
                    follow(session, cfg)
                except KeyboardInterrupt:
                    pass
        finally:
            if stop_on_exit:
                print(_bold("\nStopping the server"))
                with contextlib.suppress(Exception):
                    stop_server(session, cfg)
            session.close()
    if started and not args.hold:
        print(_yellow("note: the server keeps the FPGA busy until `deploy.py --stop`"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
