#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
llm_board.py — build libsmollm2.so + llm_bench on the KV260 and run the
phase-3 board gate (doc/plans/CHAT_PLAN.md): logits bit-exact with the scheduler
simulation on prefill + greedy decode for real chat prompts, the greedy text
against the study emulation, decode ms / token (per-kind profile), prefill
times, llm_open time, CMA, and the close / re-open cycle.

  upload  project sources (demo/chat/build/llm_project, generate_llm_project.py)
          -> <remote dir>/llm_project (weights/ and build/ excluded)
  weights weights/*.dat -> <weights_dir>/weights (only changed files)
  build   cmake -DINFERENCE_WEIGHTS_DIR=<weights_dir> + make llm_bench smollm2
          (and build_prof/ with -DINFERENCE_PROFILING=ON when --profile)
  install <remote dir>/lib/libsmollm2.so (the chat server's default path);
          another model (project.json "model") gets its own library, project
          and weights directory on the board (board_paths)
  run     llm_bench on prompts.bin (the chat prompts' token ids after the
          leading <|im_start|>); logits.bin downloaded
  check   every logits vector against SimSession (llm_project.py), replaying
          the board's greedy tokens; the tokens against the study emulation's
          greedy ids (llm_sched_check.py --save JSON, optional)

The board lock (flock) is held for the whole session.  Stop the chat server
first (demo/chat/deploy.py --stop) — it owns the FPGA.

usage: inference-scheduler/.venv/bin/python demo/chat/scripts/llm_board.py
           [--project demo/chat/build/llm_project] [--prompts factual,summarise,multi-turn]
           [--decode 32] [--prefill-lens 16,64,256] [--decode-at 32,256,512,768,1000]
           (prompts: the model's gate prompts, llm_project.gate_prompts; prefill lengths
           at most the context - 1)
           [--decode-at-steps 8] [--profile] [--reopen]
           [--study-json gate2.json] [--board-lock FILE] [--skip-build]
       ... llm_board.py --install-only      (deploy: upload, build, install; no bench)
       [--remote-dir DIR] [--weights-dir DIR]   (board paths; default: chat_config.json
                                                remote.dir, /root/smollm2_weights)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import struct
import sys
import time
from typing import Optional
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import llm_model                                                    # noqa: E402
import llm_project as lp                                           # noqa: E402

BERT_SCRIPTS = os.path.join(lp.REPO, "demo", "bert_squad", "scripts")
sys.path.insert(0, BERT_SCRIPTS)
from deploy_and_run import _stream_exec, board_lock, lock_path, sync_weights  # noqa: E402
from src import weight_store                                       # noqa: E402
from src.remote import RemoteSession, _dim, _green, _red           # noqa: E402

DEFAULT_PROJECT = llm_model.project_dir(llm_model.DEFAULT_MODEL)
REMOTE_DIR = "/root/kv260_chat"
WEIGHTS_DIR = llm_model.LEGACY[llm_model.DEFAULT_MODEL]["weights"]
RUN_DIR = "/tmp/llm_bench"
DEFAULT_MODEL = llm_model.DEFAULT_MODEL


def board_paths(model: str, remote_dir: str = REMOTE_DIR,
                weights_dir: Optional[str] = None) -> dict:
    """Board locations of a model's library, project sources and weights
    (llm_model.board_paths): smollm2-360m-instruct -> <remote dir>/lib/
    libsmollm2_360m.so, <remote dir>/llm_project_smollm2_360m,
    /root/smollm2_360m_weights; SmolLM2-135M keeps its original names (the chat
    server's defaults).  ``remote_dir`` is the chat install directory
    (chat_config.json remote.dir, --remote-dir); ``weights_dir`` overrides the
    weights directory (--weights-dir)."""
    return llm_model.board_paths(model, remote_dir, weights_dir)


def chat_remote_dir(path: Optional[str] = None) -> str:
    """remote.dir of the chat config (demo/chat/chat_config.json, where
    deploy.py looks for the libraries), else /root/kv260_chat."""
    path = path or os.path.join(os.path.dirname(HERE), "chat_config.json")
    try:
        with open(path) as f:
            return (json.load(f).get("remote") or {}).get("dir") or REMOTE_DIR
    except (OSError, ValueError):
        return REMOTE_DIR


def bert_config(path=None) -> dict:
    """ssh / uio_devices / run settings of the BERT-SQuAD demo config (the
    same board)."""
    for p in ([path] if path else []) + [
            os.path.join(lp.REPO, "demo", "bert_squad", "bert_squad_config.json"),
            os.path.join(lp._main_checkout(), "demo", "bert_squad", "bert_squad_config.json")]:
        if p and os.path.exists(p):
            with open(p) as f:
                return json.load(f)
    raise SystemExit("bert_squad_config.json not found (--bert-config)")


def write_prompts(path: str, ids: dict) -> list:
    """prompts.bin for llm_bench: the ids after the sink <|im_start|>; a
    "<name>/turn2" entry (llm_project.with_second_turns) is a continuation
    (negative count: no truncate, prefilled after the previous prompt's
    decode steps)."""
    names = list(ids)
    with open(path, "wb") as f:
        f.write(struct.pack("<i", len(names)))
        for n in names:
            cont = n.endswith("/turn2")
            t = ids[n] if cont else ids[n][1:]
            f.write(struct.pack("<i", -len(t) if cont else len(t)))
            f.write(np.asarray(t, "<i4").tobytes())
    return names


def gate_ids(project: str, prompts: Optional[str] = None, second_turn: Optional[str] = None) -> dict:
    """{name: token ids} of the gate prompts of the project's model (default:
    llm_project.gate_prompts) with their second-turn continuations."""
    assets = json.load(open(os.path.join(project, "project.json"))).get("assets")
    gp, gt = lp.gate_prompts(assets)
    prompts = gp if prompts is None else prompts
    second_turn = gt if second_turn is None else second_turn
    return lp.with_second_turns(lp.tokenize_prompts(prompts.split(","), assets=assets),
                                [n for n in second_turn.split(",") if n], assets=assets)


def lib_check_args(project: str, ids: dict) -> str:
    """llm_lib_check.py's prompt, second turn and context for the project's
    model (JSON; the script's defaults are SmolLM2-135M's)."""
    summary = json.load(open(os.path.join(project, "project.json")))
    name = next(n for n in ids if not n.endswith("/turn2"))
    turn2 = ids.get(name + "/turn2") or next((v for n, v in ids.items() if n.endswith("/turn2")), [])
    return json.dumps({"prompt": ids[name][1:], "turn2": turn2, "context": summary["context"]},
                      separators=(",", ":"))


def upload_project(session, local: str, remote: str, skip=()) -> int:
    session.exec_checked(f"mkdir -p {shlex.quote(remote)}", timeout=30)
    session.exec_checked(f"find {shlex.quote(remote)} -mindepth 1 -maxdepth 1 "
                         f"! -name build ! -name build_prof -exec rm -rf {{}} +", timeout=60)
    sftp = session._client.open_sftp()                           # noqa: SLF001
    n = 0
    try:
        for p in sorted(Path(local).rglob("*")):
            rel = p.relative_to(local)
            if rel.parts[0] in ("weights", "build", "build_prof", "expected", "host_emu", *skip) \
                    or rel.suffix == ".bin":
                continue
            dst = f"{remote}/{rel.as_posix()}"
            if p.is_dir():
                try:
                    sftp.mkdir(dst)
                except OSError:
                    pass
            else:
                sftp.put(str(p), dst)
                n += 1
    finally:
        sftp.close()
    return n


GUARD = r"""
set -u
B="$1"; shift
LOG="$B.guard.log"; : > "$LOG"
( "$@" ; echo $? > "$B.rc" ) &
pid=$!
peak=0
while kill -0 $pid 2>/dev/null; do
  avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
  psi=$(awk '/^some/{split($2,a,"="); print a[2]}' /proc/pressure/memory 2>/dev/null || echo 0)
  rss=$(ps -C cc1 -o rss= 2>/dev/null | sort -n | tail -1); rss=${rss:-0}
  [ "$rss" -gt "$peak" ] && peak=$rss
  echo "$(date +%T) MemAvailable=${avail}kB psi_some_avg10=$psi cc1_rss=${rss}kB" >> "$LOG"
  if [ "$avail" -lt LIMIT_KB ] || awk "BEGIN{exit !($psi > PSI_MAX)}"; then
    echo "GUARD: killing the build (MemAvailable=${avail}kB psi=$psi)" | tee -a "$LOG" >&2
    pkill -P $pid; pkill -x cc1; pkill -x make; pkill -x cmake; echo 99 > "$B.rc"
    break
  fi
  sleep 2
done
wait $pid 2>/dev/null
echo "GUARD_PEAK_CC1_KB=$peak" >&2
exit $(cat "$B.rc")
"""


def build(session, remote_proj: str, cfg: dict, active, profile: bool, jobs: int,
          weights_dir: str = WEIGHTS_DIR,
          min_avail_mb: int = 1500, limit_mb: int = 400, psi_max: float = 50.0,
          targets: str = "llm_bench smollm2") -> None:
    """cmake + make <targets> on the board under a memory guard: the
    build starts only with >= min_avail_mb MemAvailable, and is killed when
    MemAvailable drops below limit_mb or /proc/pressure/memory some avg10
    exceeds psi_max (the 3.7 MB generated inference.c once took cc1 to 3 GB
    and starved the board).  jobs defaults to 1: inference.c is compiled once
    (the PIC static library is linked into both targets)."""
    uio = cfg["remote"].get("uio_devices", {})
    defs = " ".join(f"-DINFERENCE_{k.upper()}_INSTANCE=\\\"{uio[k]}\\\"" for k in active if k in uio)
    guard = GUARD.replace("LIMIT_KB", str(limit_mb * 1024)).replace("PSI_MAX", str(psi_max))
    sftp = session._client.open_sftp()                           # noqa: SLF001
    with sftp.open(f"{remote_proj}/build_guard.sh", "w") as f:
        f.write(guard)
    sftp.close()
    for bdir, prof in (("build", False),) + ((("build_prof", True),) if profile else ()):
        out, _, _ = session.exec("awk '/MemAvailable/{print $2}' /proc/meminfo", timeout=15)
        avail = int(out.strip() or 0) // 1024
        if avail < min_avail_mb:
            raise SystemExit(f"build {bdir}: MemAvailable {avail} MB < {min_avail_mb} MB, not building")
        b = f"{remote_proj}/{bdir}"
        cmd = (f"mkdir -p {b} && cmake -S {remote_proj} -B {b} -DCMAKE_BUILD_TYPE=Release "
               f"-DINFERENCE_TARGET=LINUX -DINFERENCE_WEIGHTS_DIR={weights_dir} "
               f"-DINFERENCE_PROFILING={'ON' if prof else 'OFF'} {defs} > {b}.cmake.log 2>&1 && "
               f"make -C {b} -j{jobs} {targets} > {b}.make.log 2>&1")
        t0 = time.monotonic()
        lines = []
        _o, _e, rc = _stream_exec(session, f"bash {remote_proj}/build_guard.sh {b} bash -c "
                                  f"{shlex.quote(cmd)}", timeout=5400,
                                  on_stderr_line=lambda ln: (lines.append(ln),
                                                             print("    " + ln, flush=True)))
        guard_log, _, _ = session.exec(f"tail -3 {b}.guard.log; tail -20 {b}.make.log", timeout=30)
        peak = next((ln.split("=")[1] for ln in lines if ln.startswith("GUARD_PEAK_CC1_KB=")), "?")
        print(f"  build {bdir}: {'OK' if rc == 0 else 'FAIL'} ({time.monotonic() - t0:.0f} s, "
              f"cc1 peak {peak} kB)\n{_dim(guard_log)}", flush=True)
        if rc != 0:
            raise SystemExit(f"build {bdir} failed (rc={rc})")


def run_bench(session, remote_proj: str, bdir: str, args, tag: str) -> str:
    extra = f"-P {args.prefill_lens} -R {args.reps}" if args.prefill_lens else ""
    if getattr(args, "vlm_images", None):
        extra += " -I images.bin"
    if args.decode_at and tag == "main":
        extra += f" -D {args.decode_at} -S {args.decode_at_steps}"
    # who drives the kernels when the Cortex-R5 firmware runs (inference_rpu.h,
    # RPU_PLAN §9): the library's policy, or forced by INFERENCE_RPU
    # (a batch never takes seconds: a hung one fails the gate in 10 s, not 60)
    env = {"off": "INFERENCE_RPU=0 ", "r5": "INFERENCE_RPU=1 INFERENCE_RPU_TIMEOUT_S=10 "}.get(
        getattr(args, "rpu", "auto"), "")
    cmd = (f"mkdir -p {RUN_DIR} && cd {RUN_DIR} && "
           f"{env}{remote_proj}/{bdir}/llm_bench -i prompts.bin -o logits_{tag}.bin -k {args.decode} "
           f"{extra} {'-r' if args.reopen and tag == 'main' else ''}; rc=$?; "
           # `times` in this shell (not a $(...) subshell): its children's user / system time
           f"times > times_{tag}.txt; echo \"LLM_CPU: $(tail -1 times_{tag}.txt)\"; exit $rc")
    t0 = time.monotonic()
    out, err, rc = _stream_exec(session, cmd, timeout=7200,
                                on_stderr_line=lambda ln: print("    " + ln, flush=True))
    print(f"  llm_bench [{tag}] rc={rc} ({time.monotonic() - t0:.0f} s)", flush=True)
    if rc != 0:
        print(out[-2000:], err[-2000:])
        raise SystemExit(1)
    return out


def parse(out: str) -> dict:
    res = {"prompts": [], "prefill": [], "decode_at": [], "profiles": {}}
    phase = None
    for line in out.splitlines():
        if line.startswith("LLM_CPU:"):         # bash `times`: the bench's user / system CPU
            secs = [int(m) * 60 + float(sec) for m, sec in re.findall(r"(\d+)m([\d.]+)s", line)]
            if len(secs) == 2:
                res["cpu_s"] = {"user": secs[0], "system": secs[1]}
        for key in ("LLM_OPEN", "LLM_PROMPT", "LLM_PREFILL", "LLM_DECODE_AT", "LLM_REOPEN",
                    "LLM_SUMMARY", "LLM_IMAGE"):
            if line.startswith(key + ":"):
                d = json.loads(line[len(key) + 1:])
                if key == "LLM_IMAGE":
                    res.setdefault("images", []).append(d)
                elif key == "LLM_PROMPT":
                    res["prompts"].append(d)
                elif key == "LLM_PREFILL":
                    res["prefill"].append(d)
                elif key == "LLM_DECODE_AT":
                    res["decode_at"].append(d)
                else:
                    res[key.lower()] = d
        if line.startswith("PROFILE_PHASE:"):
            phase = line.split(":", 1)[1].strip()
        elif line.startswith("LAYERS_JSON:") and phase:
            res["profiles"][phase] = json.loads(line[len("LAYERS_JSON:"):])
            phase = None
    return res


def breakdown(profile: dict, layers: list, per: int = 1) -> dict:
    """{kind: ms per call of the phase} from the profiler's per-layer totals."""
    kind = {L["i"]: L["kind"] for L in layers}
    out = {}
    for L in profile["layers"]:
        if L["calls"]:
            k = kind.get(L["i"], "other")
            out[k] = out.get(k, 0.0) + L["total_us"] / 1000.0 / per
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def check_logits(project: str, names: list, ids: dict, res: dict, logits_path: str,
                 decode: int, study_json: str = None) -> dict:
    """Replay the board's tokens on SimSession; compare every logits vector.
    The simulation's memory as llm_sched_check.py's (CHAT_PLAN §32.3): the
    checkpoint read lazily, the entries' weights in a store beside the logits,
    one session alive at a time."""
    with weight_store.active(os.path.dirname(os.path.abspath(logits_path))):
        return _check_logits(project, names, ids, res, logits_path, decode, study_json)


def _check_logits(project, names, ids, res, logits_path, decode, study_json) -> dict:
    summary = json.load(open(os.path.join(project, "project.json")))
    cfg, W, fmt, fd = lp.load_model(summary.get("assets"), summary.get("formats"), lazy=True)
    fe = lp.frontend(cfg, W, fmt, ctx=summary["context"],
                     prefill_attn=summary.get("prefill_attn", "host"),
                     decode_attn=summary.get("decode_attn", "host"),
                     vsmx=summary.get("vsmx", False), rowops=summary.get("rowops"),
                     drope=summary.get("drope"))
    cgs = lp.make_codegens(fe, summary["buckets"])
    del fe, W
    weight_store.trim()                 # the entries' graphs are built: the raw initializers go
    raw = np.fromfile(logits_path, "<f4").reshape(-1, cfg.V)
    study = json.load(open(study_json)) if study_json and os.path.exists(study_json) else {}
    rep, k = {}, 0
    sess = None
    for pi, name in enumerate(names):
        pr = res["prompts"][pi]
        toks = [s["tok"] for s in pr["steps"]]
        if name.endswith("/turn2"):          # continuation: on top of the previous prompt
            a = sess.prefill(ids[name])
        else:
            sess = None                      # the previous prompt's caches go first
            sess = lp.SimSession(cgs, ctx=summary["context"], buckets=summary["buckets"])
            a = sess.prefill(ids[name][1:])
        exact, first_bad = 0, None
        for s in range(decode + 1):
            b = raw[k]
            k += 1
            same = np.array_equal(a.astype(np.float32).view(np.uint32), b.view(np.uint32))
            exact += same
            if not same and first_bad is None:
                first_bad = s
            if s < decode:
                a = sess.decode(toks[s])
        base, _, turn = name.partition("/")
        st = study.get(base, {}).get("turn2_generated" if turn else "generated")
        rep[name] = {"steps": decode + 1, "bit_exact_steps": exact, "first_mismatch": first_bad,
                     "tokens": toks,
                     "study_tokens_equal": (toks == st[:len(toks)]) if st else None}
        print(f"  [{name}] logits bit-exact {exact}/{decode + 1}"
              + (f" (first mismatch at step {first_bad})" if first_bad is not None else "")
              + (f", greedy tokens {'==' if rep[name]['study_tokens_equal'] else '!='} study emulation"
                 if st else ""), flush=True)
    return rep


def vlm_inputs(summary: dict, images: str):
    """(items [(COCO id, prompt)], library ids per prompt, pixels) of a VLM
    project's image prompts (vlm_study's evaluation prompts)."""
    import vlm_project as vp
    import vlm_sched_check as vc
    import vlm_study as vs
    ids = [int(x) for x in images.split(",")]
    items = [(i, vs.EVAL_PROMPTS[vs.EVAL_IDS.index(i) % len(vs.EVAL_PROMPTS)]
              if i in vs.EVAL_IDS else vs.EVAL_PROMPTS[0]) for i in ids]
    sd = lp.study.study_dir(summary["assets"])
    toks = vc.prompt_tokens(items, summary["assets"], os.path.join(sd, "sched_check", "prompt_ids.json"))
    pixd = vc.pixels(ids, os.path.join(sd, "sched_check"))
    V = summary["config"]["vocab"]
    image_token = json.load(open(os.path.join(summary["assets"], "config.json")))["image_token_id"]
    return items, [vp.library_ids(toks[i], V, image_token) for i, _ in items], [pixd[i] for i, _ in items]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    ap.add_argument("--bert-config", default=None)
    ap.add_argument("--prompts", default=None, help="default: the model's gate prompts")
    ap.add_argument("--second-turn", default=None,
                    help="prompts followed by a second-turn continuation ('' = none; default: the "
                         "first gate prompt)")
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--prefill-lens", default=None,
                    help="prefill timing lengths (default 16,64,256, at most the context - 1)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--decode-at", default="",
                    help="decode ms / token at these positions (prefill to each, then steps)")
    ap.add_argument("--decode-at-steps", type=int, default=8)
    ap.add_argument("--profile", action="store_true", help="also build and run with the profiler")
    ap.add_argument("--reopen", action="store_true", help="llm_close + llm_open cycle")
    ap.add_argument("--study-json", default=None, help="llm_sched_check.py --save output")
    ap.add_argument("--board-lock", default=None)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--install-only", action="store_true",
                    help="upload, build and install libsmollm2.so; no bench or checks")
    ap.add_argument("--jobs", type=int, default=1, help="make -j on the board (default 1)")
    ap.add_argument("--remote-dir", default=None,
                    help="chat install directory on the board: <dir>/lib/lib<model>.so and the "
                         "project sources (default: remote.dir of demo/chat/chat_config.json, "
                         "else /root/kv260_chat)")
    ap.add_argument("--weights-dir", default=None,
                    help="weights directory on the board (default /root/smollm2_weights for "
                         "SmolLM2-135M, /root/<model>_weights for the others)")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--rpu", choices=("auto", "off", "r5"), default="auto",
                    help="when the Cortex-R5 firmware runs (inference-scheduler/rpu_board.py "
                         "--start-only): the library's policy (auto), the A53 (off) or the R5 for "
                         "every run (r5) drives the kernels (INFERENCE_RPU, RPU_PLAN §9)")
    ap.add_argument("--no-lib-check", action="store_true",
                    help="skip llm_lib_check.py (ctypes: exports, threads, chunks, re-open)")
    ap.add_argument("--out", default=None, help="write the results JSON here")
    ap.add_argument("--images", default="39769,1268",
                    help="a VLM project: the COCO images of the image prompts (vlm_study)")
    args = ap.parse_args(argv)
    cfg = bert_config(args.bert_config)
    summary = json.load(open(os.path.join(args.project, "project.json")))
    layers = json.load(open(os.path.join(args.project, "layers.json")))
    if args.install_only and args.skip_build:
        ap.error("--install-only builds; it cannot be combined with --skip-build")
    if args.prefill_lens is None:
        args.prefill_lens = ",".join(str(min(p, summary["context"] - 1)) for p in (16, 64, 256))
    local_prompts = os.path.join(args.project, "prompts.bin")
    vlm = bool(summary.get("vision"))
    args.vlm_images = None
    if not args.install_only and vlm:
        import vlm_host_emu as vhe
        v_items, v_lib_ids, v_pix = vlm_inputs(summary, args.images)
        vhe.write_inputs(args.project, v_lib_ids, v_pix)
        args.vlm_images = os.path.join(args.project, "images.bin")
        names = [f"COCO {i}" for i, _ in v_items]
    elif not args.install_only:
        ids = gate_ids(args.project, args.prompts, args.second_turn)
        names = write_prompts(local_prompts, ids)
    results = {"project": summary, "prompts": [] if args.install_only else names}
    with board_lock(lock_path(cfg, args.board_lock)):
        session = RemoteSession(cfg["ssh"])
        session.connect()
        try:
            out, _, _ = session.exec("grep -E 'CmaFree|CmaTotal' /proc/meminfo | tr -s ' '", timeout=15)
            print(f"board: {out.strip()}", flush=True)
            remote_dir = args.remote_dir or chat_remote_dir()
            paths = board_paths(summary.get("model", DEFAULT_MODEL), remote_dir, args.weights_dir)
            remote_proj, lib, weights_dir = paths["proj"], paths["lib"], paths["weights"]
            if not args.skip_build:
                t0 = time.monotonic()
                n = upload_project(session, args.project, remote_proj)
                print(f"  upload: {n} files ({time.monotonic() - t0:.0f} s)", flush=True)
                s = sync_weights(session, Path(args.project) / "weights", weights_dir)
                print(f"  weights: {'OK' if s.ok else 'FAIL'} {s.output} ({s.duration:.0f} s)",
                      flush=True)
                if not s.ok:
                    return 1
                build(session, remote_proj, cfg, summary["active_kernels"], args.profile,
                      args.jobs, weights_dir)
                session.exec_checked(f"mkdir -p {os.path.dirname(lib)} && cp {remote_proj}/build/libsmollm2.so "
                                     f"{lib}", timeout=30)
                out, _, _ = session.exec(f"nm -D --defined-only {lib} "
                                         f"| awk '{{print $3}}' | sort", timeout=30)
                syms = [s for s in out.split() if s]
                results["exported"] = syms
                print(f"  {os.path.basename(lib)} exports: {syms}", flush=True)
                if args.install_only:
                    print(f"installed {lib} (weights {weights_dir})")
                    return 0
            sftp = session._client.open_sftp()                   # noqa: SLF001
            session.exec_checked(f"mkdir -p {RUN_DIR}", timeout=15)
            sftp.put(local_prompts, f"{RUN_DIR}/prompts.bin")
            if args.vlm_images:
                sftp.put(args.vlm_images, f"{RUN_DIR}/images.bin")
            # the build's and the uploads' page cache sits in the CMA area: clean it
            # before the pool's contiguous allocation (the 360M's 795 MB failed with
            # 990 MB free after a build, 2026-10-13; src/remote/cma.py)
            from src.remote.cma import clean_cma, describe
            print(f"  cma: {describe(clean_cma(session)['after'])}", flush=True)
            text = run_bench(session, remote_proj, "build", args, "main")
            res = parse(text)
            local_logits = os.path.join(args.project, "logits_board.bin")
            sftp.get(f"{RUN_DIR}/logits_main.bin", local_logits)
            results["bench"] = res
            if args.profile:
                pargs = argparse.Namespace(**vars(args))
                pargs.reopen = False
                ptext = run_bench(session, remote_proj, "build_prof", pargs, "prof")
                pres = parse(ptext)
                # decode: the profile covers the first prompt's decode steps;
                # prefill_<n>: llm_bench resets it before each repetition, so
                # it holds exactly one call
                results["profile"] = {
                    ph: breakdown(p, layers, per=(args.decode if ph == "decode" else 1))
                    for ph, p in pres["profiles"].items()}
                results["profile_runs"] = {"prompts": pres["prompts"], "prefill": pres["prefill"],
                                           "summary": pres.get("llm_summary")}
                # per layer, for the performance models (inference-scheduler
                # TACTICS_PLAN §4.4): the called layers of every phase
                results["profile_layers"] = {
                    ph: [{k: ly[k] for k in ("i", "name", "calls", "mean_us", "min_us", "total_us")
                          if k in ly} for ly in p.get("layers", []) if ly.get("calls")]
                    for ph, p in pres["profiles"].items()}
            if not args.no_lib_check:
                sftp.put(os.path.join(HERE, "llm_lib_check.py"), f"{RUN_DIR}/llm_lib_check.py")
                la = "" if vlm else " " + shlex.quote(lib_check_args(args.project, ids))
                out, err, rc = session.exec(f"cd {RUN_DIR} && python3 llm_lib_check.py "
                                            f"{lib}{la}", timeout=1800)
                line = next((ln for ln in out.splitlines() if ln.startswith("LLM_LIB_CHECK:")), None)
                results["lib_check"] = json.loads(line.split(":", 1)[1]) if line else {
                    "error": (out + err)[-2000:]}
                print(f"  lib check (ctypes): {results['lib_check']}", flush=True)
            sftp.close()
        finally:
            session.exec(f"rm -rf {RUN_DIR}", timeout=30)   # the run's inputs / outputs, downloaded
            session.close()
    o = res.get("llm_open", {})
    print(f"llm_open {o.get('open_ms')} ms, CmaFree {o.get('cma_free_kb_before')} -> "
          f"{o.get('cma_free_kb_after')} kB "
          f"({(o.get('cma_free_kb_before', 0) - o.get('cma_free_kb_after', 0)) / 1024:.1f} MB)")
    print(f"decode {res.get('llm_summary', {}).get('decode_ms_mean')} ms/token; prefill "
          + ", ".join(f"{p['n']}: {p['best_ms']:.0f} ms" for p in res["prefill"]))
    if res.get("cpu_s"):
        print(f"A53 CPU of the bench (--rpu {args.rpu}): user {res['cpu_s']['user']:.1f} s, "
              f"system {res['cpu_s']['system']:.1f} s")
    if res["decode_at"]:
        print("decode by position: " + ", ".join(
            f"{d['pos']}: {d['mean_ms']:.1f} ms (fnv {d['fnv']})" for d in res["decode_at"]))
    if "llm_reopen" in res:
        print(f"re-open: {res['llm_reopen']}")
    for ph, bd in results.get("profile", {}).items():
        print(f"profile {ph}: " + ", ".join(f"{k} {v:.2f} ms" for k, v in bd.items()))
    for im in res.get("images", []):
        print(f"image {im['i']}: llm_image {im['ms']:.0f} ms")
    if not args.no_check and vlm:
        results["check"] = vhe.check(os.path.abspath(args.project), v_items, v_lib_ids, v_pix, res,
                                     local_logits, args.decode)
    elif not args.no_check:
        results["check"] = check_logits(args.project, names, ids, res, local_logits,
                                        args.decode, args.study_json)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=1)
    ok = all(r["bit_exact_steps"] == r["steps"] for r in results.get("check", {}).values())
    print(_green("BOARD GATE: logits bit-exact") if ok else _red("BOARD GATE: MISMATCH"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
