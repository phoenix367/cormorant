# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the BERT-SQuAD demo scripts: paths, config loading
(with a copy-pasteable bootstrap message when the config is missing), the
study module import, and the preprocessed-input readers.

The tokenizer, SQuAD feature builder, span decoding and SQuAD EM / F1 live
in the stdlib-only squad_text.py (shared with the chat server in demo/chat/)
and are re-exported by bert_study.py, which holds the numpy reference
interpreter; the demo imports them through bert_study rather than keeping a
second copy.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
DEMO_DIR    = SCRIPTS_DIR.parent
REPO_ROOT   = DEMO_DIR.parent.parent
SCHED_DIR   = REPO_ROOT / "inference-scheduler"
CONFIG      = DEMO_DIR / "bert_squad_config.json"
EXAMPLE     = DEMO_DIR / "bert_squad_config.json.example"
# The scheduler's platform (AXI_PLATFORM, platforms/<name>.json): kv260 (int16) builds in build/,
# another one — kv260_i8, the 8-bit configuration — in build_<name>/, so neither overwrites the
# other's project, reference cache or results; set_platform() switches (demo/chat/deploy.py).
PLATFORM    = os.environ.get("AXI_PLATFORM") or "kv260"


def _build_dir(platform: str) -> Path:
    return DEMO_DIR / ("build" if platform == "kv260" else f"build_{platform}")


BUILD_DIR   = _build_dir(PLATFORM)
PROJECT_DIR = BUILD_DIR / "project"
PROJECT_SUMMARY = BUILD_DIR / "project.json"


def set_platform(platform: str) -> None:
    """Target ``platform`` from here on: AXI_PLATFORM for the scheduler, and this module's
    build paths (modules that import them by name afterwards see the new ones)."""
    global PLATFORM, BUILD_DIR, PROJECT_DIR, PROJECT_SUMMARY
    os.environ["AXI_PLATFORM"] = PLATFORM = platform
    BUILD_DIR = _build_dir(platform)
    PROJECT_DIR = BUILD_DIR / "project"
    PROJECT_SUMMARY = BUILD_DIR / "project.json"

for _p in (str(SCRIPTS_DIR), str(SCHED_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Role -> ONNX tensor name for bertsquad-12 (overridable under "io" in the
# config).  Roles, not C names: the C names come from OnnxGraph.
DEFAULT_IO = {
    "input_ids":      "input_ids:0",
    "segment_ids":    "segment_ids:0",
    "input_mask":     "input_mask:0",
    "unique_ids":     "unique_ids_raw_output___9:0",
    "start_logits":   "unstack:0",
    "end_logits":     "unstack:1",
    "unique_ids_out": "unique_ids:0",
}
INPUT_ROLES  = ("input_ids", "segment_ids", "input_mask", "unique_ids")
OUTPUT_ROLES = ("start_logits", "end_logits", "unique_ids_out")
OPTIONAL_ROLES = ("unique_ids", "unique_ids_out")


def log(msg: str = "") -> None:
    print(msg, file=sys.stderr, flush=True)


# ── config ───────────────────────────────────────────────────────────────────

def format_missing_config(path: Path) -> str:
    lines = ["", "ERROR: BERT-SQuAD demo config not found.", "",
             f"  Expected at: {path}"]
    if EXAMPLE.exists():
        lines += [
            f"  Example   : {EXAMPLE}", "",
            "To bootstrap the demo:", "",
            f"  cp '{EXAMPLE}' '{path}'",
            f"  $EDITOR '{path}'", "",
            "Required edits before the first run:",
            "  - ssh.host / ssh.user / ssh.key_file  (the KV260)",
            "  - local.driver_dirs.{VectorOPKernel,MatmulKernel} (driver sources:",
            "      make driver_vectorop_rtl driver_matmul_rtl from build/)",
            "  - model  (bertsquad-12-simplified.onnx; downloaded to assets/models/ when missing)",
            "", f"See {DEMO_DIR / 'README.md'} for every field.", ""]
    return "\n".join(lines)


def load_config(path: Optional[str] = None) -> dict:
    p = Path(path) if path else CONFIG
    if not p.exists():
        print(format_missing_config(p), file=sys.stderr)
        sys.exit(2)
    with open(p) as f:
        cfg = json.load(f)
    # the platform's own settings (its drivers, the board's weights directory) over the rest
    over = (cfg.get("platforms") or {}).get(PLATFORM)
    if over:
        _merge(cfg, over)
    io = dict(DEFAULT_IO)
    io.update({k: v for k, v in (cfg.get("io") or {}).items() if not k.startswith("_")})
    cfg["io"] = io
    return cfg


def _merge(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v


def demo_path(value: str) -> Path:
    """Resolve a config path: absolute, or relative to demo/bert_squad/."""
    p = Path(os.path.expanduser(value))
    return p if p.is_absolute() else (DEMO_DIR / p)


def model_path(cfg: dict) -> Path:
    return demo_path(cfg.get("model", "assets/models/bertsquad-12-simplified.onnx"))


def preprocessed_dir(cfg: dict) -> Path:
    return demo_path(cfg.get("inputs", {}).get("out_dir", "assets/preprocessed"))


def ensure_asset(name: str, path: Path) -> Path:
    """path, downloaded first when missing (scripts/fetch_assets.py: "model",
    "vocab", "squad_dev"); exits with the error when that fails."""
    import fetch_assets
    try:
        return fetch_assets.ensure(name, path)
    except fetch_assets.FetchError as e:
        log(f"error: {e}")
        sys.exit(1)


# ── the 8-bit platform ──────────────────────────────────────────────────────

def is_i8() -> bool:
    """The scheduler targets the 8-bit platform (AXI_PLATFORM=kv260_i8)."""
    from src import platform_config
    return platform_config.is_i8()


def i8_options(cfg: dict):
    """(formats JSON, eb) of the 8-bit library (config "i8": "formats", "eb"): the
    calibration of bert_study.py --save-formats; eb, the linears' input rounded into int8
    blocks on load (bert_study.py policy sched+vsmx+iln+w8eb, else ...+w8)."""
    o = cfg.get("i8", {})
    return demo_path(o.get("formats", "bertsquad-12_w8_formats.json")), bool(o.get("eb", True))


def sched_model(cfg: dict) -> Path:
    """The model the scheduler takes: the ONNX model, or on the 8-bit platform its 8-bit
    library graph (inference-scheduler/src/bert8.py), written under build/ and rewritten when
    the model, the formats or bert8.py is newer."""
    src = model_path(cfg)
    if not is_i8():
        return src
    formats, eb = i8_options(cfg)
    out = BUILD_DIR / f"{src.stem}_w8{'eb' if eb else ''}.onnx"
    deps = [src, formats, SCHED_DIR / "src" / "bert8.py"]
    if not out.exists() or any(p.stat().st_mtime > out.stat().st_mtime for p in deps):
        import onnx
        from src import bert8
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        onnx.save(bert8.rewrite(onnx.load(str(src)), bert8.load_formats(formats), eb=eb), str(tmp))
        os.replace(tmp, out)
    return out


def pool_bytes(project_dir: Optional[Path] = None) -> Optional[int]:
    """The DMA pool the generated library allocates, in bytes: inference_init()'s one
    contiguous allocation (the weights, the intermediates and the row-ops descriptor area),
    the CMA the library holds besides its small buffers — not INFERENCE_BUF_POOL_SIZE_BYTES,
    an upper bound without slot reuse.  ``project_dir`` defaults to the platform's project;
    None when it is not generated."""
    import re
    d = Path(project_dir) if project_dir else PROJECT_DIR
    try:
        src = (d / "src" / "inference.c").read_text()
        hdr = (d / "include" / "inference.h").read_text()
    except OSError:
        return None
    n = re.search(r"s_alloc_pool = inference_buf_alloc\((\d+)u\);", src)
    bpe = re.search(r"#define INFERENCE_BYTES_PER_ELEM\s+(\d+)u", hdr)
    return int(n.group(1)) * int(bpe.group(1)) if n and bpe else None


# ── study module ─────────────────────────────────────────────────────────────

def import_study(cfg: dict):
    """Import bert_study with this config's model / asset locations (it
    reads BERT_SQUAD_MODEL / BERT_SQUAD_ASSETS at import time)."""
    inp = cfg.get("inputs", {})
    vocab = demo_path(inp.get("vocab", "assets/vocab.txt"))
    os.environ["BERT_SQUAD_ASSETS"] = str(vocab.parent)
    os.environ["BERT_SQUAD_MODEL"] = str(model_path(cfg))
    import bert_study  # noqa: E402
    bert_study.HERE = str(vocab.parent)
    bert_study.MODEL = str(model_path(cfg))
    return bert_study


# ── preprocessed inputs ──────────────────────────────────────────────────────

def load_features(cfg: dict) -> dict:
    p = preprocessed_dir(cfg) / "features.json"
    if not p.exists():
        log(f"error: {p} not found — run scripts/prepare_inputs.py first")
        sys.exit(1)
    return json.loads(p.read_text())


def load_inputs(cfg: dict, seq: int) -> np.ndarray:
    """inputs.bin -> int16 array [N, 3, seq] (input_ids, segment_ids, input_mask)."""
    p = preprocessed_dir(cfg) / "inputs.bin"
    raw = np.fromfile(p, dtype="<i2")
    if raw.size % (3 * seq):
        raise ValueError(f"{p}: {raw.size} int16 values is not a multiple of 3 x {seq}")
    return raw.reshape(-1, 3, seq)


def feeds_for(io: Dict[str, str], rec: np.ndarray, uid: int) -> Dict[str, np.ndarray]:
    """ONNX feeds (int64, [1, seq]) for one inputs.bin record."""
    f = {io["input_ids"]:   rec[0].astype(np.int64)[None, :],
         io["segment_ids"]: rec[1].astype(np.int64)[None, :],
         io["input_mask"]:  rec[2].astype(np.int64)[None, :]}
    if io.get("unique_ids"):
        f[io["unique_ids"]] = np.array([uid], np.int64)
    return f


def sha1_of_files(paths: List[Path]) -> str:
    h = hashlib.sha1()
    for p in sorted(paths):
        h.update(str(p.relative_to(REPO_ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()
