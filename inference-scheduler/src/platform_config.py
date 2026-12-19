# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""The platform's kernel configuration: which kernel set its bitstream carries.

``platforms/<AXI_PLATFORM>.json`` (default ``kv260``) names it with the
top-level ``"config"`` key:

- ``"i16"`` (the key absent): the int16 kernels — VectorOPKernel, MatmulKernel,
  ConvKernel, PoolingKernel, RowOpsKernel (every bitstream to date);
- ``"i8"``: the 8-bit configuration's kernels (doc/plans/INT8_PLAN.md §10, §11.9:
  ConvKernel8, VectorOPKernel8, PoolingKernel8, RowOpsKernel8 — every MatMul on
  ConvKernel8, no MatmulKernel8),
  ``platforms/kv260_i8.json``.  The kernel names the scheduler's nodes use are
  the same; the drivers, register maps and arithmetic are the 8-bit kernels'
  (``src/int8_spec.py``, ``src/rowops_spec.py``'s ``K_I8``).

Read at call time (not frozen at import), so a test can switch it with
``AXI_PLATFORM`` or ``mock.patch.dict(os.environ, ...)``.  The kernels' bounds
stay in the ``_<kernel>_hw_config`` resolvers, which read the same file.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

_PLATFORMS_DIR = Path(__file__).resolve().parent.parent.parent / "platforms"
DEFAULT_PLATFORM = "kv260"
CONFIGS = ("i16", "i8")


class PlatformConfigError(RuntimeError):
    """The platform JSON's ``config`` (or one of the 8-bit capability flags) is invalid."""


def name() -> str:
    """The platform's name: ``AXI_PLATFORM``, else ``kv260``."""
    return os.environ.get("AXI_PLATFORM") or DEFAULT_PLATFORM


@lru_cache(maxsize=None)
def _load(platform: str) -> Dict[str, object]:
    path = _PLATFORMS_DIR / f"{platform}.json"
    if not path.is_file():
        raise PlatformConfigError(f"Platform file not found: {path}")
    with path.open() as f:
        data = json.load(f)
    cfg = data.get("config", "i16")
    if cfg not in CONFIGS:
        raise PlatformConfigError(f"{path}: config {cfg!r} is not one of {CONFIGS}")
    return data


def config(platform: str = None) -> str:
    """``"i16"`` or ``"i8"`` for the platform (default: :func:`name`)."""
    return str(_load(platform or name()).get("config", "i16"))


def is_i8(platform: str = None) -> bool:
    """The platform carries the 8-bit kernels."""
    return config(platform) == "i8"


def kernel_flag(kernel: str, key: str, default: bool, platform: str = None) -> bool:
    """An optional boolean of ``kernels.<kernel>`` (the 8-bit platform's
    ``vectorop.div``, ``pool.lp``, ``rowops.i8``), ``default`` when absent."""
    section = _load(platform or name()).get("kernels", {}).get(kernel, {})
    v = section.get(key, default)
    if not isinstance(v, bool):
        raise PlatformConfigError(f"platform {platform or name()}: kernels.{kernel}.{key} must be a boolean")
    return v


def kernel_mhz(platform: str = None) -> Optional[float]:
    """The kernel clock (MHz) of the platform's bitstreams, its top-level
    ``"kernel_mhz"`` (kv260_i8: 285.714, INT8_PLAN §11.12), or None when the
    platform does not name one (the int16 bitstreams' 250 MHz,
    ``cost_model.KERNEL_MHZ``)."""
    v = _load(platform or name()).get("kernel_mhz")
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
        raise PlatformConfigError(f"platform {platform or name()}: kernel_mhz must be a positive number")
    return float(v)
