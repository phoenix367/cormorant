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
from dataclasses import dataclass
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


HOSTS = ("soc", "pcie")


def host(platform: str = None) -> str:
    """How the platform's host drives the kernels: ``"soc"`` (the KV260: the
    A53 or the R5 on the same chip) or ``"pcie"`` (the BCU-1525: an x86 host
    over PCIe through the card's command sequencer, where every host op ends
    a sequencer program).  The platform JSON's ``host``, default ``"soc"``."""
    p = platform or name()
    v = _load(p).get("host", "soc")
    if v not in HOSTS:
        raise PlatformConfigError(f"platform {p}: host {v!r} is not one of {HOSTS}")
    return str(v)


def kernel_flag(kernel: str, key: str, default: bool, platform: str = None) -> bool:
    """An optional boolean of ``kernels.<kernel>`` (the 8-bit platform's
    ``vectorop.div``, ``pool.lp``, ``rowops.i8``), ``default`` when absent."""
    section = _load(platform or name()).get("kernels", {}).get(kernel, {})
    v = section.get(key, default)
    if not isinstance(v, bool):
        raise PlatformConfigError(f"platform {platform or name()}: kernels.{kernel}.{key} must be a boolean")
    return v


@dataclass(frozen=True)
class Conv8Build:
    """ConvKernel8's build configuration (doc/plans/CONV8_WIDE_PLAN.md §3): the
    parameters of the IP the platform's bitstream carries.  The KV260's values
    are the defaults; the BCU-1525's bitstream takes the wide ones."""

    xb:    int = 16        # bytes per data word on gmem0 (x), gmem1 (weights) and gmem3 (y)
    npix:  int = 2         # output pixels per grid instant
    pbank: bool = False    # an accumulator bank per pixel
    cbal:  bool = False    # chunks of equal height where a job has several m-groups

    @property
    def wide(self) -> bool:
        """Ports wider than 16 bytes or more than two pixels an instant: the
        scheduler's wide-configuration rules apply (``src/matmul_conv8.py``)."""
        return self.xb > 16 or self.npix > 2

    @property
    def macs(self) -> int:
        """MACs a grid instant: NPIX pixels x 16 output x 32 input channels."""
        return self.npix * 16 * 32


XB_VALUES, NPIX_VALUES = (16, 32, 64), (2, 4)


def conv8_build(platform: str = None) -> Conv8Build:
    """``kernels.conv``'s ``xb`` / ``npix`` / ``pbank`` / ``cbal`` of the platform
    (the 8-bit ones; the KV260's values where absent)."""
    p = platform or name()
    section = _load(p).get("kernels", {}).get("conv", {})
    d = Conv8Build()
    xb, npix = section.get("xb", d.xb), section.get("npix", d.npix)
    if isinstance(xb, bool) or xb not in XB_VALUES:
        raise PlatformConfigError(f"platform {p}: kernels.conv.xb must be one of {XB_VALUES}")
    if isinstance(npix, bool) or npix not in NPIX_VALUES:
        raise PlatformConfigError(f"platform {p}: kernels.conv.npix must be one of {NPIX_VALUES}")
    return Conv8Build(xb=int(xb), npix=int(npix), pbank=kernel_flag("conv", "pbank", d.pbank, p),
                      cbal=kernel_flag("conv", "cbal", d.cbal, p))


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
