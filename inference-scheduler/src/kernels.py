# Copyright 2025 GradeBuilder SL
# Modifications copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
Central registry of hardware kernels.

To add a new kernel:
  1. Append a KernelDesc entry to KERNEL_REGISTRY (this file).
  2. Implement a KernelNode subclass in nodes.py with matching kernel_name.

Everything else — driver file selection, CMakeLists, inference_init() signature,
UIO device name macros — is derived automatically from the registry.

The 8-bit platform (``platforms/kv260_i8.json``, ``src/platform_config.py``)
carries the 8-bit kernels under the same names: their entries differ in the
driver (``x<kernel>8``), its C type and the register map's length.
``KERNEL_REGISTRY`` resolves to the current platform's set at each lookup.
"""

from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Dict, Iterator, List, Tuple

from . import platform_config


__all__ = ["KernelDesc", "KERNEL_REGISTRY", "registry", "rename_8bit"]


@dataclass(frozen=True)
class KernelDesc:
    """Describes a single hardware accelerator kernel."""

    name: str          # "VectorOPKernel"    — matches node.kernel_name
    driver_prefix: str # "xvectoropkernel"   — lowercase filename prefix
    c_type: str        # "XVectoropkernel"   — C struct type from driver header
    uio_default: str   # "VectorOPKernel_0"  — UIO sysfs name (DT node label)
    axi_base: int      # 0xA000_0000         — AXI-Lite ctrl register base

    # Driver source file names (relative, copied into project driver/)
    driver_files: Tuple[str, ...] = ()
    driver_readme: str = ""

    # The Cortex-R5 firmware's lane of this kernel (runtime/rpu/rpu_ctrl.h
    # RPU_LANE_*: the registry order) and its argument registers from offset
    # 0x10 in 32-bit words (the end of its register map, kernels/<k>_rtl/
    # scripts/gen_driver.py; the control blocks decode 7 or 8 address bits, so a
    # write past the map would alias onto a register — test_kernels checks it).
    rpu_lane: int = 0
    rpu_reg_words: int = 0

    @property
    def c_var(self) -> str:
        """Static C instance variable name, e.g. 's_vectoropkernel'."""
        return f"s_{self.name.lower()}"

    @property
    def init_param(self) -> str:
        """C parameter name for inference_init(), e.g. 'vectoropkernel_instance'."""
        return f"{self.name.lower()}_instance"

    @property
    def instance_macro(self) -> str:
        """CMake / C preprocessor macro for the UIO device name override.
        e.g. 'INFERENCE_VECTOROPKERNEL_INSTANCE'."""
        return f"INFERENCE_{self.name.upper()}_INSTANCE"


# ---------------------------------------------------------------------------
# VectorOPKernel
# ---------------------------------------------------------------------------

_VECTOROP_DRIVER_FILES: Tuple[str, ...] = (
    "xvectoropkernel.h",
    "xvectoropkernel_hw.h",
    "xvectoropkernel.c",
    "xvectoropkernel_sinit.c",   # copied, not built (bare metal: base addresses)
    "xvectoropkernel_linux.c",   # LINUX target
)

_VECTOROP_README = """\
# driver/

Place XVectoropkernel driver sources here before building.

Required files:
  xvectoropkernel.h
  xvectoropkernel_hw.h
  xvectoropkernel.c
  xvectoropkernel_sinit.c   (copied, not built: bare metal initialises from base addresses)
  xvectoropkernel_linux.c   (used by INFERENCE_TARGET=LINUX)

These are the RTL VectorOPKernel's driver (the HLS driver's API), written by
kernels/vectorop_rtl/scripts/gen_driver.py.  Generate them in the axi_demo
build directory (build/):

  make driver_vectorop_rtl

then copy them from

  <axi_demo>/build/kernels/vectorop_rtl/driver/VectorOPKernel_v1_0/src/

or re-run inference_scheduler.py with:

  --driver-dir <axi_demo>/build/kernels/vectorop_rtl/driver/VectorOPKernel_v1_0/src
"""

# ---------------------------------------------------------------------------
# MatmulKernel
# ---------------------------------------------------------------------------

_MATMUL_DRIVER_FILES: Tuple[str, ...] = (
    "xmatmulkernel.h",
    "xmatmulkernel_hw.h",
    "xmatmulkernel.c",
    "xmatmulkernel_sinit.c",     # copied, not built (bare metal: base addresses)
    "xmatmulkernel_linux.c",     # LINUX target
)

_MATMUL_README = """\
# driver/

Place XMatmulkernel driver sources here before building.

Required files:
  xmatmulkernel.h
  xmatmulkernel_hw.h
  xmatmulkernel.c
  xmatmulkernel_sinit.c   (copied, not built: bare metal initialises from base addresses)
  xmatmulkernel_linux.c   (used by INFERENCE_TARGET=LINUX)

These are the RTL MatmulKernel's driver (the HLS driver's API), written by
kernels/matmul_rtl/scripts/gen_driver.py.  Generate them in the axi_demo
build directory (build/):

  make driver_matmul_rtl

then copy them from

  <axi_demo>/build/kernels/matmul_rtl/driver/MatmulKernel_v1_0/src/

or re-run inference_scheduler.py with:

  --driver-dir <axi_demo>/build/kernels/matmul_rtl/driver/MatmulKernel_v1_0/src
"""

# ---------------------------------------------------------------------------
# ConvKernel
# ---------------------------------------------------------------------------

_CONV_DRIVER_FILES: Tuple[str, ...] = (
    "xconvkernel.h",
    "xconvkernel_hw.h",
    "xconvkernel.c",
    "xconvkernel_sinit.c",    # copied, not built (bare metal: base addresses)
    "xconvkernel_linux.c",    # LINUX target
)

_CONV_README = """\
# driver/

Place XConvkernel driver sources here before building.

Required files:
  xconvkernel.h
  xconvkernel_hw.h
  xconvkernel.c
  xconvkernel_sinit.c   (copied, not built: bare metal initialises from base addresses)
  xconvkernel_linux.c   (used by INFERENCE_TARGET=LINUX)

These are the RTL ConvKernel's driver (the HLS driver's API), written by
kernels/conv_rtl/scripts/gen_driver.py.  Generate them in the axi_demo
build directory (build/):

  make driver_conv_rtl

then copy them from

  <axi_demo>/build/kernels/conv_rtl/driver/ConvKernel_v1_0/src/

or re-run inference_scheduler.py with:

  --driver-dir <axi_demo>/build/kernels/conv_rtl/driver/ConvKernel_v1_0/src
"""

# ---------------------------------------------------------------------------
# PoolKernel
# ---------------------------------------------------------------------------

_POOL_DRIVER_FILES: Tuple[str, ...] = (
    "xpoolingkernel.h",
    "xpoolingkernel_hw.h",
    "xpoolingkernel.c",
    "xpoolingkernel_sinit.c",    # copied, not built (bare metal: base addresses)
    "xpoolingkernel_linux.c",    # LINUX target
)

_POOL_README = """\
# driver/

Place XPoolingkernel driver sources here before building.

Required files:
  xpoolingkernel.h
  xpoolingkernel_hw.h
  xpoolingkernel.c
  xpoolingkernel_sinit.c   (copied, not built: bare metal initialises from base addresses)
  xpoolingkernel_linux.c   (used by INFERENCE_TARGET=LINUX)

These are the RTL PoolingKernel's driver (the HLS driver's API), written by
kernels/pool_rtl/scripts/gen_driver.py.  Generate them in the axi_demo
build directory (build/):

  make driver_pool_rtl

then copy them from

  <axi_demo>/build/kernels/pool_rtl/driver/PoolingKernel_v1_0/src/

or re-run inference_scheduler.py with:

  --driver-dir <axi_demo>/build/kernels/pool_rtl/driver/PoolingKernel_v1_0/src
"""

# ---------------------------------------------------------------------------
# RowOpsKernel (the row-ops unit, doc/plans/HOSTOPS_PLAN.md)
# ---------------------------------------------------------------------------

_ROWOPS_DRIVER_FILES: Tuple[str, ...] = (
    "xrowopskernel.h",
    "xrowopskernel_hw.h",
    "xrowopskernel.c",
    "xrowopskernel_sinit.c",     # copied, not built (bare metal: base addresses)
    "xrowopskernel_linux.c",     # LINUX target
)

_ROWOPS_README = """\
# driver/

Place XRowopskernel driver sources here before building.

Required files:
  xrowopskernel.h
  xrowopskernel_hw.h
  xrowopskernel.c
  xrowopskernel_sinit.c   (copied, not built: bare metal initialises from base addresses)
  xrowopskernel_linux.c   (used by INFERENCE_TARGET=LINUX)

These are the RowOpsKernel's driver (the HLS drivers' API), written by
kernels/rowops_rtl/scripts/gen_driver.py.  Generate them in the axi_demo
build directory (build/):

  make driver_rowops_rtl

then copy them from

  <axi_demo>/build/kernels/rowops_rtl/driver/RowOpsKernel_v1_0/src/

or re-run inference_scheduler.py with:

  --driver-dir <axi_demo>/build/kernels/rowops_rtl/driver/RowOpsKernel_v1_0/src
"""

# ---------------------------------------------------------------------------
# Registry — ordered dict; iteration order defines init order in generated C.
# To add a new kernel, append a new entry here.
# ---------------------------------------------------------------------------

_I16_REGISTRY: Dict[str, KernelDesc] = {
    "VectorOPKernel": KernelDesc(
        name="VectorOPKernel",
        rpu_lane=0,
        rpu_reg_words=28,
        driver_prefix="xvectoropkernel",
        c_type="XVectoropkernel",
        uio_default="VectorOPKernel_0",
        axi_base=0xA000_0000,
        driver_files=_VECTOROP_DRIVER_FILES,
        driver_readme=_VECTOROP_README,
    ),
    "MatmulKernel": KernelDesc(
        name="MatmulKernel",
        rpu_lane=1,
        rpu_reg_words=29,
        driver_prefix="xmatmulkernel",
        c_type="XMatmulkernel",
        uio_default="MatmulKernel_0",
        axi_base=0xA001_0000,
        driver_files=_MATMUL_DRIVER_FILES,
        driver_readme=_MATMUL_README,
    ),
    "ConvKernel": KernelDesc(
        name="ConvKernel",
        rpu_lane=2,
        rpu_reg_words=51,              # 0x10 .. 0xDB (the y pattern's 0xC8 / 0xD0 / 0xD8, RPU_PLAN §13.2)
        driver_prefix="xconvkernel",
        c_type="XConvkernel",
        uio_default="ConvKernel_0",
        axi_base=0xA002_0000,
        driver_files=_CONV_DRIVER_FILES,
        driver_readme=_CONV_README,
    ),
    "PoolKernel": KernelDesc(
        name="PoolKernel",
        rpu_lane=3,
        rpu_reg_words=39,
        driver_prefix="xpoolingkernel",
        c_type="XPoolingkernel",
        uio_default="PoolKernel_0",
        axi_base=0xA003_0000,
        driver_files=_POOL_DRIVER_FILES,
        driver_readme=_POOL_README,
    ),
    "RowOpsKernel": KernelDesc(
        name="RowOpsKernel",
        rpu_lane=4,
        rpu_reg_words=27,              # 0x10 .. 0x7B (the chain's 0x70 / 0x74 / 0x78, RPU_PLAN §13.3)
        driver_prefix="xrowopskernel",
        c_type="XRowopskernel",
        uio_default="RowOpsKernel_0",
        axi_base=0xA004_0000,
        driver_files=_ROWOPS_DRIVER_FILES,
        driver_readme=_ROWOPS_README,
    ),
}


# ---------------------------------------------------------------------------
# The 8-bit configuration's kernels (doc/plans/INT8_PLAN.md §10): the same
# names, lanes, bases and UIO names; their drivers are kernels/<k>_i8_rtl/
# scripts/gen_driver.py's (x<kernel>8, X<Kernel>8), their register maps longer.
# ---------------------------------------------------------------------------

_I8_DRIVER = {   # name -> (driver prefix, C type, argument words from 0x10, the kernel's directory)
    # VectorOPKernel8 to 0xBB: smx_ncol at 0xB8 (the narrow softmax, doc/plans/CONV8_WIDE_PLAN.md §9)
    "VectorOPKernel": ("xvectoropkernel8", "XVectoropkernel8", 43, "vectorop_i8_rtl", "VectorOPKernel8"),
    "ConvKernel":     ("xconvkernel8", "XConvkernel8", 62, "conv_i8_rtl", "ConvKernel8"),   # to 0x107: the delta plane
    "PoolKernel":     ("xpoolingkernel8", "XPoolingkernel8", 43, "pool_i8_rtl", "PoolingKernel8"),
    "RowOpsKernel":   ("xrowopskernel8", "XRowopskernel8", 27, "rowops_i8_rtl", "RowOpsKernel8"),
}


def _i8_files(prefix: str) -> Tuple[str, ...]:
    return (f"{prefix}.h", f"{prefix}_hw.h", f"{prefix}.c", f"{prefix}_sinit.c", f"{prefix}_linux.c")


def _i8_readme(prefix: str, c_type: str, kdir: str, ip: str) -> str:
    files = "\n".join(f"  {f}" for f in _i8_files(prefix))
    return (f"# driver/\n\nPlace {c_type} driver sources here before building.\n\n"
            f"Required files:\n{files}\n\n"
            f"These are {ip}'s driver (the 8-bit configuration, doc/plans/INT8_PLAN.md),\n"
            f"written by kernels/{kdir}/scripts/gen_driver.py.  Generate them in the\n"
            f"axi_demo build directory (build/):\n\n  make driver_{kdir}\n\n"
            f"then copy them from\n\n  <axi_demo>/build/kernels/{kdir}/driver/{ip}_v1_0/src/\n")


_I8_REGISTRY: Dict[str, KernelDesc] = {
    name: replace(kd, driver_prefix=_I8_DRIVER[name][0], c_type=_I8_DRIVER[name][1],
                  rpu_reg_words=_I8_DRIVER[name][2], driver_files=_i8_files(_I8_DRIVER[name][0]),
                  driver_readme=_i8_readme(*_I8_DRIVER[name][:2], *_I8_DRIVER[name][3:]))
    for name, kd in _I16_REGISTRY.items() if name in _I8_DRIVER
}


def registry(config: str = None) -> Dict[str, KernelDesc]:
    """The kernel set of a configuration (``"i16"`` / ``"i8"``; default: the
    current platform's, ``platform_config.config()``).  The 8-bit configuration has
    no MatmulKernel8 (INT8_PLAN §11.9: every MatMul on ConvKernel8; the platform's
    ``kernels.matmul.present`` is false)."""
    return _I8_REGISTRY if (config or platform_config.config()) == "i8" else _I16_REGISTRY


class _PlatformRegistry(Mapping):
    """``KERNEL_REGISTRY``: the current platform's kernel set, resolved at each
    lookup (importers hold this object, so a platform switch reaches them)."""

    def __getitem__(self, name: str) -> KernelDesc:
        return registry()[name]

    def __iter__(self) -> Iterator[str]:
        return iter(registry())

    def __len__(self) -> int:
        return len(registry())

    def __repr__(self) -> str:
        return f"KERNEL_REGISTRY({platform_config.config()}: {list(registry())})"


KERNEL_REGISTRY: Mapping = _PlatformRegistry()


def rename_8bit(text: str) -> str:
    """Generated C on the 8-bit platform: VectorOPKernel8's, RowOpsKernel8's and
    PoolingKernel8's int16 calls are the int16 kernels' (VectorOPKernel8 keeps every
    register and adds fmt / shift / clip_lo / clip_hi, PoolingKernel8 fmt / shift;
    RowOpsKernel8's map is the same), so their driver
    names become the 8-bit drivers' (X<Kernel>8_*, X<KERNEL>8_*).  ConvKernel8 has helpers
    of its own (src/conv8.py): the int16 names of ConvKernel and MatmulKernel (which the
    8-bit configuration lacks) stay, so a call the 8-bit platform cannot make does not
    compile."""
    import re
    return re.sub(r"\b(XVectoropkernel|XRowopskernel|XPoolingkernel|XVECTOROPKERNEL|XROWOPSKERNEL|XPOOLINGKERNEL)_",
                  r"\g<1>8_", text)


def all_driver_files() -> List[str]:
    """All driver file names across all registered kernels (for multi-kernel projects)."""
    files: List[str] = []
    seen = set()
    for kd in KERNEL_REGISTRY.values():
        for f in kd.driver_files:
            if f not in seen:
                seen.add(f)
                files.append(f)
    return files


def mixed_driver_readme(kernel_names: List[str]) -> str:
    """Generate a combined driver/README.md for projects using multiple kernels."""
    sections = []
    for name in kernel_names:
        kd = KERNEL_REGISTRY[name]
        rtl = {"MatmulKernel": "matmul", "VectorOPKernel": "vectorop", "PoolKernel": "pool",
               "ConvKernel": "conv", "RowOpsKernel": "rowops"}.get(kd.name)
        suffix = "_i8_rtl" if kd.driver_prefix.endswith("8") else "_rtl"
        source = (f"make driver_{rtl}{suffix} (the SystemVerilog kernel's driver)"
                  if rtl else f"Vitis HLS synthesis output for {kd.name}")
        sections.append(
            f"## {kd.name} driver\n\n"
            + "\n".join(f"  {f}" for f in kd.driver_files)
            + f"\n\nSource: {source}.\n"
            f"AXI-Lite base address: 0x{kd.axi_base:08X}\n"
            f"UIO device name:       {kd.uio_default}\n"
        )
    return (
        "# driver/\n\n"
        "This project uses multiple hardware kernels. Place all driver\n"
        "sources from each kernel below before building.\n\n"
        + "\n".join(sections)
    )


_KERNEL_ID = {"VectorOPKernel": "KERNEL_VECTOROP", "MatmulKernel": "KERNEL_MATMUL", "ConvKernel": "KERNEL_CONV",
              "PoolKernel": "KERNEL_POOL", "RowOpsKernel": "KERNEL_ROWOPS"}   # kernel_id_t (codegen/_source.py)


def seq_calc(kernel: str, reg: str, val: str, *, w64: bool = False, var: int = 0, a: int = 0,
             q: int = 0, c: int = 0, m: int = 1, indent: str = "        ") -> str:
    """The line before a kernel call's Start that names one of its argument
    registers as a function of a run-time value — the token's position — for the
    BCU-1525's command sequencer (ISA 2, CALC; doc/plans/CONV8_WIDE_PLAN.md §9):
    register ``reg`` of ``kernel`` (its driver's ``..._CTRL_ADDR_<REG>_DATA``;
    ``w64``: a 64-bit address) is ``min(roundup(VAR<var> + a, 2^q), c) · m + base``
    (``c`` 0: no clamp), VAR<var> being ``val`` (a C expression) in this call.  The
    sequencer computes it from its variable register, so a decode step's programs
    are the same at every position and stay in card memory
    (runtime/inference_seq.c); the runtime takes the base from what the call wrote,
    so an annotation that does not hold costs that reuse, never a wrong register.
    "" off the card (platform host "pcie"): the KV260's code does not change."""
    if platform_config.host() != "pcie":
        return ""
    assert 0 <= var < 4 and 0 <= q < 16 and -32768 <= a < 32768 and 0 <= c < 65536 and 0 <= m < 65536
    kd = registry()[kernel]
    return (f"{indent}INFERENCE_SEQ_CALC({_KERNEL_ID[kernel]}, {kd.driver_prefix.upper()}_CTRL_ADDR_"
            f"{reg.upper()}_DATA, {int(w64)}u, {var}u, {val}, {a}, {q}u, {c}u, {m}u);")


def seq_keys_calc(kernel: str, reg: str, pos: str, n: int, C: int, Q: int, indent: str = "        ") -> str:
    """seq_calc() for a count of keys llm_keys(pos, n, n, C, Q) — min(roundup(pos + n,
    Q), C) for a constant n, Q a power of two (the decode step's attention); "" for
    any other (a key count the sequencer cannot compute is sent as it is)."""
    if Q & (Q - 1) or not 0 < Q <= C < 65536 or not 0 < n < 32768:
        return ""
    return seq_calc(kernel, reg, pos, a=n, q=Q.bit_length() - 1, c=C, indent=indent)
