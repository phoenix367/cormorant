# Copyright 2025 GradeBuilder SL
# Modifications copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
Tensor metadata and code-emission helpers.

TensorInfo wraps an ONNX tensor (weight, input, intermediate, or output)
and knows how to emit:
  - a static weight array (for constants/initializers)
  - a buffer declaration (for mutable intermediate tensors)
"""

from __future__ import annotations
import contextlib
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Optional
import numpy as np

from . import weight_store

if TYPE_CHECKING:
    from .dtype import DataType


def _sanitize_c_name(name: str) -> str:
    """Turn any ONNX tensor name into a valid C identifier."""
    # Replace anything that isn't alphanumeric or underscore
    s = re.sub(r"[^A-Za-z0-9_]", "_", name)
    # Identifiers must not start with a digit
    if s and s[0].isdigit():
        s = "t_" + s
    # Collapse runs of underscores for readability
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "tensor"


# Weight tensors with more elements than this are written to external .dat
# files and loaded at runtime via fread(), rather than embedded as C arrays.
# 4096 elements = 8 KB in ap_fixed<16,8>; keeps generated C files small.
LARGE_WEIGHT_THRESHOLD = 4096

# ONNX element types (as numpy dtype names, see graph._ONNX_DTYPE_MAP) that
# are integers: stored as raw integers in Data_t-sized DMA elements.
INT_DTYPE_NAMES = frozenset({
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64", "bool",
})


# the array attributes a weight store holds (src/weight_store.py)
_SPILLED = frozenset({"data", "packed_data", "wexp", "wexp8", "init_data"})

# the element type whose storage words a large kernel image (packed_data) is held
# in while a weight store is active: the ROM / .dat content, 2 bytes an element
# for ap_fixed<16,8> instead of a float32 value (OnnxGraph sets it, image_words)
_WORDS: "Optional[DataType]" = None


@contextlib.contextmanager
def image_words(dtype: "DataType"):
    """While the block runs, with a weight store active, a large ``packed_data``
    assigned as values is held as ``dtype``'s storage words (``DataType.
    storage_words``: the bytes its .dat file gets; the readers — ``emit_data``'s
    ROM / .dat writers — take either form)."""
    global _WORDS
    outer, _WORDS = _WORDS, dtype
    try:
        yield
    finally:
        _WORDS = outer


@dataclass
class TensorInfo:
    onnx_name: str
    shape:     List[int]       # [] = scalar
    dtype:     str             # 'float32', 'int8', …  (ONNX dtype string)
    data:      Optional[np.ndarray] = field(default=None, repr=False)

    # Kernel-specific packed image of `data` (float, flat), when the hardware
    # wants a layout other than the ONNX row-major one — e.g. ConvKernel's
    # tile-major weights and word-padded bias (ConvNode.from_onnx sets it).
    # `data`/`shape` stay logical for the simulator; `numel`, the ROM array,
    # the .dat file and the DMA buffer size follow the packed image.  With a
    # weight store a large one is held as the storage words (image_words).
    packed_data: Optional[np.ndarray] = field(default=None, repr=False)
    packed_note: str = ""

    # ---- Numerics beyond the element type (doc/plans/CHAT_PLAN.md §10.5, set from
    # the model's "axi.numeric" metadata, see src/numeric.py) -------------
    # exp: power-of-two exponent f of a fixed-point DMA / host-int16 tensor
    #      (value = raw * 2^-f) — None = the element type's own (8 for
    #      ap_fixed<16,8>), else an int64 array broadcastable to `shape`
    #      (a scalar, or one exponent per last-axis channel).
    exp:       Optional[np.ndarray] = field(default=None, repr=False)
    # chexp: one exponent per channel of a 4-D [N][C][H][W] Conv tensor (axis
    #      1; ``exp`` is then None): the output of a Conv with per-channel
    #      weight exponents, read only by Convs (numeric.check), e.g. the
    #      depthwise 1 x 1 rescale that floors it to one exponent.
    chexp:     Optional[np.ndarray] = field(default=None, repr=False)
    # wexp: a constant MatMul weight encoded at the rank-1 exponent
    #      f_w[i][j] = f_out[j] + F - f_in[i] (F = the kernels' output shift);
    #      `data` then holds raw / 2^F so every existing encode / pack path
    #      emits the raw bits unchanged, and the simulator's value is
    #      data * 2^(F - wexp).  [K][M], the narrowest integer type that
    #      holds it (int8 in practice).
    wexp:      Optional[np.ndarray] = field(default=None, repr=False)
    # host: tensor lives in host memory, never in a DMA buffer: "f32"
    #      (float32, e.g. a transformer's residual stream), "i32" (int32
    #      token ids / positions) or "i16" (raw int16 at `exp`, e.g. a KV
    #      cache only host ops touch).  None = a DMA buffer (the default).
    host:      Optional[str] = None
    # dma: a DMA buffer of another element width: "i32" — int32 at `exp`
    #      (4 bytes per element, e.g. a transformer's residual stream on the
    #      row-ops unit, doc/plans/HOSTOPS_PLAN.md §6).  Its DMA buffer holds
    #      2 Data_t per element (alloc_numel); only the row-ops kernel nodes
    #      and the LLM host ops touch it.  "f32" — the unit's DEQUANT output.
    #      "i8" — the 8-bit platform's int8 storage (one byte an element,
    #      ceil(n / 2) Data_t; doc/plans/INT8_PLAN.md §11.2).  None = Data_t
    #      elements.
    dma:       Optional[str] = None
    # u8: an "i8" tensor of unsigned values u in [0, 255] at `exp`, stored as
    #      u - 128 (int8_spec.to_offset; the CNNs' post-ReLU tensors,
    #      doc/plans/INT8_PLAN.md §11.7).  Only the 8-bit kernels' nodes that
    #      handle the offset read or write it (src/fuse8.py check_u8).
    u8:        bool = False
    # is_state: persistent across inference_run() calls (and shared by the
    #      entries of a multi-entry project); init_data = its initial VALUE
    #      (None = zeros).  Excluded from buffer reuse.
    is_state:  bool = False
    init_data: Optional[np.ndarray] = field(default=None, repr=False)
    # group_layout: (G, D) — a state whose logical shape is [R][G*D] (a KV
    #      cache [positions][kv_heads * head_dim]) stored GROUP-MAJOR as
    #      [G][R][D] in memory, so every group's rows are contiguous (the
    #      FPGA prefill attention reads one KV head's rows as a conv weight /
    #      input).  The simulator keeps the logical array; the C init image
    #      and the LLM ops index the physical layout.  None = row-major.
    group_layout: Optional[tuple] = None
    # group_kw: K > 1 additionally interleaves the rows of every group as the
    #      ConvKernel x image of a 1 x K lowered MatMul whose B is the
    #      group's [R][D] (nodes.conv_lowered_b_image): row r, element d at
    #      ((r / 16K) * 16 + r % 16) * D*K + d*K + (r / 16) % K within the
    #      group (the V cache P.V reads with kw = K: 4x fewer weight requests).
    group_kw: int = 1
    # wexp8: the 8-bit platform's int8 weight exponent per output column
    #      (src/matmul8.py: data = wq * 2^-wexp8, the image the int8 bytes;
    #      with a weight store a MatMul B's data holds wq itself, int8 — see
    #      values())
    wexp8: Optional[np.ndarray] = field(default=None, repr=False)
    # wenc: a MatMul weight its frontend wrote encoded (axi.numeric "wenc",
    #      graph_builder.GraphBuilder._mm_init): (A's exponents, C's exponents,
    #      the saturated count) it was encoded for — data is raw / 2^F already,
    #      numeric.encode_matmul_weights checks them and only sets wexp
    wenc: Optional[tuple] = field(default=None, repr=False)

    def __setattr__(self, name, value):
        # while a weight store is active (src/weight_store.py) a large constant
        # array goes to its file as soon as it is assigned: the tensor keeps a
        # read-only memory-mapped view of it
        if name in _SPILLED and value is not None:
            if (name == "packed_data" and _WORDS is not None and isinstance(value, np.ndarray)
                    and value.nbytes >= weight_store.MIN_BYTES and weight_store.current() is not None):
                value = _WORDS.storage_words(value)
            value = weight_store.spill(value, (self.onnx_name, name))
        object.__setattr__(self, name, value)

    # ------------------------------------------------------------------ #
    # Derived properties                                                   #
    # ------------------------------------------------------------------ #

    def values(self) -> np.ndarray:
        """``data`` as float64 values in ``shape``: a MatMul B whose ``data``
        holds its int8 weights (matmul8.encode_b with a weight store) scaled by
        its column exponents ``wexp8`` (wq * 2^-wexp8, the exact values)."""
        d = np.asarray(self.data)
        if d.dtype == np.int8 and self.wexp8 is not None:
            return (d.reshape(self.shape).astype(np.float64)
                    * np.power(2.0, -np.asarray(self.wexp8, np.float64)))
        return d.reshape(self.shape).astype(np.float64)

    @property
    def is_host(self) -> bool:
        """True for a host-memory tensor (``host`` set): no DMA buffer."""
        return self.host is not None

    @property
    def dma_elem_bytes(self) -> int:
        """Bytes per element in the DMA buffer (2 for Data_t, 4 for dma i32 /
        f32, 1 for dma i8: the 8-bit platform's int8 tensors)."""
        return 4 if self.dma in ("i32", "f32") else 1 if self.dma == "i8" else 2

    @property
    def alloc_numel(self) -> int:
        """The DMA buffer's size in Data_t elements: numel, twice that for a
        dma i32 / f32 tensor, half (rounded up) for a dma i8 one."""
        if self.dma == "i8":
            return (self.numel + 1) // 2
        return self.numel * (2 if self.dma in ("i32", "f32") else 1)

    def exp_full(self, default: int) -> np.ndarray:
        """Exponent of every element in the logical shape (int64)."""
        e = np.asarray(default if self.exp is None else self.exp, np.int64)
        return np.broadcast_to(e, tuple(self.shape) if self.shape else ())

    def exp_channels(self, default: int) -> np.ndarray:
        """Exponent per last-axis channel (length shape[-1]).  ``exp`` is a
        scalar or a vector over the last axis (src/numeric.py validates)."""
        n = int(self.shape[-1]) if self.shape else 1
        e = np.asarray(default if self.exp is None else self.exp, np.int64)
        return np.broadcast_to(e, (n,)).copy()

    @property
    def numel(self) -> int:
        if self.packed_data is not None:
            return max(int(self.packed_data.size), 1)
        n = 1
        for d in self.shape:
            n *= d
        return max(n, 1)

    @property
    def emit_data(self) -> Optional[np.ndarray]:
        """The array actually written to the ROM / .dat (packed if present)."""
        return self.packed_data if self.packed_data is not None else self.data

    @property
    def c_name(self) -> str:
        return _sanitize_c_name(self.onnx_name)

    @property
    def is_weight(self) -> bool:
        return self.data is not None

    @property
    def is_int(self) -> bool:
        """True for integer / bool ONNX tensors (token ids, masks, ...).

        Integer tensors are stored in DMA buffers as RAW signed integers of
        the element width (int16 for ap_fixed<16,8>), not in the fixed-point
        encoding; only host ops (Gather / OneHot / Cast / data movement)
        read or write them."""
        return self.dtype in INT_DTYPE_NAMES

    @property
    def is_large_weight(self) -> bool:
        """True when the weight should be stored in an external .dat file."""
        return self.is_weight and self.numel > LARGE_WEIGHT_THRESHOLD

    # ------------------------------------------------------------------ #
    # Code emission                                                        #
    # ------------------------------------------------------------------ #

    def emit_weight_decl(self, dtype: "DataType") -> str:
        """
        Emit a ROM array (prefixed _rom_) plus a DMA buffer pointer initialised
        to NULL.  inference_init() allocates the DMA buffer and copies the ROM
        data into it so the kernel can access the weights via physical addresses.

        Example:
            /* ROM data for weight 'bias' ... */
            static const uint16_t _rom_bias[64] = { 0x0100, ... };
            /* DMA buffer pointer — allocated at inference_init() */
            static inference_buf_t *bias = NULL;
        """
        if not self.is_weight:
            raise ValueError(f"Tensor '{self.onnx_name}' has no data")

        literals = dtype.encode_weight(self.emit_data)
        n        = len(literals)
        c_type   = dtype.c_array_type

        # Format 8 values per row for readability
        rows = []
        for i in range(0, n, 8):
            rows.append("    " + ", ".join(literals[i:i+8]))
        inner = ",\n".join(rows)

        packed = f"  packed: {self.packed_note}\n" if self.packed_data is not None else ""
        return (
            f"/* ROM data for weight '{self.onnx_name}'"
            f"  shape={self.shape}  dtype={self.dtype}\n{packed}"
            f" * Copied into a DMA-capable buffer at inference_init(). */\n"
            f"static const {c_type} _rom_{self.c_name}[{n}] = {{\n"
            f"{inner}\n"
            f"}};\n"
            f"/* DMA buffer pointer for '{self.onnx_name}' */\n"
            f"static inference_buf_t *{self.c_name} = NULL;"
        )

    def emit_weight_decl_strided(self,
                                 outer_count: int,
                                 aligned_chunk_size: int,
                                 dtype: "DataType") -> str:
        """
        Emit a ROM array in strided layout for a weight that is used alongside
        a strided buffer in a non-broadcast run_op() call.

        The data is split into outer_count blocks; each block occupies
        aligned_chunk_size slots in the array.  The first (numel // outer_count)
        slots contain the encoded weight values; the remaining
        (aligned_chunk_size - numel // outer_count) slots are zero-padded so
        every block starts at an INFERENCE_ALIGN_BYTES-aligned offset.

        Example for bias shape=[4,6], outer_count=4, aligned_chunk_size=8:
          [row0_e0..e5, 0x0000, 0x0000,   <- block 0: 6 data + 2 gap
           row1_e0..e5, 0x0000, 0x0000,   <- block 1
           row2_e0..e5, 0x0000, 0x0000,   <- block 2
           row3_e0..e5, 0x0000, 0x0000]   <- block 3
        """
        if not self.is_weight:
            raise ValueError(f"Tensor '{self.onnx_name}' has no data")
        if self.packed_data is not None:
            raise ValueError(
                f"Tensor '{self.onnx_name}' has a kernel-packed layout and "
                f"cannot also be emitted in strided broadcast layout")

        chunk_size = self.numel // outer_count
        gap        = aligned_chunk_size - chunk_size
        total      = outer_count * aligned_chunk_size
        c_type     = dtype.c_array_type

        literals  = dtype.encode_weight(self.data)
        zero_lit  = dtype.format_literal(0)

        padded: list = []
        for i in range(outer_count):
            padded.extend(literals[i * chunk_size : (i + 1) * chunk_size])
            padded.extend([zero_lit] * gap)

        rows = []
        for i in range(0, len(padded), 8):
            rows.append("    " + ", ".join(padded[i:i+8]))
        inner = ",\n".join(rows)

        return (
            f"/* ROM data for weight '{self.onnx_name}'"
            f"  shape={self.shape}  dtype={self.dtype}\n"
            f" * Strided layout: {outer_count} blocks × {aligned_chunk_size} elements"
            f" ({chunk_size} data + {gap} zero-pad per block).\n"
            f" * Co-input to a non-broadcast run_op() that processes a strided buffer;\n"
            f" * gap zeros ensure both operands are aligned at every block boundary. */\n"
            f"static const {c_type} _rom_{self.c_name}[{total}] = {{\n"
            f"{inner}\n"
            f"}};\n"
            f"/* DMA buffer pointer for '{self.onnx_name}' */\n"
            f"static inference_buf_t *{self.c_name} = NULL;"
        )

    def emit_large_weight_ptr_decl(self) -> str:
        """
        For large weights: emit only the DMA buffer pointer (no ROM array).
        The data is loaded at runtime from a .dat file.

        Example:
            /* External weight 'bias'  shape=[64,64,16,16]  numel=1048576
             * Loaded at inference_init() from weights/bias.dat */
            static inference_buf_t *bias = NULL;
        """
        return (
            f"/* External weight '{self.onnx_name}'"
            f"  shape={self.shape}  numel={self.numel}\n"
            f" * Loaded at inference_init() from weights/{self.c_name}.dat */\n"
            f"static inference_buf_t *{self.c_name} = NULL;"
        )

    def to_dat_bytes(self, dtype: "DataType") -> bytes:
        """
        Serialise the weight tensor to raw little-endian bytes for external
        .dat files.  Written to weights/<c_name>.dat by the scheduler and
        loaded at runtime by fread().
        """
        if not self.is_weight:
            raise ValueError(f"Tensor '{self.onnx_name}' has no data")
        return dtype.dat_bytes(self.emit_data)

    def emit_buffer_decl(self) -> str:
        """
        Emit a DMA buffer pointer for an intermediate tensor.
        Allocated at inference_init(); NULL until then.

        Example:
            static inference_buf_t *add_Y = NULL;  /* 'add_Y' shape=[1,64] */
        """
        return (
            f"static inference_buf_t *{self.c_name} = NULL;"
            f"  /* '{self.onnx_name}'  shape={self.shape} */"
        )
