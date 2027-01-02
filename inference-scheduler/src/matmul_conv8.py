# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""MatMuls on ConvKernel8 with int16 conv weights — P4 (doc/plans/INT8_PLAN.md §10.9,
§11.5): the 8-bit platform's prefill linears in the int16 design's swapped roles.

For ``C[N][M] = A[N][K] · B[K][M]`` with an int16 A at one exponent e (W8A16) and a
constant B, one ConvKernel8 call (``nodes.MatmulConvNode`` with ``k8``):

    conv weights  A, int16, row-major — the layout [N][K/(16 kw)][1][kw][16] when
                  K % (16 kw) == 0; read as int8_spec.w16_operand, in two planes
    x             B's int8 weights (int8_spec.encode_weights per output column, f_w) in
                  the kw image — the same bytes as the decode GEMV's (matmul8.encode_b),
                  BLOCKED: pixel (feature) j's δ_j = 7 - (S - sh_j)
    records       per output channel (token): {0, S}, S = max_j sh_j
    y             C int16 row-major [N][M] at the output's exponents f_out[j]

A one-row MatMul whose image planes (M·kw bytes a channel) are a multiple of 32 KB runs as
column chunks (``col_chunks``): the 16 channels a beat reads would sit in one or two DRAM
banks (the LM head: 576 → 49 152 at 12.2 ms, 4 chunks of 12 288 columns ~4 ms on the board,
INT8_PLAN §11.10).  The image is then chunk after chunk, each the kw image of its columns;
one call a chunk, at its x and y offsets, with its own δ plane.

with sh_j = e + f_w[j] - f_out[j].  The kernel's rne(sum A' w 2^(7 - δ_j) / 2^S) is the
W8A16 rne(sum A' w / 2^sh_j) exactly (``simulate``: int8_spec.matmul_w8a16 with the operand
rule); the features' shifts must lie within 7 of each other — an all-zero weight column
aside where they do not (``shift_window``: a padded head's, Moonshine's; its sums are 0 at
any δ).  Every MatMul with constant
weights and an int16 input takes this path on the 8-bit platform, which has no MatmulKernel8
(INT8_PLAN §11.9: decode's one-row GEMVs and the LM head too); one it cannot take is refused
(matmul8.refuse).

Enabled where the platform's ConvKernel8 has the int16-weight mode
(``kernels.conv.w16``: the 8-bit bitstreams from 9bba6431cc33 on; ``AXI_CONV_W16=0`` /
``1`` overrides).

**Round on load** (fmt b5 + b6, INT8_PLAN §11.11 step 3): a MatMul the model lists under
``axi.numeric`` ``ablk`` (its output; Moonshine's linears over the encoder frames with the
policy's ``i8_eb``) reads its int16 A as int8 blocks of 32 along K — ConvKernel8's weight
loader rounds each block (int8_spec.w16blk_round: d the largest shift in [0, 7] that keeps
rne(A / 2^(8 - d)) in [-127, 127]) as it reads it.  The engine then takes one instant a tap
instead of the int16 planes' two; the arithmetic is int8_spec.matmul_w16blk: A' at the base
e - 8, so the records' shift is S - 1.  Needs ``kernels.conv.w16blk`` (``AXI_CONV_W16BLK``);
the kernel width prefers 2 (``kw_for_blk``: one ow-tile of 32 pixels, the 1024 MAC/cycle
rate; kw 4 re-reads A per ow-tile of 16).

**Row pieces** (``row_pieces``): a call of N rows re-reads its A rows once per chunk of
output rows — ConvKernel8's 65 536 accumulators hold out_w · 16 · ceil(N / 16) per row,
so a chunk is 4096 / (out_w · ceil(N / 16)) rows of the M outputs — and A is read at one
128-bit beat a cycle.  Where the model (``p4_cycles``: max(MAC cycles, A's beats) plus a
call's fill, within 4 % of Verilator on the Moonshine and SmolLM2 shapes) says calls of
fewer rows are at least ``PIECE_GAIN`` faster, the rows are split into such calls, B and its
δ plane shared (A's and y's offsets advance; the records are per output channel, equal).

**The wide kernel** (the BCU-1525's ConvKernel8, ``kernels.conv`` xb / npix / pbank /
cbal, ``platform_config.conv8_build``; doc/plans/CONV8_WIDE_PLAN.md E3) computes the same;
the geometry follows it: out_w in whole pixel groups with x rows of whole XB-byte words
(``_out_w``), so GEMVs and calls of up to one m-group take the x stream (``x_stream``:
the pool's slots are 64-byte aligned), and the row pieces use its own model (``_p4_wide``).
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from . import int8_spec as _s8
from . import platform_config
from .matmul8 import BLOCK_ELEMS, column_nonzero, encode_b, encode_columns, records, weight_q

KWS = (4, 2, 1)                 # the kernel widths, preferred first (Verilator: 1 x 4 ~2x 1 x 1)
MIN_ROWS = 1                    # every row count: no MatmulKernel8 on the 8-bit platform (INT8_PLAN §11.9)
MAX_IN_CH, MAX_OUT_CH = 1024, 1280      # ConvKernel8's bounds (kernels.conv)
LANE_TILE = 32                  # the input channels a sweep takes (CONV_I8_RTL_KERNEL.md §32 input lanes)
SHIFT_MAX = 39
BANK_PERIOD = 32 * 1024         # plane strides at a multiple of this share DRAM banks (INT8_PLAN §11.10)
FMT_X_BLOCKED = 1               # fmt b1:0: x int8 blocked (the δ plane)
FMT_Y16 = 4                     # fmt b2: y int16
FMT_W16 = 32                    # fmt b5: conv weights int16 (P4)
FMT_WBLK = 64                   # fmt b6: blocked conv weights; with b5: int16 rounded on load
LBC = 64                        # ConvKernel8's line-buffer columns (kernels.conv.max_line_buf_cols)
LBR = 16                        # its line-buffer rows (a chunk's residency cap at kh 1)
ACCN = 65536                    # its accumulators (kernels.conv.max_acc_persist_entries)
MPG = 4                         # its m-tiles a group (kernels.conv.max_m_per_group)
CALL_FILL = 10000               # the cycles a call adds to max(MAC, A beats) (Verilator, fast timing)
PIECE_GAIN = 0.05               # row pieces where the model says they are at least this much faster
XS_ROW = 256                    # the x stream's row bytes a tile (cv8_core: an ow-tile of XS_ROW / kw pixels)
WIDE_FILL = 1900                # the wide model's cycles a call (_p4_wide)
WIDE_BETA = 0.4                 # how much of A's reads the MAC does not hide (_p4_wide)
WIDE_LB = 24                    # the line buffer's bytes of B a cycle on the wide kernel (Verilator)


def enabled() -> bool:
    if not platform_config.is_i8():
        return False
    env = os.environ.get("AXI_CONV_W16")
    if env is not None:
        return env == "1"
    return platform_config.kernel_flag("conv", "w16", False)


def blk_enabled() -> bool:
    """ConvKernel8 rounds int16 conv weights into int8 blocks on load (fmt b5 + b6):
    ``kernels.conv.w16blk``, ``AXI_CONV_W16BLK=0`` / ``1`` overrides."""
    if not enabled():
        return False
    env = os.environ.get("AXI_CONV_W16BLK")
    if env is not None:
        return env == "1"
    return platform_config.kernel_flag("conv", "w16blk", False)


def kw_for_blk(k: int) -> Optional[int]:
    """The kernel width of a MatMul whose A is rounded on load: 2 where K % 32 == 0 and
    K / 2 within the in_ch bound (1024 MAC/cycle over one ow-tile of 32 pixels: Verilator,
    INT8_PLAN §11.11), else kw_for."""
    if k % 32 == 0 and k // 2 <= MAX_IN_CH:
        return 2
    return kw_for(k)


def x_stream(kw: int, in_w: int, out_w: int, out_ch: int, fmt: int, x_addr: int = 0, d_addr: int = 0,
             cfg: Optional[platform_config.Conv8Build] = None) -> bool:
    """Whether ConvKernel8 reads a 1 x kw call at stride (1, kw) with out_h = in_h (P4, the
    attention's P·V) past its line buffer, on the x stream (cv8_core's ``q_xs``,
    doc/kernels/CONV_I8_RTL_KERNEL.md): kw in {1, 2, 4}, an int8 x whose rows (``in_w``
    bytes) are whole 16-byte words and hold the output's ``out_w · kw`` columns; one m-tile,
    or two with kw > 1 unless the conv weights are int16 in two planes (fmt b5 without b6);
    on a wide ConvKernel8 (``cfg``, default the platform's) up to one m-group, the rows whole
    XB-byte words, x and (a blocked x) its δ plane at XB-byte addresses (``x_addr`` /
    ``d_addr``: bytes from any XB-aligned base, a pool slot's)."""
    cfg = cfg or platform_config.conv8_build()
    xfmt = 2 if fmt & 3 == 3 else fmt & 3
    mt = -(-out_ch // 16)
    w16 = fmt & (FMT_W16 | FMT_WBLK) == FMT_W16
    if kw not in (1, 2, 4) or in_w % 16 or out_w * kw > in_w or xfmt == 2:
        return False
    if cfg.xb > 16 and (in_w % cfg.xb or x_addr % cfg.xb or (xfmt == 1 and d_addr % cfg.xb)):
        return False
    return mt == 1 or (mt == 2 and kw != 1 and not w16) or (cfg.xb > 16 and mt <= MPG)


def p4_cycles(n: int, k: int, m: int, kw: int, ow: int, blk: bool,
              cfg: Optional[platform_config.Conv8Build] = None) -> float:
    """The model of one P4 call's cycles with ideal memory: A (N rows of K int16) is read
    at one 16-byte beat a cycle once per chunk and ow-tile; the engine multiplies at 512
    MAC/cycle with int16 conv weights (two planes) or 1024 with int8 ones (rounded on
    load); B streams beside them; a call adds ``CALL_FILL``.  A wide ConvKernel8 (``cfg``,
    default the platform's) has its own model, ``_p4_wide``."""
    cfg = cfg or platform_config.conv8_build()
    if cfg.wide:
        return _p4_wide(n, k, m, kw, ow, blk, cfg)
    mt = -(-n // 16)
    oh = m // ow
    rows = max(1, min(ACCN // (ow * mt * 16), LBR))
    ow_tile = (LBC - kw) // kw + 1
    passes = -(-oh // rows) * -(-ow // ow_tile)
    a_beats = passes * n * k * 2 / 16
    mac = n * k * m / (1024 if blk else 512)
    return max(mac, a_beats, k * m / 16) + CALL_FILL


def _p4_wide(n: int, k: int, m: int, kw: int, ow: int, blk: bool, cfg: platform_config.Conv8Build) -> float:
    """p4_cycles on a wide ConvKernel8 (doc/plans/CONV8_WIDE_PLAN.md E3, fitted to its
    Verilator runs at XB 64 / NPIX 4 within 12 %, with int16 conv weights rounded on load
    and in two planes; its row pieces at least as fast as one call on every measured
    shape): the grid's ``cfg.macs`` MAC a cycle (half with int16 conv weights in two
    planes) over the input channels in whole lane tiles; A read at ``XB`` bytes a cycle
    once per chunk and tile, overlapped with the MAC but for ``WIDE_BETA`` · min³ / max²;
    B on the x stream at 2 · XB bytes a cycle where the call takes it (``x_stream``, the
    pool's 64-byte slots), else the line buffer's ``WIDE_LB`` bytes a cycle;
    ``WIDE_FILL`` a call."""
    mt = -(-n // 16)
    oh = m // ow
    fmt = FMT_X_BLOCKED | FMT_Y16 | FMT_W16 | (FMT_WBLK if blk else 0)
    xs = x_stream(kw, ow * kw, ow, n, fmt, cfg=cfg)
    per = max(1, min(ACCN // (ow * mt * 16), LBR))
    tile = min(ow, XS_ROW // kw) if xs else (LBC - kw) // kw + 1
    chunks_tiles = -(-oh // per) * -(-ow // tile)
    icp = -(-(k // kw) // LANE_TILE) * LANE_TILE
    mac = 16 * mt * icp * kw * m / (cfg.macs if blk else cfg.macs // 2)
    a = chunks_tiles * n * k * 2 / cfg.xb
    x = k * m / (2 * cfg.xb) if xs else k * m / WIDE_LB
    hi, lo = max(mac, a), min(mac, a)
    return max(hi + WIDE_BETA * hi * (lo / hi) ** 3, x) + WIDE_FILL


def row_pieces(n: int, k: int, m: int, kw: int, ow: int, blk: bool,
               cfg: Optional[platform_config.Conv8Build] = None) -> int:
    """Rows per call: N, or the multiple of 16 whose calls the model (``p4_cycles``) says
    are fastest when that is at least ``PIECE_GAIN`` faster than one call."""
    cfg = cfg or platform_config.conv8_build()
    one = p4_cycles(n, k, m, kw, ow, blk, cfg)
    best, best_t = n, one
    for r in range(16, n, 16):
        full, rest = divmod(n, r)
        t = full * p4_cycles(r, k, m, kw, ow, blk, cfg) + (p4_cycles(rest, k, m, kw, ow, blk, cfg) if rest else 0.0)
        if t < best_t:
            best, best_t = r, t
    return best if best_t <= (1.0 - PIECE_GAIN) * one else n


def kw_for(k: int) -> Optional[int]:
    """The image's kernel width for K: of KWS with K % (16 kw) == 0 and K / kw within
    ConvKernel8's in_ch bound, the first whose K / kw is whole lane tiles (LANE_TILE: a
    sweep takes 32 input channels, so 144 channels would leave half a tile idle — K = 576
    takes kw 2), else the first (None: none fits)."""
    fits = [kw for kw in KWS if k % (16 * kw) == 0 and k // kw <= MAX_IN_CH]
    for kw in fits:
        if (k // kw) % LANE_TILE == 0:
            return kw
    return fits[0] if fits else None


def _one_exp(t) -> Optional[int]:
    """A's one exponent: its annotation's, or Q8.8's 8 for an unannotated fixed-point tensor
    (an ONNX model's, BERT-SQuAD's: src/bert8.py); None for several, or an integer tensor."""
    if t.exp is None:
        return None if t.is_int else 8
    e = np.asarray(t.exp_channels(8), np.int64)
    return int(e[0]) if (e == e[0]).all() else None


def _out_w(m: int, kw: int = 1) -> int:
    """The output plane's width: 32 pixels (the measured geometry) or the largest
    divisor of M up to it.  On a wide ConvKernel8 (``platform_config.conv8_build``,
    doc/plans/CONV8_WIDE_PLAN.md E3) the largest divisor of M up to max(32, XB / kw)
    that is whole pixel groups (NPIX) and whose x rows (out_w · kw bytes of B's image)
    are whole XB-byte words: the x stream takes only such rows (a GEMV off them runs
    through the line buffer, ~4× slower); the narrow rule where M has none.  B's image
    is the same bytes at any out_w (a channel's plane is contiguous), so the calls that
    share it may differ."""
    cfg = platform_config.conv8_build()
    if cfg.wide:
        for d in range(min(max(32, cfg.xb // kw), m), 0, -1):
            if m % d == 0 and d % cfg.npix == 0 and (d * kw) % cfg.xb == 0:
                return d
    for d in range(min(32, m), 0, -1):
        if m % d == 0:
            return d
    return 1


def col_chunks(n: int, m: int, kw: int, ow: int) -> int:
    """The column chunks of a P4 MatMul: 1, or for one row with M·kw a multiple of
    BANK_PERIOD the fewest chunks whose planes are not (each a multiple of out_w columns)."""
    if n != 1 or (m * kw) % BANK_PERIOD:
        return 1
    for c in range(2, m // ow + 1):
        mc = m // c
        if m % c == 0 and mc % ow == 0 and (mc * kw) % BANK_PERIOD:
            return c
    return 1


def shift_window(sh: np.ndarray, live: np.ndarray) -> Optional[int]:
    """The records' shift S of features with shifts ``sh``: max sh when every feature lies within
    [S - 7, S] and [0, SHIFT_MAX]; else, an all-zero weight column (``live`` False: a padded
    head's, whose sums are 0 at any δ) aside, the live features' max (their δ in range, the
    others' clipped into it); None when the live ones do not fit either."""
    sh = np.asarray(sh, np.int64)
    for cols in (np.ones(sh.size, bool), np.asarray(live, bool)):
        if not cols.any():
            continue
        s = sh[cols]
        if int(s.max()) - int(s.min()) <= 7 and int(s.min()) >= 0 and int(s.max()) <= SHIFT_MAX:
            return int(s.max())
    return None


def plan(sn, kw_hint: Optional[Dict[str, int]] = None, blk: bool = False):
    """(kw, sh) of MatmulNode ``sn`` on ConvKernel8, or None where P4 does not apply:
    an int16 A at one exponent, a constant [K][M] B, an int16 C, >= MIN_ROWS rows, no
    batch, a kernel width (the hint's, else kw_for; ``blk``, A rounded on load: kw_for_blk),
    the bounds, the shifts' spread <= 7 (``blk``: the records' shift S - 1 >= 0)."""
    a, b, c = sn.inputs[0], sn.inputs[1], sn.output
    if (sn.n < MIN_ROWS or sn.batch != 1 or sn.outer_count != 1 or b.data is None
            or b.data.size != sn.k * sn.m or a.dma is not None or a.is_host or c.dma is not None
            or c.is_host or sn.n > MAX_OUT_CH):
        return None
    e = _one_exp(a)
    if e is None:
        return None
    kw = (kw_hint or {}).get(b.onnx_name)
    if kw not in KWS or sn.k % (16 * kw) or sn.k // kw > MAX_IN_CH:
        kw = kw_for_blk(sn.k) if blk else kw_for(sn.k)
    if kw is None:
        return None
    fw = getattr(b, "wexp8", None)
    if fw is None:
        _wq, fw = encode_columns(b.data, sn.k, sn.m)
        del _wq
    fo = c.exp_channels(8).astype(np.int64)
    if fo.size != sn.m:
        return None
    sh = e + np.asarray(fw, np.int64) - fo
    S = shift_window(sh, column_nonzero(b.data, sn.k, sn.m))
    if S is None or (blk and S < 1):
        return None
    return kw, sh


def lower(nodes: list, kw_hint: Optional[Dict[str, int]] = None, ablk=None) -> Dict[str, int]:
    """Replace the MatmulNodes P4 applies to with MatmulConvNodes (``k8``); ``ablk``: the
    outputs of the MatMuls whose A is rounded on load (``axi.numeric`` ``ablk``; each must
    take P4 on a ConvKernel8 with the mode).  Returns {"lowered", "kept", "blk", "pieces"}."""
    from .nodes import MatmulConvNode, MatmulNode, SchedulerError
    ablk = set(ablk or ())
    if ablk and not blk_enabled():
        raise SchedulerError(f"{len(ablk)} MatMul(s) read their int16 A as int8 blocks (axi.numeric ablk, e.g. "
                             f"'{sorted(ablk)[0]}'): the platform's ConvKernel8 has no round-on-load mode "
                             f"(kernels.conv.w16blk, AXI_CONV_W16BLK)")
    stats = {"lowered": 0, "kept": 0, "blk": 0, "pieces": 0}
    for i, sn in enumerate(nodes):
        if type(sn) is not MatmulNode:
            continue
        blk = sn.output.onnx_name in ablk
        p = plan(sn, kw_hint, blk)
        if p is None:
            if blk:
                raise SchedulerError(f"MatMul '{sn.onnx_node.name}': listed under axi.numeric ablk but P4 does not "
                                     f"apply (src/matmul_conv8.py plan: bounds, shift spread, S >= 1)")
            stats["kept"] += 1
            continue
        kw, _sh = p
        ow = _out_w(sn.m, kw)
        nc = col_chunks(sn.n, sn.m, kw, ow)
        rp = row_pieces(sn.n, sn.k, sn.m, kw, ow, blk) if nc == 1 else sn.n
        calls = nc if nc > 1 else -(-sn.n // rp)
        cn = MatmulConvNode(onnx_node=sn.onnx_node, inputs=list(sn.inputs), output=sn.output, index=sn.index,
                            align_elems=sn.align_elems, n=sn.n, k=sn.k, m=sn.m, batch=1,
                            kw=kw, out_h=sn.m // nc // ow, out_w=ow, conv_n=rp, conv_batch=1, calls=calls,
                            b_relayout=False, k8=True)
        cn.p4_blk, cn.p4_rows = blk, rp
        nodes[i] = cn
        stats["lowered"] += 1
        stats["blk"] += blk
        stats["pieces"] += rp < sn.n
    return stats


def col_calls(sn) -> int:
    """The node's column chunks (1 where it runs as row pieces or one call)."""
    return sn.calls if sn.p4_rows in (0, sn.n) else 1


def finalize(nodes: list, tensors: dict) -> int:
    """The P4 nodes' operands: B's int8 image (shared with the GEMV: matmul8.encode_b;
    column chunks: chunk after chunk), the records, a δ plane per call, fmt.  Returns their
    count."""
    from .nodes import MatmulConvNode, SchedulerError
    from .tensor import TensorInfo
    from .matmul8 import bytes_as_data
    n = 0
    for sn in nodes:
        if not (isinstance(sn, MatmulConvNode) and getattr(sn, "k8", False)):
            continue
        a, b, c = sn.inputs[0], sn.inputs[1], sn.output
        name = sn.onnx_node.name or c.onnx_name
        nc = col_calls(sn)
        blk = sn.p4_blk
        mc = sn.m // nc
        _wq, fw = encode_b(b, sn.k, sn.m, (False, sn.kw) if nc == 1 else (False, sn.kw, mc), name)
        e = _one_exp(a)
        sh = e + fw - c.exp_channels(8).astype(np.int64)
        S = shift_window(sh, column_nonzero(_wq, sn.k, sn.m))
        if S is None or (blk and S < 1):
            raise SchedulerError(f"MatMul '{name}': the shifts {int(sh.min())} .. {int(sh.max())} after encoding: "
                                 f"a spread > 7 or outside [{int(blk)}, {SHIFT_MAX}]")
        delta = np.clip(7 - (S - sh), 0, 7).astype(np.uint8)    # per feature (output pixel)
        cin = sn.k // sn.kw
        q = np.arange(sn.in_h * sn.in_w)                               # one call's x (a chunk)
        feat = (q // sn.in_w) * sn.out_w + (q % sn.in_w) // sn.kw     # x pixel -> its feature
        # A rounded on load is at the base e - 8 (int8_spec.matmul_w16blk): the shift S - 1
        rec = TensorInfo(onnx_name=f"{c.onnx_name}__p4_p", shape=[sn.conv_n * 4], dtype="float32",
                         data=bytes_as_data(records(np.zeros(sn.conv_n, np.int64), np.full(sn.conv_n, S - blk))))
        tensors[rec.onnx_name] = rec
        dpls = []
        for g in range(nc):
            plane = np.tile(delta[g * mc + feat], -(-cin // 32))        # [ceil(C/32)][in_h][in_w]
            dpl = TensorInfo(onnx_name=f"{c.onnx_name}__p4_d" + (str(g) if nc > 1 else ""),
                             shape=[(plane.size + 1) // 2], dtype="float32", data=bytes_as_data(plane.tobytes()))
            tensors[dpl.onnx_name] = dpl
            dpls.append(dpl)
        sn.inputs = [a, b, rec] + dpls
        sn.mm8_aexp = e
        sn.p4_shift = S
        sn.p4_delta = delta
        sn.fmt8 = FMT_X_BLOCKED | FMT_Y16 | FMT_W16 | (FMT_WBLK if blk else 0)
        n += 1
    return n


def emit_call(sn) -> str:
    """run_conv8_at(): x = B's image, the conv weights = A, the δ plane, fmt; a call per
    column chunk (one row: y's chunk at its column) or per row piece (A's and y's rows),
    each after the previous one."""
    a, b, rec = sn.inputs[:3]
    rp = sn.p4_rows or sn.n
    if rp < sn.n:
        out = []
        for i in range(sn.calls):
            r0 = i * rp
            rows = min(rp, sn.n - r0)
            if i:
                out.append("    kernel_wait(KERNEL_CONV);   /* the next row piece */")
            out.append(f"    run_conv8_at({b.c_name}, 0u, {a.c_name}, {r0 * sn.k * 2}u, {rec.c_name}, "
                       f"{sn.output.c_name}, {r0 * sn.m * 2}u, {sn.inputs[3].c_name},\n"
                       f"                 1u, {sn.in_ch}u, {sn.in_h}u, {sn.in_w}u, {rows}u, {sn.out_h}u, "
                       f"{sn.out_w}u,\n"
                       f"                 1u, {sn.kw}u, 1u, {sn.kw}u, 1u, 1u, 0u, 0u, 0u, {sn.fmt8}u, 0u, 0u, 0u, 0u);")
        return "\n".join(out)
    mc = sn.m // sn.calls
    out = []
    for g, dpl in enumerate(sn.inputs[3:3 + sn.calls]):
        if g:
            out.append("    kernel_wait(KERNEL_CONV);   /* the next column chunk */")
        out.append(f"    run_conv8_at({b.c_name}, {g * sn.k * mc}u, {a.c_name}, 0u, {rec.c_name}, {sn.output.c_name},"
                   f" {g * mc * 2}u, {dpl.c_name},\n"
                   f"                 1u, {sn.in_ch}u, {sn.in_h}u, {sn.in_w}u, {sn.conv_n}u, {sn.out_h}u, {sn.out_w}u,\n"
                   f"                 1u, {sn.kw}u, 1u, {sn.kw}u, 1u, 1u, 0u, 0u, 0u, {sn.fmt8}u, 0u, 0u, 0u, 0u);")
    return "\n".join(out)


def simulate(sn, a: np.ndarray) -> np.ndarray:
    """The node's C values for A values ``a`` (float64, on A's 2^-e grid): the W8A16 sums
    of int8_spec.matmul_w8a16 (A read by the operand rule, w16_operand), rne + saturation
    to int16 per column at C's exponents — what the swapped-role conv computes exactly."""
    b = sn.inputs[1]
    fw = np.asarray(b.wexp8, np.int64)
    e = int(sn.mm8_aexp)
    x = np.asarray(a, np.float64) * 2.0 ** e
    if not np.array_equal(x, np.rint(x)):
        raise ValueError(f"MatMul '{sn.onnx_node.name}': A is not on its 2^-{e} grid")
    xi = x.astype(np.int64).reshape(-1, sn.k)
    if sn.p4_blk:                          # A rounded into int8 blocks on load (fmt b5 + b6)
        aq, ad = _s8.w16blk_round(xi)      # (matmul_w16blk, A's blocks rounded once)
    fo = sn.output.exp_channels(8).astype(np.int64)
    out = np.empty((xi.shape[0], sn.m), np.float64)
    # a block of columns at a time: each column's sums are its own (and exact), so no copy of
    # the whole weight in float64 / int64
    cols = max(1, BLOCK_ELEMS // max(sn.k, 1))
    for j0 in range(0, sn.m, cols):
        j1 = min(sn.m, j0 + cols)
        wq = weight_q(b, sn.k, sn.m, j0, j1)
        if sn.p4_blk:
            acc, g = _s8.matmul_ablk(aq, e - _s8.W16BLK_SHIFT, ad, wq, fw[j0:j1])
        else:
            acc, g = _s8.matmul_w8a16(xi, e, wq, fw[j0:j1], clamp=True)
        r = _s8.requant(acc, g[None, :], fo[None, j0:j1], -32768, 32767)
        out[:, j0:j1] = r / np.power(2.0, fo[j0:j1])[None, :]
    return out.reshape(x.shape[:-1] + (sn.m,))


__all__ = ("enabled", "blk_enabled", "kw_for", "kw_for_blk", "col_chunks", "col_calls", "p4_cycles", "row_pieces", "x_stream",
           "plan", "lower", "finalize", "emit_call", "simulate", "KWS", "MIN_ROWS", "FMT_W16", "FMT_WBLK",
           "BANK_PERIOD")
