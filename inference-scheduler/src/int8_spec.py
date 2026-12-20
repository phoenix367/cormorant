# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Integer specification of the 8-bit configuration (doc/plans/INT8_PLAN.md §6):
what the 8-bit kernels compute, bit for bit, as plain integer arithmetic — the
oracle of the studies' ``i8`` policies, of the scheduler's simulator and of the
RTL testbenches, the pattern of ``rowops_spec.py``.

Conventions (those of ``numeric.py``): ``*_raw`` / ``q`` arrays are integers
(numpy int64); ``f`` is a power-of-two exponent, value = raw * 2^-f; ``rne`` is
round half to even.  numpy and the standard library only: the studies load this
file by path.

**Weights.**  int8 in [-127, 127] (symmetric: the packed DSP pair below needs
it), one exponent per output channel ``f_w[n]``, the error-minimal of three
candidates: the finest grid that does not clip and the two coarser ones.

**Blocked activations.**  A tensor read by ConvKernel / MatmulKernel is int8 in
[-128, 127] with a per-tensor exponent ``f`` and, per block of ``BLOCK`` values
along the reduction axis (the last axis here), a shift ``d`` in [0, DELTA_MAX]:
element value = q * 2^-(f + d).  ``d`` is the largest shift whose rounded block
still fits int8 — chosen by the kernel that writes the tensor
(``block_round``).  A static tensor has d = 0 everywhere (``dmax = 0``).

**Accumulation.**  Within a block the products are summed exactly; the block
sum enters the accumulator shifted left by ``DELTA_MAX - d`` (so the
accumulator is at exponent ``f_x + DELTA_MAX + f_w[n]``), which is a two's
complement integer of ``ACC_BITS`` bits that wraps, as today's kernels' int32
does.  Output: a per-channel shift, rne, saturation (``requant``), or a blocked
int8 output by the same rule as any producer (``requant_blocked``).

**Packed DSP pair.**  One DSP48E2 multiplies the 27-bit word
``w0 * 2^FIELD + w1`` by an int8 x: P = S0 * 2^FIELD + S1.  With weights in
[-127, 127] and x in [-128, 127] each product is within ±16 256, so CHAIN = 16
products keep |S1| <= 260 096 < 2^(FIELD-1) and both sums are recovered exactly
(``unpack``).

**W8A16.**  ``matmul_w8a16``: an int16 input times int8 weights, one product per DSP — for a
layer whose input needs 16 bits while its weight bytes matter (the LM head; every LLM linear,
INT8_PLAN §10.9).  MatmulKernel8's int16 A and ConvKernel8's int16 conv weights (P4, §11.5)
read the operand as ``w16_operand`` does (``clamp=True``): saturated to [-W16_HI, W16_HI]
(W16_HI = 32 639) and a low byte 0x80 read one higher, so its two planes
``w16_planes`` — x = hi 2^8 + lo — both lie in [-127, 127], the packed DSP pair's range (the
upper slot's w1 2^19 + w0 must fit the 27-bit pre-adder).  ConvKernel8's int16 x keeps the
full range (its 9-bit patch lanes).

**Unsigned tensors.**  A static post-ReLU tensor holds u in [0, 255] stored as
q = u - 128; the consumer adds 128 * sum_k w[k][n] to its accumulator (in the
bias, ``offset_bias``), and the padding of such a tensor is -128.

**Element-wise ops** (VectorOPKernel8's int8 mode, ``vop8``): static int8 or
offset operands, each shifted left onto a common grid (``vop8_shifts``), the
exact sum / difference / product, a clamp (Relu, Relu6, Clip), rne by the
output's shift and saturation — the exact result rounded once, what the CNN
study's VectorOP computes (``onnx_i8``: the exact function of the exact
operands, rne into the output's format).

**Pooling** (PoolingKernel8's int8 mode, ``pool8``): MaxPool exact (the output
keeps the input's exponent); AveragePool the exact mean rne into the output's
format, ``rne(S * 2^sh / d)`` of the window sum S over d taps (``pool8_div``),
which the kernel computes as a reciprocal estimate and one correction
(``pool8_div_hw``, equal for every S, d and sh in range).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

I8_LO, I8_HI = -128, 127      # activations
W8_LO, W8_HI = -127, 127      # weights: symmetric, for the packed pair
BLOCK = 32                    # block length along the reduction axis
DELTA_MAX = 7                 # the block shift's range: 3 bits
CHAIN = 16                    # products per DSP cascade
FIELD = 19                    # the packed word's low-field width
ACC_BITS = 40                 # the block-shifted accumulator (wraps)
U8_OFFSET = 128               # unsigned tensors are stored as u - 128
WEIGHT_CANDIDATES = 3


# ------------------------------------------------------------------ helpers
def rne_shr(v, k):
    """round half to even of v / 2^k, elementwise; v an integer array, k an
    integer or an integer array broadcastable to v (k <= 0: exact left shift)."""
    v = np.asarray(v, dtype=np.int64)
    k = np.broadcast_to(np.asarray(k, dtype=np.int64), v.shape)
    left = k <= 0
    kp = np.where(left, 1, k)
    q = v >> kp
    r = v - (q << kp)
    half = np.int64(1) << (kp - 1)
    up = (r > half) | ((r == half) & ((q & 1) == 1))
    return np.where(left, v << np.where(left, -k, 0), q + up)


def rne_float(x) -> np.ndarray:
    """round half to even of a float64 array to int64 (exact for x * 2^k)."""
    return np.round(np.asarray(x, dtype=np.float64)).astype(np.int64)


def wrap(v, bits: int = ACC_BITS) -> np.ndarray:
    """two's complement wrap to ``bits`` bits; bits >= 63: no wrap (int64 itself)."""
    v = np.asarray(v, dtype=np.int64)
    if bits >= 63:
        return v
    m = np.int64(1) << bits
    return ((v + (m >> 1)) & (m - 1)) - (m >> 1)


# ------------------------------------------------------------------ weights
def encode_weights(w, axis: int = 0, f_max=None) -> Tuple[np.ndarray, np.ndarray]:
    """float weights -> (q int8 in [-127, 127], f_w per output channel).

    ``axis`` is the output-channel axis (0 for a Conv [O, I, kh, kw] or a
    torch Linear [out, in]; 1 for a MatMul B [K, N]).  Per channel the
    candidates are f0, the finest exponent at which max |w| rounds into
    [-127, 127], and f0 + 1, f0 + 2 (finer grids that clip the largest
    weights); the one with the least squared error wins, ties to the coarser.
    An all-zero channel gets f = 0.  ``f_max`` (an int, or one per channel)
    bounds f_w: the candidates finer than it are dropped, and a channel whose
    f0 is finer takes f_max (``u8_weight_cap``)."""
    w = np.asarray(w, dtype=np.float64)
    wm = np.moveaxis(w, axis, 0).reshape(w.shape[axis], -1)
    amax = np.abs(wm).max(axis=1)
    f_w = np.zeros(len(amax), dtype=np.int64)
    q = np.zeros(wm.shape, dtype=np.int64)
    fmx = None if f_max is None else np.broadcast_to(np.asarray(f_max, dtype=np.int64), amax.shape)
    for n, a in enumerate(amax):
        if a == 0.0:
            if fmx is not None:
                f_w[n] = min(0, int(fmx[n]))
            continue
        f0 = int(np.floor(np.log2(W8_HI / a)))
        while abs(round(a * 2.0 ** f0)) > W8_HI:       # rne(a * 2^f0) must fit
            f0 -= 1
        while abs(round(a * 2.0 ** (f0 + 1))) <= W8_HI:
            f0 += 1
        cands = range(f0, f0 + WEIGHT_CANDIDATES)
        if fmx is not None:
            cands = [f for f in cands if f <= fmx[n]] or [int(fmx[n])]
        best = None
        for f in cands:
            qn = np.clip(rne_float(wm[n] * 2.0 ** f), W8_LO, W8_HI)
            err = float(np.sum((qn * 2.0 ** -f - wm[n]) ** 2))
            if best is None or err < best[0]:
                best = (err, f, qn)
        f_w[n], q[n] = best[1], best[2]
    qm = q.reshape((w.shape[axis],) + tuple(np.delete(w.shape, axis)))
    return np.moveaxis(qm, 0, axis), f_w


U8_SHIFT_MAX = 23            # an unsigned output's shift: 128 * 2^s within the int32 record bias


def u8_weight_cap(g0, f_out):
    """The finest weight exponent per output channel at which an unsigned (offset)
    output's shift s = g0 + f_w - f_out stays <= U8_SHIFT_MAX, so the kernel's record
    bias holds its -128 * 2^s (ConvKernel8 / MatmulKernel8 write an unsigned output as
    the int8 saturation of rne(acc / 2^s) - 128).  g0: the input's grid without the
    weights (e + 7 for an int8 x, e for an int16 one); f_out: the output's exponent(s).
    Only near-dead channels reach it (weights below ~2^-16 at the usual grids)."""
    return U8_SHIFT_MAX + np.asarray(f_out, dtype=np.int64) - np.asarray(g0, dtype=np.int64)


# ------------------------------------------------------------------ the block rule
def _blocks(a: np.ndarray, block: int) -> np.ndarray:
    n = a.shape[-1]
    if n % block:
        raise ValueError(f"last axis {n} is not a multiple of the block {block}")
    return a.reshape(a.shape[:-1] + (n // block, block))


def block_round(A, k, block: int = BLOCK, dmax: int = DELTA_MAX,
                lo: int = I8_LO, hi: int = I8_HI) -> Tuple[np.ndarray, np.ndarray]:
    """The producer's rule.  A: integers [..., N] (the value A * 2^-g); k: the
    shift g - f to the tensor's base grid, an integer or a per-element array
    [..., N] (per-channel exponents).  Per block of ``block`` along the last
    axis, d = the largest shift in [0, dmax] at which every element of the
    block, rne_shr(A, k - d), lies in [lo, hi]; none fits -> d = 0 and the
    elements saturate.  Returns (q [..., N], d [..., N / block])."""
    A = np.asarray(A, dtype=np.int64)
    kk = np.broadcast_to(np.asarray(k, dtype=np.int64), A.shape)
    if dmax == 0:
        d_best = np.zeros(A.shape[:-1] + (A.shape[-1] // block,), dtype=np.int64)
    elif A.size == 0 or (A.max() < 2 ** 53 and A.min() > -(2 ** 53)):
        d_best = _block_shifts(np.ldexp(A.astype(np.float64), -kk), block, dmax, lo, hi)   # A * 2^-k: exact
    else:                                              # beyond float64's integers: each shift in turn
        d_best = np.zeros(A.shape[:-1] + (A.shape[-1] // block,), dtype=np.int64)
        for d in range(1, dmax + 1):
            r = _blocks(rne_shr(A, kk - d), block)
            fits = (r.min(axis=-1) >= lo) & (r.max(axis=-1) <= hi)
            d_best = np.where(fits, d, d_best)
    dk = np.repeat(d_best, block, axis=-1)
    q = np.clip(rne_shr(A, kk - dk), lo, hi)
    return q, d_best


def _block_shifts(y, block: int, dmax: int, lo: int, hi: int) -> np.ndarray:
    """d per block of y [..., N] (float64): the largest d in [1, dmax] at which every
    rne(y * 2^d) of the block lies in [lo, hi], else 0.  rne is monotone, so a block fits
    where its extremes do, and rne(t) <= hi exactly when t < hi + 1/2 (or t = hi + 1/2 for
    an even hi, the tie rounding down to it), rne(t) >= lo when t > lo - 1/2 (or = for an
    even lo); y * 2^d is exact — the rule of block_round's definition, one pass over y
    instead of one per shift."""
    yb = _blocks(y, block)
    ymax, ymin = yb.max(axis=-1), yb.min(axis=-1)
    up, dn = hi + 0.5, lo - 0.5
    d_best = np.zeros(ymax.shape, dtype=np.int64)
    for d in range(1, dmax + 1):
        t_hi, t_lo = np.ldexp(ymax, d), np.ldexp(ymin, d)
        fits = (((t_hi < up) | ((t_hi == up) & (hi % 2 == 0)))
                & ((t_lo > dn) | ((t_lo == dn) & (lo % 2 == 0))))
        d_best = np.where(fits, d, d_best)
    return d_best


def block_round_float(x, f: int, block: int = BLOCK, dmax: int = DELTA_MAX,
                      lo: int = I8_LO, hi: int = I8_HI) -> Tuple[np.ndarray, np.ndarray]:
    """The same rule for a producer that computes in double (a host op, the
    studies' calibration): rne(x * 2^(f + d))."""
    x = np.asarray(x, dtype=np.float64)
    if dmax == 0:
        d_best = np.zeros(x.shape[:-1] + (x.shape[-1] // block,), dtype=np.int64)
    else:
        d_best = _block_shifts(x * 2.0 ** f, block, dmax, lo, hi)
    dk = np.repeat(d_best, block, axis=-1)
    q = np.clip(rne_float(x * np.exp2(f + dk)), lo, hi)
    return q, d_best


def block_value(q, f: int, d, block: int = BLOCK) -> np.ndarray:
    """the float64 value of a blocked tensor (exact)."""
    dk = np.repeat(np.asarray(d, dtype=np.int64), block, axis=-1)
    return np.asarray(q, dtype=np.float64) * np.exp2(-(f + dk))


def base_exponent(amax: float, margin: int = 0) -> int:
    """the per-tensor exponent E of a calibrated tensor: the finest f at which
    amax rounds into [-128, 127], ``margin`` bits coarser (headroom)."""
    if amax <= 0.0:
        return 0
    f = int(np.floor(np.log2(I8_HI / amax)))
    while abs(round(amax * 2.0 ** f)) > I8_HI:
        f -= 1
    while abs(round(amax * 2.0 ** (f + 1))) <= I8_HI:
        f += 1
    return f - margin


# ------------------------------------------------------------------ the MAC side
def matmul(xq, f_x: int, xd, wq, f_w, block: int = BLOCK, dmax: int = DELTA_MAX,
           bias_acc=None, acc_bits: int = ACC_BITS) -> Tuple[np.ndarray, np.ndarray]:
    """y[..., n] = sum_k x[..., k] w[k, n] as the 8-bit kernels compute it.

    xq: int8 [..., K] blocked (f_x, xd [..., K / block]; a static tensor passes
    the scalar xd = 0, and then K is free); wq: int8 [K, N] at the per-column
    exponents f_w [N].  Each block's
    products are summed exactly and shifted left by dmax - d; bias_acc (raw at
    the accumulator's exponent, [N]) seeds the sum; the accumulator wraps at
    acc_bits.  Returns (acc [..., N], g [N]): value = acc * 2^-g,
    g = f_x + dmax + f_w."""
    xq = np.asarray(xq, dtype=np.int64)
    wq = np.asarray(wq, dtype=np.int64)
    K = xq.shape[-1]
    if wq.shape[0] != K:
        raise ValueError(f"K mismatch: x {K}, w {wq.shape[0]}")
    if K * 128 * 128 << dmax >= 1 << 53:
        raise ValueError(f"K = {K}: the exact float64 evaluation needs K * 2^(14 + dmax) < 2^53")
    # every block's elements times 2^(dmax - d): |x'| < 2^(7 + dmax), and every partial sum of
    # x' @ w is below K * 2^(14 + dmax) < 2^53 — exact in float64, whatever order BLAS sums in
    if np.ndim(xd) == 0:                         # a static input: any K
        xs = xq << (dmax - int(xd))
    else:
        if K % block:
            raise ValueError(f"K = {K} is not a multiple of the block {block}")
        xd = np.broadcast_to(np.asarray(xd, dtype=np.int64), xq.shape[:-1] + (K // block,))
        xs = xq * (np.int64(1) << np.repeat(dmax - xd, block, axis=-1))
    acc = np.rint(xs.astype(np.float64) @ wq.astype(np.float64)).astype(np.int64)
    if bias_acc is not None:
        acc = acc + np.asarray(bias_acc, dtype=np.int64)
    g = f_x + dmax + np.asarray(f_w, dtype=np.int64)
    return wrap(acc, acc_bits), g


W16_HI = 32639              # the W8A16 int16 operand's bound (INT8_PLAN §11.5): |hi| <= 127


def w16_operand(x16) -> np.ndarray:
    """The W8A16 int16 operand as MatmulKernel8's A and ConvKernel8's int16 conv weights read
    it (INT8_PLAN §11.5): saturated to [-W16_HI, W16_HI], then a low byte 0x80 read one
    higher (int64).  Its planes (w16_planes) then lie in [-127, 127]."""
    c = np.clip(np.asarray(x16, dtype=np.int64), -W16_HI, W16_HI)
    return c + ((c & 0xFF) == 0x80)


def w16_planes(x16) -> Tuple[np.ndarray, np.ndarray]:
    """(hi, lo) of an operand read by w16_operand: x = hi 2^8 + lo, both in [-127, 127] —
    ConvKernel8's two int16-weight sweeps (P4: hi at the code 15 - δ, lo at 7 - δ)."""
    x = w16_operand(x16)
    hi = (x + 128) >> 8
    return hi, x - (hi << 8)


def matmul_w8a16(x16, f_x: int, wq, f_w, bias_acc=None,
                 acc_bits: int = ACC_BITS, clamp: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """The W8A16 mode (INT8_PLAN §9.5): an int16 input at one exponent f_x times int8 weights at
    the per-column exponents f_w — one product per DSP48E2 (int16 on the 18-bit port, int8 on the
    27-bit one), no blocks, no packing.  For the layers whose input 8 bits cost too much while
    their weights' bytes are what matters (the LM head: a bandwidth-bound GEMV in decode).
    Returns (acc, g): value = acc * 2^-g, g = f_x + f_w; exact (|x * w| < 2^22, K < 2^31).
    ``clamp``: the int16 input read by w16_operand first (MatmulKernel8's A, ConvKernel8's
    int16 conv weights; ConvKernel8's int16 x: the full range)."""
    x16 = w16_operand(x16) if clamp else np.asarray(x16, dtype=np.int64)
    wq = np.asarray(wq, dtype=np.int64)
    if x16.shape[-1] != wq.shape[0]:
        raise ValueError(f"K mismatch: x {x16.shape[-1]}, w {wq.shape[0]}")
    acc = np.rint(x16.astype(np.float64) @ wq.astype(np.float64)).astype(np.int64)
    if bias_acc is not None:
        acc = acc + np.asarray(bias_acc, dtype=np.int64)
    return wrap(acc, acc_bits), f_x + np.asarray(f_w, dtype=np.int64)


# ------------------------------------------------------------------ blocked conv weights (P4's int8 A)
# ConvKernel8's fmt b6 (doc/kernels/CONV_I8_RTL_KERNEL.md; INT8_PLAN §11.11): the conv weights
# int8 and blocked like an activation — in P4's roles (matmul_conv8: C[N][M] = A[N][K] B[K][M], A
# the conv weights) a linear's int8 input blocked along K.  An output channel's weight row, in
# the layout [ic_tiles][kh][kw][16], is cut into blocks of BLOCK = 32 consecutive bytes (two
# 16-byte words), each with its shift d in [0, DELTA_MAX] (a δ plane of one byte per block,
# [out_ch][wblk_blocks]); P4's A row-major [N][K] (K % (16 kw) == 0) is that layout, so its
# blocks are 32 consecutive k: the δ plane [N][ceil(K / 32)] of a blocked activation.
#
# The block sum enters the accumulator shifted by DELTA_MAX - d, as x's does: each 16-term chain
# sum by (7 - δx) + (7 - δw), 0..14, so the accumulator is at f_x + f_w + 2 DELTA_MAX.  An
# element -128 is read as -127 (wblk_operand: the packed pair takes weights in [-127, 127]).
# Headroom: |x'| <= 128 * 2^7 and |w'| <= 127 * 2^7, so a K of WBLK_K_SAFE or less never wraps the
# 40-bit accumulator; above it the bound of the actual weights decides (ablk_acc_bound).
WBLK_K_SAFE = 2048               # K * 127 * 128 * 2^14 < 2^39 for K <= 2064: no K below wraps


def wblk_operand(q) -> np.ndarray:
    """A blocked int8 conv weight (P4's int8 A) as ConvKernel8 reads it: -128 as -127 (int64), the
    packed pair's [-127, 127]; a producer that writes [-127, 127] (block_round(..., lo=-127)) is read
    as written."""
    return np.maximum(np.asarray(q, dtype=np.int64), W8_LO)


def wblk_blocks(ic: int, kh: int, kw: int) -> int:
    """The blocks of a blocked conv weight's row (its δ bytes a channel): the layout's
    ic_tiles * kh * kw words of 16 lanes in pairs, ceil(ic_tiles * kh * kw / 2).  P4 (1 x kw, K =
    ic * kw a multiple of 16 kw): ceil(K / 32)."""
    return (-(-ic // 16) * kh * kw + 1) // 2


def wblk_block_index(ic: int, kh: int, kw: int) -> np.ndarray:
    """[ic, kh, kw]: the block of weight (c, khi, kwi) in its channel's row — its layout word
    (c // 16) kh kw + khi kw + kwi, halved (two words a block)."""
    c = np.arange(ic)[:, None, None]
    khi = np.arange(kh)[None, :, None]
    kwi = np.arange(kw)[None, None, :]
    return ((c // 16) * kh * kw + khi * kw + kwi) >> 1


def matmul_wblk(xq, f_x: int, xd, wq, f_w, wd, block: int = BLOCK, dmax: int = DELTA_MAX,
                bias_acc=None, acc_bits: int = ACC_BITS) -> Tuple[np.ndarray, np.ndarray]:
    """ConvKernel8 with blocked conv weights (fmt b6) over an im2col: y[..., n] = sum_k x'[..., k]
    w'[k, n], the 40-bit accumulator (wraps) seeded with bias_acc [N].

    x' = xq * 2^(dmax - d) as in ``matmul`` (xd [..., K / block]: x's blocks of ``block``
    consecutive k, or a scalar for a static x: 0 is x * 2^dmax); w' = wblk_operand(wq) *
    2^(dmax - wd) with wd [K, N] (broadcastable) the shift of each weight's block — P4's A blocked
    along K: ``np.repeat(ad.T, block, axis=0)[:K]``; a conv's: its channel's δ row at
    ``wblk_block_index``.  Returns (acc [..., N], g [N]): value = acc * 2^-g, g = f_x + f_w + 2 dmax."""
    xq = np.asarray(xq, dtype=np.int64)
    wq = wblk_operand(wq)
    K = xq.shape[-1]
    if wq.shape[0] != K:
        raise ValueError(f"K mismatch: x {K}, w {wq.shape[0]}")
    wd = np.broadcast_to(np.asarray(wd, dtype=np.int64), wq.shape)
    if np.any((wd < 0) | (wd > dmax)):
        raise ValueError(f"a weight block shift outside [0, {dmax}]")
    if np.ndim(xd) == 0:
        xs = xq << (dmax - int(xd))
    else:
        if K % block:
            raise ValueError(f"K = {K} is not a multiple of the block {block}")
        xd = np.broadcast_to(np.asarray(xd, dtype=np.int64), xq.shape[:-1] + (K // block,))
        xs = xq * (np.int64(1) << np.repeat(dmax - xd, block, axis=-1))
    ws = wq << (dmax - wd)
    # |x' w'| < 2^(15 + 2 dmax) and K < 2^(52 - 15 - 2 dmax): every partial sum exact in float64
    if K >= 1 << (52 - 15 - 2 * dmax):
        raise ValueError(f"K = {K}: the exact float64 evaluation needs K * 2^(15 + 2 dmax) < 2^53")
    acc = np.rint(xs.astype(np.float64) @ ws.astype(np.float64)).astype(np.int64)
    if bias_acc is not None:
        acc = acc + np.asarray(bias_acc, dtype=np.int64)
    return wrap(acc, acc_bits), f_x + np.asarray(f_w, dtype=np.int64) + 2 * dmax


def matmul_ablk(aq, f_a: int, ad, wq, f_w, block: int = BLOCK, dmax: int = DELTA_MAX,
                bias_acc=None, acc_bits: int = ACC_BITS) -> Tuple[np.ndarray, np.ndarray]:
    """P4 with an int8 blocked A (ConvKernel8 fmt b6): C = A B for A [..., N, K] int8 blocked along
    K at f_a (ad [..., N, ceil(K / block)], a short last block allowed), read by wblk_operand, and B
    = wq [K, M] int8 at the per-column exponents f_w — each output column at its own exponent, as
    ``matmul`` with A as x.  Returns (acc, g): value = acc * 2^-g, g = f_a + dmax + f_w.

    The kernel computes it in the swapped roles (A the conv weights with their δ plane ad, B's image
    x blocked by feature: δ_j = dmax - (S - sh_j)) at one record shift S + dmax (S = max_j sh_j,
    sh_j = g_j - f_out_j): its accumulator is this one's times 2^(dmax - δ_j)
    (``matmul_wblk``), so its outputs are requant(acc, g, f_out) exactly while that accumulator
    stays within 40 bits (``ablk_acc_bound``)."""
    aq = wblk_operand(aq)
    K = aq.shape[-1]
    nb = -(-K // block)
    ad = np.asarray(ad, dtype=np.int64)
    if ad.shape[-1] != nb:
        raise ValueError(f"ad has {ad.shape[-1]} blocks, K = {K} needs {nb}")
    kp = nb * block                                   # a short last block: zeros past K
    if kp != K:
        aq = np.concatenate([aq, np.zeros(aq.shape[:-1] + (kp - K,), np.int64)], axis=-1)
        wq = np.concatenate([np.asarray(wq, np.int64), np.zeros((kp - K,) + np.shape(wq)[1:], np.int64)])
    return matmul(aq, f_a, ad, wq, f_w, block, dmax, bias_acc, acc_bits)


# ------------------------------------------------------------------ int16 conv weights rounded on load (P4's int16 A)
# ConvKernel8's fmt b5 + b6 (INT8_PLAN §11.11 step 3): the conv weights int16 in memory (fmt b5's layout),
# which the weight loader rounds into int8 blocks of two layout words (32 elements, fmt b6's blocks) as
# it reads them — a producer's int16 at one exponent e read as the blocked int8 of base e - W16BLK_SHIFT,
# without a δ plane.  Per block, d = the largest shift in [0, DELTA_MAX] at which every
# rne_shr(w, W16BLK_SHIFT - d) lies in [-127, 127] (none: 0, saturated), the elements rne_shr(w, 8 - d)
# saturated to [-127, 127] (block_round, lo = W8_LO): no -128, the packed pair's range.  Bounds: |w| <=
# 255 * 2^(7 - d) - 1 fits at d (W16BLK_THRESH), so a block's largest |w| alone decides.
W16BLK_SHIFT = 8
W16BLK_THRESH = tuple(255 * (1 << (DELTA_MAX - d)) - 1 for d in range(DELTA_MAX + 1))   # d = 0 .. 7


def w16blk_round(x16, block: int = BLOCK, dmax: int = DELTA_MAX) -> Tuple[np.ndarray, np.ndarray]:
    """int16 values [..., K] (blocks of ``block`` consecutive elements along the last axis, a short last
    one allowed — P4's A row-major [N][K], K a multiple of 16: a block is 32 consecutive k) as ConvKernel8's
    weight loader rounds them (fmt b5 + b6): returns (q [..., K] in [-127, 127], d [..., ceil(K / block)]);
    the value q * 2^-(e - W16BLK_SHIFT + d) for an input at 2^-e."""
    x = np.asarray(x16, dtype=np.int64)
    if x.size and (x.min() < -32768 or x.max() > 32767):
        raise ValueError("w16blk_round: an input outside int16")
    K = x.shape[-1]
    kp = -(-K // block) * block
    if kp != K:                                    # zeros past K: they do not move a block's maximum
        x = np.concatenate([x, np.zeros(x.shape[:-1] + (kp - K,), np.int64)], axis=-1)
    q, d = block_round(x, W16BLK_SHIFT, block, dmax, lo=W8_LO, hi=W8_HI)
    return q[..., :K], d


def matmul_w16blk(x16, f_x: int, wq, f_w, block: int = BLOCK, dmax: int = DELTA_MAX,
                  bias_acc=None, acc_bits: int = ACC_BITS) -> Tuple[np.ndarray, np.ndarray]:
    """P4 with an int16 A rounded on load (ConvKernel8 fmt b5 + b6): C = A B for A [..., N, K] int16 at
    one exponent f_x, rounded by w16blk_round, times B = wq [K, M] int8 at the per-column exponents f_w:
    ``matmul_ablk`` of the rounded A at the base f_x - W16BLK_SHIFT.  Returns (acc, g): value =
    acc * 2^-g, g = f_x - W16BLK_SHIFT + dmax + f_w; the kernel's records shift S + dmax as fmt b6's,
    S = max_j (f_x - W16BLK_SHIFT + f_w[j] - f_out[j])."""
    aq, ad = w16blk_round(x16, block, dmax)
    return matmul_ablk(aq, f_x - W16BLK_SHIFT, ad, wq, f_w, block, dmax, bias_acc, acc_bits)


def ablk_acc_bound(wq, delta=None, dmax: int = DELTA_MAX) -> np.ndarray:
    """The largest |accumulator| (before the bias) of P4's ConvKernel8 call with an int8 blocked A
    (fmt b6) over the int8 weights wq [K, M] of B, per output column: every element of A at
    +-127 with d = 0 (2^dmax), B' = wq * 2^(dmax - delta_j) (delta [M]: x's δ per feature; None:
    0, the largest).  The call is exact (no 40-bit wrap) when bound + |bias| < 2^(ACC_BITS - 1);
    K <= WBLK_K_SAFE always is."""
    wq = np.asarray(wq, dtype=np.int64)
    d = np.zeros(wq.shape[1], np.int64) if delta is None else np.asarray(delta, dtype=np.int64)
    return W8_HI * (np.abs(wq).sum(axis=0) << (2 * dmax - d))


def bias_raw(bias, g) -> np.ndarray:
    """a float bias at the accumulator's per-channel exponents g (rne)."""
    return rne_float(np.asarray(bias, dtype=np.float64) * np.exp2(np.asarray(g, dtype=np.float64)))


def requant(acc, g, f_out, lo: int = I8_LO, hi: int = I8_HI) -> np.ndarray:
    """a static output: rne_shr(acc, g - f_out) saturated to [lo, hi]
    (int8 by default; int16 -32768 / 32767 where a row op reads it)."""
    return np.clip(rne_shr(acc, np.asarray(g) - np.asarray(f_out)), lo, hi)


def requant_blocked(acc, g, f_out: int, block: int = BLOCK, dmax: int = DELTA_MAX):
    """a blocked int8 output along the output channels (the next linear's
    reduction axis): ``block_round`` straight from the accumulator, one
    rounding per element.  Returns (q, d)."""
    return block_round(acc, np.asarray(g) - f_out, block, dmax)


# ------------------------------------------------------------------ the packed DSP pair
def pack_pair(w0, w1) -> np.ndarray:
    """the 27-bit word of two weights sharing an activation: w0 * 2^FIELD + w1."""
    w0 = np.asarray(w0, dtype=np.int64)
    w1 = np.asarray(w1, dtype=np.int64)
    if np.any((w0 < W8_LO) | (w0 > W8_HI) | (w1 < W8_LO) | (w1 > W8_HI)):
        raise ValueError("packed weights must lie in [-127, 127]")
    return (w0 << FIELD) + w1


def unpack(P) -> Tuple[np.ndarray, np.ndarray]:
    """(S0, S1) from the cascade's P = S0 * 2^FIELD + S1: S1 = sext(P[FIELD-1:0]),
    S0 = (P - S1) >> FIELD; exact while |S1| < 2^(FIELD-1)."""
    P = np.asarray(P, dtype=np.int64)
    S1 = wrap(P, FIELD)
    return (P - S1) >> FIELD, S1


def chain_bound(n: int = CHAIN) -> int:
    """the largest |S1| n products can reach (weights ±127, x in [-128, 127])."""
    return n * W8_HI * -I8_LO


# ------------------------------------------------------------------ unsigned tensors
def to_offset(u) -> np.ndarray:
    """an unsigned tensor u in [0, 255] as stored: u - 128."""
    return np.asarray(u, dtype=np.int64) - U8_OFFSET


def offset_bias(wq, axis: int = 0, dmax: int = DELTA_MAX) -> np.ndarray:
    """what the consumer of an offset (static, d = 0) tensor adds to its
    accumulator, at the accumulator's exponent: (128 * sum_k w[k][n]) << dmax;
    ``axis`` is the reduction axis of wq."""
    return (U8_OFFSET * np.asarray(wq, dtype=np.int64).sum(axis=axis)) << dmax


# ------------------------------------------------------------------ element-wise (VectorOPKernel8)
VOP8_ADD, VOP8_SUB, VOP8_MUL = 0, 1, 2      # any other op code: a alone (pass, unary)
VOP8_SHIFT_MAX = 15                          # the operands' pre-shifts: 4 bits
VOP8_SO_MAX = 31                             # the output's shift: 5 bits (right only)
VOP8_V_BITS = 25                             # v's range: (255 << 15) * 2 < 2^24, the clamp's bounds
I32_LO, I32_HI = -2 ** 31, 2 ** 31 - 1       # the clamp registers (int32)


def vop8_load(q, offset: bool = False) -> np.ndarray:
    """A stored int8 tensor's integers: q, or u = q + 128 for an offset (unsigned) one."""
    q = np.asarray(q, dtype=np.int64)
    return q + U8_OFFSET if offset else q


def vop8_store(r, offset: bool = False) -> np.ndarray:
    """An int8 output's stored bytes: r saturated to [-128, 127], or to [0, 255] and
    stored as u - 128 (an offset tensor)."""
    r = np.asarray(r, dtype=np.int64)
    if offset:
        return np.clip(r, 0, 2 * U8_OFFSET - 1) - U8_OFFSET
    return np.clip(r, I8_LO, I8_HI)


def vop8(op: int, A, B=None, sa: int = 0, sb: int = 0, so: int = 0,
         lo: int = I32_LO, hi: int = I32_HI) -> np.ndarray:
    """VectorOPKernel8's int8 mode on loaded integers A, B (``vop8_load``), before
    the store's saturation:
      v = (A << sa) + (B << sb)  (ADD),  (A << sa) - (B << sb)  (SUB),  A * B  (MUL),
          A << sa  (any other op: unary);
      v = min(max(v, lo'), hi')     the clamp (Relu lo = 0, ...), its bounds saturated to
                                    v's 25-bit range: lo' = clip(lo, -2^24, 2^24 - 1)
      r = rne(v / 2^so)             (so in [0, 31]: a finer output comes from the pre-shifts)."""
    if not (0 <= sa <= VOP8_SHIFT_MAX and 0 <= sb <= VOP8_SHIFT_MAX and 0 <= so <= VOP8_SO_MAX
            and I32_LO <= lo <= I32_HI and I32_LO <= hi <= I32_HI):
        raise ValueError(f"vop8: a shift or bound out of range (sa {sa}, sb {sb}, so {so})")
    vlo, vhi = -2 ** (VOP8_V_BITS - 1), 2 ** (VOP8_V_BITS - 1) - 1
    A = np.asarray(A, dtype=np.int64)
    if op == VOP8_MUL:
        v = A * np.asarray(B, dtype=np.int64)
    elif op in (VOP8_ADD, VOP8_SUB):
        b = np.asarray(B, dtype=np.int64) << sb
        v = (A << sa) + (b if op == VOP8_ADD else -b)
    else:
        v = A << sa
    v = np.minimum(np.maximum(v, min(max(lo, vlo), vhi)), min(max(hi, vlo), vhi))
    return rne_shr(v, so)


def vop8_shifts(op: int, fa: int, fb: int = 0, fo: int = 0) -> Tuple[int, int, int]:
    """(sa, sb, so) for operands at exponents fa, fb and the output at fo: ADD / SUB
    and a unary op on the grid F = max(fa, fb, fo) (sa = F - fa, sb = F - fb, so = F -
    fo: a finer output through the pre-shifts), MUL at fa + fb (fo <= fa + fb).  The
    clamp's bounds are integers at that grid (``vop8_grid``).  A pre-shift past
    VOP8_SHIFT_MAX, or a MUL output finer than its product, raises ValueError."""
    if op == VOP8_MUL:
        sa, sb, so = 0, 0, fa + fb - fo
    else:
        F = vop8_grid(op, fa, fb, fo)
        sa, sb, so = F - fa, (F - fb if op in (VOP8_ADD, VOP8_SUB) else 0), F - fo
    if max(sa, sb) > VOP8_SHIFT_MAX or not 0 <= so <= VOP8_SO_MAX:
        raise ValueError(f"vop8: exponents {fa}, {fb} -> {fo} out of the kernel's shifts "
                         f"(sa {sa}, sb {sb}, so {so})")
    return sa, sb, so


def vop8_grid(op: int, fa: int, fb: int = 0, fo: int = 0) -> int:
    """The exponent of ``vop8``'s v (before the output shift): fa + fb for MUL, else
    max(fa, fb, fo) (fb for ADD / SUB only).  The clamp's bounds are value * 2^grid,
    e.g. Relu6's hi = 6 * 2^grid (an integer for grid >= -1)."""
    if op == VOP8_MUL:
        return fa + fb
    return max(fa, fb, fo) if op in (VOP8_ADD, VOP8_SUB) else max(fa, fo)


# ---------------------------------------------------------------------------
# An activation from int16 into int8 by threshold tables (VectorOPKernel8,
# doc/plans/INT8_PLAN.md §11.8: YOLO's SiLU under a16, the conv's int16 output in,
# the next conv's static int8 operand out).  The study's function of the exact
# operand rounded once — y(x) = sat(rne(fn(x 2^-fi) 2^fo)) — is, over the int16
# grid, a step function non-increasing below a split point and non-decreasing from
# it (SiLU, GELU: one minimum; ReLU-like and sigmoid-like: split = -32768).  Each
# branch is a sorted table of 255 thresholds and a pad: the output's index (the
# int8 code + 128, or the unsigned code u) is the count of thresholds <= x', with
# x' = x on the upper branch and -x below the split; the stored byte is the index
# - 128 (signed and offset outputs alike).  Exact by construction: act8_table
# derives the tables from the function on all 65 536 inputs and checks them.
ACT8_ENTRIES = 256                  # a branch's table: 255 thresholds + the pad
ACT8_INF = 1 << 16                  # the pad (and "never"): above every x' (|x'| <= 32 768)
ACT8_SILU, ACT8_GELU, ACT8_SIGMOID = "silu", "gelu", "sigmoid"


def act8_fn(name: str):
    """The study's float64 activations (onnx_i8: silu = x / (1 + exp(-x)))."""
    if name == ACT8_SILU:
        return lambda x: x / (1.0 + np.exp(-x))
    if name == ACT8_SIGMOID:
        return lambda x: 1.0 / (1.0 + np.exp(-x))
    if name == ACT8_GELU:
        from math import erf
        verf = np.vectorize(erf)
        return lambda x: 0.5 * x * (1.0 + verf(x / np.sqrt(2.0)))
    raise ValueError(f"act8: unknown activation {name!r}")


def act8_reference(fn, fi: int, fo: int, unsigned: bool = False) -> np.ndarray:
    """The study's output index on every int16 input x = -32768 .. 32767 (int64 [65536]):
    sat(rne(fn(x 2^-fi) 2^fo)) + 128 (signed: [-128, 127]), or u in [0, 255] (unsigned)."""
    if callable(fn):
        f = fn
    else:
        f = act8_fn(fn)
    x = np.arange(-32768, 32768, dtype=np.int64)
    y = rne_float(f(x.astype(np.float64) * 2.0 ** -fi) * 2.0 ** fo)
    return np.clip(y, 0, 255) if unsigned else np.clip(y, I8_LO, I8_HI) + 128


def act8_table(fn, fi: int, fo: int, unsigned: bool = False) -> Tuple[int, np.ndarray]:
    """(split, T [2][256] int64): the tables of ``act8`` for the activation ``fn`` (a name or
    a callable) from int16 at 2^-fi into int8 at 2^-fo (``unsigned``: stored u - 128).
    T[0]: x >= split, thresholds of x; T[1]: x < split, thresholds of -x.  Raises
    ValueError when the function is not non-increasing then non-decreasing on the grid."""
    idx = act8_reference(fn, fi, fo, unsigned)
    x = np.arange(-32768, 32768, dtype=np.int64)
    split = int(x[int(np.argmin(idx))])
    lo, hi = idx[:split + 32768], idx[split + 32768:]
    if (np.diff(lo) > 0).any() or (np.diff(hi) < 0).any():
        raise ValueError(f"act8: the activation is not non-increasing below {split} and "
                         f"non-decreasing from it on the int16 grid (fi {fi}, fo {fo})")
    T = np.full((2, ACT8_ENTRIES), ACT8_INF, dtype=np.int64)
    j = np.arange(1, ACT8_ENTRIES)                        # index thresholds 1 .. 255
    xu = x[split + 32768:]
    k = np.searchsorted(hi, j, side="left")              # the first x >= split with index >= j
    T[0, :255] = np.where(k < len(xu), xu[np.minimum(k, len(xu) - 1)], ACT8_INF)
    if len(lo):
        xl = -x[:split + 32768][::-1]                      # x' = -x, ascending
        il = lo[::-1]                                      # non-decreasing in x'
        k = np.searchsorted(il, j, side="left")
        T[1, :255] = np.where(k < len(xl), xl[np.minimum(k, len(xl) - 1)], ACT8_INF)
    got = act8(x, split, T)
    if not np.array_equal(got + 128, idx):
        raise ValueError(f"act8: the tables do not reproduce the activation (fi {fi}, fo {fo})")
    return split, T


def act8(x16, split: int, T) -> np.ndarray:
    """VectorOPKernel8's table activation on int16 inputs: the stored int8 bytes (index - 128).
    x' = x (x >= split, table 0) or -x (table 1); index = #{j < 255 : T[b][j] <= x'}, which
    the kernel finds by an 8-step binary search over the 256 entries (T[b][255] = the pad)."""
    x = np.asarray(x16, dtype=np.int64)
    T = np.asarray(T, dtype=np.int64)
    b = x < split
    xp = np.where(b, -x, x)
    idx = np.where(b, np.searchsorted(T[1, :255], xp, side="right"),
                   np.searchsorted(T[0, :255], xp, side="right"))
    return idx - 128


def act8_search(x16, split: int, T) -> np.ndarray:
    """``act8`` as the kernel's binary search: pos = 0; for s = 7 .. 0, pos += 2^s where
    T[b][pos + 2^s - 1] <= x'.  Equal to act8 for sorted tables with the pad at 255."""
    x = np.asarray(x16, dtype=np.int64)
    T = np.asarray(T, dtype=np.int64)
    b = (x < split).astype(np.int64)
    xp = np.where(b == 1, -x, x)
    pos = np.zeros_like(x)
    for st in range(7, -1, -1):
        step = 1 << st
        pos = np.where(T[b, pos + step - 1] <= xp, pos + step, pos)
    return pos - 128


def act8_image(split: int, T) -> bytes:
    """The table as the kernel reads it: 512 little-endian int32 (T[0] then T[1], 2 KiB)."""
    del split                                              # (a register, not in the image)
    return np.asarray(T, dtype="<i4").reshape(-1).tobytes()


# ---------------------------------------------------------------------------
# PoolingKernel8's int8 mode (doc/plans/INT8_PLAN.md §10.8): a static or offset
# int8 tensor in, a static or offset int8 tensor out.
POOL8_MAX, POOL8_AVG = 0, 1
POOL8_SH_MAX = 8                    # |sh| (the output's exponent minus the input's)
POOL8_RK = 25                       # the reciprocal's bits: R(d) = ceil(2^25 / d) <= 2^25
POOL8_D_MAX = 49                    # the taps of a window (7 x 7)


def pool8_div(S, d, sh: int) -> np.ndarray:
    """rne(S * 2^sh / d), exactly (integers S, d >= 1; |sh| <= POOL8_SH_MAX)."""
    S = np.asarray(S, dtype=np.int64)
    d = np.asarray(d, dtype=np.int64)
    num = S << max(sh, 0)
    den = d << max(-sh, 0)
    q = np.floor_divide(num, den)
    r = num - q * den
    up = (2 * r > den) | ((2 * r == den) & (q & 1 == 1))
    return q + up


def pool8_recip(d) -> np.ndarray:
    """The finaliser's reciprocal table: ceil(2^POOL8_RK / d) (0 for d = 0)."""
    d = np.asarray(d, dtype=np.int64)
    return np.where(d > 0, -((-(1 << POOL8_RK)) // np.maximum(d, 1)), 0)


def pool8_div_hw(S, d, sh: int) -> np.ndarray:
    """pool8_div as PoolingKernel8's finaliser computes it: q0 = (S * R(d)) >> (RK - sh)
    (within one of floor(S 2^sh / d) for |S| < 2^14, |sh| <= 8), the remainder
    r = S 2^max(sh,0) - q0 d 2^max(-sh,0) brought into [0, den) by one step, then
    rne from 2r against den (ties to even).  d = 0 (no tap) gives 0."""
    S = np.asarray(S, dtype=np.int64)
    d = np.asarray(d, dtype=np.int64)
    num = S << max(sh, 0)
    den = d << max(-sh, 0)
    q0 = (S * pool8_recip(d)) >> (POOL8_RK - sh)
    r = num - q0 * den
    lo, hi = r < 0, r >= den
    q1 = q0 - lo + hi
    r1 = r + np.where(lo, den, 0) - np.where(hi, den, 0)
    up = (2 * r1 > den) | ((2 * r1 == den) & (q1 & 1 == 1))
    return np.where(d > 0, q1 + up, 0)


def pool8(x, kh: int, kw: int, sh: int = 1, sw: int = 1, pt: int = 0, pl: int = 0,
          oh: int = None, ow: int = None, dh: int = 1, dw: int = 1, mode: int = POOL8_MAX,
          x_off: bool = False, y_off: bool = False, shift: int = 0,
          count_include_pad: bool = False) -> np.ndarray:
    """PoolingKernel8's int8 mode on stored bytes x [N, C, H, W] (int8, or offset u - 128)
    -> the stored bytes of y [N, C, oh, ow]:
      MAX  v = the largest in-bounds tap (none: the output's low end)
      AVG  v = pool8_div(S, d, shift): S the in-bounds taps' sum, d = kh * kw with
           count_include_pad, else the in-bounds taps (a tap outside the input adds 0)
    over the loaded integers (vop8_load: q, or u = q + 128), then vop8_store (saturation
    to int8, or to [0, 255] stored as u - 128).  oh / ow default to the unpadded-right
    output size: (H + pt - (kh - 1) dh - 1) // sh + 1."""
    if mode not in (POOL8_MAX, POOL8_AVG) or abs(shift) > POOL8_SH_MAX:
        raise ValueError(f"pool8: mode {mode} / shift {shift} out of range")
    v = vop8_load(x, x_off)
    N, C, H, W = v.shape
    if oh is None:
        oh = (H + pt - (kh - 1) * dh - 1) // sh + 1
    if ow is None:
        ow = (W + pl - (kw - 1) * dw - 1) // sw + 1
    out = np.zeros((N, C, oh, ow), np.int64)
    for i in range(oh):
        for jj in range(ow):
            taps, cnt = [], 0
            for a in range(kh):
                for b in range(kw):
                    ih, iw = i * sh - pt + a * dh, jj * sw - pl + b * dw
                    if 0 <= ih < H and 0 <= iw < W:
                        taps.append(v[:, :, ih, iw])
                        cnt += 1
            if mode == POOL8_MAX:
                r = np.max(taps, axis=0) if taps else np.full((N, C), -(1 << 40), np.int64)
            else:
                S = np.sum(taps, axis=0) if taps else np.zeros((N, C), np.int64)
                d = kh * kw if count_include_pad else cnt
                r = pool8_div_hw(S, np.full((N, C), d), shift)
            out[:, :, i, jj] = r
    return vop8_store(out, y_off)

