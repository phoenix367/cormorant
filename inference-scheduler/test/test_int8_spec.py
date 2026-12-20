# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""src/int8_spec.py — the 8-bit configuration's integer specification
(doc/plans/INT8_PLAN.md §6) against exact arithmetic: the rounding helpers, the
weight encoding, the producers' block rule (maximal shift, single rounding),
the blocked MatMul equal to the exact dyadic product, the requantization, the
packed DSP pair over whole 16-term chains, the unsigned offset."""

import unittest
from fractions import Fraction

import numpy as np

from src import int8_spec as s8


class TestHelpers(unittest.TestCase):

    def test_rne_shr(self):
        v = np.array([5, 6, 7, -5, -6, -7, 4, -4, 12, 20], dtype=np.int64)
        self.assertEqual(list(s8.rne_shr(v, 2)), [1, 2, 2, -1, -2, -2, 1, -1, 3, 5])
        self.assertEqual(int(s8.rne_shr(np.int64(3), 0)), 3)
        self.assertEqual(int(s8.rne_shr(np.int64(3), -2)), 12)

    def test_rne_shr_per_element_shifts(self):
        rng = np.random.default_rng(1)
        v = rng.integers(-(2 ** 40), 2 ** 40, size=5000, dtype=np.int64)
        k = rng.integers(-3, 30, size=5000, dtype=np.int64)
        got = s8.rne_shr(v, k)
        ref = [round(Fraction(int(a), 2 ** int(b))) if b > 0 else int(a) << -int(b) for a, b in zip(v, k, strict=True)]
        np.testing.assert_array_equal(got, np.array(ref, dtype=np.int64))

    def test_wrap(self):
        self.assertEqual(int(s8.wrap(2 ** 39, 40)), -(2 ** 39))
        self.assertEqual(int(s8.wrap(2 ** 39 - 1, 40)), 2 ** 39 - 1)
        self.assertEqual(int(s8.wrap(-(2 ** 39) - 1, 40)), 2 ** 39 - 1)
        self.assertEqual(int(s8.wrap(-5, 40)), -5)
        big = np.array([2 ** 50, -(2 ** 50)], np.int64)
        np.testing.assert_array_equal(s8.wrap(big, 63), big)          # no wrap: the studies' peak recording
        np.testing.assert_array_equal(s8.wrap(big, 64), big)


class TestWeights(unittest.TestCase):

    def test_range_and_error(self):
        rng = np.random.default_rng(2)
        w = rng.standard_t(4, size=(64, 96)) * 0.05          # heavy tails, as trained weights
        w[7] = 0.0
        q, f = s8.encode_weights(w, axis=0)
        self.assertEqual(q.shape, w.shape)
        self.assertTrue(np.all((q >= -127) & (q <= 127)))
        self.assertEqual(int(f[7]), 0)
        self.assertTrue(np.all(q[7] == 0))
        for n in range(64):
            if n == 7:
                continue
            a = np.abs(w[n]).max()
            f0 = max(ff for ff in range(-10, 40) if round(a * 2.0 ** ff) <= 127)
            self.assertIn(int(f[n]), (f0, f0 + 1, f0 + 2))
            errs = {ff: np.sum((np.clip(np.round(w[n] * 2.0 ** ff), -127, 127) * 2.0 ** -ff - w[n]) ** 2)
                    for ff in (f0, f0 + 1, f0 + 2)}
            self.assertAlmostEqual(errs[int(f[n])], min(errs.values()), places=15)
            np.testing.assert_array_equal(q[n], np.clip(np.round(w[n] * 2.0 ** f[n]), -127, 127))

    def test_axis(self):
        rng = np.random.default_rng(3)
        w = rng.normal(size=(40, 24))
        q0, f0 = s8.encode_weights(w, axis=0)
        q1, f1 = s8.encode_weights(w.T, axis=1)
        np.testing.assert_array_equal(q0, q1.T)
        np.testing.assert_array_equal(f0, f1)
        wc = rng.normal(size=(8, 4, 3, 3))                    # a Conv weight [O, I, kh, kw]
        qc, fc = s8.encode_weights(wc, axis=0)
        self.assertEqual(qc.shape, wc.shape)
        self.assertEqual(fc.shape, (8,))


class TestBlockRule(unittest.TestCase):

    def _check(self, A, k, q, d, block, dmax):
        A = np.asarray(A, np.int64)
        kk = np.broadcast_to(np.asarray(k, np.int64), A.shape)
        nb = A.shape[-1] // block
        for idx in np.ndindex(A.shape[:-1] + (nb,)):
            *row, b = idx
            sl = tuple(row) + (slice(b * block, (b + 1) * block),)
            db = int(d[idx])
            self.assertTrue(0 <= db <= dmax)
            r = s8.rne_shr(A[sl], kk[sl] - db)
            np.testing.assert_array_equal(q[sl], np.clip(r, -128, 127))
            if db > 0:                                       # fits at d
                self.assertTrue(r.min() >= -128 and r.max() <= 127)
            if db < dmax:                                    # and not at d + 1
                r1 = s8.rne_shr(A[sl], kk[sl] - db - 1)
                self.assertFalse(r1.min() >= -128 and r1.max() <= 127)

    def test_maximal_shift(self):
        rng = np.random.default_rng(4)
        scale = np.exp2(rng.integers(0, 14, size=(6, 8, 1)))       # blocks of very different sizes
        A = (rng.normal(size=(6, 8, 32)) * scale).astype(np.int64).reshape(6, 256)
        A[0, :32] = 0                                                # an all-zero block
        A[1, 32:64] = 0
        A[1, 40] = 2 ** 20                                           # one outlier: saturates at d = 0
        q, d = s8.block_round(A, 8)
        self.assertEqual(d.shape, (6, 8))
        self._check(A, 8, q, d, 32, 7)
        self.assertEqual(int(d[0, 0]), 7)
        self.assertEqual(int(d[1, 1]), 0)
        self.assertEqual(int(q[1, 40]), 127)

    def test_rounding_edges(self):
        # rne(127.5) = 128 overflows, rne(-128.5) = -128 fits: the rule follows the rounded values
        A = np.zeros(32, np.int64)
        A[0] = 255                        # 127.5 at k = 1 rounds to 128: no shift fits, d = 0 saturates
        q, d = s8.block_round(A, 1, dmax=1)
        self.assertEqual(int(d[0]), 0)
        self.assertEqual(int(q[0]), 127)
        A[0] = -257                       # -128.5 -> -128 (even): fits at k = 1
        q, d = s8.block_round(A, 2, dmax=1)
        self.assertEqual(int(d[0]), 1)
        self.assertEqual(int(q[0]), -128)

    def test_per_channel_shifts(self):
        rng = np.random.default_rng(5)
        A = rng.integers(-(2 ** 22), 2 ** 22, size=(3, 64), dtype=np.int64)
        k = rng.integers(10, 18, size=64)
        q, d = s8.block_round(A, k)
        self._check(A, k, q, d, 32, 7)

    def test_static(self):
        rng = np.random.default_rng(6)
        A = rng.integers(-5000, 5000, size=(4, 64), dtype=np.int64)
        q, d = s8.block_round(A, 5, dmax=0)
        self.assertTrue(np.all(d == 0))
        np.testing.assert_array_equal(q, np.clip(s8.rne_shr(A, 5), -128, 127))

    def test_float_rule_matches_integer_rule(self):
        rng = np.random.default_rng(7)
        A = (rng.normal(size=(5, 96)) * np.exp2(rng.integers(4, 16, size=(5, 1)))).astype(np.int64)
        g, f = 20, 6
        qi, di = s8.block_round(A, g - f)
        qf, df = s8.block_round_float(A * 2.0 ** -g, f)
        np.testing.assert_array_equal(qi, qf)
        np.testing.assert_array_equal(di, df)

    @staticmethod
    def _loop_shifts(r_of_d, nb_shape, block, dmax, lo, hi):
        # the rule as defined: every shift in turn, the rounded block in [lo, hi]
        d_best = np.zeros(nb_shape, np.int64)
        for d in range(1, dmax + 1):
            r = s8._blocks(r_of_d(d), block)
            d_best = np.where((r.min(axis=-1) >= lo) & (r.max(axis=-1) <= hi), d, d_best)
        return d_best

    def test_one_pass_rule_equals_the_definition(self):
        # block_round / block_round_float decide d from each block's extremes in one pass: the
        # same d as rounding the block at every shift, at the rounding ties, with per-element
        # shifts (some left), odd and even bounds, and past float64's integers (the loop)
        rng = np.random.default_rng(17)
        for case in range(40):
            rows, nb = int(rng.integers(1, 5)), int(rng.integers(1, 6))
            k = rng.integers(-2, 12, size=(1, nb * 32)) if case % 2 else int(rng.integers(0, 12))
            kk = np.broadcast_to(np.asarray(k, np.int64), (rows, nb * 32))
            A = (rng.normal(size=(rows, nb * 32)) * np.exp2(rng.integers(0, 22, size=(rows, nb, 1)))
                 .repeat(32, 2).reshape(rows, nb * 32)).astype(np.int64)
            for _ in range(8):                                    # ties: (hi + 1/2) 2^(k-d), (lo - 1/2) 2^(k-d)
                i, j = int(rng.integers(rows)), int(rng.integers(nb * 32))
                s = int(kk[i, j]) - int(rng.integers(1, 8))
                if s >= 1:
                    A[i, j] = int(rng.choice([255, -257, 253, -255])) << (s - 1)
            lo, hi = [(-128, 127), (-127, 127), (-128, 126), (0, 255)][case % 4]
            if case == 39:
                A[0, 0] = 2 ** 60
            q, d = s8.block_round(A, k, lo=lo, hi=hi)
            ref = self._loop_shifts(lambda dd: s8.rne_shr(A, kk - dd), d.shape, 32, 7, lo, hi)  # noqa: B023
            np.testing.assert_array_equal(d, ref)
            np.testing.assert_array_equal(q, np.clip(s8.rne_shr(A, kk - np.repeat(ref, 32, -1)), lo, hi))
            f = int(rng.integers(-3, 10))
            x = A * 2.0 ** -(f + 12)
            qf, df = s8.block_round_float(x, f, lo=lo, hi=hi)
            reff = self._loop_shifts(lambda dd: s8.rne_float(x * 2.0 ** (f + dd)), df.shape, 32, 7, lo, hi)  # noqa: B023
            np.testing.assert_array_equal(df, reff)

    def test_rule_is_idempotent_on_values(self):
        # a blocked tensor's values, rounded again by the rule, are the same values (the shift may
        # differ only where -128 * 2^-(f+d+1) = -64 * 2^-(f+d)): a consumer may re-derive blocks
        rng = np.random.default_rng(13)
        A = (rng.normal(size=(40, 128)) * np.exp2(rng.integers(2, 18, size=(40, 4)).repeat(32, 1))).astype(np.int64)
        A[0, :32] = -257 * 2 ** 6                          # the -128.5 edge
        q, d = s8.block_round(A, 9)
        v = s8.block_value(q, 0, d)                      # A at 2^-9, base 0
        q2, d2 = s8.block_round_float(v, 0)
        np.testing.assert_array_equal(s8.block_value(q2, 0, d2), v)

    def test_base_exponent(self):
        for amax in (0.3, 1.0, 1.9921875, 127.0, 127.6, 1e-4):
            f = s8.base_exponent(amax)
            self.assertLessEqual(abs(round(amax * 2.0 ** f)), 127)
            self.assertGreater(abs(round(amax * 2.0 ** (f + 1))), 127)
        self.assertEqual(s8.base_exponent(1.0, margin=1), s8.base_exponent(1.0) - 1)


class TestMatmul(unittest.TestCase):

    def test_exact_dyadic_product(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(5, 128)) * np.exp2(rng.integers(-6, 3, size=(5, 128 // 32)).repeat(32, 1))
        w = rng.normal(size=(128, 24)) * 0.05
        f_x = s8.base_exponent(np.abs(x).max())
        xq, xd = s8.block_round_float(x, f_x)
        wq, f_w = s8.encode_weights(w, axis=1)
        bias = rng.normal(size=24)
        g = f_x + s8.DELTA_MAX + f_w
        acc, g2 = s8.matmul(xq, f_x, xd, wq, f_w, bias_acc=s8.bias_raw(bias, g))
        np.testing.assert_array_equal(g, g2)
        xv = s8.block_value(xq, f_x, xd)
        wv = wq * np.exp2(-f_w)
        ref = xv @ wv + s8.bias_raw(bias, g) * np.exp2(-g)          # exact in double (< 2^53)
        np.testing.assert_array_equal(acc * np.exp2(-g), ref)
        # the blocked product is close to float: dominated by the activations' rounding
        rel = np.abs(xv @ wv - x @ w).max() / np.abs(x @ w).max()
        self.assertLess(rel, 0.03)

    def test_static_input_any_k(self):
        rng = np.random.default_rng(12)
        xq = rng.integers(-128, 128, size=(3, 16))           # K = 16 < BLOCK: a head of 16
        wq = rng.integers(-127, 128, size=(16, 5))
        acc, g = s8.matmul(xq, 3, 0, wq, np.arange(5))
        np.testing.assert_array_equal(acc, (xq @ wq) << s8.DELTA_MAX)
        np.testing.assert_array_equal(g, 3 + s8.DELTA_MAX + np.arange(5))
        with self.assertRaises(ValueError):                  # blocked inputs need whole blocks
            s8.matmul(xq, 3, np.zeros((3, 1), np.int64), wq, np.arange(5))

    def test_static_input_and_wrap(self):
        xq = np.full((1, 64), -128, np.int64)
        wq = np.full((64, 2), -127, np.int64)
        acc, g = s8.matmul(xq, 0, 0, wq, [0, 1])
        self.assertEqual(int(acc[0, 0]), (64 * 128 * 127) << s8.DELTA_MAX)
        np.testing.assert_array_equal(g, [7, 8])
        acc, _ = s8.matmul(xq, 0, 0, wq, [0, 0], acc_bits=20)
        self.assertEqual(int(acc[0, 0]), int(s8.wrap((64 * 128 * 127) << 7, 20)))

    def test_requant(self):
        rng = np.random.default_rng(9)
        acc = rng.integers(-(2 ** 30), 2 ** 30, size=(4, 64), dtype=np.int64)
        g = rng.integers(18, 24, size=64)
        q = s8.requant(acc, g, 2)
        exact = np.array([[round(Fraction(int(a), 2 ** int(gg - 2))) for a, gg in zip(row, g, strict=True)] for row in acc])
        np.testing.assert_array_equal(q, np.clip(exact, -128, 127))
        q16 = s8.requant(acc, g, 8, lo=-32768, hi=32767)
        self.assertTrue(np.all(np.abs(q16) <= 32768))
        qb, d = s8.requant_blocked(acc, g, 2)
        qb2, d2 = s8.block_round(acc, g - 2)
        np.testing.assert_array_equal(qb, qb2)
        np.testing.assert_array_equal(d, d2)


class TestW8A16(unittest.TestCase):

    def test_exact(self):
        rng = np.random.default_rng(14)
        x = rng.integers(-32768, 32768, size=(3, 576))
        wq = rng.integers(-127, 128, size=(576, 40))
        f_w = rng.integers(4, 9, size=40)
        acc, g = s8.matmul_w8a16(x, 9, wq, f_w)
        ref = np.array([[sum(int(a) * int(b) for a, b in zip(row, col, strict=True)) for col in wq.T] for row in x])
        np.testing.assert_array_equal(acc, ref)
        np.testing.assert_array_equal(g, 9 + f_w)
        self.assertLess(np.abs(acc).max(), 2 ** (s8.ACC_BITS - 1))

    def test_operand(self):
        """The 8-bit kernels' W8A16 operand (MatmulKernel8's A, ConvKernel8's int16 conv
        weights, INT8_PLAN §11.5): saturated to +-W16_HI and a low byte 0x80 read one higher,
        so both planes x = hi 2^8 + lo lie in [-127, 127] — every int16 checked."""
        self.assertEqual(s8.W16_HI, 127 * 256 + 127)
        x = np.arange(-32768, 32768)
        op = s8.w16_operand(x)
        hi, lo = s8.w16_planes(x)
        np.testing.assert_array_equal(hi * 256 + lo, op)
        self.assertEqual((int(hi.min()), int(hi.max()), int(lo.min()), int(lo.max())), (-127, 127, -127, 127))
        moved = op != x
        self.assertTrue(((x[moved] > s8.W16_HI) | (x[moved] < -s8.W16_HI) | ((x[moved] & 0xFF) == 0x80)).all())
        self.assertLessEqual(int(np.abs(op[np.abs(x) <= s8.W16_HI] - x[np.abs(x) <= s8.W16_HI]).max()), 1)
        np.testing.assert_array_equal(s8.w16_operand([-32768, 128, -128, 32640, 32767]),
                                      [-32639, 129, -127, 32639, 32639])
        wq = np.ones((5, 1), np.int64)
        xs = np.array([[-32768, 128, -128, 32640, 32767]])
        acc, _ = s8.matmul_w8a16(xs, 0, wq, [0], clamp=True)
        self.assertEqual(int(acc[0, 0]), -32639 + 129 - 127 + 32639 + 32639)
        acc, _ = s8.matmul_w8a16(xs, 0, wq, [0])               # ConvKernel8's int16 x: the full range
        self.assertEqual(int(acc[0, 0]), int(xs.sum()))


class TestBlockedWeights(unittest.TestCase):
    """ConvKernel8's blocked int8 conv weights (fmt b6, INT8_PLAN §11.11): P4's int8 A blocked
    along K, the kernel's arithmetic and the linear's equal to the exact dyadic product."""

    def test_operand_and_layout(self):
        np.testing.assert_array_equal(s8.wblk_operand([-128, -127, 0, 127]), [-127, -127, 0, 127])
        # P4 (kh = 1, K = ic kw a multiple of 16 kw): weight (c, 0, t) is k = (c // 16) 16 kw +
        # 16 t + c % 16, and a row's blocks are 32 consecutive k
        for kw in (1, 2, 4):
            for n in (1, 2, 3, 5):
                K = 16 * kw * n
                ic = K // kw
                c = np.arange(ic)[:, None]
                t = np.arange(kw)[None, :]
                k = (c // 16) * 16 * kw + 16 * t + c % 16
                np.testing.assert_array_equal(s8.wblk_block_index(ic, 1, kw)[:, 0, :], k // 32)
                self.assertEqual(s8.wblk_blocks(ic, 1, kw), -(-K // 32))
        self.assertEqual(s8.wblk_blocks(40, 3, 3), (3 * 9 + 1) // 2)     # a conv: 27 words

    def test_kernel_arithmetic_exact(self):
        rng = np.random.default_rng(31)
        K, M, N = 96, 5, 7
        xq = rng.integers(-128, 128, size=(M, K))
        xd = rng.integers(0, 8, size=(M, K // 32))
        wq = rng.integers(-128, 128, size=(K, N))
        wd = np.repeat(rng.integers(0, 8, size=(K // 32, N)), 32, axis=0)
        f_w = rng.integers(2, 6, size=N)
        acc, g = s8.matmul_wblk(xq, 3, xd, wq, f_w, wd)
        np.testing.assert_array_equal(g, 3 + f_w + 2 * s8.DELTA_MAX)
        xv = xq * np.exp2(-(3 + np.repeat(xd, 32, axis=1)))
        wv = s8.wblk_operand(wq) * np.exp2(-(f_w[None, :] + wd))
        np.testing.assert_array_equal(acc * np.exp2(-g), xv @ wv)     # exact in double (< 2^53)
        acc0, _ = s8.matmul_wblk(xq, 3, 0, wq, f_w, 0)                 # static x, unshifted weights
        np.testing.assert_array_equal(acc0, (xq @ s8.wblk_operand(wq)) << (2 * s8.DELTA_MAX))
        with self.assertRaises(ValueError):
            s8.matmul_wblk(xq, 3, xd, wq, f_w, s8.DELTA_MAX + 1)

    def test_linear_exact(self):
        rng = np.random.default_rng(32)
        for K in (96, 80):                                   # 80: a short last block
            nb = -(-K // 32)
            af = rng.standard_normal((6, nb * 32)) * np.exp2(rng.integers(-5, 2, size=(6, nb)).repeat(32, 1))
            af[:, K:] = 0.0
            f_a = s8.base_exponent(float(np.abs(af).max()))
            aq, ad = s8.block_round_float(af, f_a)
            aq = aq[:, :K]
            aq[rng.random(aq.shape) < 0.05] = -128            # read as -127
            bq, f_w = s8.encode_weights(rng.standard_normal((K, 9)) * 0.05, axis=1)
            acc, g = s8.matmul_ablk(aq, f_a, ad, bq, f_w)
            np.testing.assert_array_equal(g, f_a + s8.DELTA_MAX + f_w)
            av = s8.wblk_operand(aq) * np.exp2(-(f_a + np.repeat(ad, 32, axis=1)[:, :K]))
            np.testing.assert_array_equal(acc * np.exp2(-g), av @ (bq * np.exp2(-f_w)))

    def test_acc_bound(self):
        """ablk_acc_bound bounds the kernel's accumulator in P4's swapped roles (A the conv
        weights, B's image x at δ_j a column) and the worst A reaches it: every element +-127
        with its weight's sign, d = 0."""
        rng = np.random.default_rng(33)
        K, M = 64, 6
        bq = rng.integers(-127, 128, size=(K, M))
        delta = rng.integers(0, 8, size=M)
        bound = s8.ablk_acc_bound(bq, delta)
        xd = np.repeat(delta[:, None], K // 32, axis=1)      # x's rows: B's columns, at δ_j
        worst = np.where(bq >= 0, 127, -127).T                # A's row j: the worst for column j
        acc, _ = s8.matmul_wblk(bq.T, 0, xd, worst.T, 0, 0)
        np.testing.assert_array_equal(np.diag(acc), bound)
        aq = rng.integers(-128, 128, size=(M, K))
        acc, _ = s8.matmul_wblk(bq.T, 0, xd, aq.T, 0, rng.integers(0, 8, size=(K, M)))
        self.assertTrue((np.abs(acc) <= bound[:, None]).all())
        self.assertLess(s8.WBLK_K_SAFE * 127 * 128 << (2 * s8.DELTA_MAX), 1 << (s8.ACC_BITS - 1))


class TestW16Blk(unittest.TestCase):
    """ConvKernel8's int16 conv weights rounded into int8 blocks on load (fmt b5 + b6, INT8_PLAN
    §11.11 step 3): the rule, its thresholds (the RTL's), and the linear as matmul_ablk of it."""

    def test_rule(self):
        rng = np.random.default_rng(41)
        x = rng.integers(-32768, 32768, size=(40, 96)) >> rng.integers(0, 16, size=(40, 1))
        x[0, :32] = -32768
        x[1, :32] = 0
        q, d = s8.w16blk_round(x)
        self.assertTrue((q >= -127).all() and (q <= 127).all())
        for r in range(x.shape[0]):
            for b in range(3):
                blk = x[r, 32 * b: 32 * b + 32]
                m = int(np.abs(blk).max())
                want = max([dd for dd in range(8) if m <= s8.W16BLK_THRESH[dd]], default=0)
                self.assertEqual(int(d[r, b]), want)           # the largest fitting shift (the RTL's rule)
                fits = [dd for dd in range(8)
                        if (np.abs(s8.rne_shr(blk, s8.W16BLK_SHIFT - dd)) <= 127).all()]
                self.assertEqual(want, max(fits, default=0))   # = block_round's definition
                np.testing.assert_array_equal(
                    q[r, 32 * b: 32 * b + 32], np.clip(s8.rne_shr(blk, s8.W16BLK_SHIFT - want), -127, 127))
        self.assertEqual(int(d[1, 0]), s8.DELTA_MAX)            # zeros: the finest grid
        self.assertEqual(int(d[0, 0]), 0)                       # -32768: saturated to -127
        self.assertEqual(int(q[0, 0]), -127)

    def test_thresholds(self):
        for dd, t in enumerate(s8.W16BLK_THRESH):
            k = s8.W16BLK_SHIFT - dd
            self.assertEqual(int(s8.rne_shr(np.int64(t), k)), 127)
            self.assertEqual(int(s8.rne_shr(np.int64(t + 1), k)), 128)
            self.assertEqual(int(s8.rne_shr(np.int64(-t), k)), -127)
            self.assertEqual(int(s8.rne_shr(np.int64(-t - 1), k)), -128)

    def test_short_last_block(self):
        rng = np.random.default_rng(42)
        x = rng.integers(-3000, 3000, size=(5, 80))
        q, d = s8.w16blk_round(x)
        self.assertEqual(d.shape, (5, 3))
        q2, d2 = s8.w16blk_round(np.pad(x, ((0, 0), (0, 16))))
        np.testing.assert_array_equal(q, q2[:, :80])
        np.testing.assert_array_equal(d, d2)

    def test_linear(self):
        rng = np.random.default_rng(43)
        K, N, M, e = 96, 6, 9, 11
        x = rng.integers(-32639, 32640, size=(N, K)) >> rng.integers(0, 12, size=(N, K // 32)).repeat(32, 1)
        bq, f_w = s8.encode_weights(rng.standard_normal((K, M)) * 0.05, axis=1)
        acc, g = s8.matmul_w16blk(x, e, bq, f_w)
        np.testing.assert_array_equal(g, e - s8.W16BLK_SHIFT + s8.DELTA_MAX + f_w)
        q, d = s8.w16blk_round(x)
        av = q * np.exp2(-(e - s8.W16BLK_SHIFT + np.repeat(d, 32, axis=1)))
        np.testing.assert_array_equal(acc * np.exp2(-g), av @ (bq * np.exp2(-f_w)))
        err = np.abs(av - x * np.exp2(-e))                     # unsaturated: half a step of its block's grid
        self.assertTrue((err <= np.exp2(-(e - s8.W16BLK_SHIFT + np.repeat(d, 32, axis=1)) - 1)).all())
        with self.assertRaises(ValueError):
            s8.w16blk_round([[40000]])


class TestPackedPair(unittest.TestCase):

    def test_chain_bound(self):
        self.assertEqual(s8.chain_bound(), 16 * 127 * 128)
        self.assertLess(s8.chain_bound(), 2 ** (s8.FIELD - 1))
        self.assertLess(abs(int(s8.pack_pair(-127, -127))), 2 ** 26)      # 27-bit signed word
        self.assertLess(int(s8.pack_pair(127, 127)), 2 ** 26)
        with self.assertRaises(ValueError):
            s8.pack_pair(-128, 0)

    def test_chains_exact(self):
        rng = np.random.default_rng(10)
        for trial in range(2000):
            if trial < 4:                                    # the extremes
                x = np.full(16, (-128, 127, -128, 127)[trial], np.int64)
                w0 = np.full(16, (127, -127, -127, 127)[trial], np.int64)
                w1 = np.full(16, (-127, 127, -127, 127)[trial], np.int64)
            else:
                x = rng.integers(-128, 128, 16)
                w0 = rng.integers(-127, 128, 16)
                w1 = rng.integers(-127, 128, 16)
            P = int(np.sum(s8.pack_pair(w0, w1) * x))
            self.assertLess(abs(P), 2 ** 47)                 # inside the 48-bit P register
            S0, S1 = s8.unpack(P)
            self.assertEqual(int(S0), int(np.dot(w0, x)))
            self.assertEqual(int(S1), int(np.dot(w1, x)))

    def test_minus_128_weights_break_the_chain(self):
        # why the weights are symmetric: with -128 the low field overflows within 16 terms
        x = np.full(16, -128, np.int64)
        w1 = np.full(16, -128, np.int64)
        S1 = int(np.dot(w1, x))
        self.assertGreaterEqual(S1, 2 ** (s8.FIELD - 1))


class TestUnsignedOffset(unittest.TestCase):

    def test_offset_identity(self):
        rng = np.random.default_rng(11)
        u = rng.integers(0, 256, size=(3, 64))
        wq = rng.integers(-127, 128, size=(64, 5))
        f_w = np.zeros(5, np.int64)
        acc_u = (u @ wq) << s8.DELTA_MAX
        acc_s, _ = s8.matmul(s8.to_offset(u), 0, 0, wq, f_w, bias_acc=s8.offset_bias(wq, axis=0))
        np.testing.assert_array_equal(acc_s, acc_u)
        self.assertTrue(np.all((s8.to_offset(u) >= -128) & (s8.to_offset(u) <= 127)))


class TestPool8(unittest.TestCase):

    def test_division_hw_equals_exact(self):
        # every window sum of up to 49 offset bytes (and of signed ones), every d, every shift
        S = np.arange(-49 * 128, 49 * 255 + 1, dtype=np.int64)
        for sh in range(-s8.POOL8_SH_MAX, s8.POOL8_SH_MAX + 1):
            for d in range(1, s8.POOL8_D_MAX + 1):
                np.testing.assert_array_equal(s8.pool8_div_hw(S, d, sh), s8.pool8_div(S, d, sh),
                                              err_msg=f"d {d} sh {sh}")

    def test_division_is_rne_of_the_exact_quotient(self):
        from fractions import Fraction
        rng = np.random.default_rng(3)
        for _ in range(3000):
            S, d, sh = int(rng.integers(-6272, 12496)), int(rng.integers(1, 50)), int(rng.integers(-8, 9))
            q = Fraction(S) * Fraction(2) ** sh / d
            fl = q.numerator // q.denominator
            rem = q - fl
            want = fl + (1 if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2) else 0)
            self.assertEqual(int(s8.pool8_div(S, d, sh)), want)

    def test_pool_against_float(self):
        # the CNN study's semantics: max over the in-bounds taps, the exact mean rne
        rng = np.random.default_rng(5)
        for _ in range(60):
            kh, kw = int(rng.integers(1, 8)), int(rng.integers(1, 8))
            sh_, sw = int(rng.integers(1, 3)), int(rng.integers(1, 3))
            pt, pl = int(rng.integers(0, kh)), int(rng.integers(0, kw))
            H, W = int(rng.integers(kh, 12)), int(rng.integers(kw, 12))
            x_off, y_off = bool(rng.integers(0, 2)), bool(rng.integers(0, 2))
            mode = int(rng.integers(0, 2))
            shift = int(rng.integers(-3, 4)) if mode == s8.POOL8_AVG else 0
            cip = bool(rng.integers(0, 2))
            x = rng.integers(-128, 128, size=(1, 3, H, W))
            y = s8.pool8(x, kh, kw, sh_, sw, pt, pl, mode=mode, x_off=x_off, y_off=y_off,
                         shift=shift, count_include_pad=cip)
            v = x + (128 if x_off else 0)
            oh, ow = y.shape[2:]
            for i in range(oh):
                for j in range(ow):
                    vals, cnt = [], 0
                    for a in range(kh):
                        for b in range(kw):
                            ih, iw = i * sh_ - pt + a, j * sw - pl + b
                            if 0 <= ih < H and 0 <= iw < W:
                                vals.append(v[0, :, ih, iw].astype(np.float64))
                                cnt += 1
                    if mode == s8.POOL8_MAX:
                        f = np.max(vals, axis=0)
                    else:
                        f = np.sum(vals, axis=0) / (kh * kw if cip else cnt) * 2.0 ** shift
                    lo, hi = (0, 255) if y_off else (-128, 127)
                    want = np.clip(s8.rne_float(f), lo, hi) - (128 if y_off else 0)
                    np.testing.assert_array_equal(y[0, :, i, j], want)



class TestAct8(unittest.TestCase):
    """The int16 -> int8 activation by threshold tables (VectorOPKernel8, INT8_PLAN §11.8):
    the tables reproduce the study's rounded function on every int16 input, the kernel's
    binary search equals the count, the image is the kernel's 2 KiB."""

    X = np.arange(-32768, 32768, dtype=np.int64)

    def test_tables_reproduce_the_study(self):
        for name in (s8.ACT8_SILU, s8.ACT8_GELU, s8.ACT8_SIGMOID):
            for fi, fo, u in ((8, 4, False), (11, 4, False), (12, 5, False), (14, 7, False),
                              (10, 3, True), (6, 0, False), (15, 2, False)):
                if name == s8.ACT8_SILU and u:
                    continue
                with self.subTest(name=name, fi=fi, fo=fo, unsigned=u):
                    sp, T = s8.act8_table(name, fi, fo, u)
                    want = s8.act8_reference(name, fi, fo, u) - 128
                    np.testing.assert_array_equal(s8.act8(self.X, sp, T), want)
                    np.testing.assert_array_equal(s8.act8_search(self.X, sp, T), want)
                    self.assertTrue((np.diff(T[0]) >= 0).all() and (np.diff(T[1]) >= 0).all())
                    self.assertEqual(T[0, 255], s8.ACT8_INF)
                    self.assertTrue((np.abs(T[T < s8.ACT8_INF]) <= 32768).all())

    def test_the_study_function(self):
        """SiLU is the CNN study's x / (1 + exp(-x)) rounded once into the int8 format."""
        sp, T = s8.act8_table(s8.ACT8_SILU, 11, 4)
        x = np.array([-32768, -4521, -4520, -1, 0, 1, 2047, 2048, 32767])
        v = x / 2.0 ** 11
        want = np.clip(s8.rne_float(v / (1.0 + np.exp(-v)) * 16), -128, 127)
        np.testing.assert_array_equal(s8.act8(x, sp, T), want)

    def test_refused_and_image(self):
        with self.assertRaises(ValueError):
            s8.act8_table(lambda v: np.sin(v), 12, 6)                 # many extrema
        sp, T = s8.act8_table(s8.ACT8_SILU, 12, 5)
        img = s8.act8_image(sp, T)
        self.assertEqual(len(img), 2048)
        np.testing.assert_array_equal(np.frombuffer(img, "<i4").reshape(2, 256), T)


if __name__ == "__main__":
    unittest.main()
