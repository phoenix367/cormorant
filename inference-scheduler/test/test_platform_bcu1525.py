# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""The BCU-1525 card's platforms (platforms/bcu1525.json and bcu1525_i8.json,
doc/plans/BCU1525_PLAN.md): the card carries the KV260's kernels, so the
scheduler must see the same configuration, bounds and capability flags on it as
on the KV260 platform each one mirrors, or the card's results would not be
bit-exact with the KV260's.  The part, the board and the clock differ, and
ConvKernel8's build configuration (``kernels.conv`` xb / npix / pbank / cbal,
doc/plans/CONV8_WIDE_PLAN.md §3): the card's wide kernel computes the same, so
only the scheduler's geometry rules and cost model follow it; and VectorOPKernel8's
narrow softmax (``kernels.vectorop.smx_narrow``, §9): one more mode of the same
integer softmax, which the 8-bit decode uses (the study's ...+dsmx)."""

import json
import os
import unittest
from unittest import mock

from src import (_conv_hw_config, _matmul_hw_config, _pool_hw_config, _rowops_hw_config,
                 _vectorop_hw_config, platform_config)
from src.kernels import registry

PLATFORMS = os.path.join(os.path.dirname(__file__), "..", "..", "platforms")
MIRRORS = {"bcu1525": "kv260", "bcu1525_i8": "kv260_i8"}
CONV8_BUILD = ("xb", "npix", "pbank", "cbal")
VOP8_BUILD = ("smx_narrow",)
RESOLVERS = (_conv_hw_config, _matmul_hw_config, _pool_hw_config, _rowops_hw_config,
             _vectorop_hw_config)


def _json(name):
    with open(os.path.join(PLATFORMS, name + ".json")) as f:
        return json.load(f)


class TestCardPlatforms(unittest.TestCase):
    def test_part(self):
        for card in MIRRORS:
            # the 0.72 V variant: the card runs VCCINT at 0.79 V (doc/plans/BCU1525_PLAN.md §1)
            self.assertEqual(_json(card)["part"], "xcvu9p-fsgd2104-2LV-e")

    def test_same_kernels_block(self):
        def strip(k):                      # without ConvKernel8's / VectorOPKernel8's build configuration
            return {**k, "conv": {f: v for f, v in k["conv"].items() if f not in CONV8_BUILD},
                    "vectorop": {f: v for f, v in k["vectorop"].items() if f not in VOP8_BUILD}}
        for card, kv in MIRRORS.items():
            with self.subTest(card=card):
                self.assertEqual(strip(_json(card)["kernels"]), strip(_json(kv)["kernels"]))

    def test_conv8_build(self):
        self.assertEqual(platform_config.conv8_build("bcu1525_i8"),
                         platform_config.Conv8Build(xb=64, npix=4, pbank=True, cbal=True))
        self.assertTrue(platform_config.conv8_build("bcu1525_i8").wide)
        for p in ("kv260", "kv260_i8", "bcu1525"):
            with self.subTest(platform=p):
                self.assertEqual(platform_config.conv8_build(p), platform_config.Conv8Build())
                self.assertFalse(platform_config.conv8_build(p).wide)

    def test_configuration_and_clock(self):
        for card, kv in MIRRORS.items():
            with self.subTest(card=card):
                self.assertEqual(platform_config.config(card), platform_config.config(kv))
                self.assertEqual(platform_config.is_i8(card), platform_config.is_i8(kv))
        # lower than the KV260's 250 / 285.714: the designs close timing at 0.72 V
        self.assertEqual(platform_config.kernel_mhz("bcu1525"), 200)
        self.assertEqual(platform_config.kernel_mhz("bcu1525_i8"), 214.286)

    def test_host(self):
        # the card's host drives the kernels over PCIe (its decode attention in the "grouped" order)
        for card, kv in MIRRORS.items():
            with self.subTest(card=card):
                self.assertEqual(platform_config.host(card), "pcie")
                self.assertEqual(platform_config.host(kv), "soc")

    def test_resolvers(self):
        for card, kv in MIRRORS.items():
            for r in RESOLVERS:
                with self.subTest(card=card, resolver=r.__name__):
                    a, b = r.resolve(card), r.resolve(kv)
                    if r is _vectorop_hw_config:           # the narrow softmax: the card's 8-bit build
                        self.assertEqual(a.pop("VECTOROP_SMX_NARROW"), card == "bcu1525_i8")
                        self.assertFalse(b.pop("VECTOROP_SMX_NARROW"))
                    self.assertEqual(a, b)

    def test_kernel_set(self):
        for card, kv in MIRRORS.items():
            with self.subTest(card=card):
                with mock.patch.dict(os.environ, {"AXI_PLATFORM": card}):
                    on_card = sorted(registry())
                with mock.patch.dict(os.environ, {"AXI_PLATFORM": kv}):
                    on_kv = sorted(registry())
                self.assertEqual(on_card, on_kv)


if __name__ == "__main__":
    unittest.main()
