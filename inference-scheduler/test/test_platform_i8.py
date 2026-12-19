# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""The 8-bit platform (platforms/kv260_i8.json, doc/plans/INT8_PLAN.md §11):
its configuration, the kernel set it selects, the hardware resolvers on it and
the narrow int8 storage kind (dma "i8")."""

import os
import unittest
from unittest import mock

from src import _conv_hw_config, _matmul_hw_config, _pool_hw_config, platform_config
from src.kernels import KERNEL_REGISTRY, registry
from src.numeric import NumericError, apply, empty
from src.tensor import TensorInfo

I8_ENV = {"AXI_PLATFORM": "kv260_i8"}


class TestPlatformConfig(unittest.TestCase):
    def test_configs(self):
        self.assertEqual(platform_config.config("kv260"), "i16")
        self.assertEqual(platform_config.config("kv260_i8"), "i8")
        self.assertTrue(platform_config.is_i8("kv260_i8"))
        self.assertFalse(platform_config.is_i8("kv260"))

    def test_follows_axi_platform(self):
        with mock.patch.dict(os.environ, I8_ENV):
            self.assertEqual(platform_config.name(), "kv260_i8")
            self.assertTrue(platform_config.is_i8())

    def test_capability_flags(self):
        # the 8-bit kernels drop VectorOPKernel's DIV and PoolingKernel's Lp; the row-ops
        # unit has the int8 C kind
        self.assertFalse(platform_config.kernel_flag("vectorop", "div", True, "kv260_i8"))
        self.assertFalse(platform_config.kernel_flag("pool", "lp", True, "kv260_i8"))
        self.assertTrue(platform_config.kernel_flag("rowops", "i8", False, "kv260_i8"))
        self.assertTrue(platform_config.kernel_flag("vectorop", "div", True, "kv260"))   # absent: default

    def test_unknown_platform(self):
        with self.assertRaises(platform_config.PlatformConfigError):
            platform_config.config("no_such_platform")

    def test_kernel_clock(self):
        # the 8-bit bitstreams clock the kernels at 285.714 MHz (INT8_PLAN §11.12); the
        # int16 platform names none: cost_model.KERNEL_MHZ
        from src import cost_model
        self.assertEqual(platform_config.kernel_mhz("kv260_i8"), 285.714)
        self.assertIsNone(platform_config.kernel_mhz("kv260"))
        with mock.patch.dict(os.environ, {"AXI_PLATFORM": "kv260", "AXI_KERNEL_MHZ": ""}):
            self.assertEqual(cost_model.kernel_mhz(), cost_model.KERNEL_MHZ)
            self.assertEqual(cost_model.cycles_to_ms(250e3), 1.0)
        with mock.patch.dict(os.environ, {**I8_ENV, "AXI_KERNEL_MHZ": ""}):
            self.assertEqual(cost_model.kernel_mhz(), 285.714)
            self.assertAlmostEqual(cost_model.cycles_to_ms(285.714e3), 1.0)
        with mock.patch.dict(os.environ, {**I8_ENV, "AXI_KERNEL_MHZ": "200"}):
            self.assertEqual(cost_model.kernel_mhz(), 200.0)          # the override


class TestRegistry(unittest.TestCase):
    def test_same_names_lanes_bases(self):
        """The 8-bit set is the int16 one without MatmulKernel (INT8_PLAN §11.9: every MatMul
        on ConvKernel8), each kernel on the same lane, base and UIO name."""
        a, b = registry("i16"), registry("i8")
        self.assertEqual(list(b), [n for n in a if n != "MatmulKernel"])
        for name in b:
            self.assertEqual((a[name].rpu_lane, a[name].axi_base, a[name].uio_default, a[name].c_var),
                             (b[name].rpu_lane, b[name].axi_base, b[name].uio_default, b[name].c_var))

    def test_8bit_drivers(self):
        kd = registry("i8")["ConvKernel"]
        self.assertEqual((kd.driver_prefix, kd.c_type), ("xconvkernel8", "XConvkernel8"))
        self.assertIn("xconvkernel8_linux.c", kd.driver_files)
        self.assertIn("make driver_conv_i8_rtl", kd.driver_readme)
        self.assertNotIn("MatmulKernel", registry("i8"))
        self.assertEqual(registry("i8")["PoolKernel"].c_type, "XPoolingkernel8")

    def test_registry_follows_the_platform(self):
        self.assertEqual(KERNEL_REGISTRY["ConvKernel"].driver_prefix, "xconvkernel")
        with mock.patch.dict(os.environ, I8_ENV):
            self.assertEqual(KERNEL_REGISTRY["ConvKernel"].driver_prefix, "xconvkernel8")
            self.assertEqual(KERNEL_REGISTRY.get("RowOpsKernel").c_type, "XRowopskernel8")
            self.assertEqual(len(KERNEL_REGISTRY), 4)                        # no MatmulKernel8 (§11.9)


class TestResolvers(unittest.TestCase):
    def test_bounds(self):
        mm = _matmul_hw_config.resolve("kv260_i8")
        self.assertEqual((mm["MATMUL_TILE_M"], mm["MATMUL_MAX_K"]), (64, 4096))   # 64-column packed tiles
        cv = _conv_hw_config.resolve("kv260_i8")
        self.assertEqual((cv["CONV_TILE_M"], cv["CONV_TILE_IC"], cv["CONV_MAX_OUT_CH"]), (16, 16, 1280))
        self.assertEqual(_pool_hw_config.resolve("kv260_i8")["POOL_MAX_KH"], 7)


class TestI8Storage(unittest.TestCase):
    def test_sizes(self):
        t = TensorInfo("x", [3, 5], "float32", dma="i8")
        self.assertEqual(t.dma_elem_bytes, 1)
        self.assertEqual(t.alloc_numel, 8)             # 15 bytes in 16-bit Data_t elements
        t = TensorInfo("y", [4, 4], "float32", dma="i8")
        self.assertEqual(t.alloc_numel, 8)

    def _apply(self):
        from src.dtype import AP_FIXED_16_8
        tensors = {"x": TensorInfo("x", [2, 16], "float32")}
        meta = empty()
        meta["dma"] = {"x": "i8"}
        apply(tensors, meta, AP_FIXED_16_8)
        return tensors["x"]

    def test_only_on_the_8bit_platform(self):
        with mock.patch.dict(os.environ, {"AXI_PLATFORM": "kv260"}):
            with self.assertRaises(NumericError):
                self._apply()
        with mock.patch.dict(os.environ, I8_ENV):
            self.assertEqual(self._apply().dma, "i8")


if __name__ == "__main__":
    unittest.main()
