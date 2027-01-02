# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""The BCU-1525's LINUX_PCIE target (doc/plans/BCU1525_PLAN.md §3.2,
doc/plans/BCU1525_SEQ_PLAN.md §5).

- runtime/inference_pcie.c and the command-sequencer backend runtime/inference_seq.c
  against a fake card (runtime/test/test_inference_seq.c: the XDMA device files as
  regular files, a thread playing the sequencer): every job the sequencer starts
  sees the registers the host wrote for it, errors, the card-memory allocator;
  the sequencer's ISA 2 — registers computed from its variable register (CALC) and
  a decode step's programs found in card memory at every position
  (doc/plans/CONV8_WIDE_PLAN.md §9);
- one recorder: the sequencer backend's enable / room / wait and its Start
  without computed registers (record_start) are the Cortex-R5 backend's
  (runtime/inference_rpu.c), word for word;
- the generated inference_buf.c (its PCIe section, the drivers' Initialize on
  the BAR0 slots) and CMakeLists.txt (the LINUX_PCIE target);
- a generated project built for LINUX_PCIE, warning-free, where the kernels'
  drivers are in the build tree (make driver_<k>_rtl).
"""
from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from helpers import _model, _models_exist
from src.codegen import CodeGenerator
from src.graph import OnnxGraph

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "runtime"
BUILD = ROOT.parent / "build" / "kernels"


def _cc() -> str:
    for cc in ("cc", "gcc", "clang"):
        p = shutil.which(cc)
        if p:
            return p
    return ""


def _shm_files(dev: str):
    """inference_pcie.c's shared files of a device path (shm_path())."""
    d = dev[5:] if dev.startswith("/dev/") else dev
    name = d.lstrip("/").replace("/", "_")
    return glob.glob(f"/dev/shm/cormorant-{name}-*")


@unittest.skipUnless(_cc(), "C compiler not available on host")
@unittest.skipUnless(sys.platform.startswith("linux"), "the PCIe runtime is Linux-only")
class TestFakeCard(unittest.TestCase):

    def test_fake_card(self):
        with tempfile.TemporaryDirectory(prefix="seq_runtime_test_") as td:
            exe = os.path.join(td, "test_inference_seq")
            dev_dir = os.path.join(td, "dev")
            os.makedirs(dev_dir)
            cmd = [_cc(), "-std=gnu99", "-O2", "-Wall", "-Wextra", "-Werror", "-pthread",
                   "-I", str(RUNTIME), "-I", str(RUNTIME / "rpu"),
                   str(RUNTIME / "inference_pcie.c"), str(RUNTIME / "inference_seq.c"),
                   str(RUNTIME / "test" / "test_inference_seq.c"), "-o", exe]
            r = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            try:
                r = subprocess.run([exe, dev_dir], capture_output=True, text=True, timeout=120)
            finally:
                for f in _shm_files(os.path.join(dev_dir, "xdma0")):
                    os.unlink(f)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("ALL PASSED", r.stdout)
            for what in ("design checks", "allocator", "sequencer jobs == host registers",
                         "error, then recovery", "timed wait: sequencer jobs == host registers",
                         "timed wait", "ISA 1, annotations ignored: sequencer jobs == host registers",
                         "ISA 2, computed registers: sequencer jobs == host registers",
                         "decode steps: sequencer jobs == host registers",
                         "decode steps: one program set at every position"):
                self.assertIn(f"PASS {what}", r.stdout)


def _function(text: str, signature: str) -> str:
    """The body of the C function `signature` (to its closing brace), whitespace
    normalised."""
    at = text.index(signature + "\n{")
    i, depth = text.index("{", at), 0
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return "\n".join(line.strip() for line in text[i:j + 1].splitlines())
    raise AssertionError(f"{signature}: no closing brace")


class TestOneRecorder(unittest.TestCase):
    """SEQ_PLAN §5: one recorder for the R5 and the sequencer — the R5 backend
    stays as it is (it runs in production on the KV260), so the sequencer
    backend carries its recording functions verbatim and this test keeps them so:
    its Start is the R5's where the call names no computed register
    (record_start; CONV8_WIDE_PLAN §9 adds calc_start beside it)."""

    def test_recorder_functions_identical(self):
        rpu = (RUNTIME / "inference_rpu.c").read_text()
        seq = (RUNTIME / "inference_seq.c").read_text()
        for sig in ("static void enable(int on)", "static void room(uint32_t words)",
                    "void inference_rpu_wait(unsigned k)"):
            self.assertEqual(_function(seq, sig), _function(rpu, sig), sig)
        self.assertEqual(_function(seq, "static void record_start(unsigned k)"),
                         _function(rpu, "void inference_rpu_start(unsigned k)"), "record_start")
        def line(text: str, decl: str) -> str:
            return next(x.split("/*")[0].strip() for x in text.splitlines() if x.startswith(decl))
        for decl in ("#define SHADOW_WORDS", "static uint32_t  s_shadow[", "static uint32_t  s_sent["):
            self.assertEqual(line(seq, decl), line(rpu, decl), decl)


@unittest.skipUnless(_models_exist(), "Run test/gen_all_models.py first")
class TestGenerated(unittest.TestCase):

    MODEL = "mixed_all_conv_matmul_relu.onnx"

    def _cg(self, name: str = MODEL) -> CodeGenerator:
        return CodeGenerator(OnnxGraph(_model(name)), model_path=_model(name))

    def test_buf_pcie_section(self):
        b = self._cg().generate_buf_impl()
        pcie, xrt = b.index("#if defined(__linux__) && defined(INFERENCE_PCIE)"), b.index("#elif defined(__linux__)")
        self.assertLess(pcie, xrt)
        self.assertLess(xrt, b.index("#else  /* bare-metal */"))
        sec = b[pcie:xrt]
        self.assertIn("inference_pcie_open(INFERENCE_PCIE_SET_INT16)", sec)
        for fn in ("inference_pcie_alloc(", "inference_pcie_write(", "inference_pcie_read(", "inference_pcie_free("):
            self.assertIn(fn, sec)
        self.assertNotIn("xcl", sec)

    def test_drivers_on_bar0_slots(self):
        """Each active kernel's Initialize takes BAR0 slot = its R5 lane + 1
        (hw/bcu1525/scripts/bd.tcl), and no other kernel's."""
        cg = self._cg()
        sec = cg.generate_buf_impl()
        active = {kd.c_type: kd.rpu_lane + 1 for kd in cg._active_kernels}
        self.assertTrue({"XConvkernel", "XMatmulkernel", "XVectoropkernel"} <= set(active))
        for t, slot in active.items():
            m = re.search(rf"int {t}_Initialize\({t} \*InstancePtr, const char \*InstanceName\)\n\{{\n"
                          rf"    void \*base = inference_pcie_kernel\((\d+)u\);", sec)
            self.assertIsNotNone(m, t)
            self.assertEqual(int(m.group(1)), slot, t)
            self.assertIn(f"int {t}_Release({t} *InstancePtr)", sec)
        self.assertEqual(len(re.findall(r"_Initialize\(", sec)), len(active))

    def test_kernel_set_follows_the_platform(self):
        with mock.patch.dict(os.environ, {"AXI_PLATFORM": "kv260_i8"}):
            cg = self._cg("single_add.onnx")
            self.assertEqual(cg._pcie_kernel_set(), "INFERENCE_PCIE_SET_I8")
            self.assertIn("int XVectoropkernel8_Initialize(XVectoropkernel8 *InstancePtr", cg._pcie_drivers())
        self.assertEqual(self._cg("single_add.onnx")._pcie_kernel_set(), "INFERENCE_PCIE_SET_INT16")

    def test_cmake_target(self):
        cm = self._cg().generate_cmake()
        self.assertIn("set_property(CACHE INFERENCE_TARGET PROPERTY STRINGS BARE_METAL LINUX LINUX_PCIE)", cm)
        branch = cm[cm.index('elseif(INFERENCE_TARGET STREQUAL "LINUX_PCIE")'):cm.index("else() # LINUX")]
        for f in ("src/inference_pcie.c", "src/inference_seq.c", "src/inference_irq.c", "INFERENCE_PCIE=1",
                  "-ffp-contract=off"):
            self.assertIn(f, branch)
        self.assertNotIn("inference_rpu.c", branch)
        self.assertNotIn("_linux.c", branch)
        linux = cm[cm.index("else() # LINUX"):cm.index("# Static library")]
        self.assertIn("src/inference_rpu.c", linux)
        self.assertNotIn("inference_seq.c", linux)


def _drivers_built() -> bool:
    return all(glob.glob(str(BUILD / f"{k}_rtl" / "driver" / "*_v1_0" / "src" / "*_linux.c"))
               for k in ("vectorop", "matmul", "conv"))


@unittest.skipUnless(_models_exist(), "Run test/gen_all_models.py first")
@unittest.skipUnless(_cc() and shutil.which("cmake"), "C compiler or cmake not available")
@unittest.skipUnless(_drivers_built(), "the kernels' drivers are not built (make driver_<k>_rtl)")
class TestBuild(unittest.TestCase):

    def test_project_builds_for_linux_pcie(self):
        with tempfile.TemporaryDirectory(prefix="pcie_project_") as td:
            out = os.path.join(td, "p")
            r = subprocess.run([sys.executable, str(ROOT / "inference_scheduler.py"),
                                _model(TestGenerated.MODEL), "--out-dir", out, "--no-report"],
                               capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            for k in ("vectorop", "matmul", "conv", "pool", "rowops"):
                for src in glob.glob(str(BUILD / f"{k}_rtl" / "driver" / "*_v1_0" / "src" / "*")):
                    shutil.copy(src, os.path.join(out, "driver"))
            b = os.path.join(out, "build-pcie")
            r = subprocess.run(["cmake", "-S", out, "-B", b, "-DINFERENCE_TARGET=LINUX_PCIE"],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
            r = subprocess.run(["cmake", "--build", b, "-j4"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-3000:])
            self.assertNotIn("warning:", r.stdout + r.stderr)
            self.assertTrue(os.path.isfile(os.path.join(b, "test_inference")))
            nm = subprocess.run(["nm", os.path.join(b, "libinference.a")], capture_output=True, text=True).stdout
            self.assertIn("T inference_pcie_open", nm)
            self.assertIn("T inference_rpu_flush", nm)          # the sequencer's (inference_seq.c)
            self.assertNotIn("xclAllocBO", nm)


if __name__ == "__main__":
    unittest.main()
