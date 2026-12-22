# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""The disk-backed weight store (src/weight_store.py): large constant arrays
live in its files as read-only views while a project is generated, the
frontends' initializers refer to the files, and the generated project is
byte-identical with or without it.  Also the blockwise weight conversions
(dtype.dat_bytes, the simulator's _weight_value) against the whole-tensor
arithmetic they replace."""

import contextlib
import gc
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import onnx

import gen_llama_models as G
import src.codegen._simulate as sim_mod
import src.dtype as dtype_mod
import src.int8_spec as s8
import src.matmul8 as m8
import src.matmul_conv8 as mc8
from src import weight_store as ws
from src.codegen.multi import MultiEntryGenerator
from src.dtype import AP_FIXED_16_8, FLOAT32
from src.llm_entries import EntryModels, entry_graphs
from src.llm_nodes import HostTable
from src.tensor import TensorInfo

_TMP = os.environ.get("TMPDIR") or None


@contextlib.contextmanager
def _store(enable: bool = True):
    """A store of the test's own (whatever store the caller has active),
    or none."""
    with ws.active(enable=False):
        if not enable:
            yield None
            return
        with ws.active(tempfile.mkdtemp(prefix="ws-test-", dir=_TMP)) as s:
            yield s


class TestStore(unittest.TestCase):
    def test_put_dedup_and_versions(self):
        a = np.arange(1 << 15, dtype=np.float32).reshape(128, 256)
        with _store() as s:
            v = s.put(a, ("w", "data"))
            self.assertTrue(s.owns(v))
            self.assertFalse(v.flags.writeable)
            np.testing.assert_array_equal(v, a)
            self.assertIs(s.put(a.copy(), ("w", "data")), v)          # same key, same contents
            self.assertEqual((s.files, s.reused), (1, 1))
            w = s.put(a + 1, ("w", "data"))                           # same key, new contents
            self.assertIsNot(w, v)
            self.assertIs(s.put(a + 1, ("w", "data")), w)
            self.assertIsNot(s.put(a), v)                             # no key: a file of its own
            self.assertIs(s.put(v, ("x", "data")), v)                 # already a view of the store
            self.assertEqual(s.files, 3)
            with self.assertRaises(ValueError):
                v[0, 0] = 1.0                                         # read-only

    def test_spill_threshold_and_types(self):
        small = np.zeros(16, np.float32)
        big = np.zeros(ws.MIN_BYTES // 4, np.float32)
        with _store(enable=False):
            self.assertIs(ws.spill(big), big)                         # no active store
        with _store():
            self.assertIs(ws.spill(small), small)
            lst = [1, 2]
            self.assertIs(ws.spill(lst), lst)
            self.assertEqual(ws.spill(3), 3)
            self.assertTrue(ws.is_backed(ws.spill(big)))
            obj = np.empty(ws.MIN_BYTES, object)
            self.assertIs(ws.spill(obj), obj)

    def test_lifetime(self):
        with _store() as s:
            root = s.root
            v = ws.spill(np.full(1 << 15, 7, np.int16))
            self.assertIs(ws.current(), s)
            with ws.active() as inner:                                # nested: the outer store
                self.assertIs(inner, s)
            self.assertTrue(os.path.isdir(root))
        self.assertIsNot(ws.current(), s)
        self.assertFalse(os.path.exists(root))
        self.assertEqual(int(v[-1]), 7)                               # views outlive the files

    def test_disabled(self):
        with mock.patch.dict(os.environ, {ws.ENV: "off"}):
            with ws.active() as s:
                self.assertIsNone(s)
        with ws.active(enable=False) as s:
            self.assertIsNone(s)

    def test_initializer_round_trip(self):
        a = np.random.default_rng(0).normal(size=(64, 300)).astype(np.float32)
        with _store():
            t = ws.initializer(ws.spill(a, ("w", "init")), "w")
            self.assertEqual(t.data_location, onnx.TensorProto.EXTERNAL)
            self.assertEqual(len(t.raw_data), 0)
            r = ws.to_array(t)
            self.assertTrue(ws.is_backed(r))
            np.testing.assert_array_equal(r, a)
            e = ws.initializer(a[:2], "small")                       # not a view of the store
            self.assertEqual(e.data_location, onnx.TensorProto.DEFAULT)
            np.testing.assert_array_equal(ws.to_array(e), a[:2])
        with self.assertRaises(ValueError):
            ws.to_array(t)                                            # its store is closed

    def test_saved_model_reloads_while_the_store_lives(self):
        a = np.arange(1 << 15, dtype=np.float32).reshape(128, 256)
        b = np.ones((4, 4), np.float32)
        with _store(), tempfile.TemporaryDirectory(dir=_TMP) as d:
            x = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 128])
            y = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 256])
            g = onnx.helper.make_graph([onnx.helper.make_node("MatMul", ["x", "w"], ["y"])], "g", [x], [y],
                                       [ws.initializer(ws.spill(a, ("w", "init")), "w"),
                                        onnx.numpy_helper.from_array(b, "small")])
            p = os.path.join(d, "m.onnx")
            onnx.save(onnx.helper.make_model(g), p)
            m = ws.load(p)
            w, sm = (ws.to_array(t) for t in m.graph.initializer)
            self.assertTrue(ws.is_backed(w))
            np.testing.assert_array_equal(w, a)
            np.testing.assert_array_equal(sm, b)


    def test_zero_pages_are_holes(self):
        a = np.zeros((300, 1024), np.float32)
        a[5, 3], a[250:] = 1.5, 2.0
        with _store() as s:
            v = s.put(a, ("w", "data"))
            st = os.stat(os.path.join(s.root, s.location(v)))
            np.testing.assert_array_equal(v, a)
            self.assertEqual(st.st_size, a.nbytes)
            self.assertLess(st.st_blocks * 512, a.nbytes // 2)       # the zero pages take no blocks
            z = s.put(np.zeros(100_001, np.float32))
            self.assertEqual(os.stat(os.path.join(s.root, s.location(z))).st_blocks, 0)
            self.assertEqual(float(np.abs(z).max()), 0.0)

    def test_compact_arrays_stay(self):
        e = np.broadcast_to(np.arange(64, dtype=np.int8)[None, :], (1 << 14, 64))
        with _store() as s:
            self.assertIs(ws.spill(e, ("w", "wexp")), e)              # a broadcast view: no file
            self.assertEqual(s.files, 0)

    def test_trim(self):
        a = np.arange(1 << 15, dtype=np.float32)
        with _store() as s:
            kept = ws.spill(a, ("kept", "data"))
            ref = ws.initializer(ws.spill(a + 1, ("raw", "init")), "raw")   # only a model refers to it
            fk = os.path.join(s.root, s.location(kept))
            fr = ws._store_ref(ref)
            gc.collect()
            self.assertTrue(os.path.exists(fr))                       # held until trim()
            self.assertEqual(ws.trim(), a.nbytes)
            self.assertFalse(os.path.exists(fr))
            self.assertTrue(os.path.exists(fk))
            with self.assertRaisesRegex(ValueError, "freed"):
                ws.to_array(ref)                                      # its file is gone
            again = ws.spill(a.copy(), ("kept", "data"))              # dedup with the live version
            self.assertTrue(np.shares_memory(again, kept))
            np.testing.assert_array_equal(kept, a)
            del kept, again
            gc.collect()
            self.assertFalse(os.path.exists(fk))                      # its last view went
            self.assertEqual(s.freed, 2 * a.nbytes)
        with ws.active(enable=False):
            self.assertEqual(ws.trim(), 0)                            # no store: nothing

    def test_trim_leaves_an_outer_store(self):
        a = np.arange(1 << 15, dtype=np.float32)
        with _store() as s:
            ref = ws.initializer(ws.spill(a, ("raw", "init")), "raw")
            with ws.active() as inner:                                # a generator inside a program
                self.assertIs(inner, s)
                self.assertEqual(ws.trim(), 0)                        # not its store to trim
            gc.collect()
            np.testing.assert_array_equal(ws.to_array(ref), a)        # the outer model still reads
            with ws.active(enable=False), _store() as own:            # a store of its own: trimmed
                ws.spill(a + 1, ("x", "init"))
                self.assertEqual(ws.trim(), a.nbytes)
                self.assertIsNot(own, s)
            self.assertEqual(ws.trim(), a.nbytes)                     # the opener trims


class TestSpillOnAssign(unittest.TestCase):
    def test_tensor_and_table(self):
        big = np.ones((256, 128), np.float32)
        with _store():
            t = TensorInfo("w", [256, 128], "float32", data=big)
            self.assertTrue(ws.is_backed(t.data))
            t.packed_data = big.reshape(-1) * 2
            t.wexp = np.zeros((512, 256), np.int8) + 3                # 128 KiB
            t.exp = np.zeros(256 * 128, np.int64)                     # not a spilled attribute
            self.assertTrue(ws.is_backed(t.packed_data) and ws.is_backed(t.wexp))
            self.assertFalse(ws.is_backed(t.exp))
            t.data = None
            self.assertIsNone(t.data)
            tb = HostTable("emb", "f32", np.zeros(1 << 16, np.float32))
            self.assertTrue(ws.is_backed(tb.data))


def _tiny_entries():
    fe = G.tiny(0)[3]
    em = EntryModels()
    em.add("decode", lambda: fe.entry("decode"))
    em.add("prefill_16", lambda: fe.entry("prefill", 16))
    em.add("head", lambda: fe.entry("head"))
    return entry_graphs(em, log=lambda *a: None)


def _tree(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                data = fh.read()
            if f.endswith((".c", ".h", ".md", ".txt", ".json", ".sh", ".cmake")):
                data = b"\n".join(x for x in data.split(b"\n") if b"Generated at" not in x)
            out[os.path.relpath(p, root)] = data
    return out


class TestSameProject(unittest.TestCase):
    """A multi-entry Llama project (the tiny random model) with every array of
    at least 256 bytes in the store equals the one generated in memory."""

    def _write(self, d, store: bool):
        with mock.patch.object(ws, "MIN_BYTES", 256), _store(enable=store) as s:
            entries = _tiny_entries()
            if store:
                self.assertGreater(s.files, 0)
                n = sum(ws.is_backed(t.data) for _, g in entries for t in g.weight_tensors)
                self.assertGreater(n, 0)
                self.assertGreater(ws.trim(), 0)          # as the generators: the raw initializers go
            MultiEntryGenerator(entries, "tiny").write_project(d)
        return _tree(d)

    def test_byte_identical(self):
        with tempfile.TemporaryDirectory(dir=_TMP) as a, tempfile.TemporaryDirectory(dir=_TMP) as b:
            mem, disk = self._write(a, False), self._write(b, True)
        self.assertEqual(sorted(mem), sorted(disk))
        self.assertTrue(any(k.startswith("weights") for k in mem))
        for k in mem:
            self.assertEqual(mem[k], disk[k], k)

    def test_weight_exponents_broadcast(self):
        """The MatMul weights' exponents f_out[j] + 8 - f_in[i] at a per-tensor input
        exponent are a broadcast view, not an array of K x M."""
        with _store(enable=False):
            entries = _tiny_entries()
        wexp = [t.wexp for _, g in entries for t in g.weight_tensors
                if t.wexp is not None and t.wexp.ndim == 2]
        self.assertTrue(wexp)
        self.assertTrue(all(0 in w.strides for w in wexp))

    def test_entry_model_holds_no_weights(self):
        with mock.patch.object(ws, "MIN_BYTES", 256), _store():
            m = G.tiny(0)[3].entry("decode")
            big = [i for i in m.graph.initializer if int(np.prod(i.dims)) * 4 >= 256]
            self.assertTrue(big)
            for i in big:
                self.assertEqual(i.data_location, onnx.TensorProto.EXTERNAL, i.name)
                self.assertEqual(len(i.raw_data), 0)


class TestLoadedModel(unittest.TestCase):
    """An ONNX file's large initializers go into the store as it is loaded
    (weight_store.load): the project is the same, embedded or external data."""

    MODELS = ("bert_tiny_h128_s64", "conv_fc_7x7_64to256", "mm_packed_fc_512x1000")

    def _project(self, path, out, store: bool):
        """The CLI's project (``inference_scheduler.main``, which uses the store it finds
        active, here the test's)."""
        import contextlib as cl
        import io

        import inference_scheduler
        with _store(enable=store) as s, cl.redirect_stderr(io.StringIO()), cl.redirect_stdout(io.StringIO()):
            self.assertEqual(inference_scheduler.main([path, "--out-dir", out, "--no-report"]), 0)
            if store:
                self.assertGreater(s.files, 0)
        return _tree(out)

    def test_same_project(self):
        from onnx import external_data_helper as xd
        for name in self.MODELS:
            src = os.path.join(os.path.dirname(__file__), "models", name + ".onnx")
            if not os.path.exists(src):
                self.skipTest(f"{name}.onnx: run test/gen_all_models.py")
            with self.subTest(model=name), tempfile.TemporaryDirectory(dir=_TMP) as d:
                m = onnx.load(src)
                os.makedirs(os.path.join(d, "ext"))
                ext = os.path.join(d, "ext", name + ".onnx")      # (the project names the model's file)
                xd.convert_model_to_external_data(m, all_tensors_to_one_file=True, location=name + ".bin",
                                                  size_threshold=1024)
                onnx.save(m, ext)
                ref = self._project(src, os.path.join(d, "a"), False)
                for p, sub in ((src, "b"), (ext, "c")):
                    got = self._project(p, os.path.join(d, sub), True)
                    self.assertEqual(sorted(got), sorted(ref))
                    for k in ref:
                        self.assertEqual(got[k], ref[k], (p, k))

    def test_refs_only_with_a_store(self):
        src = os.path.join(os.path.dirname(__file__), "models", "mm_packed_fc_512x1000.onnx")
        if not os.path.exists(src):
            self.skipTest("run test/gen_all_models.py")
        with _store(enable=False):
            self.assertFalse(any(ws.is_ref(t) for t in ws.load(src).graph.initializer))
        with _store():
            m = ws.load(src)
            refs = [t for t in m.graph.initializer if ws.is_ref(t)]
            self.assertTrue(refs)
            ref0 = onnx.load(src)
            byname = {t.name: t for t in ref0.graph.initializer}
            for t in refs:
                np.testing.assert_array_equal(ws.to_array(t), onnx.numpy_helper.to_array(byname[t.name]))


class TestFrontendEncoded(unittest.TestCase):
    """The frontends write their MatMul weights encoded (GraphBuilder._mm_init,
    axi.numeric "wenc"): the project equals the one made from the raw weights, which
    numeric.encode_matmul_weights encodes."""

    @staticmethod
    def _raw():
        from src.graph_builder import GraphBuilder
        return mock.patch.object(GraphBuilder, "_mm_init", lambda s, x, n, W, y: s._init(n, W))

    def _write(self, d, raw: bool, store: bool):
        with (self._raw() if raw else contextlib.nullcontext()), \
                mock.patch.object(ws, "MIN_BYTES", 256), _store(enable=store):
            entries = _tiny_entries()
            sat = {k: v for _, g in entries for k, v in g.weights_saturated.items()}
            enc = sum(t.wenc is not None for _, g in entries for t in g.weight_tensors)
            ws.trim()
            MultiEntryGenerator(entries, "tiny").write_project(d)
        return _tree(d), sat, enc

    def test_same_project(self):
        with tempfile.TemporaryDirectory(dir=_TMP) as a, tempfile.TemporaryDirectory(dir=_TMP) as b:
            (ref, sat0, n0), (got, sat1, n1) = self._write(a, True, False), self._write(b, False, True)
        self.assertEqual(n0, 0)
        self.assertGreater(n1, 0)
        self.assertEqual(sat0, sat1)
        self.assertEqual(sorted(got), sorted(ref))
        for k in ref:
            self.assertEqual(got[k], ref[k], k)

    def test_encoded_initializer(self):
        """The initializer holds raw / 2^8 (no raw float32 copy reaches the store)."""
        from src import numeric
        with _store(enable=False):
            m = G.tiny(0)[3].entry("decode")
        meta = numeric.parse(m)
        self.assertTrue(meta["wenc"])
        inits = {t.name: onnx.numpy_helper.to_array(t) for t in m.graph.initializer}
        for name, rec in meta["wenc"].items():
            raw = inits[name] * 256.0
            np.testing.assert_array_equal(raw, np.rint(raw))
            self.assertTrue((np.abs(raw) <= 32768).all())
            self.assertEqual(rec["F"], 8)

    def test_other_exponents_raise(self):
        """A weight read at exponents other than those it was written for is an error,
        not a silently mis-scaled weight."""
        from src import numeric
        from src.graph import OnnxGraph
        with _store(enable=False):
            m = G.tiny(0)[3].entry("decode")
            meta = numeric.parse(m)
            name, rec = next(iter(meta["wenc"].items()))
            rec["c"] = (np.asarray(rec["c"]) + 1).tolist()
            for p in m.metadata_props:
                if p.key == numeric.METADATA_KEY:
                    p.value = numeric.to_metadata(meta)
            with self.assertRaisesRegex(numeric.NumericError, name):
                OnnxGraph(m)


class TestImageWords(unittest.TestCase):
    """With a store a large kernel image (packed_data) is held as the type's storage
    words — the .dat file's bytes, written as a hard link to the store's file."""

    def test_storage_words(self):
        rng = np.random.default_rng(7)
        x = (rng.normal(size=(5, 9)) * 200).astype(np.float32)          # out of range too
        with mock.patch.object(dtype_mod, "DAT_BLOCK_ELEMS", 7):
            w = AP_FIXED_16_8.storage_words(x)
            self.assertEqual(w.dtype, AP_FIXED_16_8.np_storage)
            self.assertTrue(AP_FIXED_16_8.is_words(w) and not AP_FIXED_16_8.is_words(x))
            self.assertEqual(AP_FIXED_16_8.dat_bytes(w), AP_FIXED_16_8.dat_bytes(x))
            self.assertEqual(AP_FIXED_16_8.encode_weight(w), AP_FIXED_16_8.encode_weight(x))
        np.testing.assert_array_equal(AP_FIXED_16_8.image_values(w), AP_FIXED_16_8.quantize(x))
        np.testing.assert_array_equal(AP_FIXED_16_8.image_values(x), x.astype(np.float64))
        self.assertIs(FLOAT32.storage_words(x), x)
        self.assertFalse(FLOAT32.is_words(x))
        np.testing.assert_array_equal(FLOAT32.image_values(x), x.astype(np.float64))

    def test_words_and_link(self):
        from src.codegen import CodeGenerator
        from src.graph import OnnxGraph
        src = os.path.join(os.path.dirname(__file__), "models", "mm_packed_fc_512x1000.onnx")
        if not os.path.exists(src):
            self.skipTest("run test/gen_all_models.py")
        with _store(enable=False):
            ref = {t.onnx_name: CodeGenerator(g0, src).generate_weight_dat(t)
                   for g0 in [OnnxGraph(src)] for t in g0.weight_tensors if t.packed_data is not None}
        self.assertTrue(ref)
        with _store(), tempfile.TemporaryDirectory(dir=_TMP) as d:
            g = OnnxGraph(src)
            cg = CodeGenerator(g, src)
            for t in g.weight_tensors:
                if t.packed_data is None:
                    continue
                self.assertTrue(AP_FIXED_16_8.is_words(t.packed_data), t.onnx_name)
                self.assertTrue(ws.is_backed(t.packed_data))
                p = os.path.join(d, t.c_name + ".dat")
                self.assertEqual(cg.write_weight_dat(t, p), len(ref[t.onnx_name]))
                self.assertEqual(os.stat(p).st_nlink, 2)               # the store's file
                with open(p, "rb") as f:
                    self.assertEqual(f.read(), ref[t.onnx_name])


class TestBlockwise(unittest.TestCase):
    """The block loops change no value: the whole-tensor arithmetic they replace."""

    @staticmethod
    def _dat_old(dt, data):
        if dt is FLOAT32:
            return dt.float_to_storage(data.flatten().astype(np.float64)).astype("<f4").tobytes()
        s = dt.float_to_storage(data.flatten().astype(np.float64))
        return s.astype(s.dtype.newbyteorder("<")).tobytes()

    def test_dat_bytes(self):
        rng = np.random.default_rng(2)
        with mock.patch.object(dtype_mod, "DAT_BLOCK_ELEMS", 7):
            for dt in (AP_FIXED_16_8, FLOAT32):
                for shape in ((0,), (1,), (13,), (5, 9), (3, 4, 7)):
                    x = (rng.normal(size=shape) * 200).astype(np.float32)      # out of range too
                    self.assertEqual(dt.dat_bytes(x), self._dat_old(dt, x), (dt.name, shape))
                x = (rng.normal(size=(6, 10)) * 50).astype(np.float32)[:, ::2]   # not contiguous
                self.assertEqual(dt.dat_bytes(x), self._dat_old(dt, x))

    def test_weight_value(self):
        rng = np.random.default_rng(3)
        cg = mock.Mock()
        cg._dtype = AP_FIXED_16_8
        cases = [
            (rng.normal(size=(40, 24)), rng.integers(-3, 9, size=(40, 24))),          # MatMul [K][M]
            (rng.normal(size=(12, 5, 3, 3)), rng.integers(0, 9, size=(12, 5, 1, 1))),   # Conv, broadcast
            (rng.normal(size=(2, 40, 24)), rng.integers(0, 9, size=(40, 24))),          # batched B
            (rng.normal(size=(40, 24)), None),
        ]
        for w, e in cases:
            t = TensorInfo("w", list(w.shape), "float32", data=(w * 30).astype(np.float32))
            if e is not None:
                t.wexp = e.astype(np.int8)
            ref = AP_FIXED_16_8.quantize(t.data.reshape(t.shape).astype(np.float64))
            if e is not None:
                ref = ref * np.power(2.0, 8 - t.wexp.astype(np.float64))
            with mock.patch.object(sim_mod, "DAT_BLOCK_ELEMS", 50):
                got = sim_mod._SimulateMixin._weight_value(cg, t)
            self.assertEqual(got.shape, ref.shape)
            np.testing.assert_array_equal(got, ref)


class TestBlockwise8(unittest.TestCase):
    """The 8-bit platform's weight conversions in blocks (src/matmul8.py, matmul_conv8.simulate)
    against the whole-weight arithmetic they replace."""

    @staticmethod
    def _image_old(wq, packed, kw, mc=0):
        k, m = wq.shape
        size = k * (-(-m // m8.TILE) * m8.TILE) if (kw == 0 and packed) else k * m
        out = np.zeros(size, np.int8)
        kk, j = np.meshgrid(np.arange(k, dtype=np.int64), np.arange(m, dtype=np.int64), indexing="ij")
        out[m8.b_index(kk, j, k, m, packed, kw, mc)] = wq.astype(np.int8)
        return out.tobytes()

    def setUp(self):
        p = mock.patch.object(m8, "BLOCK_ELEMS", 50)
        p.start()
        self.addCleanup(p.stop)
        q = mock.patch.object(mc8, "BLOCK_ELEMS", 50)
        q.start()
        self.addCleanup(q.stop)

    def test_encode_and_image(self):
        rng = np.random.default_rng(4)
        k, m = 64, 40
        w = (rng.normal(size=(k, m)) * np.exp2(rng.integers(-6, 3, size=m))[None, :]).astype(np.float32)
        w[:, 5] = 0.0                                                   # an all-zero column
        for f_max in (None, 4, rng.integers(0, 8, size=m)):
            q, f = m8.encode_columns(w, k, m, f_max)
            q0, f0 = s8.encode_weights(w.astype(np.float64), axis=1, f_max=f_max)
            np.testing.assert_array_equal(f, f0)
            np.testing.assert_array_equal(q, q0)
            self.assertEqual(q.dtype, np.int8)
        np.testing.assert_array_equal(m8.column_nonzero(w, k, m), np.abs(w).max(axis=0) > 0)
        for layout in ((False, 1), (False, 2), (False, 4, 8), (True, 0), (False, 0)):
            self.assertEqual(m8.b_image(q, *layout), self._image_old(q, *layout), layout)
        img = m8.b_image(q, False, 2) + b"\x7f"                           # odd length
        old = (np.frombuffer(img + b"\0", "<i2").astype(np.float64) / 256.0).astype(np.float32)
        np.testing.assert_array_equal(m8.bytes_as_data(img), old)
        np.testing.assert_array_equal(m8.bytes_as_data(np.frombuffer(img[:-1], np.int8)), old[:-1])

    def test_encode_b(self):
        rng = np.random.default_rng(5)
        k, m = 64, 40
        w = rng.normal(size=(k, m)).astype(np.float32)
        b = TensorInfo("w", [k, m], "float32", data=w.copy())
        with _store(enable=False):                                    # (the exact values in data)
            wq, fw = m8.encode_b(b, k, m, (False, 2), "mm")
        q0, f0 = s8.encode_weights(w.astype(np.float64), axis=1)
        np.testing.assert_array_equal(wq, q0)
        np.testing.assert_array_equal(fw, f0)
        np.testing.assert_array_equal(b.data, (q0 * np.power(2.0, -f0)[None, :]).astype(np.float32))
        np.testing.assert_array_equal(b.packed_data, m8.bytes_as_data(self._image_old(q0, False, 2)))
        wq2, fw2 = m8.encode_b(b, k, m, (False, 2), "mm2")              # the second reader
        np.testing.assert_array_equal(wq2, q0)
        np.testing.assert_array_equal(fw2, f0)

    def test_encode_b_int8(self):
        """With a store the weight's data holds its int8 values (1 byte an element):
        values() == the exact float32 data of the store-less path, the second reader
        and column_nonzero the same."""
        rng = np.random.default_rng(5)
        k, m = 64, 40
        w = rng.normal(size=(k, m)).astype(np.float32)
        w[:, 7] = 0.0
        ref = TensorInfo("w", [k, m], "float32", data=w.copy())
        with _store(enable=False):
            m8.encode_b(ref, k, m, (False, 2), "mm")
        with _store():
            b = TensorInfo("w", [k, m], "float32", data=w.copy())
            wq, fw = m8.encode_b(b, k, m, (False, 2), "mm")
            self.assertEqual(b.data.dtype, np.int8)
            np.testing.assert_array_equal(b.data, wq)
            np.testing.assert_array_equal(b.values(), ref.data.astype(np.float64))
            np.testing.assert_array_equal(b.packed_data, ref.packed_data)   # (values outside OnnxGraph)
            wq2, fw2 = m8.encode_b(b, k, m, (False, 2), "mm2")
            np.testing.assert_array_equal(wq2, wq)
            np.testing.assert_array_equal(fw2, fw)
            np.testing.assert_array_equal(m8.column_nonzero(b.data, k, m), m8.column_nonzero(ref.data, k, m))
            np.testing.assert_array_equal(m8.weight_q(b, k, m, 3, 17), m8.weight_q(ref, k, m, 3, 17))
            cg = mock.Mock()
            cg._dtype = AP_FIXED_16_8
            np.testing.assert_array_equal(sim_mod._SimulateMixin._weight_value(cg, b),
                                          sim_mod._SimulateMixin._weight_value(cg, ref))

    def test_simulate(self):
        rng = np.random.default_rng(6)
        k, m, n, e = 64, 40, 3, 6
        q = rng.integers(-127, 128, size=(k, m))
        fw = rng.integers(4, 9, size=m)
        b = TensorInfo("w", [k, m], "float32", data=(q * np.power(2.0, -fw)[None, :]).astype(np.float32))
        b.wexp8 = fw
        b8 = TensorInfo("w", [k, m], "float32", data=q.astype(np.int8))       # (a store's form)
        b8.wexp8 = fw
        fo = rng.integers(3, 7, size=m)
        out = mock.Mock()
        out.exp_channels.return_value = fo
        a = rng.integers(-32768, 32768, size=(n, k)) / 2.0 ** e
        for blk in (False, True):
            sn = mock.Mock(inputs=[None, b], output=out, mm8_aexp=e, k=k, m=m, p4_blk=blk)
            x = (a * 2.0 ** e).astype(np.int64)
            if blk:
                acc, g = s8.matmul_w16blk(x, e, q, fw)
            else:
                acc, g = s8.matmul_w8a16(x, e, q, fw, clamp=True)
            ref = s8.requant(acc, g[None, :], fo[None, :], -32768, 32767) / np.power(2.0, fo)[None, :]
            np.testing.assert_array_equal(mc8.simulate(sn, a), ref)
            sn.inputs = [None, b8]
            np.testing.assert_array_equal(mc8.simulate(sn, a), ref)


if __name__ == "__main__":
    unittest.main()
