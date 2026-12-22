# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""A disk-backed store for the generator's large constant arrays.

Generating a project used to hold every weight of a model in host RAM
several times over: the frontend's float32 initializers, the entry's
ModelProto, the encoded values (``TensorInfo.data``), the kernel image
(``packed_data``), the weight exponents (``wexp``) and, while an entry was
built, a second copy of all of them until it was shared with the other
entries — about 25 bytes per parameter at the peak (SmolLM2-135M: 3.1 GiB).

While a store is active (``active()``), every such array of at least
``MIN_BYTES`` is written to a file in the store's directory as soon as it
is made, and the code keeps a read-only memory-mapped view of the file
instead: ``spill(arr)`` is called when a ``TensorInfo`` / ``HostTable``
array attribute is assigned and when a frontend adds an initializer, so a
weight exists in RAM only while it is being computed.  The views are
ordinary read-only ``numpy.ndarray`` objects, so the code that reads them is
unchanged; their pages are the kernel's page cache, which it drops under
memory pressure instead of failing an allocation.  The frontends' ONNX
initializers refer to the files (``external_data``) instead of carrying the
values, so an entry's ModelProto holds no weights either.

An array spilled under the same key (a tensor name and attribute) with the
same contents as an earlier one reuses its file, so the entries of one model
share one copy on disk, as they share one in memory without a store
(``graph.share_constant_arrays``).  Pages of zeros are holes in their file
(no disk blocks), and an array that is already compact — a broadcast view
with a zero stride — stays as it is.  The store holds every file until
``trim()``: from then on a file is deleted as soon as no view of it is left
(the frontends' raw initializers once their entries' graphs are built, the
arrays a later stage replaced).  The generated project is byte-identical
with or without a store.

``AXI_WEIGHT_STORE`` names the directory the store is made in (``off``
disables it); the generators put it beside their output directory.
"""

from __future__ import annotations

import contextlib
import gc
import mmap
import os
import shutil
import sys
import tempfile
import weakref
from typing import Dict, Hashable, Iterator, List, Optional, Tuple

import numpy as np
import onnx
import onnx.numpy_helper as nph

__all__ = ("WeightStore", "active", "current", "spill", "trim", "is_backed", "is_ref", "load",
           "to_array", "initializer", "MIN_BYTES", "ENV")

ENV = "AXI_WEIGHT_STORE"

# Arrays below this size stay in memory: the many small ones (biases,
# exponents of narrow layers, tables) are not worth a file and a mapping each.
MIN_BYTES = int(os.environ.get("AXI_WEIGHT_STORE_MIN_BYTES", 64 << 10))

# the external-data location prefix of a store-backed initializer
_LOCATION_PREFIX = "axi-weight-store:"

# zero pages become holes in a store file (the file system's block size or a multiple)
_PAGE = 4096
_WRITE_CHUNK = 16 << 20                  # bytes scanned for zero pages at a time


class WeightStore:
    """Files in ``root``, one per array, each memory-mapped read-only."""

    def __init__(self, root: str, own: bool = False):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._own = own
        # key -> its versions: (file name, dtype, shape, the view put returned)
        self._by_key: Dict[Hashable, List[Tuple[str, np.dtype, tuple, weakref.ref]]] = {}
        self._maps: Dict[int, mmap.mmap] = {}            # id(mmap) -> mmap: what is ours
        self._views = weakref.WeakValueDictionary()       # file name -> its flat view
        self._held: Dict[str, np.ndarray] = {}            # the store's own references, until trim()
        self._names: Dict[Tuple[int, int], str] = {}      # (address, bytes) -> file name
        self._trimmed = False
        self._n = 0
        self.files = 0
        self.bytes = 0
        self.reused = 0
        self.freed = 0                                    # bytes of files deleted since trim()

    # ------------------------------------------------------------------ #
    def put(self, arr: np.ndarray, key: Optional[Hashable] = None) -> np.ndarray:
        """A read-only view of ``arr``'s contents in a file of the store (the
        same view as an earlier ``put`` of the same ``key`` and contents)."""
        if self.owns(arr):
            return arr
        versions = self._by_key.setdefault(key, []) if key is not None else []
        versions[:] = [ver for ver in versions if ver[0] in self._views]   # (freed since trim())
        for name, dtype, shape, ref in versions:
            flat = self._views.get(name)
            if flat is None or dtype != arr.dtype or shape != arr.shape:
                continue
            v = ref()                       # the same view object while it lives
            if v is None:
                v = flat.view(dtype).reshape(shape)
            if np.array_equal(v, arr):
                self.reused += 1
                return v
        a = np.ascontiguousarray(arr)
        name = f"a{self._n:06d}.bin"
        self._n += 1
        path = os.path.join(self.root, name)
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            _write_sparse(f, np.frombuffer(memoryview(a).cast("B"), np.uint8))
        os.replace(tmp, path)
        view = self._map(name, a.dtype).reshape(a.shape)
        del a
        self.files += 1
        self.bytes += view.nbytes
        if key is not None:
            versions.append((name, view.dtype, view.shape, weakref.ref(view)))
        return view

    def _map(self, name: str, dtype) -> np.ndarray:
        flat = self._views.get(name)
        if flat is None:
            path = os.path.join(self.root, name)
            try:
                f = open(path, "rb")
            except FileNotFoundError:
                raise ValueError(f"weight store file {name} was freed (trim(): nothing "
                                 f"referred to it any more)") from None
            with f:
                m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._maps[id(m)] = m
            flat = self._views[name] = np.frombuffer(m, dtype=np.uint8)
            addr = (flat.ctypes.data, flat.nbytes)
            self._names[addr] = name
            if not self._trimmed:
                self._held[name] = flat
            # the last view of the mapping gone (after trim()): the file goes
            weakref.finalize(flat.base, self._free, name, id(m), addr)
        return flat.view(dtype)

    def _free(self, name: str, mid: int, addr: Tuple[int, int]) -> None:
        m = self._maps.pop(mid, None)
        if self._names.get(addr) == name:
            del self._names[addr]
        if m is None:                       # close() came first
            return
        try:
            m.close()
        except (BufferError, ValueError):
            pass
        if any(n == name for n in self._names.values()):
            return                          # another mapping of the file is alive
        try:
            st = os.stat(os.path.join(self.root, name))
            if st.st_nlink == 1:            # (else an output file shares it: link())
                self.freed += st.st_size
            os.unlink(os.path.join(self.root, name))
        except OSError:
            pass

    def trim(self) -> int:
        """Drop the store's own references: from now on a file is deleted
        when the last view of it goes.  The files no view refers to any more
        go at once; returns their bytes.  A model whose initializers refer to
        a deleted file can no longer be read (``to_array`` raises)."""
        before = self.freed
        self._trimmed = True
        self._held.clear()
        gc.collect()
        return self.freed - before

    def owns(self, arr) -> bool:
        """``arr`` is a view of one of this store's files."""
        b = arr
        while isinstance(b, np.ndarray):
            b = b.base
        if isinstance(b, memoryview):           # np.frombuffer's base: a view of the mmap
            b = b.obj
        return isinstance(b, mmap.mmap) and self._maps.get(id(b)) is b

    def location(self, arr: np.ndarray) -> Optional[str]:
        """The file name of a whole-file view ``put`` returned, else None."""
        if not self.owns(arr) or not arr.flags.c_contiguous:
            return None
        return self._names.get((arr.ctypes.data, arr.nbytes))

    def view(self, name: str, dtype, shape) -> np.ndarray:
        return self._map(name, dtype).reshape(shape)

    def release(self) -> None:
        """Drop the mapped pages from this process's resident set (they stay
        in the page cache); the views stay valid and read them back."""
        for m in self._maps.values():
            try:
                m.madvise(mmap.MADV_DONTNEED)
            except (AttributeError, OSError, ValueError):
                pass

    def close(self) -> None:
        """Forget the files (the views stay valid while they are referenced)
        and delete the directory if the store made it."""
        self._by_key.clear()
        self._views.clear()
        self._held.clear()
        self._names.clear()
        self._maps.clear()
        if self._own:
            shutil.rmtree(self.root, ignore_errors=True)


_ACTIVE: Optional[WeightStore] = None
_SHARED = 0             # active() blocks inside the one that opened _ACTIVE


def current() -> Optional[WeightStore]:
    return _ACTIVE


@contextlib.contextmanager
def active(root: Optional[str] = None, enable: bool = True) -> Iterator[Optional[WeightStore]]:
    """Spill large arrays into a store while the block runs.  The store is a
    new directory inside ``$AXI_WEIGHT_STORE`` when that is set, else inside
    ``root`` (default: the system's temporary directory), deleted when the
    block ends.  ``AXI_WEIGHT_STORE=off`` or ``enable=False`` runs the block
    without a store; a block inside another one uses the outer store (and
    ``trim`` leaves it to the block that opened it)."""
    global _ACTIVE, _SHARED
    env = os.environ.get(ENV, "")
    if not enable or env.lower() in ("off", "0", "no", "false"):
        outer, shared, _ACTIVE, _SHARED = _ACTIVE, _SHARED, None, 0
        try:
            yield None
        finally:
            _ACTIVE, _SHARED = outer, shared
        return
    if _ACTIVE is not None:
        _SHARED += 1
        try:
            yield _ACTIVE
        finally:
            _SHARED -= 1
        return
    parent = env or root
    if parent:
        os.makedirs(parent, exist_ok=True)
    store = WeightStore(tempfile.mkdtemp(prefix="axi-weights-", dir=parent or None), own=True)
    _ACTIVE = store
    try:
        yield store
    finally:
        _ACTIVE = None
        store.close()


def spill(arr, key: Optional[Hashable] = None):
    """``arr`` as a view of a file of the active store when it is a large
    ndarray; anything else unchanged."""
    s = _ACTIVE
    if (s is None or not isinstance(arr, np.ndarray) or arr.nbytes < MIN_BYTES
            or arr.dtype.hasobject or (arr.size > 1 and 0 in arr.strides)):
        return arr                          # (a zero stride: a broadcast view, compact already)
    return s.put(arr, key)


def link(arr, path: str) -> bool:
    """Make ``path`` a hard link to the store's file of ``arr`` when ``arr`` is the
    whole file (a view ``put`` returned) and its bytes are what ``path`` is to hold —
    an integer array of the store, on a little-endian host: a kernel image held as
    storage words is its .dat file's content already, so the project's file costs no
    disk.  False (nothing done) otherwise, or when the link fails (another file
    system: ``AXI_WEIGHT_STORE``); ``path`` is then the caller's to write."""
    s = _ACTIVE
    if (s is None or sys.byteorder != "little" or not isinstance(arr, np.ndarray)
            or arr.dtype.kind not in "ui" or not arr.flags.c_contiguous):
        return False
    name = s.location(arr)
    if name is None:
        return False
    tmp = f"{path}.{os.getpid()}.lnk"
    try:
        os.link(os.path.join(s.root, name), tmp)
        os.replace(tmp, path)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        return False
    return True


def trim() -> int:
    """``WeightStore.trim`` of the active store (0 without one): call it when
    the models whose initializers refer to the store are no longer read —
    the entries' graphs are built.  Only in the ``active()`` block that opened
    the store: inside an outer one's (a generator called by a program with a
    store of its own) it does nothing — the outer program may still read
    models that refer to the store's files."""
    if _ACTIVE is None or _SHARED:
        return 0
    return _ACTIVE.trim()


def _write_sparse(f, b: np.ndarray) -> None:
    """Write the bytes ``b`` to the new file ``f``, its whole zero pages as
    holes (seek over them; the size set at the end)."""
    n = b.size
    for c0 in range(0, n, _WRITE_CHUNK):
        c = b[c0:c0 + _WRITE_CHUNK]
        full = c.size // _PAGE
        if full:
            nz = c[:full * _PAGE].reshape(full, _PAGE).any(axis=1)
            edges = np.flatnonzero(np.diff(nz.astype(np.int8))) + 1
            starts = np.concatenate(([0], edges))
            ends = np.concatenate((edges, [full]))
            for p0, p1 in zip(starts.tolist(), ends.tolist(), strict=True):
                if nz[p0]:
                    f.seek(c0 + p0 * _PAGE)
                    f.write(c[p0 * _PAGE:p1 * _PAGE])
        if c.size > full * _PAGE and c[full * _PAGE:].any():
            f.seek(c0 + full * _PAGE)
            f.write(c[full * _PAGE:])
    f.truncate(n)


def is_backed(arr) -> bool:
    s = _ACTIVE
    return s is not None and isinstance(arr, np.ndarray) and s.owns(arr)


# ---------------------------------------------------------------------- #
# ONNX initializers that refer to the store                               #
# ---------------------------------------------------------------------- #

def initializer(arr: np.ndarray, name: str) -> onnx.TensorProto:
    """A float32 TensorProto of ``arr``: without its values, referring to the
    store's file, when ``arr`` is a whole-file view of the active store."""
    s = _ACTIVE
    loc = s.location(arr) if (s is not None and arr.dtype == np.float32) else None
    if loc is None:
        return nph.from_array(np.ascontiguousarray(arr, np.float32), name)
    t = onnx.TensorProto()
    t.name = name
    t.data_type = onnx.TensorProto.FLOAT
    t.dims.extend(int(d) for d in arr.shape)
    t.data_location = onnx.TensorProto.EXTERNAL
    for k, v in (("location", _LOCATION_PREFIX + os.path.join(s.root, loc)),
                 ("offset", "0"), ("length", str(arr.nbytes))):
        e = t.external_data.add()
        e.key, e.value = k, v
    return t


def _store_ref(t: onnx.TensorProto) -> Optional[str]:
    if t.data_location != onnx.TensorProto.EXTERNAL:
        return None
    for e in t.external_data:
        if e.key == "location" and e.value.startswith(_LOCATION_PREFIX):
            return e.value[len(_LOCATION_PREFIX):]
    return None


def is_ref(t: onnx.TensorProto) -> bool:
    """``t`` refers to a weight store's file (``initializer``) instead of holding values."""
    return _store_ref(t) is not None


def load(path: str) -> onnx.ModelProto:
    """``onnx.load(path)``, parsed from the mapped file (no copy of its bytes).  With a store
    active, every float32 initializer of at least MIN_BYTES — in the file or in an external
    data file — moves into the store as it is read and the model keeps a reference to it
    (``initializer``), so the model holds no weights.  A reference to a live store (a
    frontend's model saved while its store was active) is kept as is; any other external
    data is read as onnx reads it."""
    from onnx import external_data_helper as xd
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) if size else None
    model = onnx.ModelProto()
    if mm is not None:
        try:
            model.ParseFromString(memoryview(mm))
        finally:
            mm.close()
    base = os.path.dirname(os.path.abspath(path))
    store = _ACTIVE
    if store is not None:
        g = model.graph
        inits = []
        for t in g.initializer:
            ref = None
            if (t.data_type == onnx.TensorProto.FLOAT and not is_ref(t)
                    and int(np.prod(t.dims, dtype=np.int64)) * 4 >= MIN_BYTES):
                ref = initializer(spill(_float32_values(t, base), (t.name, "init")), t.name)
            if ref is None:
                ref = onnx.TensorProto()
                ref.CopyFrom(t)
            inits.append(ref)
        g.ClearField("initializer")
        light = onnx.ModelProto()
        light.CopyFrom(model)                   # the structure alone: the weights' arena is freed
        del model, g
        light.graph.initializer.extend(inits)
        model = light
    for t in xd._get_all_tensors(model):
        if xd.uses_external_data(t) and not is_ref(t):
            xd.load_external_data_for_tensor(t, base)
            t.data_location = onnx.TensorProto.DEFAULT
            del t.external_data[:]
    return model


def _float32_values(t: onnx.TensorProto, base: str) -> np.ndarray:
    """A float32 initializer's values; external data mapped from its file (no copy)."""
    from onnx import external_data_helper as xd
    shape = tuple(int(d) for d in t.dims)
    if not xd.uses_external_data(t):
        return nph.to_array(t)
    info = xd.ExternalDataInfo(t)
    fp = os.path.join(base, info.location)
    off = int(info.offset or 0)
    n = int(np.prod(shape, dtype=np.int64))
    return np.memmap(fp, dtype="<f4", mode="r", offset=off, shape=(n,)).reshape(shape)


def to_array(t: onnx.TensorProto) -> np.ndarray:
    """``onnx.numpy_helper.to_array`` that also reads a store-backed
    initializer (as a read-only view of its file, no copy)."""
    path = _store_ref(t)
    if path is None:
        return nph.to_array(t)
    s = _ACTIVE
    root, name = os.path.split(path)
    if s is None or os.path.abspath(root) != s.root:
        raise ValueError(f"initializer '{t.name}' refers to a closed weight store ({path})")
    return s.view(name, np.float32, tuple(int(d) for d in t.dims))
