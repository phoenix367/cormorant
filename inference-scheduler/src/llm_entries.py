# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
The graphs of a Llama multi-entry project (src/llama.py entries: decode,
prefill_<T>, head) scheduled so that the project keeps ONE copy of every
weight (doc/plans/CHAT_PLAN.md §13.1, MATMUL_OPTIMISATION.md §8b).

The prefill linears run on ConvKernel, which reads a weight in its x image
of some kernel width kw (``nodes.conv_lowered_b_image``); the decode and head
linears (one row) run on MatmulKernel.  With the kernel's GEMV streaming
path (``kernels.matmul.gemv_max_m > 0``) MatmulKernel reads that very image:

  1. the largest prefill bucket plans the kernel widths, limited to the
     widths the GEMV path reads (1 / 2 / 4 / 8); the smaller buckets reuse
     them (``matmul_conv_kw``) so all buckets share one image;
  2. decode and head read every weight in that image (``matmul_gemv_kw``).

multi.py then deduplicates each weight by name and image.  Without the GEMV
path (or where a decode MatMul cannot use it) decode keeps MatmulKernel's
packed tile-major copy and multi.py renames the prefill copy ``<name>@1``.

On the 8-bit platform (doc/plans/INT8_PLAN.md §11.4, §11.5) every weight is read in
one ConvKernel image of kernel width ``matmul_conv8.kw_for(K)``: by the decode GEMVs,
by the prefill linears on ConvKernel8 (P4, src/matmul_conv8.py; its x is that image),
and by those left on MatmulKernel8 (it streams B once per 4-row panel whatever the
layout).

With planning (``plan``, doc/plans/TACTICS_PLAN.md §4.1) step 1 becomes a
joint choice: each shared weight takes the kernel width whose predicted
time, summed over the prefill buckets and decode / head weighted by
``planning.entry_weight``, is least (:func:`plan_shared_kw`); every bucket
then plans its own geometry at that width.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import gc
import time
from collections.abc import MutableMapping
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import onnx

from ._matmul_hw_config import MATMUL_GEMV_MAX_M
from .graph import OnnxGraph
from .matmul_gemv import GEMV_KWS
from .matmul_lowering import shared_weight_layouts


class EntryModels(MutableMapping):
    """``{entry name: onnx.ModelProto}`` whose models are built when first
    read: ``entry_graphs`` pops them one at a time, so only one entry's
    model — a float32 copy of every weight — exists at once.  ``add(name,
    build)`` registers a builder; assigning a ModelProto stores it as is."""

    def __init__(self):
        self._items: Dict[str, object] = {}

    def add(self, name: str, build: Callable[[], onnx.ModelProto]) -> None:
        self._items[name] = build

    def __getitem__(self, name: str) -> onnx.ModelProto:
        v = self._items[name]
        if not isinstance(v, onnx.ModelProto):
            v = self._items[name] = v()
        return v

    def __setitem__(self, name: str, model: onnx.ModelProto) -> None:
        self._items[name] = model

    def __delitem__(self, name: str) -> None:
        del self._items[name]

    def __iter__(self):
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)


def _release_memory() -> None:
    """Collect garbage and hand freed heap back to the OS (glibc)."""
    gc.collect()
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        libc.malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _matmul_weights(model: onnx.ModelProto) -> Dict[str, Tuple[int, int]]:
    """{constant B name: (k, m)} of the model's 2-D-weight MatMuls."""
    inits = {t.name: tuple(t.dims) for t in model.graph.initializer}
    out = {}
    for node in model.graph.node:
        if node.op_type == "MatMul" and len(node.input) > 1 and node.input[1] in inits:
            dims = inits[node.input[1]]
            if len(dims) == 2:
                out[node.input[1]] = (int(dims[0]), int(dims[1]))
    return out


def plan_shared_kw(models: Dict[str, onnx.ModelProto], prefills: List[str], kws, perf_model,
                   weight: Callable[[str], float],
                   log: Optional[Callable[[str], None]] = None) -> Dict[str, int]:
    """{weight name: kernel width} for the constant MatMul weights of the
    prefill entries.  Per width: the best priced prefill tactic of every
    bucket (a ConvKernel geometry reading that image, at kw 1 also
    MatmulKernel's tiled path on row-major B, and on the RTL kernel
    MatmulKernel's image path at that width for any bucket) and GEMV in
    decode / head at that width, each times its entry weight.  On the RTL
    kernel width 0 — the tiled path's packed layout, read by MatmulKernel
    in every entry — is a candidate too.  The least total replaces the
    unplanned width (the unplanned choice for the largest bucket: its
    ConvKernel width, or on the RTL kernel the MatmulKernel layout it keeps)
    only when it is faster beyond the model's error band
    (perf_model.clearly_faster); a weight whose unplanned width cannot be
    priced is left out (the unplanned rule then decides it)."""
    from . import cost_model
    from .cost_model import CALL_OVERHEAD, gemv_cycles, matmul_cycles
    from .matmul_gemv import gemv_shape_reason
    from .matmul_lowering import (LOWER_MARGIN, PLAN_MIN_GAIN, conv_plans, plan_conv_calls,
                                  plan_mm_calls, plan_tiled_calls)
    from .perf_model import clearly_faster
    from .tactics import _MM

    class _T:
        is_int, data, onnx_name = False, None, ""

    one_row = [n for n in ("decode", "head") if n in models]
    one_row_w = {n: _matmul_weights(models[n]) for n in one_row}
    shapes: Dict[str, Tuple[int, int]] = {}
    for name in prefills:
        shapes.update(_matmul_weights(models[name]))
    largest = max(int(n.split("_")[1]) for n in prefills)

    rtl = cost_model.MATMUL_IMPL == "rtl"

    def cost(b, k, m, kw):
        tot = err = 0.0
        for name in prefills:
            mm = _MM(int(name.split("_")[1]), k, m, 1, 0, 0, 0, [_T(), _T()])
            if kw == 0:                          # the tiled path's packed layout
                bands = [perf_model.calls_band(plan_tiled_calls(mm, True))]
            else:
                bands = [perf_model.calls_band(plan_conv_calls(mm, p))
                         for p in conv_plans(mm, [kw], splits="all")]
                if kw == 1:
                    bands.append(perf_model.calls_band(plan_tiled_calls(mm, False)))
                if rtl and gemv_shape_reason(mm, kw) is None:
                    bands.append(perf_model.calls_band(plan_mm_calls(mm, kw, True)))
            bands = [x for x in bands if x is not None]
            if not bands:
                return None
            t, e = min(bands)
            tot += weight(name) * t
            err += weight(name) * t * e
        for name in one_row:
            if b not in one_row_w[name]:
                continue
            mm = _MM(1, k, m, 1, 0, 0, 0, [])
            if kw and gemv_shape_reason(mm, kw) is not None:
                return None
            x = perf_model.calls_band(plan_mm_calls(mm, kw, True))
            if x is None:
                return None
            tot += weight(name) * x[0]
            err += weight(name) * x[0] * x[1]
        return tot, (err / tot if tot > 0 else 0.0)

    def unplanned(n, k, m, plans):
        """The largest bucket's unplanned layout (lower_matmuls, then the
        GEMV pass's rule for a MatMul kept on MatmulKernel)."""
        if not rtl or plans[0].board_cycles < LOWER_MARGIN * (matmul_cycles(n, k, m, 1, b_packed=False)
                                                       + CALL_OVERHEAD):
            return plans[0].kw
        mm = _MM(n, k, m, 1, 0, 0, 0, [])
        return 1 if (gemv_shape_reason(mm, 1) is None
                     and gemv_cycles(n, k, m, 1, 1) < matmul_cycles(n, k, m, 1, b_packed=False)) else 0

    out: Dict[str, int] = {}
    changed = 0
    widths = list(kws) + ([0] if rtl else [])
    for b, (k, m) in sorted(shapes.items()):
        plans = conv_plans(_MM(largest, k, m, 1, 0, 0, 0, [_T(), _T()]), list(kws))
        if not plans:
            continue
        base_kw = unplanned(largest, k, m, plans)
        base = cost(b, k, m, base_kw)
        if base is None:
            continue
        best_kw, best = base_kw, base
        for kw in widths:
            c = cost(b, k, m, kw) if kw != base_kw else None
            if c is not None and c[0] < best[0]:
                best_kw, best = kw, c
        if best_kw != base_kw and clearly_faster(best, base, PLAN_MIN_GAIN):
            out[b] = best_kw
            changed += 1
        else:
            out[b] = base_kw
    if log:
        from collections import Counter
        log(f"  planned kernel widths of {len(out)} / {len(shapes)} shared weights "
            f"({changed} changed): "
            + ", ".join(f"kw {k}: {n}" for k, n in sorted(Counter(out.values()).items())))
    return out


def entry_graphs(models: Dict[str, onnx.ModelProto], *, prefill_engine: str = "conv",
                 matmul_on_conv: Optional[str] = None,
                 log: Optional[Callable[[str], None]] = None,
                 plan=None) -> List[Tuple[str, OnnxGraph]]:
    """``[(name, OnnxGraph)]`` in the order decode, prefill buckets
    (ascending), head, then any other entry (a VLM's ``vision``, src/vit.py:
    its own weights, the default lowering), for ``models`` = {entry name:
    ModelProto} with names ``decode``, ``prefill_<T>``, ``head``, ....  ``prefill_engine`` is "conv"
    (MatMul-on-ConvKernel where the cost model prefers it) or "matmul";
    ``matmul_on_conv`` overrides the prefill lowering mode (tests).  ``plan``
    (src/planning.py) goes to every entry's graph.

    ``models`` is consumed: each entry's ModelProto is removed from it (an
    ``EntryModels`` builds it only then) and its graph shares the constant
    arrays of the graphs before it (``OnnxGraph(array_pool=...)``), so a
    Llama project holds one copy of each array plus one entry's model at a
    time (SmolLM2-360M: 7.7 GiB peak for the whole generation)."""
    log = log or (lambda _msg: None)
    pool: Dict[Tuple[str, str], np.ndarray] = {}
    mode = matmul_on_conv or ("auto" if prefill_engine == "conv" else "off")
    kws = GEMV_KWS if MATMUL_GEMV_MAX_M > 0 else None
    graphs: Dict[str, OnnxGraph] = {}
    prefills = sorted((n for n in models if n.startswith("prefill_")),
                      key=lambda n: -int(n.split("_")[1]))
    kw = None
    if plan is not None and plan.enabled and prefills and mode != "off":
        from .planning import PlanError, entry_weight, resolve_perf_model
        from .nodes import SchedulerError
        try:
            pm = resolve_perf_model(plan)
        except PlanError as e:
            raise SchedulerError(str(e)) from None
        kw = plan_shared_kw(models, prefills, kws or GEMV_KWS, pm,
                            lambda n: entry_weight(plan, n), log) or None
    from . import platform_config
    i8 = platform_config.is_i8()
    for name in prefills:
        t0 = time.time()
        mp = models.pop(name)
        # the 8-bit platform: every MatMul weight in one image (kw_for(K): P4's x, the GEMV's B)
        gkw = None
        if i8:
            from .matmul_conv8 import kw_for
            dims = {t.name: list(t.dims) for t in mp.graph.initializer}
            gkw = {nd.input[1]: (kw_for(dims[nd.input[1]][0]) or 1) for nd in mp.graph.node
                   if nd.op_type == "MatMul" and nd.input[1] in dims}
        g = OnnxGraph(mp, fuse_act=True, s2d_stem=True,
                      matmul_on_conv=mode, matmul_conv_kw=kw, matmul_conv_kws=kws, plan=plan,
                      array_pool=pool, matmul_gemv_kw=gkw)
        del mp
        _release_memory()
        if kw is None or name == prefills[0]:
            # the first bucket's layouts pin the others (on the RTL kernel the
            # MatmulKernel ones too); a planned width wins
            first = shared_weight_layouts(g.nodes)
            kw = first if kw is None else {**first, **kw}
        graphs[name] = g
        st = g.matmul_conv_stats
        est = (f", est. {st['conv_cycles'] / 1e6:.1f} M cycles vs {st['matmul_cycles'] / 1e6:.1f} M "
               f"on MatmulKernel" if st["lowered"] else "")
        log(f"  {name}: {len(g.nodes)} nodes, MatMul on ConvKernel "
            f"{st['lowered']} / kept {st['kept']}{est} ({time.time() - t0:.0f} s)")
    for name in ("decode", "head"):
        if name not in models:
            continue
        t0 = time.time()
        g = OnnxGraph(models.pop(name), fuse_act=True, s2d_stem=True, matmul_gemv_kw=kw,
                      plan=plan, array_pool=pool)
        _release_memory()
        graphs[name] = g
        st = g.matmul_gemv_stats
        log(f"  {name}: {len(g.nodes)} nodes, MatMul GEMV {st['gemv']} "
            f"(conv image {st['kw>1']}) ({time.time() - t0:.0f} s)")
    others = sorted(models)
    for name in others:
        t0 = time.time()
        g = OnnxGraph(models.pop(name), fuse_act=True, s2d_stem=True, matmul_on_conv=mode,
                      plan=plan, array_pool=pool)
        _release_memory()
        graphs[name] = g
        st = g.matmul_conv_stats
        log(f"  {name}: {len(g.nodes)} nodes, MatMul on ConvKernel {st['lowered']} / kept "
            f"{st['kept']} ({time.time() - t0:.0f} s)")
    order = (["decode"] + sorted(prefills, key=lambda n: int(n.split("_")[1])) + ["head"]
             + others)
    return [(n, graphs[n]) for n in order if n in graphs]


__all__ = ("EntryModels", "entry_graphs", "plan_shared_kw")
