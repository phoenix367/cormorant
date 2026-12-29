# Copyright 2025 GradeBuilder SL
# Modifications copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""
ONNX model loading and graph resolution.

OnnxGraph
---------
  1. Loads the model and runs shape inference so every intermediate tensor
     has a known shape.
  2. Builds a flat dict of TensorInfo objects covering:
       - constant weights  (model.graph.initializer)
       - graph inputs      (model.graph.input)
       - graph outputs     (model.graph.output)
       - intermediate      (model.graph.value_info, produced by shape inference)
  3. Wraps each NodeProto in a ScheduledNode (validates op support and shapes).
  4. Exposes the ordered node list ready for code generation.
"""

from __future__ import annotations
import functools
import os
import weakref
from typing import Dict, List, Sequence, Tuple

import numpy as np
import onnx
import onnx.helper as onnx_helper
import onnx.numpy_helper as nph
from onnx import shape_inference, TensorProto

from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    from .planning import PlanOptions
from .tensor import TensorInfo, image_words
from .nodes  import (
    ACT_NONE, ACTIVATION_OPS, _pack_matmul_b, _s2d_stem_geometry, _s2d_stem_weight,
    ScheduledNode, MatmulNode, MatmulConvNode, ConvNode, PoolNode, ReshapeNode,
    SpaceToDepthNode,
    POOL_OP_TYPES, VECTOROP_OP_TYPES, RESHAPE_OP_TYPES, SPACE_TO_DEPTH_OP_TYPES,
    SchedulerError)
from .dtype  import DataType, AP_FIXED_16_8
from ._conv_hw_config import CONV_TILE_IC
from .host_nodes import HOST_OP_FACTORIES, HOST_OP_TYPES, HostContext, SliceNode
from .llm_nodes import LLM_DOMAIN, LLM_OP_FACTORIES, HostTable
from .vit_nodes import VIT_OP_FACTORIES
from .tts_nodes import TTS_OP_FACTORIES
from .stereo_nodes import STEREO_OP_FACTORIES
from .asr_nodes import ASR_OP_FACTORIES
from .vla_nodes import VLA_OP_FACTORIES
from .vjepa2_nodes import VJ_OP_FACTORIES
from .bert8 import BERT8_OP_FACTORIES
from . import cost_model
from . import fusion
from . import matmul_lowering
from . import numeric
from . import vectorop_act
from . import rowops_nodes
from . import smx_nodes
from .matmul_gemv import choose_gemv
from . import matmul8
from . import matmul_conv8
from . import conv8
from . import vectorop8
from . import pool8
from . import fuse8
from . import platform_config
from . import fc_conv as fc_conv_mod
from . import weight_store

_ALL_SUPPORTED_OP_TYPES: frozenset = (
    {"MatMul", "Conv", "Gemm", "Split", "Constant", "LeakyRelu"} | POOL_OP_TYPES
    | VECTOROP_OP_TYPES | RESHAPE_OP_TYPES | SPACE_TO_DEPTH_OP_TYPES | HOST_OP_TYPES
)

# Raw (original-dtype) copies are kept for initializers up to this size so
# host-op factories can read integer constants (Slice starts / ends, OneHot
# depth, ...) exactly; TensorInfo.data is always float32.
_RAW_CONST_MAX = 1 << 16


# ------------------------------------------------------------------ #
# ONNX dtype → numpy dtype string                                     #
# ------------------------------------------------------------------ #

_ONNX_DTYPE_MAP = {
    TensorProto.FLOAT:   "float32",
    TensorProto.DOUBLE:  "float64",
    TensorProto.INT8:    "int8",
    TensorProto.INT16:   "int16",
    TensorProto.INT32:   "int32",
    TensorProto.INT64:   "int64",
    TensorProto.UINT8:   "uint8",
    TensorProto.UINT16:  "uint16",
    TensorProto.UINT32:  "uint32",
    TensorProto.UINT64:  "uint64",
    TensorProto.FLOAT16: "float16",
    TensorProto.BOOL:    "bool",
}


def _onnx_dtype_name(onnx_dtype: int) -> str:
    return _ONNX_DTYPE_MAP.get(onnx_dtype, f"onnx_dtype_{onnx_dtype}")


def _shape_from_type_proto(tp: onnx.TypeProto) -> List[int]:
    """Extract a concrete integer shape list from a TypeProto."""
    if not tp.HasField("tensor_type"):
        return []
    shape = tp.tensor_type.shape
    if shape is None:
        return []
    dims = []
    for d in shape.dim:
        if d.HasField("dim_value"):
            dims.append(d.dim_value)
        else:
            # Symbolic / dynamic dimension — use 0 as placeholder
            dims.append(0)
    return dims


def _detached_node(node: onnx.NodeProto) -> onnx.NodeProto:
    """A standalone copy of ``node``: it keeps no reference to its model."""
    out = onnx.NodeProto()
    out.CopyFrom(node)
    return out


# Initializers above this many elements are weights, never the constant
# inputs shape inference reads (Reshape shapes, Slice starts, ...).
_LIGHT_INIT_ELEMS = 1 << 12


def _copy_fields(dst, src, skip: str) -> None:
    """Copy every set field of message ``src`` except ``skip`` into ``dst``."""
    for fd, val in src.ListFields():
        if fd.name == skip:
            continue
        if fd.is_repeated:
            getattr(dst, fd.name).extend(val)
        elif fd.type == fd.TYPE_MESSAGE:
            getattr(dst, fd.name).CopyFrom(val)
        else:
            setattr(dst, fd.name, val)


def _numel(init: onnx.TensorProto) -> int:
    n = 1
    for d in init.dims:
        n *= int(d)
    return n


def _checked_inferred(model: onnx.ModelProto):
    """``onnx.checker`` and shape inference without serialising the weights.

    Both serialise the whole model several times (4-5 copies of the weights
    at once, and a model over 2 GB cannot be serialised at all), so they run
    on a structural copy in which every initializer of more than
    ``_LIGHT_INIT_ELEMS`` elements is a graph input of the same type and
    shape.  Returns ``(work, held)``: ``work`` is a new model — the inferred
    structure with ``model``'s graph inputs and initializers, in their
    order — and ``held`` {name: TensorProto of ``model``} the large
    initializers read only as a MatMul's B or by ``axi.llm`` nodes (no
    rewrite pass touches those): ``work`` carries a placeholder for each
    (name, type and dims, no data) and the tensor registry reads the data
    from ``model``.  ``model`` itself is not modified."""
    g = model.graph
    light = onnx.ModelProto()
    _copy_fields(light, model, skip="graph")
    _copy_fields(light.graph, g, skip="initializer")
    have = {vi.name for vi in g.input}
    for init in g.initializer:
        # (a weight store's reference carries no values for the checker to read)
        if _numel(init) <= _LIGHT_INIT_ELEMS and not weight_store.is_ref(init):
            light.graph.initializer.append(init)
        elif init.name not in have:
            light.graph.input.append(onnx_helper.make_tensor_value_info(
                init.name, init.data_type, list(init.dims)))
    onnx.checker.check_model(light)
    work = shape_inference.infer_shapes(light)
    del light
    plain: Dict[str, bool] = {}                 # name -> only MatMul B / axi.llm reads
    for node in g.node:
        for k, name in enumerate(node.input):
            ok = (node.domain == LLM_DOMAIN
                  or (node.op_type == "MatMul" and node.domain in ("", "ai.onnx") and k == 1))
            plain[name] = plain.get(name, True) and ok
    wg = work.graph
    wg.ClearField("input")
    wg.input.extend(g.input)
    wg.ClearField("initializer")
    held: Dict[str, onnx.TensorProto] = {}
    for init in g.initializer:
        if _numel(init) > _LIGHT_INIT_ELEMS and plain.get(init.name, False):
            ph = wg.initializer.add()
            ph.name, ph.data_type = init.name, init.data_type
            ph.dims.extend(init.dims)
            held[init.name] = init
        else:
            wg.initializer.append(init)
    return work, held


def share_constant_arrays(g: "OnnxGraph", pool: "Dict[Tuple[str, str], List[weakref.ref]]") -> None:
    """Point g's constant arrays — tensor data, packed images, weight
    exponents, state initial values and the nodes' host tables — at an
    array ``pool`` holds for the same name when their contents are equal
    (the entries of one model share every weight): one copy per array in
    memory instead of one per graph.  New arrays join the pool.  The arrays
    are read-only once encoded.

    The pool holds weak references, every array of a name a graph still
    holds: an array a later pass replaced (the 8-bit platform's finalize
    writes the weights anew after the first call) leaves it with its graph,
    and the replacement is shared at the next call — the old way, one
    array per name, kept the replaced one alive and the replacements
    unshared, a copy of every weight per entry (Qwen3-0.6B: 1.6 GB each)."""
    def share(obj, attr: str, key: Tuple[str, str]) -> None:
        a = getattr(obj, attr, None)
        if not isinstance(a, np.ndarray) or a.nbytes < 4096:
            return
        live = [r for r in pool.get(key, ()) if r() is not None]
        pool[key] = live
        for r in live:
            b = r()
            if b is a:
                return
            if b is not None and b.dtype == a.dtype and b.shape == a.shape and np.array_equal(a, b):
                setattr(obj, attr, b)
                return
        live.append(weakref.ref(a))

    for t in g._tensors.values():
        for attr in ("data", "packed_data", "wexp", "init_data"):
            share(t, attr, (t.onnx_name, attr))
    for sn in g._nodes:
        tab = getattr(sn, "table", None)
        if isinstance(tab, HostTable):
            share(tab, "data", (f"table:{tab.name}", "data"))



def _with_image_words(init):
    """OnnxGraph.__init__ with the graph's kernel images held as its element type's
    storage words while a weight store is active (tensor.image_words)."""
    @functools.wraps(init)
    def wrapper(self, model_path, dtype=None, *args, **kwargs):
        with image_words(dtype if dtype is not None else AP_FIXED_16_8):
            return init(self, model_path, dtype, *args, **kwargs)
    return wrapper

class OnnxGraph:
    """Parsed, validated, and resolved ONNX computation graph."""

    @staticmethod
    def _preprocess_model(model: onnx.ModelProto):
        """Rewrite Gemm → MatMul + Add (when applicable) so downstream node
        classes only see the supported op set.

        Returns ``(rewritten_model, gemm_decomposed_count)``.  The count is
        zero for graphs that contained no Gemm nodes (in which case the
        original model is returned unmodified).
        """
        """
        Simplify the ONNX graph before scheduling:

          1. Decompose Gemm (alpha=1, beta=1, transA=0) into MatMul + Add
             so existing MatmulNode / ScheduledNode handle it.  When
             transB=1, the constant B initializer is transposed offline
             and a new "<B>_T" initializer is appended so the rewritten
             MatMul can read it as a row-major tensor (transB=0
             semantics).  transB=1 with a non-constant B is rejected
             — runtime transpose is not supported.

        Requires that shape inference has already been run on the model
        so that intermediate shapes are available for the new MatMul output.
        """
        graph = model.graph

        # Build a shape map from all known tensors (inputs, outputs, value_info,
        # and initializers — initializers don't appear in value_info).
        shape_map: Dict[str, List[int]] = {}
        for init in graph.initializer:
            shape_map[init.name] = [int(d) for d in init.dims]
        for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
            dims = [
                d.dim_value if d.HasField("dim_value") else 0
                for d in vi.type.tensor_type.shape.dim
            ]
            shape_map[vi.name] = dims

        gemm_counter = [0]
        new_nodes: List[onnx.NodeProto] = []
        new_value_info: List[onnx.ValueInfoProto] = []

        for node in graph.node:
            if node.op_type != "Gemm":
                new_nodes.append(node)
                continue

            attrs = {a.name: a for a in node.attribute}
            alpha  = attrs["alpha"].f  if "alpha"  in attrs else 1.0
            beta   = attrs["beta"].f   if "beta"   in attrs else 1.0
            transA = attrs["transA"].i if "transA" in attrs else 0
            transB = attrs["transB"].i if "transB" in attrs else 0

            if abs(alpha - 1.0) > 1e-6 or abs(beta - 1.0) > 1e-6:
                raise SchedulerError(
                    f"Gemm node '{node.name}': alpha={alpha}, beta={beta}. "
                    f"Only alpha=1, beta=1 is supported."
                )
            if transA != 0:
                raise SchedulerError(
                    f"Gemm node '{node.name}': transA={transA}. "
                    f"Only transA=0 is supported (A is a runtime tensor; "
                    f"offline transpose is not feasible)."
                )
            if transB not in (0, 1):
                raise SchedulerError(
                    f"Gemm node '{node.name}': transB={transB}. "
                    f"Must be 0 or 1."
                )

            A = node.input[0]
            B = node.input[1]
            C = node.input[2] if len(node.input) >= 3 and node.input[2] else None
            Y = node.output[0]

            # transB=1: transpose the constant B initializer offline so the
            # rewritten MatMul reads it row-major.  We append a new
            # "<B>_T" initializer rather than mutating B in place so any
            # other consumer of the original tensor is left untouched.
            if transB == 1:
                b_init = next(
                    (init for init in graph.initializer if init.name == B),
                    None,
                )
                if b_init is None:
                    raise SchedulerError(
                        f"Gemm node '{node.name}': transB=1 requires B '{B}' "
                        f"to be a constant initializer; runtime transpose is "
                        f"not supported."
                    )
                arr = weight_store.to_array(b_init)
                if arr.ndim != 2:
                    raise SchedulerError(
                        f"Gemm node '{node.name}': transB=1 with non-2D B "
                        f"(shape={list(arr.shape)}) is not supported."
                    )
                new_B = f"{B}_T"
                if not any(init.name == new_B for init in graph.initializer):
                    graph.initializer.append(
                        nph.from_array(arr.T.copy(), name=new_B)
                    )
                    shape_map[new_B] = list(arr.T.shape)
                B = new_B

            gemm_counter[0] += 1
            n = gemm_counter[0]

            if C:
                # Gemm → MatMul(A,B)→tmp  +  Add(tmp,C)→Y
                tmp = f"_gemm_mm_out_{n}"
                # Infer tmp shape: A[-2] × B[-1]
                a_shape = shape_map.get(A, [])
                b_shape = shape_map.get(B, [])
                if len(a_shape) >= 2 and len(b_shape) >= 2:
                    tmp_shape = a_shape[:-1] + [b_shape[-1]]
                else:
                    tmp_shape = []
                if tmp_shape:
                    new_value_info.append(
                        onnx_helper.make_tensor_value_info(
                            tmp, TensorProto.FLOAT, tmp_shape
                        )
                    )
                new_nodes.append(
                    onnx_helper.make_node("MatMul", inputs=[A, B], outputs=[tmp],
                                          name=f"_gemm_matmul_{n}")
                )
                new_nodes.append(
                    onnx_helper.make_node("Add", inputs=[tmp, C], outputs=[Y],
                                          name=f"_gemm_add_{n}")
                )
            else:
                # No bias: Gemm → MatMul(A,B)→Y
                new_nodes.append(
                    onnx_helper.make_node("MatMul", inputs=[A, B], outputs=[Y],
                                          name=f"_gemm_matmul_{n}")
                )

        if gemm_counter[0] == 0:
            return model, 0  # nothing changed

        new_graph = onnx_helper.make_graph(
            new_nodes,
            graph.name,
            list(graph.input),
            list(graph.output),
            initializer=list(graph.initializer),
            value_info=list(graph.value_info) + new_value_info,
        )
        new_model = onnx_helper.make_model(
            new_graph, opset_imports=list(model.opset_import)
        )
        new_model.ir_version = model.ir_version
        return new_model, gemm_counter[0]

    # ------------------------------------------------------------------ #
    # Space-to-depth stem (ConvKernel IC-lane utilisation)                 #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _space_to_depth_stems(model: onnx.ModelProto):
        """Rewrite every stride-2 Conv with few input channels as
        ``SpaceToDepth(blocksize=2)`` + stride-1 Conv over 4x the channels.

        ConvKernel multiplies kTileIC (16) input-channel lanes per cycle, so
        an RGB stem (ResNet-18: 7x7 s2 p3, 3 -> 64) keeps 3 of 16 lanes busy.
        Moving the 2x2 stride phase into the channel dimension gives the
        kernel 4*C lanes and a quarter of the taps:

          x'[n][(ph*2+pw)*C + c][r][cc] = x[n][c][2r+ph][2cc+pw]
          w'[m][(ph*2+pw)*C + c][R][Cc] = w[m][c][2R+ph+off_h][2Cc+pw+off_w]
              (zero when the source tap is outside the kh x kw window)
          K'  = (k - 1 - off) // 2 + 1,   P' = ceil(pad / 2),   off = pad - 2P'

        per axis (``_s2d_stem_geometry``): a stride-1 tap (R, ph) of the
        new conv with pad P' reads original row 2o + 2R + ph - 2P', i.e.
        original tap t = 2R + ph + off, so the two convolutions read the
        same products and the output is bit-for-bit identical (the
        scheduler's own fixed-point simulation truncates once, after the
        whole accumulation, in both cases).  7x7 p3 -> 4x4 P'=2 (off -1,
        one zero tap row/column); 5x5 p2 -> 3x3 P'=1; 3x3 p1 -> 2x2 P'=1.
        The ONNX ``pads`` of the new conv are [P't, P'l, Pb', Pr'] with the
        bottom/right values chosen so shape inference reproduces the
        original output size; ConvKernel only takes pad_top / pad_left and
        zero-pads bottom/right by its bounds check, which is exactly the
        implicit-padding semantics the identity above relies on.

        A Conv is rewritten when it has group 1, dilations 1, strides
        [2, 2], explicit pads (``auto_pad`` absent or NOTSET), a constant
        4-D weight, a 4-D input of known shape with EVEN H and W (odd sizes
        are left alone: the ONNX SpaceToDepth op requires divisibility, and
        the reorder loop stays branch-free), and ``4 * C <= kTileIC`` so the
        widened channel count still fits one IC tile (C <= 4 on the KV260).
        The reorder itself runs on the host CPU (``SpaceToDepthNode``); one
        SpaceToDepth output is shared by every rewritten Conv reading the
        same tensor.  The weight is appended as a new ``<W>_s2d`` initializer
        (the original is left for any other consumer), so it flows through
        the normal ConvNode weight packing / ROM / .dat path.

        Returns ``(rewritten_model, stem_count)``; the model is returned
        unmodified when nothing qualifies.
        """
        graph = model.graph
        shape_map: Dict[str, List[int]] = {}
        for init in graph.initializer:
            shape_map[init.name] = list(init.dims)
        for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
            shape_map[vi.name] = _shape_from_type_proto(vi.type)
        inits = {init.name: init for init in graph.initializer}

        new_nodes:      List[onnx.NodeProto]      = []
        new_value_info: List[onnx.ValueInfoProto] = []
        new_inits:      List[onnx.TensorProto]    = []
        s2d_out_for:  Dict[str, str]   = {}   # x name -> SpaceToDepth output
        weight_for:   Dict[tuple, str] = {}   # (W, pad_t, pad_l) -> W' name
        count = 0

        for node in graph.node:
            geo = OnnxGraph._s2d_stem_candidate(node, shape_map, inits)
            if geo is None:
                new_nodes.append(node)
                continue
            x, w_name, b_name, y = geo["x"], geo["w"], geo["b"], geo["y"]
            n_val, c_in, h_in, w_in = shape_map[x]
            count += 1

            x_s2d = s2d_out_for.get(x)
            if x_s2d is None:
                x_s2d = f"{x}_s2d"
                while x_s2d in shape_map:
                    x_s2d += "_"
                s2d_out_for[x] = x_s2d
                s2d_shape = [n_val, 4 * c_in, h_in // 2, w_in // 2]
                shape_map[x_s2d] = s2d_shape
                new_nodes.append(onnx_helper.make_node(
                    "SpaceToDepth", inputs=[x], outputs=[x_s2d],
                    name=f"_s2d_stem_{count}", blocksize=2))
                new_value_info.append(onnx_helper.make_tensor_value_info(
                    x_s2d, TensorProto.FLOAT, s2d_shape))

            key = (w_name, geo["src_pad_top"], geo["src_pad_left"])
            w_s2d = weight_for.get(key)
            if w_s2d is None:
                w_s2d = f"{w_name}_s2d"
                while w_s2d in shape_map:
                    w_s2d += "_"
                weight_for[key] = w_s2d
                w_arr = weight_store.to_array(inits[w_name])
                w_new = _s2d_stem_weight(w_arr, geo["src_pad_top"], geo["src_pad_left"])
                new_inits.append(nph.from_array(np.ascontiguousarray(w_new), name=w_s2d))
                shape_map[w_s2d] = list(w_new.shape)

            conv_inputs = [x_s2d, w_s2d] + ([b_name] if b_name else [])
            new_nodes.append(onnx_helper.make_node(
                "Conv", inputs=conv_inputs, outputs=[y], name=node.name,
                kernel_shape=[geo["kh"], geo["kw"]],
                strides=[1, 1], dilations=[1, 1], group=1,
                pads=[geo["pad_top"], geo["pad_left"],
                      geo["pad_bottom"], geo["pad_right"]]))

        if count == 0:
            return model, 0

        new_graph = onnx_helper.make_graph(
            new_nodes,
            graph.name,
            list(graph.input),
            list(graph.output),
            initializer=list(graph.initializer) + new_inits,
            value_info=list(graph.value_info) + new_value_info,
        )
        new_model = onnx_helper.make_model(
            new_graph, opset_imports=list(model.opset_import)
        )
        new_model.ir_version = model.ir_version
        return new_model, count

    @staticmethod
    def _s2d_stem_candidate(node: onnx.NodeProto, shape_map: dict, inits: dict):
        """Geometry of the rewritten Conv for a qualifying stride-2 stem, or
        None when ``node`` is left alone (see ``_space_to_depth_stems``)."""
        if node.op_type != "Conv" or len(node.input) < 2 or not node.output:
            return None
        attrs = {a.name: a for a in node.attribute}

        def _ints(name, default):
            return list(attrs[name].ints) if name in attrs else default

        if (attrs["group"].i if "group" in attrs else 1) != 1:
            return None
        if "auto_pad" in attrs and attrs["auto_pad"].s.decode("utf-8") != "NOTSET":
            return None
        if _ints("strides", [1, 1]) != [2, 2]:
            return None
        if any(d != 1 for d in _ints("dilations", [1, 1])):
            return None
        pads = _ints("pads", [0, 0, 0, 0])
        if len(pads) != 4 or min(pads) < 0:
            return None

        x, w_name = node.input[0], node.input[1]
        b_name = node.input[2] if len(node.input) >= 3 and node.input[2] else None
        y = node.output[0]
        if w_name not in inits or x not in shape_map or y not in shape_map:
            return None
        x_shape, w_shape, y_shape = shape_map[x], list(inits[w_name].dims), shape_map[y]
        if len(x_shape) != 4 or len(w_shape) != 4 or len(y_shape) != 4:
            return None
        if min(x_shape) <= 0 or min(y_shape) <= 0:
            return None                                  # symbolic dims
        _, c_in, h_in, w_in = x_shape
        m_val, c_w, kh, kw = w_shape
        if c_w != c_in or 4 * c_in > CONV_TILE_IC:
            return None
        if h_in % 2 or w_in % 2:
            return None
        if _ints("kernel_shape", [kh, kw]) != [kh, kw]:
            return None
        _, _, out_h, out_w = y_shape

        kh2, pt2, _ = _s2d_stem_geometry(kh, pads[0])
        kw2, pl2, _ = _s2d_stem_geometry(kw, pads[1])
        # bottom / right pads that make ONNX shape inference reproduce the
        # original out_h / out_w for the stride-1 conv over the H/2 x W/2 map
        pb2 = out_h - 1 + kh2 - h_in // 2 - pt2
        pr2 = out_w - 1 + kw2 - w_in // 2 - pl2
        if pb2 < 0 or pr2 < 0:
            return None
        return dict(x=x, w=w_name, b=b_name, y=y, kh=kh2, kw=kw2,
                    pad_top=pt2, pad_left=pl2, pad_bottom=pb2, pad_right=pr2,
                    src_pad_top=pads[0], src_pad_left=pads[1])

    @_with_image_words
    def __init__(self, model_path: "Union[str, onnx.ModelProto]",
                 dtype: DataType = None,
                 fuse_act: bool = False,
                 s2d_stem: bool = False,
                 fuse_patterns: bool = True,
                 matmul_on_conv="auto",
                 matmul_conv_kw: "Dict[str, int]" = None,
                 matmul_conv_kws: "Sequence[int]" = None,
                 matmul_gemv="auto",
                 matmul_gemv_kw: "Dict[str, int]" = None,
                 fc_conv="auto",
                 dw_slice="auto",
                 plan: "PlanOptions" = None,
                 array_pool: "Dict[Tuple[str, str], list]" = None) -> None:
        """
        fuse_act: fold a Relu / Clip(0,6) node into the VectorOP node that
        produces its input (the kernel's `act` register) when the producer's
        output has no other consumer and is not a graph output.  Off by
        default so generated code is unchanged unless asked for; the CLI
        enables it.  ``self.act_fused_count`` reports how many were folded.

        s2d_stem: rewrite stride-2 Convs with 4*C <= kTileIC input channels
        as a host-side SpaceToDepth(2) + stride-1 Conv over 4*C channels
        (``_space_to_depth_stems``).  Off by default; the CLI enables it.
        ``self.s2d_stem_count`` reports how many Convs were rewritten.

        fuse_patterns: run ``fusion.fuse_patterns`` — TF-style LayerNorm and
        GELU (tanh / erf) subgraphs become single host-op nodes, and
        constant operands the VectorOP kernel cannot broadcast efficiently
        are reshaped (scalar -> [last dim], or pre-broadcast).  ON by default
        (library and CLI, ``--no-fuse-patterns``): it only changes graphs
        that contain these patterns — every graph without a transformer
        block generates exactly as before.  ``self.fusion_counts`` reports
        ``{"layernorm", "gelu", "const_bcast"}``.

        matmul_on_conv: run MatMuls on ConvKernel with swapped operand roles
        where the engine cost model says it is faster (``matmul_lowering``,
        doc/plans/BERT_PLAN.md §2 2A).  "auto" (default, also ``True``), "always"
        (every eligible MatMul) or "off" (``False``; CLI
        ``--no-matmul-on-conv``).  Batch-1 FC layers — the only MatMuls of
        the CNN models — are never eligible, so their projects are unchanged.
        ``self.matmul_conv_stats`` reports ``{"lowered", "kept",
        "conv_calls", "conv_cycles", "matmul_cycles"}``.
        ``matmul_conv_kw`` ({constant B name: kw}) pins the kernel width of
        a lowered weight (a multi-entry project's graphs must re-lay out a
        shared weight identically); ``matmul_conv_kws`` limits the kernel
        widths the lowering may choose (e.g. (1, 2, 4, 8): the widths a GEMV
        decode can read too).

        matmul_gemv: run MatMuls on MatmulKernel's GEMV / image path
        (``matmul_gemv``, MATMUL_OPTIMISATION §8b): single-row ones (batch-1
        FC layers, LLM decode) on the HLS kernel, any on the RTL one.  "auto" (default, also ``True``: where the
        cost model says it is faster), "always" or "off" (``False``; CLI
        ``--matmul-gemv off``).  Never selected when the platform's kernel
        has no GEMV path (``kernels.matmul.gemv_max_m = 0``).
        ``matmul_gemv_kw`` ({constant B name: kw}) reads those weights in the
        ConvKernel image of that kernel width — a multi-entry project passes
        its prefill graphs' widths so decode and prefill share one buffer.
        On the RTL MatmulKernel (``kernels.matmul.impl == "rtl"``) it
        defaults to ``matmul_conv_kw``: a MatMul kept on MatmulKernel reads a
        pinned weight in its pinned layout, whatever its row count.
        ``self.matmul_gemv_stats`` reports ``{"gemv", "kw>1",
        "tiled_cycles", "gemv_cycles"}``.

        fc_conv: run fully-connected Convs (the kernel covers the whole
        unpadded input: one output pixel, e.g. LeNet's 7x7 conv on a 7x7 map
        or a 1x1 conv on a 1x1 map) as Flatten + MatMul + Reshape (+ bias
        Add) on MatmulKernel (``fc_conv.lower_fc_convs``,
        doc/plans/LENET_PLAN.md).  "auto" (default, also ``True``: where the
        engine cost model estimates the MatMul at least 20 % faster),
        "always" or "off" (``False``; CLI ``--fc-conv off``).  Bit-identical
        unless the sum before the bias saturates.  ``self.fc_conv_stats``
        reports ``{"lowered", "kept", "conv_cycles", "matmul_cycles"}``.

        dw_slice: issue a batch-1 depthwise Conv as several ConvKernel calls of
        16, 32 or 64 channels where the cost model says it is faster
        (``cost_model.dw_slice``, doc/scheduler/INFERENCE_SCHEDULER.md
        §Depthwise channel slices): a call of fewer channels gets taller
        output-row chunks, so fewer halo rows are read again.  "auto"
        (default, also ``True``), "off" (``False``; CLI ``--dw-slice off``) or
        a multiple of 16 (every depthwise Conv with more channels, in calls of
        that many).  Bit-identical.  ``self.dw_slice_stats`` reports
        ``{"sliced", "kept", "calls"}``.

        plan: the opt-in planning mode (src/planning.py, doc/plans/
        TACTICS_PLAN.md).  ``None`` / disabled: every choice as without
        planning (the default); ``self.plan`` keeps the options.

        array_pool: a dict shared by the graphs of one model (the entries
        of a Llama project, src/llm_entries.py): constant arrays equal to a
        pooled one of the same name are replaced by it
        (``share_constant_arrays``, weak references) — once the weights are
        encoded and again at the end — so the model's graphs hold one copy
        of each.

        Always applied (these ops were unsupported before): ``Constant``
        nodes become initializers and ``Split`` is lowered to one ``Slice``
        per output (``self.split_lowered_count``).

        ``model_path`` may also be an ``onnx.ModelProto`` (a frontend's
        in-memory graph, e.g. src/llama.py).  Numeric annotations in the
        model's ``axi.numeric`` metadata (power-of-two exponents, host
        tensors, states — src/numeric.py) are applied to the tensors; nodes
        of the ``axi.llm`` domain are the host ops of src/llm_nodes.py.
        """
        from .planning import PlanOptions
        self.plan = plan if plan is not None else PlanOptions()
        if isinstance(model_path, onnx.ModelProto):
            model = model_path
        else:
            if not os.path.isfile(model_path):
                raise FileNotFoundError(f"ONNX model not found: {model_path}")
            model = weight_store.load(model_path)
        _dtype      = dtype if dtype is not None else AP_FIXED_16_8
        align_elems = _dtype.align_elems

        # Validate and run shape inference so every intermediate tensor gets
        # a shape; from here on ``model`` is this graph's own copy (the
        # passes below rewrite it in place)
        model, held = _checked_inferred(model)
        self.numeric = numeric.parse(model)
        self.opset = fusion.default_opset(model)
        self.constant_nodes_folded = fusion.fold_constant_nodes(model)
        # the 8-bit platform (no MatmulKernel8, INT8_PLAN §11.9): a CNN's one-row int8 Gemm -> a Conv
        self.gemm_conv8_count = fuse8.gemm_convs(model, self.numeric) if platform_config.is_i8() else 0

        # Simplify: decompose Gemm → MatMul + Add.  The count is exposed via
        # ``self.gemm_decomposed_count`` so the report generator can list it
        # as an applied transformation.
        model, self.gemm_decomposed_count = OnnxGraph._preprocess_model(model)

        # Split -> one Slice per output (host copy or zero-cost view).
        self.split_lowered_count = fusion.lower_split(model)

        # Fully-connected Convs (one output pixel) -> MatMul where the cost
        # model says MatmulKernel is faster, see src/fc_conv.py.
        # (not on the 8-bit platform: ConvKernel8 runs them as the study computes them)
        model, self.fc_conv_stats = fc_conv_mod.lower_fc_convs(
            model, "off" if platform_config.is_i8() else fc_conv)

        # Space-to-depth stems (opt-in): stride-2 Conv on <= kTileIC/4
        # channels -> SpaceToDepth + stride-1 Conv, see _space_to_depth_stems.
        model, self.s2d_stem_count = (
            OnnxGraph._space_to_depth_stems(model) if s2d_stem else (model, 0)
        )

        # Transformer patterns (LayerNorm / GELU) and VectorOP constant
        # broadcast normalisation, see fusion.py.
        # x * Sigmoid(x) -> Silu only where VectorOPKernel can run it.
        self.fusion_counts = (
            fusion.fuse_patterns(model, align_elems,
                                 silu=vectorop_act.enabled() and vectorop_act.is_q88(_dtype))
            if fuse_patterns
            else {"layernorm": 0, "gelu": 0, "silu": 0, "const_bcast": 0}
        )
        self._dtype = _dtype

        graph = model.graph

        # ---------------------------------------------------------- #
        # Build the tensor registry                                    #
        # ---------------------------------------------------------- #
        self._tensors: Dict[str, TensorInfo] = {}

        # 1. Constant weights / initializers
        self._raw_consts: Dict[str, np.ndarray] = {}
        for init in graph.initializer:
            arr = weight_store.to_array(held.get(init.name, init))
            if arr.size <= _RAW_CONST_MAX:
                self._raw_consts[init.name] = arr.copy()
            ti  = TensorInfo(
                onnx_name=init.name,
                shape=list(arr.shape),
                dtype=_onnx_dtype_name(init.data_type),
                # always store as float32 (a float32 view of the weight store as is)
                data=(arr if weight_store.is_backed(arr) and arr.dtype == np.float32
                      else np.array(arr, dtype=np.float32)),
            )
            del arr
            self._tensors[init.name] = ti

        # 2. Graph inputs (may overlap with initializers for older opsets)
        for vi in graph.input:
            if vi.name in self._tensors:
                continue  # already registered as initializer
            shape = _shape_from_type_proto(vi.type)
            dtype = _onnx_dtype_name(vi.type.tensor_type.elem_type)
            self._tensors[vi.name] = TensorInfo(
                onnx_name=vi.name,
                shape=shape,
                dtype=dtype,
                data=None,
            )

        # 3. Intermediate tensors (shape-inferred by onnx.shape_inference)
        for vi in graph.value_info:
            if vi.name in self._tensors:
                continue
            shape = _shape_from_type_proto(vi.type)
            dtype = _onnx_dtype_name(vi.type.tensor_type.elem_type)
            self._tensors[vi.name] = TensorInfo(
                onnx_name=vi.name,
                shape=shape,
                dtype=dtype,
                data=None,
            )

        # 4. Graph outputs
        for vi in graph.output:
            if vi.name in self._tensors:
                continue
            shape = _shape_from_type_proto(vi.type)
            dtype = _onnx_dtype_name(vi.type.tensor_type.elem_type)
            self._tensors[vi.name] = TensorInfo(
                onnx_name=vi.name,
                shape=shape,
                dtype=dtype,
                data=None,
            )

        # ---------------------------------------------------------- #
        # Identify model boundaries                                    #
        # ---------------------------------------------------------- #
        # Graph inputs that are NOT in the initializer set are true
        # model inputs (data that the caller supplies at run time).
        init_names = {init.name for init in graph.initializer}
        self._input_names: List[str] = [
            vi.name for vi in graph.input if vi.name not in init_names
        ]
        self._output_names: List[str] = [
            vi.name for vi in graph.output
        ]
        # The tensor registry holds the weights now: drop this graph's proto
        # copy of them before the nodes are built.
        graph.ClearField("initializer")
        del held

        # ---------------------------------------------------------- #
        # Resolve nodes                                               #
        # ---------------------------------------------------------- #
        numeric.apply(self._tensors, self.numeric, _dtype)
        self._input_names = [n for n in self._input_names if not self._tensors[n].is_state]

        self._nodes: List[Union[ScheduledNode, MatmulNode, MatmulConvNode, ConvNode, PoolNode,
                                ReshapeNode, SpaceToDepthNode]] = []
        try:
            frac_bits = _dtype.frac_bits
        except NotImplementedError:
            frac_bits = 8
        host_ctx = HostContext(opset=self.opset, consts=self._raw_consts, frac_bits=frac_bits)
        for idx, node in enumerate(graph.node):
            # A detached copy: a NodeProto taken from graph.node keeps the
            # whole ModelProto — initializers included — alive for as long as
            # the scheduled node holds it (the Python protobuf runtime pins a
            # message's root); a Llama project holds five graphs.
            node = _detached_node(node)
            if node.domain == LLM_DOMAIN:
                factories = {**LLM_OP_FACTORIES, **VIT_OP_FACTORIES, **TTS_OP_FACTORIES,
                             **STEREO_OP_FACTORIES, **ASR_OP_FACTORIES, **VLA_OP_FACTORIES,
                             **VJ_OP_FACTORIES, **BERT8_OP_FACTORIES,
                             **rowops_nodes.LLM_OVERRIDES, **rowops_nodes.VIT_OVERRIDES,
                             **rowops_nodes.TTS_OVERRIDES}
                if node.op_type not in factories:
                    raise SchedulerError(
                        f"Node '{node.name or node.op_type}': unknown {LLM_DOMAIN} op "
                        f"'{node.op_type}' (known: {sorted(factories)})")
                sn = factories[node.op_type](node, self._tensors, idx, align_elems,
                                                    host_ctx)
            elif node.op_type in vectorop_act.ONNX_OP_TYPES:
                # Gelu / LeakyRelu / Silu: VectorOPKernel's activation unit, or
                # (Gelu) the host op where the unit cannot run it
                sn = vectorop_act.from_onnx(node, self._tensors, idx, align_elems,
                                            host_ctx, _dtype)
            elif node.op_type == "Softmax":
                # VectorOPKernel's softmax unit, or the host op where it cannot run
                sn = smx_nodes.from_onnx_softmax(node, self._tensors, idx, align_elems,
                                                 host_ctx, _dtype)
            elif node.op_type == "LayerNormalization":
                # the row-ops unit, or the host op where the platform has none
                sn = rowops_nodes.from_onnx_layernorm(node, self._tensors, idx, align_elems,
                                                      host_ctx, _dtype)
            elif node.op_type == "Transpose":
                # the row-ops unit's COPY / TRANSPOSE, or the host copy (RPU_PLAN §3.1)
                sn = rowops_nodes.from_onnx_transpose(node, self._tensors, idx, align_elems,
                                                      host_ctx, _dtype)
            elif node.op_type in HOST_OP_FACTORIES:
                sn = HOST_OP_FACTORIES[node.op_type](node, self._tensors, idx, align_elems,
                                                     host_ctx)
            elif node.op_type == "MatMul":
                sn = MatmulNode.from_onnx_node(node, self._tensors, idx, align_elems)
            elif node.op_type == "Conv":
                sn = ConvNode.from_onnx_node(node, self._tensors, idx, align_elems)
            elif node.op_type in POOL_OP_TYPES:
                sn = PoolNode.from_onnx_node(node, self._tensors, idx, align_elems)
            elif node.op_type in RESHAPE_OP_TYPES:
                sn = ReshapeNode.from_onnx_node(node, self._tensors, idx, align_elems)
            elif node.op_type in SPACE_TO_DEPTH_OP_TYPES:
                sn = SpaceToDepthNode.from_onnx_node(node, self._tensors, idx, align_elems)
                sn.src_is_graph_input = node.input[0] in self._input_names
            else:
                if node.op_type not in VECTOROP_OP_TYPES:
                    raise SchedulerError(
                        f"Node '{node.name or node.op_type}' "
                        f"(op_type='{node.op_type}') is not supported.\n"
                        f"Supported ops: {sorted(_ALL_SUPPORTED_OP_TYPES)}"
                        f"{fusion.pattern_hint(node.op_type)}"
                    )
                sn = ScheduledNode.from_onnx_node(node, self._tensors, idx, align_elems)
            self._nodes.append(sn)

        self._check_integer_inputs()
        # the 8-bit platform: a Conv's / VectorOP node's Relu / Relu6 into the kernel node; an
        # int8 SpaceToDepth's output in its input's format (the stem rewrite's own tensor)
        self.fuse8_counts = (fuse8.fuse(self._nodes, self._output_names) if platform_config.is_i8()
                             else {"acts": 0, "relu6_on_vop": 0})
        if platform_config.is_i8():
            fuse8.s2d_formats(self._nodes)
        numeric.check(self._nodes, _dtype)
        self.weights_saturated = {**numeric.encode_matmul_weights(self._nodes, _dtype),
                                  **numeric.encode_conv_weights(self._nodes, _dtype)} \
            if numeric.is_active(self.numeric) else {}
        if array_pool is not None:
            share_constant_arrays(self, array_pool)
        self.act_fused_count = self._fuse_activations() if fuse_act else 0
        perf_model, self.plan_log = None, []
        if self.plan.enabled:
            from .planning import PlanError, resolve_perf_model
            try:
                perf_model = resolve_perf_model(self.plan)
            except PlanError as e:
                raise SchedulerError(str(e)) from None
        self.perf_model = perf_model
        if matmul_gemv_kw is None and cost_model.MATMUL_IMPL == "rtl":
            # the RTL kernel reads a pinned weight in its pinned layout too
            # (an image width, or 0: the tiled path's), whatever n is
            matmul_gemv_kw = matmul_conv_kw
        # the 8-bit platform runs every MatMul on ConvKernel8 (P4 below, INT8_PLAN §11.9)
        self._nodes, self.matmul_conv_stats = matmul_lowering.lower_matmuls(
            self._nodes, mode="off" if matmul8.enabled() else matmul_on_conv,
            is_ap_fixed_16_8=(_dtype.name == AP_FIXED_16_8.name),
            graph_io=self._input_names + self._output_names,
            kw_override=matmul_conv_kw, kw_choices=matmul_conv_kws,
            gemv_mode=matmul_gemv, gemv_hint=matmul_gemv_kw,
            perf_model=perf_model, plan_log=self.plan_log,
            engine=self.numeric.get("engine"))
        # the 8-bit platform's P4 (src/matmul_conv8.py): the prefill linears on ConvKernel8
        self.matmul_p4_stats = (matmul_conv8.lower(self._nodes, matmul_gemv_kw, self.numeric.get("ablk"))
                                if matmul_conv8.enabled() else {"lowered": 0, "kept": 0})
        self.matmul_gemv_stats = choose_gemv(
            self._nodes, mode=matmul_gemv,
            is_ap_fixed_16_8=(_dtype.name == AP_FIXED_16_8.name),
            graph_io=self._input_names + self._output_names,
            kw_hint=matmul_gemv_kw, perf_model=perf_model, plan_log=self.plan_log)
        # (no channel slices on ConvKernel8 yet: src/conv8.py)
        self.dw_slice_stats = self._choose_dw_slices("off" if conv8.enabled() else dw_slice)
        self._pack_matmul_weights()
        if matmul8.enabled():
            # no MatmulKernel8 (INT8_PLAN §11.9): a MatMul P4 did not take is refused
            matmul8.refuse(self._nodes)
        if conv8.enabled():
            # ConvKernel8: int8 weights in its layout, the channel records; P4's operands
            self.weights_saturated.update(conv8.finalize(self._nodes, self._tensors))
            matmul_conv8.finalize(self._nodes, self._tensors)
            # VectorOPKernel8's / PoolingKernel8's int8 modes for the nodes on int8 tensors
            vectorop8.finalize(self._nodes, self._tensors)
            pool8.finalize(self._nodes)
            fuse8.check_u8(self._nodes)
        self._choose_slice_views()
        self.order_log = None
        if self.plan.enabled:
            # the issue order from the timed simulation (src/order_search.py)
            from .order_search import plan_order
            plan_order(self)
        if array_pool is not None:
            share_constant_arrays(self, array_pool)

    # ------------------------------------------------------------------ #
    # Integer tensors / Slice views                                        #
    # ------------------------------------------------------------------ #

    def _check_integer_inputs(self) -> None:
        """Integer tensors (ids, masks) hold raw integers, not Data_t values:
        only host ops and buffer aliases may read them."""
        for sn in self._nodes:
            if not isinstance(sn, (ScheduledNode, MatmulNode, MatmulConvNode, ConvNode,
                                   PoolNode, SpaceToDepthNode)):
                continue
            for t in sn.inputs:
                if t.is_int and not t.is_weight:
                    raise SchedulerError(
                        f"Node '{sn.onnx_node.name or sn.onnx_node.op_type}' "
                        f"({sn.onnx_node.op_type}) reads integer tensor "
                        f"'{t.onnx_name}' ({t.dtype}); integer tensors are stored "
                        f"as raw integers and must go through a Cast first.")

    def _choose_dw_slices(self, mode) -> dict:
        """Channels per ConvKernel call of every batch-1 depthwise ConvNode
        (``ConvNode.dw_slice``; see ``__init__``'s ``dw_slice``)."""
        if mode is True:
            mode = "auto"
        if mode is False or mode is None:
            mode = "off"
        if not (mode in ("auto", "off") or (isinstance(mode, int) and mode > 0 and mode % 16 == 0)):
            raise ValueError(f"dw_slice: 'auto', 'off' or a positive multiple of 16, not {mode!r}")
        stats = {"sliced": 0, "kept": 0, "calls": 0}
        for sn in self._nodes:
            if not (isinstance(sn, ConvNode) and sn.is_depthwise and sn.batch == 1
                    and sn.out_ch > cost_model.DW_SLICES[0]):
                continue
            if mode == "off":
                s = sn.out_ch
            elif mode == "auto":
                s = cost_model.dw_slice(sn.in_ch, sn.in_h, sn.in_w, sn.out_h, sn.out_w, sn.kh, sn.kw,
                                        sn.stride_h, sn.stride_w, sn.dilation_h, sn.dilation_w,
                                        sn.pad_top, sn.pad_left)
            else:
                s = mode
            if s < sn.out_ch:
                sn.dw_slice = s
                stats["sliced"] += 1
                stats["calls"] += sn.slice_calls()
            else:
                stats["kept"] += 1
        return stats

    def _choose_slice_views(self) -> None:
        """Turn contiguous Slice pieces into zero-cost sub-buffer views where
        that is safe (``SliceNode.is_view``); everything else stays a host
        copy.  A view needs: a contiguous piece whose byte offset is a
        multiple of 64 (every DMA base the kernels see stays aligned); a
        source whose root buffer (through Reshape aliases) is an internal
        pool buffer — not a graph input, weight or output, and not aliased
        to a graph output (those buffers are swapped for the caller's at run
        time); and a piece that itself never reaches a graph output (the
        caller's buffer must receive a copy).  Chains of views are not
        formed.  The codegen demotes a view back to a copy if a broadcast
        consumer gives the piece or its root a strided layout."""
        bpe = self._dtype.bytes_per_elem
        reshape_src = {sn.output.onnx_name: sn.inputs[0].onnx_name
                       for sn in self._nodes if isinstance(sn, ReshapeNode)}
        children: Dict[str, List[str]] = {}
        for out, src in reshape_src.items():
            children.setdefault(src, []).append(out)
        producer = {sn.output.onnx_name: sn for sn in self._nodes}
        outputs, inputs = set(self._output_names), set(self._input_names)

        def reaches_output(name: str) -> bool:
            stack = [name]
            while stack:
                cur = stack.pop()
                if cur in outputs:
                    return True
                stack.extend(children.get(cur, []))
            return False

        for sn in self._nodes:
            if not isinstance(sn, SliceNode):
                continue
            sn.is_view = False
            if not sn.is_contiguous or (sn.offset * bpe) % 64 or sn.output.dma == "i8":
                continue                     # (an int8 piece: a host copy in bytes, host_copy_nd8)
            root = sn.inputs[0].onnx_name
            while root in reshape_src:
                root = reshape_src[root]
            prod = producer.get(root)
            if (prod is None or isinstance(prod, ReshapeNode)
                    or (isinstance(prod, SliceNode) and prod.is_view)
                    or root in inputs or root in outputs
                    or self._tensors[root].is_weight
                    or reaches_output(root)
                    or reaches_output(sn.output.onnx_name)):
                continue
            sn.is_view = True

    # ------------------------------------------------------------------ #
    # Activation fusion (VectorOPKernel `act` register)                    #
    # ------------------------------------------------------------------ #

    def _fuse_activations(self) -> int:
        """Fold Relu / Clip(0,6) and the activation-unit ops (LeakyRelu,
        SiLU, GELU) into their producing VectorOP node.

        A unary activation node R with input T is folded into the
        ScheduledNode P that produces T when
          * P is a VectorOP ScheduledNode with no activation fused yet and
            not itself an activation op (the kernel ignores act after those),
          * T is not a graph output (it must not be materialised),
          * R is T's only consumer, and
          * R's output has the same element count as T (unary nodes are
            validated that way already).
        P then writes R's output directly with ``act`` set, R disappears
        from the node list and node indices are renumbered.  Returns the
        number of folded nodes.
        """
        consumers: Dict[str, List[int]] = {}
        for pos, sn in enumerate(self._nodes):
            for t in sn.inputs:
                consumers.setdefault(t.onnx_name, []).append(pos)
        producer_pos: Dict[str, int] = {
            sn.output.onnx_name: pos for pos, sn in enumerate(self._nodes)
        }
        graph_outputs = set(self._output_names)

        removed: set = set()
        fused = 0
        for pos, sn in enumerate(self._nodes):
            if not isinstance(sn, ScheduledNode):
                continue
            act = sn.fusable_act
            if act is None:
                continue
            src = sn.inputs[0]
            ppos = producer_pos.get(src.onnx_name)
            if ppos is None:
                continue                                 # graph input / weight
            prod = self._nodes[ppos]
            if not isinstance(prod, ScheduledNode) or prod.act != ACT_NONE \
                    or prod.op_code in ACTIVATION_OPS:
                continue
            if src.onnx_name in graph_outputs:
                continue
            if consumers.get(src.onnx_name, []) != [pos]:
                continue
            if src.numel != sn.output.numel:
                continue
            prod.act    = act
            prod.alpha  = sn.alpha
            prod.output = sn.output
            prod.fused_nodes.append(sn.onnx_node)
            producer_pos[sn.output.onnx_name] = ppos
            removed.add(pos)
            fused += 1

        if fused:
            self._nodes = [sn for pos, sn in enumerate(self._nodes)
                           if pos not in removed]
            for idx, sn in enumerate(self._nodes):
                sn.index = idx
        return fused

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def _pack_matmul_weights(self) -> None:
        """Emit constant MatMul B operands in MatmulKernel's tile-major packed
        layout (MATMUL_OPTIMISATION §3b, MatmulNode.b_packed).

        A constant is packed only when EVERY node that reads it is a MatMul
        using it as B with the same (k, m): the packed image is a different
        byte layout, so a tensor also consumed elsewhere (a VectorOP, a
        Reshape alias, the A side of another MatMul) must keep its row-major
        form.  Such tensors, and non-constant Bs (activations), stay
        row-major and the kernel reads them through its per-row path.
        """
        readers: dict = {}
        for sn in self._nodes:
            for t in getattr(sn, "inputs", []):
                readers.setdefault(t.onnx_name, []).append(sn)
        done: set = set()
        for sn in self._nodes:
            if not isinstance(sn, MatmulNode):
                continue
            b = sn.inputs[1]
            if b.data is None or b.onnx_name in done:
                continue
            users = readers.get(b.onnx_name, [])
            if not all(isinstance(u, MatmulNode) and u.inputs[1] is b and not u.gemv_kw
                       and u.k == sn.k and u.m == sn.m for u in users):
                continue
            _pack_matmul_b(b, sn.k, sn.m)
            for u in users:
                u.pack_b()
            done.add(b.onnx_name)

    @property
    def nodes(self) -> List[Union[ScheduledNode, MatmulNode, MatmulConvNode, ConvNode, PoolNode,
                                  ReshapeNode, SpaceToDepthNode]]:
        return self._nodes

    @property
    def input_tensors(self) -> List[TensorInfo]:
        return [self._tensors[n] for n in self._input_names]

    @property
    def output_tensors(self) -> List[TensorInfo]:
        return [self._tensors[n] for n in self._output_names]

    @property
    def weight_tensors(self) -> List[TensorInfo]:
        """All constant initializer tensors, in declaration order."""
        seen = set()
        weights = []
        for sn in self._nodes:
            for t in sn.inputs:
                if t.is_weight and t.onnx_name not in seen:
                    seen.add(t.onnx_name)
                    weights.append(t)
        return weights

    @property
    def intermediate_tensors(self) -> List[TensorInfo]:
        """Non-constant, non-input, non-output DMA tensors (writable buffers).
        Host-memory tensors and states are listed by ``host_tensors`` /
        ``state_tensors`` instead."""
        boundary = (
            {t.onnx_name for t in self.input_tensors}
            | {t.onnx_name for t in self.output_tensors}
            | {t.onnx_name for t in self.weight_tensors}
        )
        seen = set()
        result = []
        for sn in self._nodes:
            for t in [sn.output] + sn.inputs:
                if (t.onnx_name not in boundary and t.onnx_name not in seen
                        and not t.is_host and not t.is_state):
                    seen.add(t.onnx_name)
                    result.append(t)
        return result

    @property
    def host_tensors(self) -> List[TensorInfo]:
        """Host-memory intermediates (not graph inputs / outputs, not states):
        the float residual stream and friends (src/numeric.py)."""
        boundary = ({t.onnx_name for t in self.input_tensors}
                    | {t.onnx_name for t in self.output_tensors})
        seen, result = set(), []
        for sn in self._nodes:
            for t in [sn.output] + sn.inputs:
                if (t.is_host and not t.is_state and t.onnx_name not in boundary
                        and t.onnx_name not in seen):
                    seen.add(t.onnx_name)
                    result.append(t)
        return result

    @property
    def state_tensors(self) -> List[TensorInfo]:
        """Persistent tensors (src/numeric.py): read / updated in place by
        host ops, kept across inference_run() calls."""
        seen, result = set(), []
        for sn in self._nodes:
            for t in [sn.output] + sn.inputs:
                if t.is_state and t.onnx_name not in seen:
                    seen.add(t.onnx_name)
                    result.append(t)
        return result

    def get_tensor(self, name: str) -> TensorInfo:
        return self._tensors[name]
