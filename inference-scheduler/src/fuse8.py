# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""The 8-bit platform's node fusions and its unsigned int8 tensors
(doc/plans/INT8_PLAN.md §11.7: the CNNs, as the study ``onnx_i8`` computes them).

``fuse`` folds, on the 8-bit platform:
  * a Relu / Clip(0, 6) that is the only reader of a Conv's output into the Conv
    (``ConvNode.act8``): the study fuses them into the drain.  ConvKernel8 has no
    activation; src/conv8.py computes it with the output's saturation (an unsigned
    output's [0, 255]) and refuses what that cannot express.  A Relu6 whose output is
    finer than 2^-5 (6 * 2^f < 255: the saturation does not reach 6) stays a VectorOP
    node instead, and the Conv writes its input in the same unsigned format: the clamp
    of the rounded value at 6 * 2^f equals the study's rounding of the clamped
    accumulator;
  * a Relu / Clip(0, 6) after an element-wise VectorOP node into it (``act``, as
    ``OnnxGraph(fuse_act=True)`` does): VectorOPKernel8's int8 mode clamps.
Only an unannotated intermediate (no ``dma`` kind, no exponent) is folded, into an int8
output: the study's formats name the fused node's output, not the tensor before it.

``gemm_convs`` (before the nodes are built) makes a CNN's one-row int8 Gemm a Conv: the
8-bit platform has no MatmulKernel8 (INT8_PLAN §11.9).

``check_u8`` refuses a node that reads or writes an unsigned int8 tensor (``u8``,
stored as u - 128) unless it handles the offset: ConvKernel8 and VectorOPKernel8's /
PoolingKernel8's int8 modes (their ``k8``), and a Reshape-class
alias between two tensors of the same format.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .nodes import ACT_NONE, ACT_RELU, ACT_RELU6, ACTIVATION_OPS, OP_RELU, OP_RELU6, SchedulerError
from . import weight_store


class Fuse8Error(SchedulerError):
    pass


def _unannotated(t) -> bool:
    return t.dma is None and t.exp is None and t.chexp is None and not t.is_host and not t.is_state


def fuse(nodes: list, graph_outputs) -> Dict[str, int]:
    """Fold the activations into Convs and VectorOP nodes (module docstring).  Returns the
    counts; ``nodes`` is renumbered in place."""
    from .nodes import ConvNode, ScheduledNode
    outs = set(graph_outputs)
    readers: Dict[str, List[int]] = {}
    for pos, sn in enumerate(nodes):
        for t in sn.inputs:
            readers.setdefault(t.onnx_name, []).append(pos)
    removed = set()
    acts = split = 0
    for sn in nodes:
        if not (isinstance(sn, ConvNode)
                or (type(sn) is ScheduledNode and sn.act == ACT_NONE and sn.op_code not in ACTIVATION_OPS
                    and sn.op_code not in (OP_RELU, OP_RELU6))):
            continue
        t = sn.output
        if t.onnx_name in outs or not _unannotated(t):
            continue
        rd = readers.get(t.onnx_name, [])
        if len(rd) != 1:
            continue
        r = nodes[rd[0]]
        if type(r) is not ScheduledNode or r.output.numel != t.numel:
            continue
        if r.output.dma != "i8":
            continue                                     # not the study's annotated output
        if type(sn) is ScheduledNode:
            if r.fusable_act not in (ACT_RELU, ACT_RELU6) or r.inputs[0] is not t:
                continue
            sn.act, sn.alpha = r.fusable_act, r.alpha
            sn.fused_nodes.append(r.onnx_node)
            acts += 1
        else:
            if r.op_code not in (OP_RELU, OP_RELU6) or r.inputs[0] is not t:
                continue
            fo = r.output.exp if r.output.chexp is None else r.output.chexp
            if (r.op_code == OP_RELU6 and r.output.u8 and fo is not None
                    and (6.0 * np.power(2.0, np.asarray(fo, np.float64)) < 255).any()):
                # the Relu6 on VectorOPKernel8 (u8 in and out), its input in its output's format
                t.dma, t.u8 = r.output.dma, True
                t.exp = None if r.output.exp is None else np.asarray(r.output.exp).copy()
                t.chexp = None if r.output.chexp is None else np.asarray(r.output.chexp).copy()
                split += 1
                continue
            sn.act8 = "relu" if r.op_code == OP_RELU else "relu6"
            acts += 1
        sn.output = r.output
        if type(sn) is not ScheduledNode:
            sn.fused8 = getattr(sn, "fused8", []) + [r.onnx_node]
        removed.add(rd[0])
    if removed:
        nodes[:] = [sn for pos, sn in enumerate(nodes) if pos not in removed]
        for idx, sn in enumerate(nodes):
            sn.index = idx
    return {"acts": acts, "relu6_on_vop": split}


def gemm_convs(model, meta: dict) -> int:
    """The 8-bit platform has no MatmulKernel8 (INT8_PLAN §11.9): a Gemm of ONE int8 row
    (``dma: "i8"``, a CNN's classifier) with a constant B becomes a 1 x kw Conv on the row's
    image — Reshape [1, K] -> [1, K / kw, 1, kw], Conv (weights [M][K / kw][1][kw], the
    Gemm's bias), Reshape [1, M, 1, 1] -> [1, M] — kw the smallest of 1 / 2 / 4 that keeps
    K / kw within ConvKernel8's in_ch.  ConvKernel8 computes the study's Gemm exactly: each
    output's weights per column, the bias at the accumulator's grid.  The new tensors take
    the row's and the output's formats in ``meta`` (axi.numeric).  Returns the count."""
    from onnx import TensorProto, helper, numpy_helper
    from ._conv_hw_config import CONV_MAX_IN_CH
    g = model.graph
    inits = {t.name: t for t in g.initializer}
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(g.value_info) + list(g.input) + list(g.output)}
    dma, exp, u8 = meta.setdefault("dma", {}), meta.setdefault("exp", {}), meta.setdefault("u8", [])
    out, count = [], 0
    for node in g.node:
        a = {x.name: helper.get_attribute_value(x) for x in node.attribute}
        ok = (node.op_type == "Gemm" and dma.get(node.input[0]) == "i8" and node.input[1] in inits
              and not a.get("transA", 0) and abs(a.get("alpha", 1.0) - 1.0) < 1e-6
              and abs(a.get("beta", 1.0) - 1.0) < 1e-6 and shapes.get(node.input[0], [0])[0] == 1
              and len(shapes.get(node.input[0], [])) == 2)
        B = weight_store.to_array(inits[node.input[1]]).astype(np.float32) if ok else None
        if ok:
            B = B.T if a.get("transB", 0) else B
            K, M = B.shape
            kw = next((k for k in (1, 2, 4) if K % k == 0 and K // k <= CONV_MAX_IN_CH), None)
            ok = kw is not None
        if not ok:
            out.append(node)
            continue
        A, Y = node.input[0], node.output[0]
        tag = f"{Y}__conv8"
        x4, y4, wn = f"{tag}_x", f"{tag}_y", f"{tag}_w"
        g.initializer.extend([
            numpy_helper.from_array(np.ascontiguousarray(B.T.reshape(M, K // kw, 1, kw)), wn),
            numpy_helper.from_array(np.array([1, K // kw, 1, kw], np.int64), f"{tag}_xs"),
            numpy_helper.from_array(np.array([1, M], np.int64), f"{tag}_ys")])
        g.value_info.extend([helper.make_tensor_value_info(x4, TensorProto.FLOAT, [1, K // kw, 1, kw]),
                             helper.make_tensor_value_info(y4, TensorProto.FLOAT, [1, M, 1, 1])])
        bias = [node.input[2]] if len(node.input) > 2 and node.input[2] else []
        out += [helper.make_node("Reshape", [A, f"{tag}_xs"], [x4], name=f"{tag}_rx"),
                helper.make_node("Conv", [x4, wn] + bias, [y4], kernel_shape=[1, kw], strides=[1, kw],
                                 name=node.name or tag),
                helper.make_node("Reshape", [y4, f"{tag}_ys"], [Y], name=f"{tag}_ry")]
        for src, dst in ((A, x4), (Y, y4)):
            if src in exp:
                exp[dst] = exp[src]
            if src in dma:
                dma[dst] = dma[src]
            if src in u8:
                u8.append(dst)
        count += 1
    if count:
        del g.node[:]
        g.node.extend(out)
    return count


def s2d_formats(nodes) -> None:
    """A SpaceToDepth (the stem rewrite's, OnnxGraph s2d_stem) of an int8 or an exponent
    tensor (the study's int16 input, ``in16``) writes its input's format: a reorder.  Its
    output is the rewrite's own tensor, which the study's formats do not name."""
    from .nodes import SpaceToDepthNode
    for sn in nodes:
        if not isinstance(sn, SpaceToDepthNode) or (sn.inputs[0].dma != "i8" and sn.inputs[0].exp is None):
            continue
        x, y = sn.inputs[0], sn.output
        if not _unannotated(y) and (y.dma, y.u8, np.asarray(y.exp).tolist()) != (
                x.dma, x.u8, np.asarray(x.exp).tolist()):
            raise Fuse8Error(f"SpaceToDepth '{sn.onnx_node.name or y.onnx_name}': its output must keep "
                             f"the int8 input's format")
        y.dma, y.u8, y.exp = x.dma, x.u8, None if x.exp is None else np.asarray(x.exp).copy()


def check_u8(nodes) -> None:
    """Refuse every node that touches an unsigned int8 tensor without handling it."""
    from .host_nodes import ConcatNode, _CopyNode
    from .nodes import ReshapeNode, SpaceToDepthNode
    for sn in nodes:
        ts = list(getattr(sn, "inputs", [])) + [sn.output]
        if not any(getattr(t, "u8", False) for t in ts):
            continue
        name = sn.onnx_node.name or sn.output.onnx_name
        if isinstance(sn, (ConcatNode, _CopyNode)):              # raw copies (host_nodes._i8 checks)
            if any(t.u8 != sn.output.u8 or t.dma != sn.output.dma for t in sn.inputs):
                raise Fuse8Error(f"{sn.onnx_node.op_type} '{name}': a copy of unsigned int8 tensors "
                                 f"keeps their one format")
            continue
        if isinstance(sn, (ReshapeNode, SpaceToDepthNode)):
            a, b = sn.inputs[0], sn.output
            if a.u8 != b.u8 or a.dma != b.dma:
                raise Fuse8Error(f"{sn.onnx_node.op_type} '{name}': '{a.onnx_name}' and '{b.onnx_name}' "
                                 f"must both be unsigned int8 tensors")
            continue
        if not getattr(sn, "k8", False) or not getattr(sn, "u8_ok", False):
            raise Fuse8Error(f"{sn.onnx_node.op_type} '{name}': reads or writes an unsigned int8 tensor "
                             f"(u8), which only ConvKernel8, the int8 modes of "
                             f"VectorOPKernel8 / PoolingKernel8 handle")


__all__ = ("fuse", "check_u8", "Fuse8Error")
