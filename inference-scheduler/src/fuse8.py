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
  * a constant row added to a MatMul's output (an ONNX Gemm's bias, which the
    scheduler decomposes into MatMul + Add) into the MatMul (``MatmulNode.mm8_bias``):
    MatmulKernel8 adds it in the accumulator, from its column records;
  * a Relu / Clip(0, 6) after an element-wise VectorOP node into it (``act``, as
    ``OnnxGraph(fuse_act=True)`` does): VectorOPKernel8's int8 mode clamps.
Only an unannotated intermediate (no ``dma`` kind, no exponent) is folded, into an
annotated output — int8 for an activation, any format for a bias: the study's
formats name the fused node's output, not the tensor before it.

``check_u8`` refuses a node that reads or writes an unsigned int8 tensor (``u8``,
stored as u - 128) unless it handles the offset: ConvKernel8, MatmulKernel8 and
VectorOPKernel8's / PoolingKernel8's int8 modes (their ``k8``), and a Reshape-class
alias between two tensors of the same format.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .nodes import ACT_NONE, ACT_RELU, ACT_RELU6, ACTIVATION_OPS, OP_ADD, OP_RELU, OP_RELU6, SchedulerError


class Fuse8Error(SchedulerError):
    pass


def _unannotated(t) -> bool:
    return t.dma is None and t.exp is None and t.chexp is None and not t.is_host and not t.is_state


def fuse(nodes: list, graph_outputs) -> Dict[str, int]:
    """Fold the activations into Convs and the bias rows into MatMuls (module
    docstring).  Returns the counts; ``nodes`` is renumbered in place."""
    from .nodes import ConvNode, MatmulNode, ScheduledNode
    outs = set(graph_outputs)
    readers: Dict[str, List[int]] = {}
    for pos, sn in enumerate(nodes):
        for t in sn.inputs:
            readers.setdefault(t.onnx_name, []).append(pos)
    removed = set()
    acts = biases = split = 0
    for sn in nodes:
        if not (isinstance(sn, (ConvNode, MatmulNode))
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
        if r.output.dma != "i8" and not (isinstance(sn, MatmulNode) and r.output.exp is not None):
            continue                                     # not the study's annotated output
        if type(sn) is ScheduledNode:
            if r.fusable_act not in (ACT_RELU, ACT_RELU6) or r.inputs[0] is not t:
                continue
            sn.act, sn.alpha = r.fusable_act, r.alpha
            sn.fused_nodes.append(r.onnx_node)
            acts += 1
        elif isinstance(sn, ConvNode):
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
        else:
            if r.op_code != OP_ADD or r.arity != 2:
                continue
            c = r.inputs[1] if r.inputs[0] is t else r.inputs[0]
            if c is t or c.data is None or c.numel != sn.m or int(np.prod(c.shape[:-1] or [1])) != 1:
                continue
            sn.mm8_bias = np.asarray(c.data, np.float64).reshape(-1).copy()
            biases += 1
        sn.output = r.output
        if type(sn) is not ScheduledNode:
            sn.fused8 = getattr(sn, "fused8", []) + [r.onnx_node]
        removed.add(rd[0])
    if removed:
        nodes[:] = [sn for pos, sn in enumerate(nodes) if pos not in removed]
        for idx, sn in enumerate(nodes):
            sn.index = idx
    return {"acts": acts, "biases": biases, "relu6_on_vop": split}


def s2d_formats(nodes) -> None:
    """An int8 SpaceToDepth (the stem rewrite's, OnnxGraph s2d_stem) writes its input's
    format: a reorder of bytes.  Its output is the rewrite's own tensor, which the
    study's formats do not name."""
    from .nodes import SpaceToDepthNode
    for sn in nodes:
        if not isinstance(sn, SpaceToDepthNode) or sn.inputs[0].dma != "i8":
            continue
        x, y = sn.inputs[0], sn.output
        if not _unannotated(y) and (y.dma, y.u8, np.asarray(y.exp).tolist()) != (
                x.dma, x.u8, np.asarray(x.exp).tolist()):
            raise Fuse8Error(f"SpaceToDepth '{sn.onnx_node.name or y.onnx_name}': its output must keep "
                             f"the int8 input's format")
        y.dma, y.u8, y.exp = x.dma, x.u8, None if x.exp is None else np.asarray(x.exp).copy()


def check_u8(nodes) -> None:
    """Refuse every node that touches an unsigned int8 tensor without handling it."""
    from .nodes import ReshapeNode, SpaceToDepthNode
    for sn in nodes:
        ts = list(getattr(sn, "inputs", [])) + [sn.output]
        if not any(getattr(t, "u8", False) for t in ts):
            continue
        name = sn.onnx_node.name or sn.output.onnx_name
        if isinstance(sn, (ReshapeNode, SpaceToDepthNode)):
            a, b = sn.inputs[0], sn.output
            if a.u8 != b.u8 or a.dma != b.dma:
                raise Fuse8Error(f"{sn.onnx_node.op_type} '{name}': '{a.onnx_name}' and '{b.onnx_name}' "
                                 f"must both be unsigned int8 tensors")
            continue
        if not getattr(sn, "k8", False) or not getattr(sn, "u8_ok", False):
            raise Fuse8Error(f"{sn.onnx_node.op_type} '{name}': reads or writes an unsigned int8 tensor "
                             f"(u8), which only ConvKernel8, MatmulKernel8 and the int8 modes of "
                             f"VectorOPKernel8 / PoolingKernel8 handle")


__all__ = ("fuse", "check_u8", "Fuse8Error")
