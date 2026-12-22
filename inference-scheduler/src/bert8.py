# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""BERT-SQuAD (bertsquad-12) on the 8-bit platform (platforms/kv260_i8.json;
doc/plans/INT8_PLAN.md §11.11 step 5): ``rewrite`` turns the ONNX graph into the 8-bit
library's — W8A16 linears and Piper's 8-bit attention — and ``BertMaskLen`` is its one
new host op.  The specification is demo/bert_squad/scripts/bert_study.py's policy
``sched+vsmx+iln+w8`` (``+eb``: ``sched+vsmx+iln+w8eb``) with the formats of its
``w8_calibrate`` (``--save-formats``; demo/bert_squad/bertsquad-12_w8_formats.json).

What changes against the int16 graph (everything else — the embeddings, the residual
adds, the LayerNorms on the row-ops unit, the GELUs on VectorOPKernel's activation unit
— is the int16 design's, Q8.8):

* every Gemm becomes MatMul (+ the bias Add): the scheduler's P4 on ConvKernel8 (int8
  weights per output column, the Q8.8 input read as int16: src/matmul_conv8.py), its
  output rne to Q8.8 — or, ``eb``, the input rounded into int8 blocks of 32 on load
  (``axi.numeric`` ``ablk``, kernels.conv.w16blk); the q / k / v projections lose their
  bias Add to the attention prep;
* the OneHot x token-type MatMul becomes a Gather of the table's rows (the same Q8.8
  values: one-hot rows select);
* each layer's attention is Piper's 8-bit encoder's (src/piper.py ``i8``): VitAttnPrep
  ``i8`` (RowOpsKernel8: q + bq at f_q into the int16 q image, K and V + their biases into
  int8 caches at the per-head k8 / v8), per head LlmAttnScores ``i8`` (W8A16 q.K^T at
  f_l - 3: the 1/sqrt(64) as an exponent, keys-major), TtsAttnSoftmax ``vsmx`` (the
  softmax unit's column mode over the n valid keys, the logits read at f_l, P at 2^-14),
  LlmAttnPV ``i8`` (W8A16 P.V at f_o) written through ConvKernel8's y channel pattern
  into the merged [T][768] (LlmAttnMerge) — the o projection's int16 input at f_o;
* the additive mask's subgraph goes: BertMaskLen counts the mask's ones (n), the
  softmax unit masks the keys j >= n.  The mask must be a prefix (ones, then zeros), as
  every SQuAD feature's is (squad_text pads after the last [SEP]).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import onnx
from onnx import TensorProto
from onnx import helper as oh
from onnx import numpy_helper as nph

from . import numeric
from . import weight_store
from .host_nodes import HostContext
from .llm_nodes import LLM_DOMAIN, LlmNode, _llm_inputs, _require, _resolve

H, HD, D = 12, 64, 768
P_EXP = 14                      # P's exponent (the softmax unit's output; P.V's int16 conv weights)
KEY_QUANTUM = 16


class Bert8Error(ValueError):
    pass


# ------------------------------------------------------------------ #
# BertMaskLen                                                          #
# ------------------------------------------------------------------ #

@dataclass
class BertMaskLenNode(LlmNode):
    """input_mask [1][T] (raw int16, a DMA graph input) -> n [1] (i32 host): the count of
    its non-zero elements — the valid length of a prefix mask."""
    T: int = 1

    @classmethod
    def from_onnx_node(cls, node, tensors, index, align_elems, ctx: HostContext):
        (m,) = _llm_inputs(node, tensors)
        y = _resolve(tensors, node.output[0], node)
        sn = cls(onnx_node=node, inputs=[m], output=y, index=index, align_elems=align_elems,
                 F=ctx.frac_bits, T=m.numel)
        sn._want(m, None, "mask")
        sn._want(y, "i32", "output")
        _require(m.is_int, node, "mask: an integer tensor")
        _require(y.numel == 1, node, "output [1]")
        return sn

    def describe(self):
        return f"the valid length of a {self.T}-element mask"

    def c_call(self, ins, out, scratch, direct, dtype):
        return [f"{{ int32_t _c = 0; for (unsigned _i = 0; _i < {self.T}u; _i++) _c += ({ins[0]}[_i] != 0); "
                f"{out}[0] = _c; }}"]

    def reference(self, ins, dtype):
        return np.array([float(np.count_nonzero(np.asarray(ins[0]).reshape(-1)))])


BERT8_OP_FACTORIES = {"BertMaskLen": BertMaskLenNode.from_onnx_node}


# ------------------------------------------------------------------ #
# The rewrite                                                          #
# ------------------------------------------------------------------ #

def load_formats(path) -> dict:
    """The formats JSON of bert_study.py --save-formats (per layer q / l / o, k8 / v8 per head)."""
    d = json.load(open(path))
    if int(d.get("version", 0)) != 1 or int(d.get("p_exp", P_EXP)) != P_EXP:
        raise Bert8Error(f"{path}: not a version-1 formats file with P at 2^-{P_EXP}")
    return d


def _attrs(n) -> dict:
    return {a.name: oh.get_attribute_value(a) for a in n.attribute}


def rewrite(model: onnx.ModelProto, formats: dict, eb: bool = False) -> onnx.ModelProto:
    """The 8-bit library's graph of bertsquad-12 (a copy; see the module docstring)."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    g = m.graph
    lays = formats["layers"]
    nodes: List[onnx.NodeProto] = list(g.node)
    prod = {o: n for n in nodes for o in n.output}
    inits = {t.name: t for t in g.initializer}
    T = next(int(i.type.tensor_type.shape.dim[-1].dim_value) for i in g.input if i.name == "input_mask:0")
    if T % KEY_QUANTUM or T > 1024:
        raise Bert8Error(f"sequence {T}: a multiple of {KEY_QUANTUM} up to 1024")
    meta = numeric.empty()
    vi: Dict[str, onnx.ValueInfoProto] = {}

    def t(name, shape, elem=TensorProto.FLOAT, exp=None, host=None, dma=None, state=False):
        vi[name] = oh.make_tensor_value_info(name, elem, list(shape))
        if exp is not None:
            meta["exp"][name] = exp
        if host:
            meta["host"][name] = host
        if dma:
            meta.setdefault("dma", {})[name] = dma
        if state:
            meta["state"].append(name)
        return name

    def zeros(name, shape):
        g.initializer.append(nph.from_array(np.zeros(shape, np.float32), name))

    drop = set()
    new: Dict[str, List[onnx.NodeProto]] = {}           # inserted before the keyed node's position
    after: Dict[str, List[onnx.NodeProto]] = {}

    # the token type: OneHot x table -> Gather (the same Q8.8 rows)
    mm = next(n for n in nodes if n.op_type == "MatMul" and n.name == "bert/embeddings/MatMul")
    oneh = prod[mm.input[0]]
    if oneh.op_type != "OneHot":
        raise Bert8Error("bert/embeddings/MatMul: not a OneHot x token-type MatMul")
    drop |= {id(mm), id(oneh)}
    new[mm.output[0]] = [oh.make_node("Gather", [mm.input[1], oneh.input[0]], [mm.output[0]],
                                      name="bert/embeddings/token_type_gather", axis=0)]

    # the additive mask's subgraph -> n
    mask_nodes = [n for n in nodes if n.name in ("bert/encoder/Reshape", "bert/encoder/Cast", "bert/encoder/mul")
                  or re.search(r"attention/self/(ExpandDims|sub|mul_1)$", n.name)]
    if len(mask_nodes) != 6:
        raise Bert8Error(f"the mask subgraph: {len(mask_nodes)} nodes, 6 expected")
    drop |= {id(n) for n in mask_nodes}
    nv = t("bert8/n", [1], TensorProto.INT32, host="i32")
    first_gemm = next(n for n in nodes if n.op_type == "Gemm")
    new.setdefault(first_gemm.output[0], []).append(
        oh.make_node("BertMaskLen", ["input_mask:0"], [nv], name="bert8/mask_len", domain=LLM_DOMAIN))

    # the shared int8 caches and the prep's staging rows (Piper's encoder: src/piper.py i8)
    kc = t("bert8/kc", [T, D], exp=0, dma="i8", state=True)
    vc = t("bert8/vc", [T, D], exp=0, dma="i8", state=True)
    qs = t("bert8/qs", [T, D], exp=0, state=True)
    vs = t("bert8/vs", [T, D], exp=0, state=True)
    for c in (kc, vc, qs, vs):
        zeros(c, (T, D))
    meta["layout"][kc] = [H, HD]
    meta["layout"][vc] = [H, HD]

    ablk = []
    common = dict(num_heads=H, num_kv_heads=H, head_dim=HD, key_quantum=KEY_QUANTUM)
    for n in nodes:
        if n.op_type != "Gemm":
            continue
        a = _attrs(n)
        if (a.get("alpha", 1.0), a.get("beta", 1.0), a.get("transA", 0), a.get("transB", 0)) != (1.0, 1.0, 0, 0) \
                or n.input[1] not in inits or len(n.input) < 3 or n.input[2] not in inits:
            raise Bert8Error(f"Gemm -> {n.output[0]}: not a plain dense layer (alpha = beta = 1, no transposes, "
                             f"constant weights and bias)")
        drop.add(id(n))
        out = n.output[0]
        y0 = out + "__mm"
        m_ = int(weight_store.to_array(inits[n.input[1]]).shape[1])
        qkv = re.search(r"/(layer_\d+)/attention/self/(query|key|value)/BiasAdd:0$", out)
        if qkv:                         # the bias goes to the prep; q at f_q, k / v Q8.8
            fy = int(lays[qkv.group(1)]["q"]) if qkv.group(2) == "query" else 8
            new.setdefault(out, []).append(
                oh.make_node("MatMul", [n.input[0], n.input[1]], [y0], name=out.replace(":0", "") + "/mm"))
            t(y0, [T, m_], exp=fy)
        elif m_ % 8:                    # the span head (2 columns): padded to 8, the 2 sliced back
            mp = -(-m_ // 8) * 8
            w = weight_store.to_array(inits[n.input[1]]).astype(np.float32)
            b = weight_store.to_array(inits[n.input[2]]).astype(np.float32).reshape(-1)
            wp, bp, yp = n.input[1] + "__pad", n.input[2] + "__pad", out + "__pad"
            g.initializer.extend([nph.from_array(np.pad(w, ((0, 0), (0, mp - m_))), wp),
                                  nph.from_array(np.pad(b, (0, mp - m_)), bp)])
            for c, v in (("starts", 0), ("ends", m_), ("axes", 1)):
                g.initializer.append(nph.from_array(np.array([v], np.int64), f"{out}__{c}"))
            t(y0, [T, mp])
            t(yp, [T, mp])
            new.setdefault(out, []).extend([
                oh.make_node("MatMul", [n.input[0], wp], [y0], name=out.replace(":0", "") + "/mm"),
                oh.make_node("Add", [y0, bp], [yp], name=out.replace(":0", "") + "/bias"),
                oh.make_node("Slice", [yp, f"{out}__starts", f"{out}__ends", f"{out}__axes"], [out],
                             name=out.replace(":0", "") + "/slice")])
        else:
            new.setdefault(out, []).extend([
                oh.make_node("MatMul", [n.input[0], n.input[1]], [y0], name=out.replace(":0", "") + "/mm"),
                oh.make_node("Add", [y0, n.input[2]], [out], name=out.replace(":0", "") + "/bias")])
        ablk.append(y0)
    for i in range(12):
        lay = f"layer_{i}"
        pre = f"bert/encoder/{lay}/attention/self/"
        f = lays[lay]
        fq, fl, fo = int(f["q"]), int(f["l"]), int(f["o"])
        fk8 = [int(v) for v in f["k8"]]
        fv8 = [int(v) for v in f["v8"]]
        block = [n for n in nodes if n.name.startswith(pre) and n.op_type != "Gemm"
                 and not re.search(r"attention/self/(ExpandDims|sub|mul_1)$", n.name)]
        names = {n.name[len(pre):] for n in block}
        want = {"Reshape", "transpose", "Reshape_1", "Reshape_2", "transpose_2", "MatMul", "Mul", "add",
                "Softmax", "MatMul_1", "transpose_3", "Reshape_3"}
        if not want <= names or len(names - want) != 1 or not next(iter(names - want)).startswith("MatMul__"):
            raise Bert8Error(f"{pre}: an unexpected attention block {sorted(names)}")
        drop |= {id(n) for n in block}
        q0, k0, v0 = (pre + c + "/BiasAdd:0__mm" for c in ("query", "key", "value"))
        bq, bk, bv = (pre + c + "/bias:0" for c in ("query", "key", "value"))
        qx = t(pre + "bert8/qx", [H, HD, T], exp=0)
        ops = [oh.make_node("VitAttnPrep", [q0, k0, v0, kc, vc, bq, bk, bv, qs, vs], [qx], name=pre + "bert8/prep",
                            domain=LLM_DOMAIN, num_heads=H, head_dim=HD, qk_kw=1, q_exp=[fq] * H, k_exp=fk8,
                            v_exp=[int(v) for v in np.repeat(fv8, HD)], rowops=1, i8=1)]
        o = []
        for h in range(H):
            s = t(pre + f"bert8/s{h}", [T, T], exp=0)
            p = t(pre + f"bert8/p{h}", [T, T], exp=0)
            o.append(t(pre + f"bert8/o{h}", [T, HD], exp=fo))
            ops += [oh.make_node("LlmAttnScores", [kc, qx], [s], name=pre + f"bert8/qk{h}", domain=LLM_DOMAIN,
                                 group=h, qk_kw=1, i8=1, q_exp=[fq], k8_exp=fk8[h], s_exp=[fl - 3], **common),
                    oh.make_node("TtsAttnSoftmax", [s, nv], [p], name=pre + f"bert8/softmax{h}", domain=LLM_DOMAIN,
                                 vsmx=1, s_exp=[fl], p_exp=[P_EXP]),
                    oh.make_node("LlmAttnPV", [p, vc], [o[-1]], name=pre + f"bert8/pv{h}", domain=LLM_DOMAIN,
                                 group=h, i8=1, p_exp=P_EXP, v8_exp=fv8[h], o_exp=fo, **common)]
        att = pre + "Reshape_3:0"
        t(att, [T, D], exp=fo)
        ops.append(oh.make_node("LlmAttnMerge", o, [att], name=pre + "bert8/merge", domain=LLM_DOMAIN,
                                num_heads=H, num_kv_heads=H, head_dim=HD))
        pos = {n.output[0]: j for j, n in enumerate(nodes)}
        last = max((pre + c + "/BiasAdd:0" for c in ("query", "key", "value")), key=pos.__getitem__)
        after[last] = ops                              # after the last of the three projections
    order = []
    for n in nodes:
        key = n.output[0]
        order += new.get(key, [])
        if id(n) not in drop:
            order.append(n)
        order += after.get(key, [])
    _topo_check(order, g)
    del g.node[:]
    g.node.extend(order)
    live = {x for n in order for x in list(n.input) + list(n.output)}
    keep_vi = [v for v in g.value_info if v.name in live and v.name not in vi]
    del g.value_info[:]
    g.value_info.extend(keep_vi + list(vi.values()))
    used = {x for n in order for x in n.input}
    keep_init = [x for x in g.initializer if x.name in used]
    del g.initializer[:]
    g.initializer.extend(keep_init)
    if eb:
        meta["ablk"] = ablk
    del m.opset_import[:]
    m.opset_import.extend([oh.make_opsetid("", 12), oh.make_opsetid(LLM_DOMAIN, 1)])
    keep = [(p.key, p.value) for p in m.metadata_props if p.key != numeric.METADATA_KEY]
    del m.metadata_props[:]
    for k, v in keep:
        m.metadata_props.add(key=k, value=v)
    m.metadata_props.add(key=numeric.METADATA_KEY, value=numeric.to_metadata(meta))
    m.metadata_props.add(key="axi.bert8", value=json.dumps({"eb": bool(eb), "p_exp": P_EXP,
                                                             "calib_examples": formats.get("calib_examples")}))
    return m


def _topo_check(order, g) -> None:
    """Every node's inputs are graph inputs, initializers or earlier outputs."""
    have = {i.name for i in g.input} | {x.name for x in g.initializer} | {""}
    for n in order:
        miss = [x for x in n.input if x not in have]
        if miss:
            raise Bert8Error(f"node {n.name or n.output[0]}: inputs {miss} not produced before it")
        have |= set(n.output)


def info(model: onnx.ModelProto) -> Optional[dict]:
    """The rewrite's record (axi.bert8), or None for another model."""
    for p in model.metadata_props:
        if p.key == "axi.bert8":
            return json.loads(p.value)
    return None


__all__ = ("BertMaskLenNode", "BERT8_OP_FACTORIES", "rewrite", "load_formats", "info", "Bert8Error", "P_EXP")
