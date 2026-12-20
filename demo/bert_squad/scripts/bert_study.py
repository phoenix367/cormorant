#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""BERT-SQuAD numeric feasibility study for the KV260 ap_fixed<16,8> datapath.

Runs bertsquad-12 three ways on SQuAD 1.1 dev examples that fit one 256-token
window:
  float   — numpy interpreter in float32 (validated against onnxruntime)
  q88     — hardware emulation: every tensor that would live in DDR is
            ap_fixed<16,8>; kernel ops (MatMul/Gemm, elementwise Add/Mul) take
            Q8.8 inputs, accumulate exactly, floor + saturate on output (AP_TRN,
            AP_SAT); host CPU regions (embeddings, LayerNorm, GELU, Softmax, mask
            prep) compute in float and round-to-nearest + saturate on output.
  sched   — the partition the phase-1 inference scheduler generates (host
            regions: fused LayerNorm / GELU, Softmax, Gather / OneHot / Cast;
            the word-embedding table is Q8.8 in DDR; everything else on the
            kernels).  bert_sched_check.py compares it bit for bit with the
            scheduler's own simulation.
  variants selected with --policies (see POLS in main()).
  i8      — (policy ...+i8) the 8-bit configuration (doc/plans/INT8_PLAN.md
            §9.10; inference-scheduler/src/int8_spec.py): the dense layers'
            weights int8 per output column, their inputs int8 in blocks of 32
            rounded from the Q8.8 tensors at a calibrated base, the bias in the
            accumulator; q / K / V int8 static per head (the least-error
            exponents), P int8 in blocks of 32 keys at 2^-6 from the softmax
            unit's 2^-14; every kernel output rne to Q8.8 (the residual stream
            and the LayerNorms stay Q8.8).  Calibrated on --calib examples
            outside the evaluation set.
  w8      — (policy ...+w8, ...+w8eb) the 8-bit library (INT8_PLAN §11.11 step 5;
            inference-scheduler/src/bert8.py, the specification of its graph):
            the dense layers W8A16 (int8 weights per output column, the Q8.8
            input as is, or with +eb rounded into int8 blocks of 32 on load),
            rne to Q8.8; the attention of Piper's 8-bit encoder — q at the
            layer's f_q, K / V int8 per head with their biases, q.K^T at
            f_l - 3, the softmax unit over the mask's n valid keys (P at 2^-14),
            P.V at f_o into the o projection.  w8_calibrate's formats
            (--save-formats FILE [--calibrate-only] writes them, --formats FILE
            reads them; demo/bert_squad/bertsquad-12_w8_formats.json).

Assets (not in git): demo/bert_squad/assets/vocab.txt (bert-base-uncased) and
dev-v1.1.json (SQuAD 1.1 dev).  Run with inference-scheduler/.venv/bin/python.
Reports EM/F1 vs ground truth, agreement with float, per-tensor ranges.
"""
import argparse, collections, json, math, re, sys, time
import numpy as np
import onnx
from onnx import numpy_helper

import os
import fetch_assets
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HERE = str(fetch_assets.default_assets_dir())                      # vocab.txt, dev-v1.1.json
MODEL = str(fetch_assets.default_model_path())                     # downloaded by fetch_assets.ensure

# ----------------------------------------------------------------- text side
# Tokenizer, SQuAD features, span decoding and metrics live in the stdlib-only
# squad_text.py (shared with the KV260 chat server); re-exported here so that
# bert_study.Tokenizer / build_feature / best_span / em / f1 keep working.
_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
import squad_text  # noqa: E402
from squad_text import (Tokenizer, _is_ctrl, _is_punct, _is_ws, _norm,  # noqa: E402,F401
                        best_span, em, f1, whitespace_tokens)

SEQ = squad_text.SEQ


def build_feature(tok, question, context):
    """squad_text.build_feature with ids / seg / mask as int64 [1, SEQ]
    arrays (the ONNX feeds); None when question + context need more than
    one window."""
    f = squad_text.build_feature(tok, question, context, SEQ)
    if f is None:
        return None
    return dict(f, ids=np.array([f["ids"]], np.int64), seg=np.array([f["seg"]], np.int64),
                mask=np.array([f["mask"]], np.int64))

# ----------------------------------------------------------------- quantisers
FRAC = 8
LO, HI = -32768, 32767

def q_trn(x):   # kernel output: AP_TRN (floor) + AP_SAT
    return np.clip(np.floor(np.asarray(x, np.float64) * 256.0), LO, HI) / 256.0

def q_rnd(x):   # host CPU write-back / weight encoding: round + saturate
    return np.clip(np.round(np.asarray(x, np.float64) * 256.0), LO, HI) / 256.0

# ----------------------------------------------------------------- regions
def region_of_sched(n):
    """Partition of the phase-1 inference scheduler (policy "sched"), derived
    independently from the ONNX graph: host CPU regions compute in float and
    round half-to-even + saturate on write-back — the fused LayerNorm and
    GELU subgraphs, Softmax, and the Gather / OneHot / Cast host ops; every
    other arithmetic op (Gemm = MatMul + bias Add, MatMul incl. the
    OneHot x token-type MatMul, embedding / residual / mask Adds, the mask
    Sub / Mul incl. ones x mask, the 1/8 scale Mul) runs on the PL kernels
    (floor + saturate); Reshape / Transpose / Split / Squeeze / Identity move
    data without changing it."""
    name, op = n.name, n.op_type
    if "/LayerNorm/" in name:
        return "cpu:ln:" + name.split("/LayerNorm/")[0]
    if "/intermediate/dense/" in name and op != "Gemm":
        return "cpu:gelu:" + name.split("/intermediate/dense/")[0]
    if op in ("Softmax", "Gather", "OneHot", "Cast"):
        return f"cpu:{op.lower()}:" + name
    if op in ("Identity", "Split", "Squeeze", "Unsqueeze", "Reshape", "Transpose"):
        return "move"
    return "kernel"


def region_of(n, pol):
    name, op = n.name, n.op_type
    if pol.get("sched"):
        return region_of_sched(n)
    if name.startswith("bert/embeddings/"):
        return "cpu:emb"
    if "/LayerNorm/" in name:
        return "cpu:ln:" + name.split("/LayerNorm/")[0]
    if pol.get("fuse_residual_ln") and op == "Add" and re.search(r"layer_\d+/(attention/output|output)/add$", name):
        return "cpu:ln:" + name.rsplit("/add", 1)[0]
    if pol.get("fuse_mask_softmax") and op in ("Add", "Mul") and re.search(r"attention/self/(add|Mul)$", name):
        return "cpu:softmax:" + name.rsplit("/", 1)[0]
    if "/intermediate/dense/" in name and op != "Gemm":
        return "cpu:gelu:" + name.split("/intermediate/dense/")[0]
    if op == "Softmax":
        return "cpu:softmax:" + name.rsplit("/", 1)[0]
    if name in ("bert/encoder/Reshape", "bert/encoder/Cast", "bert/encoder/mul") or \
       name.endswith("attention/self/ExpandDims") or name.endswith("attention/self/sub") or \
       name.endswith("attention/self/mul_1"):
        return "cpu:mask"
    if op in ("Identity", "Cast", "Split", "Squeeze", "Unsqueeze", "Reshape", "Transpose"):
        return "move"          # value-preserving data movement
    return "kernel"            # Gemm, MatMul, Add, Mul, Sub on the PL kernels

# ----------------------------------------------------------------- interpreter
_libm_tanh = np.vectorize(math.tanh, otypes=[np.float64])
_libm_exp = np.vectorize(math.exp, otypes=[np.float64])


class Bert:
    def __init__(self, path, pol=None, base=None, i8fmt=None):
        pol = pol or {}
        self.pol = pol
        self.i8 = bool(pol.get("i8"))
        self.w8 = bool(pol.get("w8"))                 # the 8-bit platform's W8A16 library (Bert._gemm_w8)
        self.i8fmt = i8fmt or {}
        if base is None:
            m = onnx.load(path)
            self.g = m.graph
            self.init0 = {t.name: numpy_helper.to_array(t) for t in self.g.initializer}
            self.nodes = list(self.g.node)
        else:
            self.g, self.init0, self.nodes = base.g, base.init0, base.nodes
        self.init = dict(self.init0)
        if pol.get("fold_qscale"):
            for k in list(self.init):
                if re.search(r"attention/self/query/(kernel|bias):0$", k):
                    self.init[k] = self.init[k] * np.float32(0.125)
            for n in self.nodes:
                if re.search(r"attention/self/Mul$", n.name):
                    self.init[n.input[1]] = np.float32(1.0)
        self.region = {id(n): region_of(n, pol) for n in self.nodes}
        consumers = collections.defaultdict(list)
        for n in self.nodes:
            for i in n.input: consumers[i].append(n)
        self.consumers = consumers
        self.outputs = {o.name for o in self.g.output}
        # constants read by PL kernels are Data_t weights; host-CPU regions keep float parameters
        kernel_inputs = {i for n in self.nodes if self.region[id(n)] == "kernel" for i in n.input}
        if pol.get("sched"):
            # the scheduler keeps the word-embedding table in DDR as Data_t (Q8.8);
            # the host Gather copies its rows
            kernel_inputs |= {n.input[0] for n in self.nodes if n.op_type == "Gather"}
        mm_weights = {n.input[1] for n in self.nodes if n.op_type in ("Gemm", "MatMul") and n.input[1] in self.init}
        def qw(k, v):
            if v.dtype.kind != "f" or k not in kernel_inputs:
                return v
            if pol.get("float_weights") and k in mm_weights:
                return v.astype(np.float64)
            if pol.get("w_shift") and k in mm_weights and v.ndim == 2:
                sh = int(np.clip(np.floor(np.log2(127.99 / max(np.abs(v).max(), 1e-9))), 0, 7))
                sc = 256.0 * (1 << sh)
                return np.clip(np.round(v.astype(np.float64) * sc), LO, HI) / sc
            return q_rnd(v)
        self.qinit = {k: qw(k, v) for k, v in self.init.items()}
        self.prod = {o: n for n in self.nodes for o in n.output}
        if self.i8 or self.w8:                        # int8 weights per output column (Gemm B as [K, N])
            s8 = _s8()
            self.wq8 = {}
            for n in self.nodes:
                if n.op_type == "Gemm" and self.region[id(n)] == "kernel":
                    a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
                    B = np.asarray(self.init[n.input[1]], np.float64)
                    self.wq8[n.output[0]] = s8.encode_weights(B.T if a.get("transB", 0) else B, axis=1)

    def run(self, feeds, mode="float", policy=None, stats=None):
        q = mode != "float"
        env = dict(self.qinit if q else self.init)
        env.update(feeds)
        policy = policy or {}
        iln = bool(q and self.pol.get("iln"))
        if iln and not hasattr(self, "_ln_regions"):
            # every "cpu:ln:<prefix>" region (its 12 nodes are contiguous): the entry tensor
            # (the residual add's Q8.8 output), the exit tensor, gamma / beta and eps
            regs = {}
            for n in self.nodes:
                r = self.region[id(n)]
                if r.startswith("cpu:ln:"):
                    regs.setdefault(r, []).append(n)
            self._ln_regions = {}
            for r, ns in regs.items():
                prefix = r[len("cpu:ln:"):]
                eps_node = next(x for x in ns if x.op_type == "Add" and x.input[1] in self.init)
                self._ln_regions[r] = (ns[0].input[0], ns[-1].output[0],
                                       self.init[prefix + "/LayerNorm/gamma:0"].astype(np.float64),
                                       self.init[prefix + "/LayerNorm/beta:0"].astype(np.float64),
                                       float(np.asarray(self.init[eps_node.input[1]]).reshape(-1)[0]))
        ln_done = set()
        w8 = bool(q and self.w8)
        if w8:
            self._e8 = {}                              # tensor -> its exponent where it is not Q8.8
            self._n_valid = mask_len(feeds["input_mask:0"])
        for n in self.nodes:
            a = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
            op = n.op_type
            reg = self.region[id(n)]
            if w8 and ATTN_SKIP.search(n.name):        # computed by the block (_attn_w8)
                continue
            if w8 and op == "Gemm" and n.output[0] in self.wq8:
                env[n.output[0]] = self._gemm_w8(n, [env[i] if i else None for i in n.input], a)
                continue
            if w8 and op == "MatMul" and n.name.endswith("/attention/self/MatMul"):
                pre = n.name[:-len("MatMul")]
                env[pre + "Reshape_3:0"] = self._attn_w8(pre, env)
                continue
            if iln and reg in self._ln_regions:
                if reg not in ln_done:                 # the unit's LayerNorm of the whole region
                    entry, exit_, ga, be, eps = self._ln_regions[reg]
                    x = np.asarray(env[entry], np.float64)
                    x_raw = np.rint(x.reshape(-1, x.shape[-1]) * 256.0).astype(np.int64)
                    y = _rowops().layer_norm(x_raw, 8, ga, be, eps, 8) / 256.0
                    env[exit_] = y.reshape(x.shape)
                    ln_done.add(reg)
                continue
            ins = [env[i] if i else None for i in n.input]
            if op == "Gemm" and q and self.i8 and n.output[0] in self.wq8:
                outs = [self._gemm8(n, ins, a)]
            elif op == "Gemm":
                A, B = ins[0], ins[1]
                if a.get("transA", 0): A = A.T
                if a.get("transB", 0): B = B.T
                if q:
                    acc = np.asarray(A, np.float64) @ np.asarray(B, np.float64)
                    if stats is not None: stats["acc_max"] = max(stats.get("acc_max", 0), float(np.abs(acc).max()))
                    y = q_trn(acc)
                    if len(ins) > 2 and ins[2] is not None:
                        y = q_trn(y + ins[2])          # VectorOP bias add
                else:
                    y = A @ B
                    if len(ins) > 2 and ins[2] is not None: y = y + ins[2]
                outs = [y]
            elif op == "MatMul" and q and reg == "kernel" and self.i8 and n.input[1] not in self.init:
                outs = [self._attn8(n, ins)]
            elif op == "MatMul":
                if q and reg == "kernel":
                    acc = np.matmul(np.asarray(ins[0], np.float64), np.asarray(ins[1], np.float64))
                    if stats is not None: stats["acc_max"] = max(stats.get("acc_max", 0), float(np.abs(acc).max()))
                    outs = [acc]
                else:
                    outs = [np.matmul(ins[0], ins[1])]
            elif op in ("Add", "Sub", "Mul", "Div", "Pow"):
                x, y = ins
                f = {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.divide, "Pow": np.power}[op]
                outs = [f(x, y)]
            elif op == "Sqrt": outs = [np.sqrt(ins[0])]
            elif op == "Reciprocal": outs = [1.0 / ins[0]]
            elif op == "Tanh":
                # policy "sched": the host C calls libm's tanh (numpy's SIMD tanh
                # differs by up to 3 ulp); Python's math module is that libm
                outs = [_libm_tanh(ins[0]) if self.pol.get("sched") else np.tanh(ins[0])]
            elif op == "ReduceMean":
                outs = [np.mean(ins[0], axis=tuple(a["axes"]), keepdims=bool(a.get("keepdims", 1)))]
            elif op == "Softmax" and self.pol.get("vsmx"):
                # VectorOPKernel's row softmax (doc/plans/SOFTMAX_PLAN.md §2.1): Q8.8 in
                # (the masked scores, already scaled), Q8.8 out; the last axis
                x = ins[0]
                raw = np.rint(np.asarray(x, np.float64) * 256.0).astype(np.int64).reshape(-1, x.shape[-1])
                cm, cs = _vsmx().scale_regs(8, 1.0)
                fp = P8_SRC if q and self.i8 else 8      # 8-bit: P at 2^-14 for its blocks
                outs = [(_vsmx().softmax_raw(raw, raw.shape[1], cm, cs, fp) / 2.0 ** fp).reshape(x.shape)]
            elif op == "Softmax":
                x = ins[0]; ax = a.get("axis", 1)
                xm = x - x.max(axis=ax, keepdims=True)
                e = _libm_exp(xm) if self.pol.get("sched") else np.exp(xm)
                outs = [e / e.sum(axis=ax, keepdims=True)]
            elif op == "Reshape":
                shp = [int(s) for s in ins[1]]
                shp = [ins[0].shape[i] if s == 0 else s for i, s in enumerate(shp)]
                outs = [ins[0].reshape(shp)]
            elif op == "Transpose": outs = [np.transpose(ins[0], a["perm"])]
            elif op == "Identity": outs = [ins[0]]
            elif op == "Cast":
                outs = [ins[0].astype({1: np.float32, 7: np.int64, 6: np.int32}[a["to"]])]
            elif op == "Gather": outs = [np.take(ins[0], ins[1], axis=a.get("axis", 0))]
            elif op == "OneHot":
                idx, depth, vals = ins; depth = int(np.asarray(depth).reshape(-1)[0])
                oh = (idx[..., None] == np.arange(depth)).astype(np.float32)
                outs = [oh * (vals[1] - vals[0]) + vals[0]]
            elif op == "Squeeze": outs = [np.squeeze(ins[0], axis=tuple(a["axes"]))]
            elif op == "Unsqueeze": outs = [np.expand_dims(ins[0], axis=tuple(a["axes"]))]
            elif op == "Split":
                ax = a.get("axis", 0); sp = a.get("split")
                if sp is None: outs = np.split(ins[0], len(n.output), axis=ax)
                else: outs = np.split(ins[0], np.cumsum(sp)[:-1], axis=ax)
            else:
                raise NotImplementedError(op)
            for name, v in zip(n.output, outs):
                if q and np.asarray(v).dtype.kind == "f":
                    v = self._quantize(n, name, v, reg, policy, stats)
                elif not q and np.asarray(v).dtype.kind == "f":
                    v = np.asarray(v, np.float32)
                env[name] = v
        return env

    def _quantize(self, n, name, v, reg, policy, stats):
        if reg == "move":
            return v
        if self.i8 and n.op_type == "Softmax":          # P at 2^-14: P.V's blocks read it (_attn8)
            return v
        leaves = any(self.region[id(c)] != reg for c in self.consumers.get(name, [])) or name in self.outputs
        if reg.startswith("cpu") and not leaves:
            return np.asarray(v, np.float64)        # stays inside a float host region
        # tensor is written to DDR as Data_t
        if stats is not None:
            if reg.startswith("cpu"):
                key = "cpu:" + reg.split(":")[1]
            else:
                tag = (name.split("/")[-2] + "/" + name.split("/")[-1]) if "/" in name else name
                tag = re.sub(r":0$", "", tag)
                tag = re.sub(r"(query|key|value)/BiasAdd", "qkv/BiasAdd", tag)
                key = f"kernel:{n.op_type}:{tag}"
            s = stats.setdefault(key, [0.0, 0, 0])
            s[0] = max(s[0], float(np.abs(v).max())); s[1] += int((np.abs(v) >= 128).sum()); s[2] += v.size
        scale = float(1 << self.pol.get("p_shift", 0)) if reg.startswith("cpu:softmax") else 1.0
        if reg.startswith("cpu"):
            return q_rnd(v * scale) / scale if scale != 1.0 else q_rnd(v)
        return q_trn(v)

    # ---- the 8-bit configuration
    def _gemm8(self, n, ins, a):
        """A dense layer on the 8-bit kernels: the Q8.8 input rounded to int8 blocks of 32 at its
        calibrated base, int8 weights per output column, the bias in the accumulator, rne to Q8.8."""
        s8 = _s8()
        A = np.asarray(ins[0], np.float64)
        assert not a.get("transA", 0)
        wq, fw = self.wq8[n.output[0]]
        E = int(self.i8fmt[("in", n.input[0])])
        xq, xd = s8.block_round(np.rint(A * 256.0).astype(np.int64), 8 - E)
        acc, g = s8.matmul(xq, E, xd, wq, fw, acc_bits=63)
        if len(ins) > 2 and ins[2] is not None:
            acc = acc + s8.bias_raw(np.asarray(ins[2], np.float64) * a.get("beta", 1.0), g)
        return s8.requant(acc, g, 8, LO, HI) / 256.0

    def _attn8(self, n, ins):
        """q.K^T / P.V on the 8-bit kernels, per head: q int8 [-128, 127], K and V int8 [-127, 127]
        at their least-error exponents (q8 / k8 / v8 of this MatMul), P int8 in blocks of 32 keys at
        2^-6 from 2^-14; the sums exact; rne to Q8.8."""
        s8 = _s8()
        A, B = (np.asarray(x, np.float64) for x in ins)
        out = np.empty(A.shape[:-1] + B.shape[-1:])
        pv = self.prod[n.input[0]].op_type == "Softmax"
        for h in range(A.shape[1]):
            if pv:
                P8, Pd = s8.block_round(np.rint(A[0, h] * 2.0 ** P8_SRC).astype(np.int64), P8_SRC - P8_BASE)
                fv = int(self.i8fmt[("v8", n.output[0])][h])
                v8 = np.clip(np.rint(B[0, h] * 2.0 ** fv), -127, 127).astype(np.int64)
                acc, g = s8.matmul(P8, P8_BASE, Pd, v8, np.full(B.shape[-1], fv), acc_bits=63)
            else:
                fq, fk = int(self.i8fmt[("q8", n.output[0])][h]), int(self.i8fmt[("k8", n.output[0])][h])
                q8 = np.clip(np.rint(A[0, h] * 2.0 ** fq), -128, 127).astype(np.int64)
                k8 = np.clip(np.rint(B[0, h] * 2.0 ** fk), -127, 127).astype(np.int64)
                acc, g = s8.matmul(q8, fq, 0, k8, np.full(B.shape[-1], fk), acc_bits=63)
            out[0, h] = s8.requant(acc, g, 8, LO, HI) / 256.0
        return out


    # ---- the 8-bit platform's library (W8A16; doc/plans/INT8_PLAN.md §11.11 step 5)
    def _gemm_w8(self, n, ins, a):
        """A dense layer on ConvKernel8 (inference-scheduler/src/matmul_conv8.py P4): the int16
        input raw at its exponent (Q8.8, or the attention output's f_o), the weights int8 per
        output column; W8A16 (int8_spec.matmul_w8a16, the operand rule) or, ``eb``, the input
        rounded into int8 blocks of 32 on load (matmul_w16blk); rne + saturation at the output's
        exponent (q: f_q, else Q8.8).  q / k / v leave their bias to the attention block's prep
        (RowOpsKernel8's COPYs, _attn_w8); every other bias is a VectorOP ADD of the Q8.8 bias."""
        s8 = _s8()
        assert not a.get("transA", 0)
        wq, fw = self.wq8[n.output[0]]
        e = int(self._e8.get(n.input[0], 8))
        x = np.rint(np.asarray(ins[0], np.float64) * 2.0 ** e).astype(np.int64)
        if self.pol.get("eb"):
            acc, g = s8.matmul_w16blk(x, e, wq, fw)
        else:
            acc, g = s8.matmul_w8a16(x, e, wq, fw, clamp=True)
        qkv = QKV.search(n.output[0])
        fy = int(self.i8fmt[("q", qkv.group(1))]) if qkv and qkv.group(2) == "query" else 8
        y = s8.requant(acc, g[None, :], fy, LO, HI) / 2.0 ** fy
        if qkv:
            self._e8[n.output[0]] = fy
            return y
        if len(ins) > 2 and ins[2] is not None:
            y = q_trn(y + ins[2])                      # the VectorOP ADD (exact, saturated)
        return y

    def _attn_w8(self, pre, env):
        """One layer's attention on the 8-bit kernels (the scheduler's VitAttnPrep i8 +
        LlmAttnScores / TtsAttnSoftmax / LlmAttnPV with i8; Piper's encoder design,
        piper_vits.encoder_forward(w8=True)): q = the prep's bias add at f_q (int16), K and V
        int8 per head at k8 / v8 (bias_round, sat8); the scores rne at f_l - 3 (q.K^T / 8 at
        f_l: the 1/sqrt(64) as an exponent), the softmax unit over the n valid keys at f_l with
        P at 2^-14, P.V W8A16 rne at f_o -> the merged [T][768] (the o projection's input)."""
        s8, ro, sm = _s8(), _rowops(), _vsmx()
        T, H, HD = SEQ, 12, 64
        lay = pre.split("/")[2]                                       # layer_<i>
        fq, fl, fo = (int(self.i8fmt[(c, lay)]) for c in ("q", "l", "o"))
        fk8 = np.asarray(self.i8fmt[("k8", pre + "MatMul:0")], np.int64)
        fv8 = np.asarray(self.i8fmt[("v8", pre + "MatMul_1:0")], np.int64)
        b = {t: self.init[f"{pre}{t}/bias:0"].astype(np.float64) for t in ("query", "key", "value")}
        y0 = {t: np.rint(np.asarray(env[f"{pre}{t}/BiasAdd:0"], np.float64) * 2.0 ** self._e8[f"{pre}{t}/BiasAdd:0"])
              .astype(np.int64) for t in ("query", "key", "value")}
        qr = ro.bias_round(y0["query"], fq, b["query"], fq)
        kr = np.clip(ro.bias_round(y0["key"], 8, b["key"], np.repeat(fk8, HD)), -127, 127)
        vr = np.clip(ro.bias_round(y0["value"], 8, b["value"], np.repeat(fv8, HD)), -127, 127)
        n = self._n_valid
        cm, cs = sm.scale_regs(fl, 1.0)
        out = np.empty((T, H * HD), np.float64)
        for h in range(H):
            sl = slice(h * HD, (h + 1) * HD)
            sc = np.clip(s8.rne_shr(qr[:, sl] @ kr[:, sl].T, fq + int(fk8[h]) - (fl - 3)), LO, HI)
            p = sm.softmax_raw(sc, n, cm, cs, P8_SRC)
            acc, g = s8.matmul_w8a16(p, P8_SRC, vr[:, sl], np.full(HD, int(fv8[h])), clamp=True)
            out[:, sl] = s8.requant(acc, g[None, :], fo, LO, HI) / 2.0 ** fo
        self._e8[pre + "Reshape_3:0"] = fo
        return out


def mask_len(mask) -> int:
    """The valid length of a SQuAD feature's input mask: its ones are a prefix (squad_text
    pads after the last [SEP]); the 8-bit library masks the keys j >= n on the softmax unit."""
    m = np.asarray(mask).reshape(-1)
    n = int(np.count_nonzero(m))
    if not (m[:n] != 0).all():
        raise ValueError("the 8-bit library takes a prefix input mask (ones, then zeros)")
    return n


QKV = re.compile(r"/(layer_\d+)/attention/self/(query|key|value)/BiasAdd:0$")
# the nodes of the attention block _attn_w8 computes from the q / k / v projections
ATTN_SKIP = re.compile(r"attention/self/(Reshape(_[123])?|transpose(_[23])?|MatMul__\d+|Mul|add|Softmax|"
                       r"MatMul_1|ExpandDims|sub|mul_1)$")


def w8_calibrate(bert, examples, margin: float = 2.0):
    """The 8-bit library's formats: i8_calibrate's per-head K / V exponents (k8 / v8), and per
    layer the int16 exponents of q (("q", layer)), the logits q.K^T / 8 (("l", layer)) and the
    attention output (("o", layer)): the finest with ``margin`` x the calibration maximum."""
    fmt = i8_calibrate(bert, examples)
    mx = collections.defaultdict(float)
    for feeds in examples:
        env = bert.run(feeds, "float")
        for k, v in env.items():
            m = re.search(r"/(layer_\d+)/attention/self/(query/BiasAdd|Mul|MatMul_1):0$", k)
            if m:
                c = {"query/BiasAdd": "q", "Mul": "l", "MatMul_1": "o"}[m.group(2)]
                mx[(c, m.group(1))] = max(mx[(c, m.group(1))], float(np.abs(v).max()))
    for key, m in mx.items():
        fmt[key] = int(min(14, math.floor(math.log2(32767.0 / (margin * max(m, 1e-6))))))
    return fmt


def w8_formats_json(fmt, calib: int) -> dict:
    """The 8-bit library's formats as the scheduler reads them (inference-scheduler/src/bert8.py):
    per layer q / l / o and the per-head k8 / v8."""
    layers = {}
    for i in range(12):
        lay, pre = f"layer_{i}", f"bert/encoder/layer_{i}/attention/self/"
        layers[lay] = {"q": int(fmt[("q", lay)]), "l": int(fmt[("l", lay)]), "o": int(fmt[("o", lay)]),
                       "k8": [int(v) for v in fmt[("k8", pre + "MatMul:0")]],
                       "v8": [int(v) for v in fmt[("v8", pre + "MatMul_1:0")]]}
    return {"version": 1, "model": "bertsquad-12", "calib_examples": int(calib), "p_exp": P8_SRC,
            "layers": layers}


def w8_formats_load(path) -> dict:
    """w8_formats_json's file -> the formats Bert(i8fmt=) takes."""
    d = json.load(open(path))
    fmt = {}
    for lay, v in d["layers"].items():
        pre = f"bert/encoder/{lay}/attention/self/"
        for c in ("q", "l", "o"):
            fmt[(c, lay)] = int(v[c])
        fmt[("k8", pre + "MatMul:0")] = np.asarray(v["k8"], np.int64)
        fmt[("v8", pre + "MatMul_1:0")] = np.asarray(v["v8"], np.int64)
    return fmt


def i8_calibrate(bert, examples):
    """The 8-bit formats from float runs over ``examples`` (feeds): each dense layer input's
    block base (the int8 exponent of its maximum: ("in", tensor)); per head the least-error int8
    exponents of q / K (("q8" / "k8", MatMul output)) and V (("v8", ...)) — llm_study.I8Sse's two
    passes."""
    s8 = _s8()
    sys.path.insert(0, os.path.join(REPO, "demo", "chat", "scripts"))
    import llm_study as ls
    dense = [n for n in bert.nodes if n.op_type == "Gemm" and bert.region[id(n)] == "kernel"]
    attn = [n for n in bert.nodes if n.op_type == "MatMul" and bert.region[id(n)] == "kernel"
            and n.input[1] not in bert.init]

    def operands(env, n):                         # [rows, heads, n] per static operand
        A, B = np.asarray(env[n.input[0]], np.float64)[0], np.asarray(env[n.input[1]], np.float64)[0]
        if bert.prod[n.input[0]].op_type == "Softmax":
            return {"v8": (B.transpose(1, 0, 2), -127)}
        return {"q8": (A.transpose(1, 0, 2), -128), "k8": (B.transpose(2, 0, 1), -127)}
    amax, hmax = {}, {}
    for feeds in examples:
        env = bert.run(feeds, "float")
        for n in dense:
            amax[n.input[0]] = max(amax.get(n.input[0], 0.0), float(np.abs(env[n.input[0]]).max()))
        for n in attn:
            for c, (x, _) in operands(env, n).items():
                m = np.abs(x).max(axis=(0, 2))
                hmax[(c, n.output[0])] = np.maximum(hmax.get((c, n.output[0]), m), m)
    sse = ls.I8Sse()
    for n in attn:
        for c in (("v8",) if bert.prod[n.input[0]].op_type == "Softmax" else ("q8", "k8")):
            sse.group((c, n.output[0]), hmax[(c, n.output[0])], -127 if c != "q8" else -128, 127)
    for feeds in examples:
        env = bert.run(feeds, "float")
        for n in attn:
            for c, (x, _) in operands(env, n).items():
                sse.add_key((c, n.output[0]), x)
    fmt = dict(sse.best())
    for t, m in amax.items():
        fmt[("in", t)] = s8.base_exponent(m)
    return fmt


P8_BASE, P8_SRC = 6, 14             # P's int8 blocks (llm_study.Model.P8_BASE / P8_SRC)


def _s8():
    """inference-scheduler/src/int8_spec.py: the 8-bit configuration's integer specification."""
    sys.path.insert(0, os.path.join(REPO, "inference-scheduler"))
    from src import int8_spec
    return int8_spec


# ----------------------------------------------------------------- policies
POLS = {
    "q88":        {},
    "fused":      {"fuse_residual_ln": 1, "fuse_mask_softmax": 1, "fold_qscale": 1},
    "fused+w":    {"fuse_residual_ln": 1, "fuse_mask_softmax": 1, "fold_qscale": 1, "w_shift": 1},
    "fused+w+p7": {"fuse_residual_ln": 1, "fuse_mask_softmax": 1, "fold_qscale": 1, "w_shift": 1, "p_shift": 7},
    "fused+fw":   {"fuse_residual_ln": 1, "fuse_mask_softmax": 1, "fold_qscale": 1, "float_weights": 1},
    "sched":      {"sched": 1},   # exactly the phase-1 scheduler partition (bert_sched_check.py)
    "sched+vsmx": {"sched": 1, "vsmx": 1},   # its Softmax on VectorOPKernel (SOFTMAX_PLAN)
    # + every LayerNorm as the row-ops unit's integer LayerNorm (HOSTOPS_PLAN §5:
    # inference-scheduler/src/rowops_spec.layer_norm on the Q8.8 residual-add output)
    "sched+vsmx+iln": {"sched": 1, "vsmx": 1, "iln": 1},
    # + the 8-bit configuration (doc/plans/INT8_PLAN.md §9.10: Bert._gemm8 / _attn8)
    "sched+vsmx+iln+i8": {"sched": 1, "vsmx": 1, "iln": 1, "i8": 1},
    # the 8-bit platform's library (doc/plans/INT8_PLAN.md §11.11 step 5: Bert._gemm_w8 /
    # _attn_w8): the dense layers W8A16 on ConvKernel8 (+eb: their input rounded into int8 blocks
    # on load), K / V int8 per head, q / P int16, the softmax unit over the valid keys
    "sched+vsmx+iln+w8": {"sched": 1, "vsmx": 1, "iln": 1, "w8": 1},
    "sched+vsmx+iln+w8eb": {"sched": 1, "vsmx": 1, "iln": 1, "w8": 1, "eb": 1},
}


def _rowops():
    """inference-scheduler/src/rowops_spec.py: the row-ops unit's integer specifications."""
    sys.path.insert(0, os.path.join(REPO, "inference-scheduler"))
    from src import rowops_spec
    return rowops_spec


def _vsmx():
    """inference-scheduler/src/vectorop_smx.py: the FPGA softmax's specification."""
    sys.path.insert(0, os.path.join(REPO, "inference-scheduler"))
    from src import vectorop_smx
    return vectorop_smx

# ----------------------------------------------------------------- examples
def pick_examples(n):
    """The study's example set: n single-window SQuAD dev questions drawn
    (seed 0) from the first 4n that fit one 256-token window."""
    tok = Tokenizer(f"{HERE}/vocab.txt")
    data = json.load(open(f"{HERE}/dev-v1.1.json"))["data"]
    exs = []
    for art in data:
        for para in art["paragraphs"]:
            for qa in para["qas"]:
                f = build_feature(tok, qa["question"], para["context"])
                if f is not None:
                    exs.append((qa, f))
            if len(exs) >= 4 * n: break
        if len(exs) >= 4 * n: break
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(exs), n, replace=False))
    rest = [exs[i] for i in range(len(exs)) if i not in set(pick)]
    pick_examples.rest = rest                   # the pool's other examples: the 8-bit calibration's
    return tok, [exs[i] for i in pick]


def feeds_of(f):
    return {"unique_ids_raw_output___9:0": np.array([0], np.int64), "segment_ids:0": f["seg"],
            "input_mask:0": f["mask"], "input_ids:0": f["ids"]}

# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--check-ort", action="store_true")
    ap.add_argument("--policies", default="q88,fused,fused+w,fused+w+p7,fused+fw")
    ap.add_argument("--calib", type=int, default=16, help="8-bit calibration examples (outside the evaluation set)")
    ap.add_argument("--save-formats", default=None,
                    help="write the w8 policies' formats (the scheduler's, src/bert8.py) to this JSON")
    ap.add_argument("--formats", default=None, help="the w8 policies' formats from this JSON (no calibration)")
    ap.add_argument("--calibrate-only", action="store_true", help="stop after --save-formats")
    args = ap.parse_args()
    fetch_assets.ensure_all(MODEL, HERE)
    tok, pick = pick_examples(args.n)
    bert = Bert(MODEL)
    if args.check_ort:
        import onnxruntime as ort
        s = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
        qa, f = pick[0]
        feeds = {"unique_ids_raw_output___9:0": np.array([0], np.int64), "segment_ids:0": f["seg"],
                 "input_mask:0": f["mask"], "input_ids:0": f["ids"]}
        r = s.run(["unstack:0", "unstack:1"], feeds)
        env = bert.run(feeds, "float")
        print("ORT vs numpy float max|diff| start %.2e end %.2e" % (
            np.abs(r[0] - env["unstack:0"]).max(), np.abs(r[1] - env["unstack:1"]).max()))
    sel = args.policies.split(",")
    i8fmt = None
    if args.formats:
        i8fmt = w8_formats_load(args.formats)
    elif any(POLS[k].get("i8") or POLS[k].get("w8") for k in sel):
        t0 = time.time()
        cal = w8_calibrate if any(POLS[k].get("w8") for k in sel) else i8_calibrate
        i8fmt = cal(bert, [feeds_of(f) for _, f in pick_examples.rest[:args.calib]])
        print(f"8-bit calibration: {args.calib} examples, {time.time() - t0:.0f} s", flush=True)
        print("  " + " ".join(f"{c}.{lay[6:]}={v}" for (c, lay), v in sorted(i8fmt.items())
                              if c in ("q", "l", "o")), flush=True)
        if args.save_formats:
            with open(args.save_formats, "w") as fh:
                json.dump(w8_formats_json(i8fmt, args.calib), fh, indent=1)
                fh.write("\n")
            print(f"  formats -> {args.save_formats}", flush=True)
        if args.calibrate_only:
            return
    models = {k: Bert(MODEL, POLS[k], base=bert, i8fmt=i8fmt if (POLS[k].get("i8") or POLS[k].get("w8")) else None)
              for k in sel}
    tot = collections.Counter(); stats = {k: {} for k in sel}
    t0 = time.time()
    for k_ex, (qa, f) in enumerate(pick):
        feeds = {"unique_ids_raw_output___9:0": np.array([0], np.int64), "segment_ids:0": f["seg"],
                 "input_mask:0": f["mask"], "input_ids:0": f["ids"]}
        golds = [x["text"] for x in qa["answers"]]
        ef = bert.run(feeds, "float")
        sp_f, txt_f = best_span(f, ef["unstack:0"][0], ef["unstack:1"][0])
        tot["n"] += 1
        tot["em:float"] += max(em(txt_f, g) for g in golds); tot["f1:float"] += max(f1(txt_f, g) for g in golds)
        line = []
        for k in sel:
            eq = models[k].run(feeds, "q88", None, stats[k])
            sp_q, txt_q = best_span(f, eq["unstack:0"][0], eq["unstack:1"][0])
            tot["em:" + k] += max(em(txt_q, g) for g in golds); tot["f1:" + k] += max(f1(txt_q, g) for g in golds)
            tot["same:" + k] += int(sp_q == sp_f)
            lim = f["ctx_off"] + f["n_ctx"]
            tot["err:" + k] += float(max(np.abs(ef["unstack:0"][0] - eq["unstack:0"][0])[:lim].max(),
                                         np.abs(ef["unstack:1"][0] - eq["unstack:1"][0])[:lim].max()))
            line.append(f"{k}={'=' if sp_q == sp_f else 'X'}")
        print(f"[{k_ex:3d}] {' '.join(line)}  {time.time() - t0:.0f}s", flush=True)
    n = tot["n"]
    print(f"\n{n} single-window SQuAD dev examples, {time.time() - t0:.0f} s")
    print(f"{'policy':12s} {'EM':>6s} {'F1':>6s}  same-span  mean max|logit err|")
    print(f"{'float':12s} {100 * tot['em:float'] / n:6.1f} {100 * tot['f1:float'] / n:6.1f}")
    for k in sel:
        print(f"{k:12s} {100 * tot['em:' + k] / n:6.1f} {100 * tot['f1:' + k] / n:6.1f}  {tot['same:' + k]:4d}/{n:<4d}  {tot['err:' + k] / n:.3f}")
    for k in sel:
        print(f"\n[{k}] DDR tensors: max|x| before quantisation, saturated elements")
        for key in sorted(stats[k]):
            if key == "acc_max": continue
            mx, sat, cnt = stats[k][key]
            print(f"  {key:44s} max|x| {mx:9.2f}   sat {sat:9d} / {cnt:11d} ({100 * sat / cnt:.4f} %)")
        print(f"  matmul accumulator max|acc| {stats[k].get('acc_max', 0):.1f}")

if __name__ == "__main__":
    main()
