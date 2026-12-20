#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""BERT_PLAN phase 1, gate (b): the inference scheduler's fixed-point
simulation of bertsquad-12 must equal the study's independent emulation of
the same partition (bert_study.py policy "sched"; "sched+vsmx" where the
platform has VectorOPKernel's softmax unit, doc/plans/SOFTMAX_PLAN.md; "+iln" where
it has the row-ops unit, doc/plans/HOSTOPS_PLAN.md) BIT FOR BIT.

The scheduler side is OnnxGraph (CLI defaults: pattern fusion, activation
fusion) + CodeGenerator.simulate(), i.e. exactly what the generated
test_inference.c expectations come from; its host ops mirror the generated C
(double arithmetic, round half to even).  The study side interprets the
original ONNX graph op by op in numpy (LayerNorm and GELU as their 12 / 8
separate nodes) with its own region / quantisation rules.

On the 8-bit platform (AXI_PLATFORM=kv260_i8; doc/plans/INT8_PLAN.md §11.11 step 5) the
scheduler runs the graph of inference-scheduler/src/bert8.py (the formats of
demo/bert_squad/bertsquad-12_w8_formats.json, --formats) and the study the policy
"sched+vsmx+iln+w8" ("...+w8eb" with --eb: the linears' input rounded into int8 blocks on load).

usage:  inference-scheduler/.venv/bin/python demo/bert_squad/scripts/bert_sched_check.py [--n 3]
        (BERT_SQUAD_MODEL / BERT_SQUAD_ASSETS override the model / asset paths)
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "inference-scheduler"))

import bert_study as bs                                  # noqa: E402
import fetch_assets                                      # noqa: E402
from src.graph import OnnxGraph                          # noqa: E402
from src.codegen import CodeGenerator                    # noqa: E402
from src.rowops_nodes import enabled as rowops_unit      # noqa: E402
from src.smx_nodes import enabled as softmax_unit        # noqa: E402
from src import bert8, platform_config                   # noqa: E402

FORMATS = os.path.join(HERE, "..", "bertsquad-12_w8_formats.json")

OUTS = ("unstack:0", "unstack:1")


def scheduler_sim(model_path):
    g = OnnxGraph(model_path, fuse_act=True, s2d_stem=True, fuse_patterns=True)
    return g, CodeGenerator(g, model_path=model_path)


def model8(src, formats, eb, out_dir):
    """The 8-bit library's graph (src/bert8.py) written to ``out_dir``; its path."""
    import onnx
    path = os.path.join(out_dir, f"bertsquad-12_w8{'eb' if eb else ''}.onnx")
    onnx.save(bert8.rewrite(onnx.load(src), bert8.load_formats(formats), eb=eb), path)
    return path


def compare(cg, bert, feeds):
    """Returns ({out: (n_diff, max_lsb)}, sched logits, study logits,
    (tensors compared, tensors differing)) — the last over every node output
    both sides materialise (every DDR tensor of the schedule)."""
    sim = cg._forward_pass({k: np.asarray(v, np.float64) for k, v in feeds.items()})
    env = bert.run(feeds, "q88")
    produced = {sn.output.onnx_name for sn in cg._graph.nodes}
    common = [n for n in produced if n in env and n in sim]
    n_bad = sum(int(not np.array_equal(np.asarray(sim[n], np.float64).reshape(-1),
                                       np.asarray(env[n], np.float64).reshape(-1)))
                for n in common)
    res, a_out, b_out = {}, {}, {}
    for o in OUTS:
        a = np.asarray(sim[o], np.float64).reshape(-1)
        b = np.asarray(env[o], np.float64).reshape(-1)
        res[o] = (int(np.count_nonzero(a != b)), float(np.abs(a - b).max() * 256.0))
        a_out[o], b_out[o] = a, b
    return res, a_out, b_out, (len(common), n_bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="SQuAD examples (study selection)")
    ap.add_argument("--formats", default=FORMATS, help="the 8-bit platform: the formats JSON")
    ap.add_argument("--eb", action="store_true", help="the 8-bit platform: the linears' input rounded on load")
    args = ap.parse_args()
    t0 = time.time()
    fetch_assets.ensure_all(bs.MODEL, bs.HERE)
    tok, pick = bs.pick_examples(args.n)
    i8 = platform_config.is_i8()
    if i8:
        import tempfile
        tmp = tempfile.mkdtemp(prefix="bert8_")
        g, cg = scheduler_sim(model8(bs.MODEL, args.formats, args.eb, tmp))
        pol = "sched+vsmx+iln+w8" + ("eb" if args.eb else "")
        bert = bs.Bert(bs.MODEL, bs.POLS[pol], i8fmt=bs.w8_formats_load(args.formats))
    else:
        g, cg = scheduler_sim(bs.MODEL)
        pol = "sched+vsmx" if softmax_unit() else "sched"
        if rowops_unit():                               # the LayerNorms on the row-ops unit
            pol += "+iln"
        bert = bs.Bert(bs.MODEL, bs.POLS[pol])
    print(f"setup {time.time() - t0:.0f} s  (scheduler: {len(g.nodes)} nodes, "
          f"fusion {g.fusion_counts}; policy {pol})", flush=True)
    bad = 0
    for k, (qa, f) in enumerate(pick):
        res, a, b, (n_cmp, n_bad) = compare(cg, bert, bs.feeds_of(f))
        span_a, txt_a = bs.best_span(f, a["unstack:0"], a["unstack:1"])
        span_b, _ = bs.best_span(f, b["unstack:0"], b["unstack:1"])
        span_a, span_b = tuple(int(v) for v in span_a), tuple(int(v) for v in span_b)
        ok = all(n == 0 for n, _ in res.values()) and n_bad == 0
        bad += not ok
        print(f"[{k}] {'BIT-EXACT' if ok else 'MISMATCH'}  "
              + "  ".join(f"{o}: {n} diff (max {m:.0f} LSB)" for o, (n, m) in res.items())
              + f"  DDR tensors {n_cmp - n_bad}/{n_cmp} identical"
              + f"  span {span_a}{'==' if span_a == span_b else '!='}{span_b} '{txt_a}'"
              + f"  gold {[x['text'] for x in qa['answers']][:2]}  {time.time() - t0:.0f} s",
              flush=True)
    print(f"{args.n - bad}/{args.n} examples bit-exact")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
