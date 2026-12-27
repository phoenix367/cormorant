#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Phase-3 / phase-5 gate 2 (doc/plans/CHAT_PLAN.md §13, §16): the inference
scheduler's fixed-point simulation of SmolLM2-135M must equal the study's
emulation of the shipped policy BIT FOR BIT on the logits — for a prefill of
real chat prompts and greedy decode steps, and for a SECOND TURN (the next
user message prefilled at position > 1 on top of the decoded answer).  The
policy follows --prefill-attn / --decode-attn: fpga / fpga (default, the chat
libraries since doc/plans/KV_DECODE_PLAN.md) = llm_study.py pow2+sink+p12 (FPGA
attention in prefill and decode), fpga / host = pow2+sink+p12+mix (xattn
decode), host / host = pow2+sink+p12+xattn (phase 3).

The scheduler side is exactly what the generated library computes: the
frontend's entry graphs (src/llama.py) through OnnxGraph + CodeGenerator's
simulation (the source of test_inference.c's expectations), driven like
llm_api.c drives the entries (SimSession: prefill split over the buckets,
head entry, decode entry, one shared KV-cache state).  The study side is
llm_study.Model — its own forward with KV cache — prefilling the whole prompt
at once and decoding one token per call.  Every step's logits must be equal
(both are raw int16 at the logits exponents, the scheduler's converted to
float32 — exact); the greedy tokens follow.

usage: inference-scheduler/.venv/bin/python demo/chat/scripts/llm_sched_check.py
           [--prompts factual,code,multi-turn] [--decode 32] [--buckets 16,64,256]
           [--second-turn factual] [--prefill-attn fpga|host] [--decode-attn fpga|host]
           [--save out.json]
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import llm_project as lp                                   # noqa: E402
import llm_study as study                                  # noqa: E402
from src import weight_store                               # noqa: E402  (llm_project's path)

def study_model(W, fd, cfg, policy=None, positions=0, sink=None):
    """llm_study.Model of the shipped policy with the formats JSON (RoPE tables
    of ``positions`` rows: the library's context).  ``sink``: the token at
    position 0 of every prompt — its float K / V computed now, then the float
    model dropped (its float64 weights serve that one token: Qwen3-0.6B's
    4.5 GB)."""
    sc = study.Cfg.from_config(cfg)
    fmt = {}
    for k, v in fd["exponents"].items():
        c, l = k.split("@")
        fmt[(c, int(l))] = v if isinstance(v, int) else np.asarray(v, np.int64)
    # the emulation first, its weights packed (llm_study.EncodedWeights): the float model's
    # 5 GB (Qwen3-0.6B) are not held while the emulation encodes its head
    sm = study.Model(W, sc, study.policy_spec(policy or lp.POLICY), fmt, positions=positions)
    sm.sink_model = study.Model(W, sc, None, positions=positions)
    if sink is not None and sm.sink:
        sm._write_sink(study.Seq(sc, 1), sink)          # kept per token (Model._sink)
        sm.sink_model = None
    return sm, sc


def peak_gib():
    """The process's peak resident memory, GiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompts", default=None,
                    help="default: factual,summarise,multi-turn (a text profile: dragon,long,dialogue)")
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--buckets", default=",".join(map(str, lp.BUCKETS)))
    ap.add_argument("--assets", default=None)
    ap.add_argument("--formats", default=None)
    ap.add_argument("--second-turn", default=None,
                    help="prompts continued by a second turn after their decode steps "
                         "(comma list, '' = none; default: the first gate prompt)")
    ap.add_argument("--prefill-attn", choices=("fpga", "host"), default=lp.PREFILL_ATTN)
    ap.add_argument("--decode-attn", choices=("fpga", "host"), default=lp.DECODE_ATTN)
    ap.add_argument("--vsmx", choices=("auto", "on", "off"), default="auto",
                    help="the prefill softmax on VectorOPKernel (policy ...+vsmx); auto: where "
                         "the platform has the unit")
    ap.add_argument("--rowops", choices=("auto", "on", "off"), default="auto",
                    help="the residual stream as int32 and the row ops on the row-ops unit "
                         "(policy ...+rowops); auto: where the platform has the unit")
    ap.add_argument("--drope", choices=("auto", "on", "off"), default="auto",
                    help="the decode steps' attention prep on the unit too (policy ...+drope); "
                         "auto: with rowops where the unit runs descriptor chains")
    ap.add_argument("--save", default=None, help="write tokens / logits checksums as JSON")
    args = ap.parse_args()
    t0 = time.time()
    buckets = tuple(int(b) for b in args.buckets.split(","))
    assets = args.assets or lp.default_assets()
    gp, gt = lp.gate_prompts(assets)
    args.prompts = gp if args.prompts is None else args.prompts
    args.second_turn = gt if args.second_turn is None else args.second_turn
    ctx = lp.context(assets)
    sink = lp.llm_model.Profile(assets).sink           # position 0 of every prompt
    ids = lp.tokenize_prompts(args.prompts.split(","), assets=assets)
    turn2 = lp.second_turn_ids(assets=assets) if args.second_turn else []
    cont = set(filter(None, args.second_turn.split(",")))
    vsmx = lp.vsmx_default() if args.vsmx == "auto" else args.vsmx == "on"
    rowops = lp.rowops_default() if args.rowops == "auto" else args.rowops == "on"
    # memory (doc/plans/CHAT_PLAN.md §32.3): the checkpoint read lazily, the study model first
    # (its float model dropped once the sink is computed), then the entries with their weights
    # in a store on disk, as the generator's (src/weight_store.py: beside --save, else in the
    # temporary directory; AXI_WEIGHT_STORE names another, off keeps them in memory)
    with weight_store.active(os.path.dirname(os.path.abspath(args.save)) if args.save else None):
        return _check(args, t0, buckets, assets, ctx, sink, ids, turn2, cont, vsmx, rowops)


def _check(args, t0, buckets, assets, ctx, sink, ids, turn2, cont, vsmx, rowops) -> int:
    cfg, W, fmt, fd = lp.load_model(assets, args.formats, lazy=True)
    drope = lp.drope_default(rowops, cfg) if args.drope == "auto" else args.drope == "on"
    policy = lp.policy(args.prefill_attn, args.decode_attn, vsmx, rowops, drope, cfg,
                       fd.get("policy") or lp.FORMATS_POLICY)
    sm, sc = study_model(W, fd, cfg, policy, positions=ctx, sink=sink)
    fe = lp.frontend(cfg, W, fmt, ctx=ctx, prefill_attn=args.prefill_attn,
                     decode_attn=args.decode_attn, vsmx=vsmx, rowops=rowops, drope=drope)
    cgs = lp.make_codegens(fe, buckets)
    del fe, W
    weight_store.trim()                 # the entries' graphs are built: the raw initializers go
    print(f"setup {time.time() - t0:.0f} s: entries {sorted(cgs)}, policy {policy}, "
          f"weights saturated {sum(sum(cg._graph.weights_saturated.values()) for cg in cgs.values())}"
          f", peak {peak_gib():.1f} GiB", flush=True)
    bad, report = 0, {}
    for name, toks in ids.items():
        t1 = time.time()
        assert toks[0] == sink, f"prompts start with the sink token {sink} (<|im_start|> / <s>)"
        sess = lp.SimSession(cgs, ctx=ctx, buckets=buckets)
        seq = study.Seq(sc, len(toks) + len(turn2) + 2 * args.decode + 2)
        rec = {"prompt_tokens": len(toks)}
        turns = [("prompt", toks[1:])] + ([("turn2", turn2)] if name in cont else [])
        ok_all = True
        for ti, (tname, tt) in enumerate(turns):
            pos0 = sess.pos
            a = sess.prefill(tt)
            b = sm.forward([seq], [np.asarray(([sink] if ti == 0 else []) + list(tt), np.int64)])[0][-1]
            steps, gen = [], []
            for step in range(args.decode + 1):
                eq = np.array_equal(a, b)
                steps.append((eq, float(np.abs(a - b).max())))
                if not eq:
                    break
                nxt = int(np.argmax(a))
                gen.append(nxt)
                if step == args.decode:
                    break
                a = sess.decode(nxt)
                b = sm.forward([seq], [np.array([nxt])], phase="decode")[0][-1]
            ok = all(e for e, _ in steps) and len(steps) == args.decode + 1
            ok_all &= ok
            first_bad = next((i for i, (e, _) in enumerate(steps) if not e), None)
            split = lp.split_prefill(len(tt), buckets)
            print(f"[{name}/{tname}] prefill {len(tt)} tokens at position {pos0} "
                  f"(calls {' + '.join(f'{k}/{B}' for k, B in split)}), {len(steps) - 1} decode "
                  f"steps: "
                  f"{'BIT-EXACT' if ok else f'MISMATCH at step {first_bad} (max |diff| {steps[first_bad][1]})'}"
                  f"  ({time.time() - t1:.0f} s)  greedy ids {gen[:12]}{'...' if len(gen) > 12 else ''}",
                  flush=True)
            if ti == 0:
                rec.update(generated=gen, bit_exact=ok)
            else:
                rec.update(turn2_tokens=len(tt), turn2_generated=gen, turn2_bit_exact=ok)
        bad += not ok_all
        report[name] = rec
        del sess, seq                   # before the next prompt's (Qwen3's 4096 positions: 3.7 GB)
    print(f"{len(ids) - bad}/{len(ids)} prompts bit-exact ({time.time() - t0:.0f} s, peak {peak_gib():.1f} GiB)")
    if args.save:
        with open(args.save, "w") as f:
            json.dump(report, f, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
