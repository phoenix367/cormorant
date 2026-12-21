#!/usr/bin/env python3
# Copyright 2026 Ivan Gubochkin
# SPDX-License-Identifier: Apache-2.0

"""Equalize q and k per channel in a checkpoint with q / k norms (Gemma 3, Qwen3), for the
8-bit configuration's attention (doc/plans/INT8_PLAN.md §11.11 step 7).

The 8-bit libraries round q and the K cache to int8 with one exponent per head
(`i8r1`): a few large key channels set the exponent and the typical channel keeps few bits
(Gemma 3 270M: 3.1 bits lost on k, 2.2 on q, on average).  q.k is unchanged when channel c
of q is multiplied by alpha_c and channel c of k divided by it; with alpha_c a power of two,
equal on RoPE's channel pairs (c, c + HD/2) and folded into the norms' scales (shared by
the heads), the float model is unchanged and q and k come out with balanced channel ranges:
alpha_c = 2^round(log2(max |k_c| / max |q_c|) / 2), the maxima over heads and positions on
the assets' calibration text (calib_wikitext2_valid.txt).

The float logits are checked unchanged on that text (fp32 stores alpha_c (1 + w) - 1
exactly); OUT_DIR gets the source files and the model in fp32.  Then, as for any
checkpoint: `llm_study.py formats --assets OUT_DIR --base <policy>`, optionally
`llm_qat.py OUT_DIR ...`, and the library from the result.

usage: llm_equalize.py ASSETS OUT_DIR [--windows 4]
"""

import argparse
import os
import shutil

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask
from transformers.models.llama.modeling_llama import repeat_kv

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("assets")
ap.add_argument("out")
ap.add_argument("--windows", type=int, default=4, help="calibration windows of 1024 tokens")
a = ap.parse_args()

tok = AutoTokenizer.from_pretrained(a.assets)
m = AutoModelForCausalLM.from_pretrained(a.assets, dtype=torch.float32).eval()
cfg = m.config
A0 = m.model.layers[0].self_attn
if not (hasattr(A0, "q_norm") and hasattr(A0, "k_norm")):
    raise SystemExit(f"{cfg.model_type}: no q / k norms to fold alpha into")
if getattr(cfg, "partial_rotary_factor", 1.0) != 1.0:
    raise SystemExit("partial rotary embedding: not implemented")
ONE = 1.0 if cfg.model_type.startswith("gemma") else 0.0     # Gemma's norms scale by 1 + w

R = {}


def record(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    """eager attention that records max |q_c|, |k_c| (after the norms and RoPE)."""
    for nm, t in (("q", query), ("k", key)):
        mx = t.detach().abs().amax(dim=(0, 1, 2))
        R[(nm, module.layer_idx)] = torch.maximum(R[(nm, module.layer_idx)], mx) \
            if (nm, module.layer_idx) in R else mx
    k = repeat_kv(key, module.num_key_value_groups)
    v = repeat_kv(value, module.num_key_value_groups)
    w = (query @ k.transpose(2, 3)) * scaling
    if attention_mask is not None:
        w = w.masked_fill(~attention_mask, float("-inf")) if attention_mask.dtype == torch.bool \
            else w + attention_mask
    p = torch.softmax(w.float(), -1).to(query.dtype)
    return (p @ v).transpose(1, 2).contiguous(), p


AttentionInterface.register("eq_record", record)
ALL_MASK_ATTENTION_FUNCTIONS.register("eq_record", eager_mask)
impl = cfg._attn_implementation
cfg._attn_implementation = "eq_record"
for li, L in enumerate(m.model.layers):
    L.self_attn.layer_idx = li

sink = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|im_start|>")
ids = tok(open(os.path.join(a.assets, "calib_wikitext2_valid.txt")).read(),
          add_special_tokens=False)["input_ids"]
wins = [torch.tensor([[sink] + ids[i * 1023:(i + 1) * 1023]]) for i in range(a.windows)
        if len(ids) >= (i + 1) * 1023]
with torch.no_grad():
    ref = [m(x).logits for x in wins]
    h2 = cfg.head_dim // 2
    for li, L in enumerate(m.model.layers):
        qm, km = R[("q", li)], R[("k", li)]
        qp = torch.maximum(qm[:h2], qm[h2:])
        kp = torch.maximum(km[:h2], km[h2:])
        al = torch.exp2(torch.round(0.5 * torch.log2(kp.clamp_min(1e-30) / qp.clamp_min(1e-30))))
        al = torch.cat([al, al])
        S = L.self_attn
        S.q_norm.weight.copy_((ONE + S.q_norm.weight) * al - ONE)
        S.k_norm.weight.copy_((ONE + S.k_norm.weight) / al - ONE)
        lq = (qm * al).max() / (qm * al).median()
        lk = (km / al).max() / (km / al).median()
        print(f"layer {li:2d}: alpha 2^[{int(torch.log2(al).min()):+d}, {int(torch.log2(al).max()):+d}]  "
              f"bits lost q {float(torch.log2(qm.max() / qm.median())):.1f} -> {float(torch.log2(lq)):.1f}, "
              f"k {float(torch.log2(km.max() / km.median())):.1f} -> {float(torch.log2(lk)):.1f}")
    d = max(float((m(x).logits - r).abs().max()) for x, r in zip(wins, ref, strict=True))
print(f"float logits on {len(wins)} calibration windows: max |change| {d:.3g}")
if d > 1e-3:
    raise SystemExit("the equalized model's float logits changed: not written")

cfg._attn_implementation = impl
os.makedirs(a.out, exist_ok=True)
for f in os.listdir(a.assets):
    if not (f.startswith("model") and ".safetensors" in f) and os.path.isfile(os.path.join(a.assets, f)):
        shutil.copy2(os.path.join(a.assets, f), a.out)
m.save_pretrained(a.out, safe_serialization=True)
print("saved", a.out)
