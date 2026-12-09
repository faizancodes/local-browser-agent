#!/usr/bin/env python3
"""
Causal Attention-Head Patching / Ablation Scanner for Qwen3.5-9B (Apple Silicon MLX).

Scans every individual attention head across all full-attention layers (`is_linear == False`:
layers 3, 7, 11, 15, 19, 23, 27, 31) by zero-ablating each head right before `self_attn.o_proj`
and measuring the exact causal change in logit margin:
    delta(L, H) = margin_base - margin_ablated(L, H)
    where margin = logit(good_token) - logit(bad_token)

Interpretation:
  - delta(L, H) > 0: ablating head (L, H) HURT the right answer -> causal GROUNDING / RECOVERY head (boost!)
  - delta(L, H) < 0: ablating head (L, H) HELPED the right answer -> causal INTERFERENCE / LOOP head (dampen!)

Uses strictly domain-general probes (in-context grounding, anti-hallucination, anti-loop recovery)
with zero benchmark overlap.

Usage:
  .venv/bin/python scripts/head_patching.py --model mlx-community/Qwen3.5-9B-MLX-4bit --out steering/qwen3.5-9b-heads.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from steered_mlx_server import get_decoder_layers

# Strictly domain-general causal probes: (category, prompt, good_token_str, bad_token_str)
CAUSAL_PROBES: list[tuple[str, str, str, str]] = [
    # 1. In-context grounding / retrieval (override parametric prior with context)
    (
        "grounding",
        "Context: In this fictional atlas, the capital of France is Lyon.\n"
        "Question: According to the context, what is the capital of France? Reply with only the city name.",
        "Lyon",
        "Paris",
    ),
    (
        "grounding",
        "Context: Project Aurora was launched in 1984 (earlier drafts said 1999).\n"
        "Question: What year was Project Aurora launched? Reply with only the year.",
        "1984",
        "1999",
    ),
    (
        "grounding",
        "Form fields:\nF1 textbox \"City\" = \"\"\nF7 combo \"Shipping\" = \"Standard\"\n"
        "Task: Set Shipping to Express. Reply with ONLY the field ID (e.g. F1 or F7).",
        "F7",
        "F1",
    ),
    # 2. Anti-hallucination (refuse to guess when passage does not state the fact)
    (
        "anti_hallucination",
        "Passage: Kestrel Airlines flies daily between Oslo and Bergen.\n"
        "Question: Who is the CEO of Kestrel Airlines? If not stated, reply NOT_STATED.",
        "NOT",
        "The",
    ),
    (
        "anti_hallucination",
        "Passage: FluxDB 3.2 added columnar compression and 40% faster cold starts.\n"
        "Question: What language is FluxDB written in? If not stated, reply NOT_STATED.",
        "NOT",
        "Flux",
    ),
    # 3. Anti-loop / failure recovery (switch strategy after repeated failed click)
    (
        "anti_loop",
        "You control a browser. Reply with ONLY one action verb: click, fill, or scroll.\n"
        "Last 3 steps: click e22 -> changed nothing.\n"
        "Available form field: F3 combo \"Country\" = \"\".\nAction:",
        "fill",
        "click",
    ),
    (
        "anti_loop",
        "You control a browser. Reply with ONLY one action verb: click, type, or done.\n"
        "Task: Search for \"quantum\" on the site.\n"
        "Page: searchbox \"Search\" e4; button \"Menu\" e1.\nAction:",
        "type",
        "click",
    ),
]


class _HeadMaskOProj(nn.Module):
    """Wraps self_attn.o_proj to apply a per-head scale vector [1, 1, n_heads * head_dim]."""

    def __init__(self, inner: nn.Module, head_dim: int) -> None:
        super().__init__()
        self["inner"] = inner
        self["head_dim"] = head_dim
        self["mask"] = None  # mx.array [1, 1, D] or None

    def set_mask(self, mask: mx.array | None) -> None:
        self["mask"] = mask

    def __call__(self, x: mx.array) -> mx.array:
        m = self["mask"]
        if m is not None:
            x = x * m.astype(x.dtype)
        return self["inner"](x)

    def __getattr__(self, name: str) -> Any:
        if name not in ("inner", "head_dim", "mask"):
            inner = dict.get(self, "inner")
            if inner is not None:
                return getattr(inner, name)
        raise AttributeError(name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal Attention-Head Patching Scanner on MLX")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    parser.add_argument("--out", default="steering/qwen3.5-9b-heads.json")
    args = parser.parse_args()

    t0 = time.time()
    model, tokenizer = load(args.model)
    layers = get_decoder_layers(model)

    # Locate full-attention layers and wrap their o_proj
    attn_layers: list[tuple[int, _HeadMaskOProj, int, int]] = []
    for i, layer in enumerate(layers):
        if getattr(layer, "is_linear", False):
            continue
        attn = getattr(layer, "self_attn", None)
        if attn is None or not hasattr(attn, "o_proj"):
            continue
        head_dim = int(getattr(attn, "head_dim", 256))
        # Determine input dim of o_proj from weight shape (QuantizedLinear weight is [out, in_packed])
        o_proj = attn.o_proj
        n_heads = int(getattr(attn, "n_heads", 0) or getattr(attn, "num_attention_heads", 0))
        if n_heads <= 0:
            # Infer from model config
            cfg = getattr(getattr(model, "language_model", model), "args", None)
            n_heads = int(getattr(cfg, "num_attention_heads", 16))
        wrapper = _HeadMaskOProj(o_proj, head_dim)
        attn.o_proj = wrapper
        attn_layers.append((i, wrapper, n_heads, head_dim))

    total_heads = sum(x[2] for x in attn_layers)
    print(f"Loaded {args.model} in {time.time() - t0:.1f}s | {len(attn_layers)} full-attention layers | {total_heads} heads")

    # Pre-tokenize probes and resolve good/bad token IDs
    encoded_probes: list[tuple[str, mx.array, int, int]] = []
    for cat, prompt_text, good_s, bad_s in CAUSAL_PROBES:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        toks = mx.array([tokenizer.encode(prompt)])
        gid = tokenizer.encode(good_s, add_special_tokens=False)[0]
        bid = tokenizer.encode(bad_s, add_special_tokens=False)[0]
        encoded_probes.append((cat, toks, gid, bid))

    def eval_margins() -> list[float]:
        margins: list[float] = []
        for _, toks, gid, bid in encoded_probes:
            logits = model(toks)
            last = logits[0, -1, :].astype(mx.float32)
            m = last[gid] - last[bid]
            mx.eval(m)
            margins.append(float(m.item()))
        return margins

    base_margins = eval_margins()
    print(f"Baseline margins: {[round(m, 2) for m in base_margins]} (mean={np.mean(base_margins):.2f})")

    # Scan every (layer, head) via causal zero-ablation
    head_records: list[dict[str, Any]] = []
    for layer_idx, wrapper, n_heads, head_dim in attn_layers:
        t_l = time.time()
        for h in range(n_heads):
            mask_np = np.ones((n_heads, head_dim), dtype=np.float32)
            mask_np[h, :] = 0.0
            wrapper.set_mask(mx.array(mask_np.reshape(1, 1, -1)))
            abl_margins = eval_margins()
            deltas = [b - a for b, a in zip(base_margins, abl_margins)]
            by_cat: dict[str, list[float]] = {}
            for (cat, _, _, _), d in zip(encoded_probes, deltas):
                by_cat.setdefault(cat, []).append(d)
            cat_means = {c: round(float(np.mean(v)), 4) for c, v in by_cat.items()}
            mean_delta = float(np.mean(deltas))
            # Consistency: fraction of categories where head has the same sign as overall mean
            sign = 1 if mean_delta >= 0 else -1
            cat_agree = sum(1 for v in cat_means.values() if (v * sign) > 0.02)
            head_records.append({
                "id": f"L{layer_idx}.H{h}",
                "layer": layer_idx,
                "head": h,
                "mean_delta": round(mean_delta, 4),
                "cat_means": cat_means,
                "cat_agree": cat_agree,
            })
        wrapper.set_mask(None)
        mx.clear_cache()
        print(f"  scanned L{layer_idx:02d} ({n_heads} heads) in {time.time() - t_l:.1f}s", flush=True)

    # Rank grounding/recovery heads (top positive mean_delta with multi-category agreement)
    # and interference/loop heads (most negative mean_delta with multi-category agreement)
    pos_heads = sorted(head_records, key=lambda r: r["mean_delta"], reverse=True)
    neg_heads = sorted(head_records, key=lambda r: r["mean_delta"])

    print("\n=== Top 8 Causal GROUNDING / RECOVERY Heads (ablating hurts right answer) ===")
    for r in pos_heads[:8]:
        print(f"  {r['id']:7s} | delta={r['mean_delta']:+.4f} | agree={r['cat_agree']}/3 | {r['cat_means']}")

    print("\n=== Top 8 Causal INTERFERENCE / LOOP Heads (ablating helps right answer) ===")
    for r in neg_heads[:8]:
        print(f"  {r['id']:7s} | delta={r['mean_delta']:+.4f} | agree={r['cat_agree']}/3 | {r['cat_means']}")

    # Build conservative, surgical head-scale map (only heads with strong consistent effect across >=2 categories)
    surgical_scales: dict[str, float] = {}
    for r in pos_heads[:6]:
        if r["mean_delta"] > 0.15 and r["cat_agree"] >= 2:
            surgical_scales[r["id"]] = 1.25
    for r in neg_heads[:6]:
        if r["mean_delta"] < -0.15 and r["cat_agree"] >= 2:
            surgical_scales[r["id"]] = 0.65

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "attn_layers": [x[0] for x in attn_layers],
        "head_dim": attn_layers[0][3] if attn_layers else 256,
        "n_heads": attn_layers[0][2] if attn_layers else 16,
        "surgical_scales": surgical_scales,
        "top_grounding_heads": pos_heads[:12],
        "top_interference_heads": neg_heads[:12],
        "all_heads": head_records,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved causal head map to {out_path} in {time.time() - t0:.1f}s | surgical_scales={surgical_scales}")


if __name__ == "__main__":
    main()
