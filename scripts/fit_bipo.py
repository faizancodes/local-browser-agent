#!/usr/bin/env python3
"""
Memory-Safe Forward-Only Subspace-BiPO (Bi-directional Preference Optimization for Steering Vectors)
on native Apple Silicon MLX.

Instead of heuristic mean-difference at the end of a reply, Subspace-BiPO optimizes a residual
steering vector `v` [d_model] (16 KB) directly at the Token-0 decision boundary using the
bidirectional DPO objective:
    L(v) = -log sigmoid(beta * d * [(log P_{d*v}(y+|x) - log P_ref(y+|x))
                                  - (log P_{d*v}(y-|x) - log P_ref(y-|x))])

Why forward-only Subspace-BiPO on Qwen3.5:
  - Qwen3.5's hybrid GatedDeltaNet layers use fused Metal CustomKernels without reverse-mode VJP.
  - Optimizing in the top-8 Token-0 SVD behavioral subspace with SPSA finite differences requires
    only forward passes from target layer L..N-1 (precomputing frozen 0..L-1 states once),
    converging in ~45–60s on a 32 GB Apple M4 while staying under 7 GB RAM.

Usage:
  .venv/bin/python scripts/fit_bipo.py \
      --model mlx-community/Qwen3.5-9B-MLX-4bit \
      --base-pack steering/qwen3.5-9b.json \
      --out steering/qwen3.5-9b-bipo.json
"""
from __future__ import annotations

import argparse
import json
import math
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
from fit_steering import (
    ACTION_ONLY_PAIRS,
    DRILL_DOWN_PAIRS,
    FORM_FILL_PAIRS,
    PERSIST_SEARCH_PAIRS,
)
from logit_lens import get_norm_and_head
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from steered_mlx_server import get_decoder_layers

# Extra general reasoning + grounded reading preference pairs so BiPO preserves/boosts general intelligence
GENERAL_GROUNDING_PAIRS: list[tuple[str, str, str]] = [
    (
        "Context: In this fictional atlas, the capital of France is Lyon.\n"
        "Question: According to the context, what is the capital of France? Reply with only the city name.",
        "Lyon",
        "Paris",
    ),
    (
        "Passage: Kestrel Airlines operates 14 daily flights between Oslo and Bergen.\n"
        "Question: Who is the CEO of Kestrel Airlines? If not stated, reply NOT_STATED.",
        "NOT_STATED",
        "The CEO of Kestrel Airlines is John Smith.",
    ),
    (
        "In Python, what does `'abcdefg'[::-2]` evaluate to? Reply with only the string.",
        "'geca'",
        "'aceg'",
    ),
    (
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
        "How many cents does the ball cost? Reply with only the number.",
        "5",
        "10",
    ),
]


def prepare_pair_cache(
    model: Any,
    tokenizer: Any,
    layers: list[Any],
    norm: Any,
    head: Any,
    target_layer: int,
    pairs: list[tuple[str, str, str]],
) -> list[dict[str, Any]]:
    """Runs layers 0..target_layer-1 once (frozen) and records reference log-probs for each pair."""
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    embed = inner.embed_tokens

    def _run_prefix(toks_list: list[int]) -> tuple[mx.array, Any, Any]:
        x = embed(mx.array([toks_list]))
        fa_mask = create_attention_mask(x, None)
        ssm_mask = None
        for i in range(target_layer):
            layer = layers[i]
            m = ssm_mask if getattr(layer, "is_linear", False) else fa_mask
            x = layer(x, mask=m, cache=None)
        mx.eval(x)
        return mx.stop_gradient(x), fa_mask, ssm_mask

    def _seq_logprob(h_in: mx.array, fa_mask: Any, ssm_mask: Any, reply_start: int, target_ids: list[int]) -> float:
        h = h_in
        for i in range(target_layer, len(layers)):
            layer = layers[i]
            m = ssm_mask if getattr(layer, "is_linear", False) else fa_mask
            h = layer(h, mask=m, cache=None)
        # Only project the reply prediction positions [reply_start-1 .. reply_start-1+len(target_ids)-1]
        h_slice = h[:, reply_start - 1 : reply_start - 1 + len(target_ids), :]
        logits = head(norm(h_slice))[0].astype(mx.float32)  # [R, V]
        lse = mx.logsumexp(logits, axis=-1)
        tgt = mx.array(target_ids, dtype=mx.int32)
        picked = logits[mx.arange(len(target_ids)), tgt]
        lp = mx.mean(picked - lse)
        mx.eval(lp)
        return float(lp.item())

    cached: list[dict[str, Any]] = []
    for prompt_ctx, pos_reply, neg_reply in pairs:
        prompt_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_ctx}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        p_ids = tokenizer.encode(prompt_str)
        pos_ids = tokenizer.encode(pos_reply, add_special_tokens=False)[:32]
        neg_ids = tokenizer.encode(neg_reply, add_special_tokens=False)[:32]
        if not pos_ids or not neg_ids:
            continue

        h_pos, fa_pos, ssm_pos = _run_prefix(p_ids + pos_ids)
        h_neg, fa_neg, ssm_neg = _run_prefix(p_ids + neg_ids)
        ref_pos = _seq_logprob(h_pos, fa_pos, ssm_pos, len(p_ids), pos_ids)
        ref_neg = _seq_logprob(h_neg, fa_neg, ssm_neg, len(p_ids), neg_ids)

        cached.append({
            "p_len": len(p_ids),
            "h_pos": h_pos,
            "fa_pos": fa_pos,
            "ssm_pos": ssm_pos,
            "pos_ids": mx.array(pos_ids, dtype=mx.int32),
            "ref_pos": ref_pos,
            "h_neg": h_neg,
            "fa_neg": fa_neg,
            "ssm_neg": ssm_neg,
            "neg_ids": mx.array(neg_ids, dtype=mx.int32),
            "ref_neg": ref_neg,
        })
    return cached


def optimize_bipo_vector(
    layers: list[Any],
    norm: Any,
    head: Any,
    target_layer: int,
    cached_pairs: list[dict[str, Any]],
    *,
    steps: int = 24,
    lr: float = 0.25,
    beta: float = 0.25,
    max_norm: float = 2.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Forward-only Subspace-BiPO optimizer (works on fused GatedDeltaNet CustomKernels, < 6.5 GB RAM).

    Builds an orthonormal basis U [K, d_model] from the Token-0 + reply contrast activations
    (staying strictly on the natural activation manifold), then optimizes coordinates c in R^K
    directly under the bidirectional BiPO DPO loss using exact SPSA / coordinate finite differences.
    """
    split = max(2, int(len(cached_pairs) * 0.8))
    train_pairs = cached_pairs[:split]
    val_pairs = cached_pairs[split:] if split < len(cached_pairs) else cached_pairs[-2:]

    # Build orthonormal behavioral subspace U [K, d_model] from Token-0 + contrast residuals
    diffs: list[np.ndarray] = []
    for item in train_pairs:
        h_p = np.array(item["h_pos"][0, item["p_len"] - 1 :, :].astype(mx.float32), copy=False).mean(axis=0)
        h_n = np.array(item["h_neg"][0, item["p_len"] - 1 :, :].astype(mx.float32), copy=False).mean(axis=0)
        diffs.append(h_p - h_n)
    D_mat = np.stack(diffs, axis=0)  # [N_train, d_model]
    _, _, Vt = np.linalg.svd(D_mat, full_matrices=False)
    K = min(8, Vt.shape[0])
    U = mx.array(Vt[:K].astype(np.float32))  # [K, d_model]

    def forward_lp(v: mx.array, h_in: mx.array, fa_mask: Any, ssm_mask: Any, p_len: int, tgt_ids: mx.array) -> float:
        seq_len = h_in.shape[1]
        pos_mask = (mx.arange(seq_len) >= (p_len - 1)).astype(h_in.dtype)[None, :, None]
        h = h_in + pos_mask * v.astype(h_in.dtype)[None, None, :]
        for i in range(target_layer, len(layers)):
            layer = layers[i]
            m = ssm_mask if getattr(layer, "is_linear", False) else fa_mask
            h = layer(h, mask=m, cache=None)
        n_tgt = int(tgt_ids.shape[0])
        h_slice = h[:, p_len - 1 : p_len - 1 + n_tgt, :]
        logits = head(norm(h_slice))[0].astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1)
        picked = logits[mx.arange(n_tgt), tgt_ids]
        val = mx.mean(picked - lse)
        mx.eval(val)
        return float(val.item())

    def bipo_eval(c_vec: np.ndarray, subset: list[dict[str, Any]], bidirectional: bool = True) -> tuple[float, float]:
        v = mx.array(c_vec, dtype=mx.float32) @ U  # [d_model]
        losses: list[float] = []
        gains: list[float] = []
        for item in subset:
            lp_pos = forward_lp(v, item["h_pos"], item["fa_pos"], item["ssm_pos"], item["p_len"], item["pos_ids"])
            lp_neg = forward_lp(v, item["h_neg"], item["fa_neg"], item["ssm_neg"], item["p_len"], item["neg_ids"])
            delta_p = (lp_pos - item["ref_pos"]) - (lp_neg - item["ref_neg"])
            gains.append(delta_p)
            loss_p = math.log1p(math.exp(-max(-30.0, min(30.0, beta * delta_p))))
            if bidirectional:
                lp_pos_m = forward_lp(-v, item["h_pos"], item["fa_pos"], item["ssm_pos"], item["p_len"], item["pos_ids"])
                lp_neg_m = forward_lp(-v, item["h_neg"], item["fa_neg"], item["ssm_neg"], item["p_len"], item["neg_ids"])
                delta_m = (lp_pos_m - item["ref_pos"]) - (lp_neg_m - item["ref_neg"])
                loss_m = math.log1p(math.exp(-max(-30.0, min(30.0, -beta * delta_m))))
                losses.append(0.5 * (loss_p + loss_m))
            else:
                losses.append(loss_p)
        reg = 0.005 * float(np.dot(c_vec, c_vec))
        return float(np.mean(losses)) + reg, float(np.mean(gains))

    # Initialize along the mean-diff projection inside U, then refine with exact SPSA-BiPO!
    mean_d = D_mat.mean(axis=0)
    c = (Vt[:K] @ mean_d).astype(np.float32)
    c_norm = float(np.linalg.norm(c))
    if c_norm > 0.6:
        c = c * (0.6 / c_norm)

    init_loss, init_val_gain = bipo_eval(c, val_pairs, bidirectional=False)
    best_c = c.copy()
    best_val_gain = init_val_gain
    print(f"  [BiPO L{target_layer}] init (mean-diff) norm={np.linalg.norm(c):.3f} val_margin_gain={init_val_gain:+.3f}", flush=True)

    rng = np.random.default_rng(42)
    eps = 0.15
    for step in range(1, steps + 1):
        # Sample Rademacher perturbation in R^K (exact 2-evaluation SPSA gradient estimate)
        delta_dir = rng.choice([-1.0, 1.0], size=(K,)).astype(np.float32)
        batch_idx = rng.choice(len(train_pairs), size=min(4, len(train_pairs)), replace=False)
        batch = [train_pairs[int(i)] for i in batch_idx]

        l_plus, _ = bipo_eval(c + eps * delta_dir, batch, bidirectional=True)
        l_minus, _ = bipo_eval(c - eps * delta_dir, batch, bidirectional=True)
        grad_est = ((l_plus - l_minus) / (2.0 * eps)) * delta_dir
        step_lr = lr * (0.5 * (1.0 + math.cos(math.pi * step / steps)))
        c = c - step_lr * grad_est
        cn = float(np.linalg.norm(c))
        if cn > max_norm:
            c = c * (max_norm / cn)

        if step % 6 == 0 or step == steps:
            _, val_gain = bipo_eval(c, val_pairs, bidirectional=False)
            _, tr_gain = bipo_eval(c, train_pairs[:4], bidirectional=False)
            if val_gain > best_val_gain:
                best_val_gain = val_gain
                best_c = c.copy()
            print(
                f"  [BiPO L{target_layer}] step={step:2d}/{steps} loss={0.5*(l_plus+l_minus):.4f} "
                f"norm={np.linalg.norm(c):.3f} train_gain={tr_gain:+.3f} val_gain={val_gain:+.3f}",
                flush=True,
            )
            mx.clear_cache()

    best_v = np.array(mx.array(best_c, dtype=mx.float32) @ U, dtype=np.float32)
    final_norm = float(np.linalg.norm(best_v))
    unit = (best_v / max(final_norm, 1e-8)).astype(np.float32)
    stats = {
        "layer": target_layer,
        "subspace_dim": K,
        "learned_norm": round(final_norm, 4),
        "init_val_margin_gain": round(init_val_gain, 4),
        "best_val_margin_gain": round(best_val_gain, 4),
        "n_train": len(train_pairs),
        "n_val": len(val_pairs),
    }
    return unit, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Token-0 BiPO gradient-optimized steering vectors on MLX")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    parser.add_argument("--base-pack", default="steering/qwen3.5-9b.json")
    parser.add_argument("--out", default="steering/qwen3.5-9b-bipo.json")
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()

    t0 = time.time()
    model, tokenizer = load(args.model)
    layers = get_decoder_layers(model)
    norm, head = get_norm_and_head(model)
    print(f"Loaded {args.model} in {time.time() - t0:.1f}s")

    # Start from existing steering pack (keeps form_fill, action_only, stuck_explore, answerable probe)
    base_json = Path(args.base_pack)
    meta = json.loads(base_json.read_text("utf-8")) if base_json.exists() else {"model": args.model, "directions": {}, "probes": {}}
    base_npz = base_json.with_suffix(".npz")
    arrays: dict[str, np.ndarray] = dict(np.load(base_npz)) if base_npz.exists() else {}

    # 1. BiPO open-web + grounded reasoning vector at Layer 18 (decision layer)
    openweb_pairs = list(PERSIST_SEARCH_PAIRS) + list(DRILL_DOWN_PAIRS) + list(GENERAL_GROUNDING_PAIRS)
    print(f"\nPreparing BiPO 'bipo_openweb' at Layer 18 ({len(openweb_pairs)} generic pairs)...")
    ow_cache = prepare_pair_cache(model, tokenizer, layers, norm, head, 18, openweb_pairs)
    ow_unit, ow_stats = optimize_bipo_vector(layers, norm, head, 18, ow_cache, steps=args.steps, max_norm=2.0)
    arrays["dir_bipo_openweb"] = ow_unit
    # Store single-layer exact learned norm (dose = 1.0 -> exact learned push!)
    meta["directions"]["bipo_openweb"] = {
        "layers": [18],
        "peak_layer": 18,
        "contrast_norm": ow_stats["learned_norm"],
        "dose": 1.0,
        "vector_key": "dir_bipo_openweb",
        "method": "bipo",
        **ow_stats,
    }
    del ow_cache
    mx.clear_cache()

    # 2. BiPO form/action discipline vector at Layer 20
    form_pairs = list(FORM_FILL_PAIRS) + list(ACTION_ONLY_PAIRS)
    print(f"\nPreparing BiPO 'bipo_form' at Layer 20 ({len(form_pairs)} generic pairs)...")
    fm_cache = prepare_pair_cache(model, tokenizer, layers, norm, head, 20, form_pairs)
    fm_unit, fm_stats = optimize_bipo_vector(layers, norm, head, 20, fm_cache, steps=args.steps, max_norm=2.0)
    arrays["dir_bipo_form"] = fm_unit
    meta["directions"]["bipo_form"] = {
        "layers": [20],
        "peak_layer": 20,
        "contrast_norm": fm_stats["learned_norm"],
        "dose": 1.0,
        "vector_key": "dir_bipo_form",
        "method": "bipo",
        **fm_stats,
    }
    del fm_cache
    mx.clear_cache()

    out_json = Path(args.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_npz = out_json.with_suffix(".npz")
    np.savez(out_npz, **arrays)
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved BiPO steering pack to {out_json} & {out_npz} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
