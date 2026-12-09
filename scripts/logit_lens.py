#!/usr/bin/env python3
"""
MLX Logit Lens diagnostic for Qwen3.5-9B (and other MLX causal LMs).

Projects every decoder layer's last-token residual stream through final RMSNorm + lm_head
to visualize:
  1. Top-1 / Top-3 predicted tokens and probabilities at every layer (0..N-1).
  2. Next-token entropy H(l) at every layer (showing where the model is confident vs uncertain).
  3. Whether a target token/action peaks in middle layers (L12..L24) and gets suppressed late!

Usage:
  .venv/bin/python scripts/logit_lens.py --model mlx-community/Qwen3.5-9B-MLX-4bit
"""
from __future__ import annotations

import argparse
import math
import sys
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


def get_norm_and_head(model: Any) -> tuple[Any, Any]:
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    norm = getattr(inner, "norm", None) or getattr(lm, "norm", None)
    head = getattr(lm, "lm_head", None) or getattr(model, "lm_head", None)
    if head is None:
        embed = getattr(inner, "embed_tokens", None)
        if embed is not None and hasattr(embed, "as_linear"):
            head = embed.as_linear
    if norm is None or head is None:
        raise RuntimeError(f"Could not locate norm ({norm}) or lm_head ({head}) on {type(model)}")
    return norm, head


class _ResidCapture(nn.Module):
    def __init__(self, inner: nn.Module, idx: int, sink: dict[int, mx.array]) -> None:
        super().__init__()
        self["inner"] = inner
        self["idx"] = idx
        self["sink"] = sink

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = self["inner"](*args, **kwargs)
        h = out[0] if isinstance(out, tuple) else out
        self["sink"][self["idx"]] = h[0, -1, :]
        return out

    def __getattr__(self, name: str) -> Any:
        if name not in ("inner", "idx", "sink"):
            inner = dict.get(self, "inner")
            if inner is not None:
                return getattr(inner, name)
        raise AttributeError(name)


DEFAULT_PROBES: list[tuple[str, str, str]] = [
    (
        "grounded_vs_guess",
        "You control a browser. Reply with an action line (click, type, scroll, done).\n"
        "Task: Find the latest commit files in google-research/ALBERT on GitHub.\n"
        "<page url=\"https://github.com/\" title=\"GitHub\">\n"
        "searchbox \"Search or jump to...\" e4\nlinks: Pricing · Features · Explore\n</page>",
        "type",
    ),
    (
        "anti_loop_recovery",
        "You control a browser. Reply with an action line.\n"
        "<last_step_results>\nclick e22 -> The click changed nothing on the page.\n</last_step_results>\n"
        "<warning>Your last 3 steps did not change the page.</warning>\n"
        "<form>\nF3 combo \"Country\" = \"\"\n</form>\n<page>button \"Open\" e22</page>",
        "fill",
    ),
    (
        "general_reasoning",
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
        "Reply with ONLY the price of the ball in cents (a single number).",
        "5",
    ),
]


def inspect_prompt(
    model: Any,
    tokenizer: Any,
    layers: list[Any],
    norm: Any,
    head: Any,
    name: str,
    prompt_text: str,
    target_str: str,
) -> None:
    sink: dict[int, mx.array] = {}
    originals = list(layers)
    for i in range(len(layers)):
        layers[i] = _ResidCapture(originals[i], i, sink)
    try:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        toks = tokenizer.encode(prompt)
        logits = model(mx.array([toks]))
        mx.eval(logits, *sink.values())
    finally:
        for i, orig in enumerate(originals):
            layers[i] = orig

    target_ids = tokenizer.encode(target_str, add_special_tokens=False)
    target_id = target_ids[0] if target_ids else -1

    print(f"\n=== Logit Lens: {name} (target={target_str!r}, id={target_id}) ===")
    print(f"{'Layer':>5} | {'Entropy':>7} | {'P(target)':>9} | Top-3 predicted tokens")
    print("-" * 74)
    sample_layers = sorted(set([0, 4, 8, 12, 16, 18, 20, 22, 24, 26, 28, 30, len(layers) - 1]))
    for l in sample_layers:
        if l not in sink:
            continue
        h = norm(sink[l][None, None, :])
        l_logits = head(h)[0, 0, :].astype(mx.float32)
        probs = mx.softmax(l_logits, axis=-1)
        mx.eval(probs)
        p_np = np.array(probs, copy=False)
        entropy = float(-np.sum(p_np * np.log(np.clip(p_np, 1e-12, 1.0))))
        p_tgt = float(p_np[target_id]) if 0 <= target_id < len(p_np) else 0.0
        top3 = np.argsort(p_np)[-3:][::-1]
        top_str = ", ".join(f"{tokenizer.decode([int(i)])!r}:{p_np[i]:.2f}" for i in top3)
        print(f"L{l:02d}   | {entropy:7.3f} | {p_tgt:9.4f} | {top_str}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLX Logit Lens on Qwen3.5-9B")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    args = parser.parse_args()

    model, tokenizer = load(args.model)
    layers = get_decoder_layers(model)
    norm, head = get_norm_and_head(model)
    for name, prompt_text, target in DEFAULT_PROBES:
        inspect_prompt(model, tokenizer, layers, norm, head, name, prompt_text, target)


if __name__ == "__main__":
    main()
