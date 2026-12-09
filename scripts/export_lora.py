#!/usr/bin/env python3
"""
MLX-native Lodestar Exact PEFT LoRA Compiler (`mlp.down_proj`, rank-1 per layer).

Compiles residual-stream steering directions from `steering/<model>.json` into a standard
zero-overhead MLX LoRA adapter (`adapter_config.json` + `adapters.safetensors`) loadable via:
  - `mlx_lm.load(model, adapter_path="steering/qwen3.5-9b-lora")`
  - `mlx_lm.server --model ... --adapter-path steering/qwen3.5-9b-lora`
  - `scripts/steered_mlx_server.py --adapter-path steering/qwen3.5-9b-lora`

Implements the exact dual ridge constant-functional algorithm from Lodestar's `interp/lora_export.py`:
  For each targeted layer l with desired residual push v_l [d_model]:
    1. Capture mlp.down_proj input activations X_cal [T, d_ff] on diverse calibration prompts.
    2. Solve a_l* = X_cal^T (X_cal X_cal^T + lam I_T)^{-1} 1_T, normalized so mean(X_val @ a_l*) == 1.0.
    3. Set lora_a [d_ff, 1] = (a_l* * s)[:, None], lora_b [1, d_model] = (v_l / s)[None, :]
       where s = sqrt(||v_l|| / ||a_l*||) for optimal fp16/bf16 dynamic range.
  Then MLX LoRALinear computes:
    down_proj(x) + scale * ((x @ lora_a) @ lora_b) ≈ down_proj(x) + 1.0 * v_l
  with zero Python hooks and zero runtime overhead.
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
from mlx_lm import load
from steered_mlx_server import SteeringPack, get_decoder_layers

CALIBRATION_TEXTS: tuple[str, ...] = (
    "Task: Select Medium size and enter Ada Lovelace.\n<form>\nF1 text \"Full name\" = \"\"\nF2 select \"Size\" = \"Choose\"\n</form>",
    "Task: Find when the observatory was founded and who directed it.\n<page url=\"https://obs.example/\">links: About · History · Staff</page>",
    "Task: Pick Ocean Blue and Coral Reef in Multiple Selection.\n<form>\nF3 combos \"Multiple Selection\" = \"\"\n</form>",
    "Task: Filter the countries table for Norway.\n<tables>\ntable 1 \"Countries\": 200 rows; columns: Country | Area | Pop\n</tables>",
    "Explain the difference between TCP and UDP in computer networking.",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    p = arr[0]\n    return quicksort([x for x in arr[1:] if x < p]) + [p] + quicksort([x for x in arr[1:] if x >= p])",
    "Task: Remove Option 3 and add Option 6 in Preselect multiple values.\n<form>\nF4 widgets \"Preselect multiple values\" = \"Option 3, Option 4\"\n</form>",
    "Task: What year did the museum open and who was its first curator?\n<page>Opened in 1963 under curator Dr. Elena Vance.</page>",
)


class _DownProjCapture(nn.Module):
    """Lightweight wrapper around layer.mlp.down_proj to record input activations X [B, T, d_ff]."""

    def __init__(self, inner: nn.Module, sink: list[np.ndarray]) -> None:
        super().__init__()
        self.inner = inner
        self._sink = sink

    def __call__(self, x: mx.array) -> mx.array:
        mx.eval(x)
        arr = np.array(x.astype(mx.float32), copy=False)
        self._sink.append(arr.reshape(-1, arr.shape[-1]))
        return self.inner(x)


def fit_constant_functional(
    X_cal: np.ndarray,
    X_val: np.ndarray,
    lam_grid: tuple[float, ...] = (0.005, 0.02, 0.1, 0.5),
) -> tuple[np.ndarray, dict[str, float]]:
    """Solve `a* = argmin ||X_cal a - 1||^2 + lam ||a||^2` via dual T×T system."""
    Xc = X_cal.astype(np.float64, copy=False)
    Xv = X_val.astype(np.float64, copy=False) if len(X_val) > 0 else Xc
    T = int(Xc.shape[0])
    G = Xc @ Xc.T
    tr_scale = max(float(np.trace(G)) / T, 1e-6)
    ones = np.ones(T, dtype=np.float64)
    eye = np.eye(T, dtype=np.float64)

    best_a: np.ndarray | None = None
    best_std = math.inf
    best_stats: dict[str, float] = {}

    for lam_rel in lam_grid:
        lam = lam_rel * tr_scale
        alpha = np.linalg.solve(G + lam * eye, ones)
        a = Xc.T @ alpha
        val_proj = Xv @ a
        mean_v = float(val_proj.mean())
        if abs(mean_v) < 1e-6:
            continue
        a_norm = a / mean_v
        vp = Xv @ a_norm
        sd = float(vp.std())
        if sd < best_std:
            best_std = sd
            best_a = a_norm.astype(np.float32)
            best_stats = {
                "lam_rel": float(lam_rel),
                "val_mean": round(float(vp.mean()), 4),
                "val_std": round(sd, 4),
                "val_p10": round(float(np.quantile(vp, 0.10)), 4),
                "val_p90": round(float(np.quantile(vp, 0.90)), 4),
                "a_norm": round(float(np.linalg.norm(best_a)), 4),
            }

    if best_a is None:
        raise RuntimeError("Failed to fit constant functional on calibration activations.")
    return best_a, best_stats


def detect_layer_prefix(model: nn.Module) -> str:
    """Detect the exact MLX parameter prefix for decoder layers (e.g. 'language_model.model.layers')."""
    from mlx.utils import tree_flatten

    for name, _ in tree_flatten(model.parameters()):
        if ".layers.0.mlp.down_proj." in name:
            return name.split(".layers.0.")[0] + ".layers"
        if name.startswith("layers.0.mlp.down_proj."):
            return "layers"
    return "model.layers"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Lodestar steering pack into a zero-overhead MLX LoRA adapter")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    parser.add_argument("--steering", default="steering/qwen3.5-9b.json")
    parser.add_argument("--recipes", default="action_only,form_fill", help="Comma-separated recipes to bake into LoRA")
    parser.add_argument("--scale", type=float, default=1.0, help="Global steering scale multiplier")
    parser.add_argument("--out", default="steering/qwen3.5-9b-lora")
    args = parser.parse_args()

    t0 = time.time()
    pack = SteeringPack(Path(args.steering))
    recipe_names = [r.strip() for r in args.recipes.split(",") if r.strip()]
    pushes = pack.build_pushes(recipe_names, scale=args.scale)
    if not pushes:
        raise SystemExit(f"No valid recipes found in {recipe_names}. Available: {list(pack.directions.keys())}")

    target_layers = sorted(pushes.keys())
    print(f"Compiling recipes {recipe_names} (scale={args.scale}) at layers {target_layers}...")

    model, tokenizer = load(args.model)
    layers = get_decoder_layers(model)
    prefix = detect_layer_prefix(model)
    print(f"Model loaded in {time.time() - t0:.1f}s | {len(layers)} layers | prefix='{prefix}'")

    # Capture mlp.down_proj input activations on train/val split of calibration texts
    split = len(CALIBRATION_TEXTS) - 2
    train_texts, val_texts = CALIBRATION_TEXTS[:split], CALIBRATION_TEXTS[split:]

    def capture(texts: tuple[str, ...]) -> dict[int, np.ndarray]:
        sinks: dict[int, list[np.ndarray]] = {l: [] for l in target_layers}
        originals: dict[int, nn.Module] = {}
        for l in target_layers:
            originals[l] = layers[l].mlp.down_proj
            layers[l].mlp.down_proj = _DownProjCapture(originals[l], sinks[l])
        try:
            for txt in texts:
                prompt = tokenizer.apply_chat_template(
                    [{"role": "user", "content": txt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                toks = tokenizer.encode(prompt)
                logits = model(mx.array([toks]))
                mx.eval(logits)
        finally:
            for l, orig in originals.items():
                layers[l].mlp.down_proj = orig
        return {l: np.concatenate(sinks[l], axis=0) for l in target_layers}

    cal_train = capture(train_texts)
    cal_val = capture(val_texts)

    # Solve constant functional a_l* per targeted layer and build MLX LoRA tensors
    # Note: MLX linear_to_lora_layers applies LoRA to the last `num_layers` layers.
    # For non-targeted layers within that tail, we set lora_a/lora_b = 0 (exact no-op).
    min_layer = min(target_layers)
    num_lora_layers = len(layers) - min_layer
    d_ff = int(cal_train[target_layers[0]].shape[-1])
    d_model = int(pushes[target_layers[0]].shape[0])

    weights: dict[str, mx.array] = {}
    layer_stats: dict[str, Any] = {}

    for l in range(min_layer, len(layers)):
        key_base = f"{prefix}.{l}.mlp.down_proj"
        if l in pushes:
            v_l = np.array(pushes[l].astype(mx.float32), copy=False)
            a_l, stats = fit_constant_functional(cal_train[l], cal_val[l])
            v_norm = float(np.linalg.norm(v_l))
            a_norm = float(np.linalg.norm(a_l))
            s = math.sqrt(max(v_norm, 1e-8) / max(a_norm, 1e-8))
            # MLX LoRALinear: (x @ lora_a) @ lora_b with lora_a [d_ff, r], lora_b [r, d_model]
            lora_a = (a_l * s)[:, None].astype(np.float16)
            lora_b = (v_l / s)[None, :].astype(np.float16)
            weights[f"{key_base}.lora_a"] = mx.array(lora_a)
            weights[f"{key_base}.lora_b"] = mx.array(lora_b)
            layer_stats[str(l)] = {**stats, "push_norm": round(v_norm, 4)}
            print(f"  layer {l:2d}: push_norm={v_norm:.4f} val_mean={stats['val_mean']:.4f} val_std={stats['val_std']:.4f}")
        else:
            weights[f"{key_base}.lora_a"] = mx.zeros((d_ff, 1), dtype=mx.float16)
            weights[f"{key_base}.lora_b"] = mx.zeros((1, d_model), dtype=mx.float16)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), weights)

    cfg = {
        "fine_tune_type": "lora",
        "num_layers": num_lora_layers,
        "lora_parameters": {
            "rank": 1,
            "scale": 1.0,
            "dropout": 0.0,
            "keys": ["mlp.down_proj"],
        },
        "lodestar_meta": {
            "model": args.model,
            "steering_pack": str(args.steering),
            "recipes": recipe_names,
            "scale": args.scale,
            "target_layers": target_layers,
            "layer_stats": layer_stats,
        },
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Sanity check: verify mlx_lm.load(model, adapter_path=out_dir) loads cleanly
    print(f"Saved {len(weights)} tensors to {out_dir}/adapters.safetensors ({(out_dir / 'adapters.safetensors').stat().st_size / 1024:.1f} KB)")
    del model
    mx.clear_cache()
    _, _ = load(args.model, adapter_path=str(out_dir))
    print(f"Verified mlx_lm.load(..., adapter_path='{out_dir}') in {time.time() - t0:.1f}s total!")


if __name__ == "__main__":
    main()
