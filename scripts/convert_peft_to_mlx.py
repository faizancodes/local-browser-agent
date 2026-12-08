#!/usr/bin/env python3
"""
Converts a HuggingFace PEFT LoRA adapter (e.g. trained on Modal H100 via `scripts/modal_sft.py`)
into native MLX LoRA format (`adapters.safetensors` + `adapter_config.json`) loadable by:
  - `mlx_lm.load("mlx-community/Qwen3.5-9B-MLX-4bit", adapter_path=...)`
  - `scripts/steered_mlx_server.py --adapter-path ...`

Exact weight transpose mapping:
  HF PEFT:  y = x @ W^T + (alpha / r) * ((x @ lora_A^T) @ lora_B^T)   where lora_A: [r, in], lora_B: [out, r]
  MLX LoRA: y = x @ W^T + scale       * ((x @ lora_a)   @ lora_b)     where lora_a: [in, r], lora_b: [r, out]
  => lora_a = lora_A.T, lora_b = lora_B.T, scale = lora_alpha / r
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load


def detect_layer_prefix(model_id: str) -> tuple[str, int]:
    model, _ = load(model_id)
    prefix = "model.layers"
    max_layer = 0
    for name, _ in tree_flatten(model.parameters()):
        m = re.match(r"^(.*\.layers)\.(\d+)\.mlp\.down_proj\.", name)
        if m:
            prefix = m.group(1)
            max_layer = max(max_layer, int(m.group(2)))
    return prefix, max_layer + 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert HuggingFace PEFT LoRA to native MLX LoRA adapter")
    parser.add_argument("--peft-dir", required=True, help="Directory with adapter_config.json + adapter_model.safetensors")
    parser.add_argument("--mlx-model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    parser.add_argument("--out-dir", required=True, help="Output directory for MLX adapters.safetensors + adapter_config.json")
    args = parser.parse_args()

    peft_dir = Path(args.peft_dir)
    peft_cfg = json.loads((peft_dir / "adapter_config.json").read_text("utf-8"))
    peft_weights = mx.load(str(peft_dir / "adapter_model.safetensors"))

    rank = int(peft_cfg["r"])
    alpha = float(peft_cfg["lora_alpha"])
    scale = alpha / rank
    prefix, n_layers = detect_layer_prefix(args.mlx_model)

    mlx_weights: dict[str, mx.array] = {}
    found_keys: set[str] = set()
    min_layer = n_layers

    for k, tensor in peft_weights.items():
        # Match e.g. base_model.model.model.layers.12.mlp.down_proj.lora_A.weight
        m = re.search(r"\.layers\.(\d+)\.(mlp\.(?:gate_proj|up_proj|down_proj))\.(lora_[AB])\.weight$", k)
        if not m:
            continue
        layer_idx = int(m.group(1))
        submod = m.group(2)
        ab = "lora_a" if m.group(3) == "lora_A" else "lora_b"
        min_layer = min(min_layer, layer_idx)
        found_keys.add(submod)
        mlx_key = f"{prefix}.{layer_idx}.{submod}.{ab}"
        mlx_weights[mlx_key] = tensor.T.astype(mx.float16)

    if not mlx_weights:
        sample = list(peft_weights.keys())[:5]
        raise SystemExit(f"No matching LoRA tensors found! Sample keys: {sample}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), mlx_weights)

    mlx_cfg = {
        "fine_tune_type": "lora",
        "num_layers": n_layers - min_layer,
        "lora_parameters": {
            "rank": rank,
            "scale": scale,
            "dropout": 0.0,
            "keys": sorted(found_keys),
        },
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=2), encoding="utf-8")
    print(f"Converted {len(mlx_weights)} tensors (rank={rank}, scale={scale}, layers={min_layer}..{n_layers - 1}) -> {out_dir}")

    # Verify MLX loads the converted adapter cleanly
    mx.clear_cache()
    _, _ = load(args.mlx_model, adapter_path=str(out_dir))
    print(f"Verified mlx_lm.load('{args.mlx_model}', adapter_path='{out_dir}')!")


if __name__ == "__main__":
    main()
