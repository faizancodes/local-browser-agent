#!/usr/bin/env python3
"""
Isolated ephemeral Modal H100 full-8k-context LoRA SFT trainer for Qwen3.5-9B.

Zero conflict with any existing Modal apps or volumes:
  - Dedicated ephemeral App: `lba-qwen35-sft` (invoked via `modal run`, auto-terminates on exit)
  - Dedicated Volume: `lba-sft-vol` (stores HF model cache + output adapter)

Trains a LoRA adapter (`r=16, alpha=32` on `gate_proj, up_proj, down_proj` across all 32 layers)
at full 8,192-token multi-turn context in bf16 with exact assistant-only loss masking,
selects the best validation-loss checkpoint, and writes the PEFT adapter locally.

Usage:
  modal run scripts/modal_sft.py \
      --train-path data/sft-h100-dataset/train.jsonl \
      --valid-path data/sft-h100-dataset/valid.jsonl \
      --out-dir adapters/qwen3.5-9b-h100-peft
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import modal

APP_NAME = "lba-qwen35-sft"
VOL_NAME = "lba-sft-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.52.0",
        "peft>=0.15.0",
        "accelerate>=1.5.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.29.0",
        "sentencepiece",
        "protobuf",
    )
    .env({"HF_HOME": "/vol/hf_cache", "TOKENIZERS_PARALLELISM": "false"})
)


def _format_and_mask(
    tokenizer: Any,
    messages: list[dict[str, str]],
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """Builds exact Qwen3.5 chat tokens + assistant-only labels (-100 for system/user/think tokens)."""
    input_ids: list[int] = []
    labels: list[int] = []

    for i, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            seg = f"<|im_start|>system\n{content}<|im_end|>\n"
            toks = tokenizer.encode(seg, add_special_tokens=False)
            input_ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "user":
            seg = f"<|im_start|>user\n{content}<|im_end|>\n"
            toks = tokenizer.encode(seg, add_special_tokens=False)
            input_ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "assistant":
            # Match steered_mlx_server.py exact format (empty <think> block before assistant reply)
            prefix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            body = f"{content}<|im_end|>\n"
            p_toks = tokenizer.encode(prefix, add_special_tokens=False)
            b_toks = tokenizer.encode(body, add_special_tokens=False)
            input_ids.extend(p_toks)
            labels.extend([-100] * len(p_toks))
            input_ids.extend(b_toks)
            labels.extend(b_toks)

    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]
    return input_ids, labels


@app.function(
    image=image,
    gpu="H100",
    volumes={"/vol": vol},
    timeout=3600,
)
def train_lora_h100(
    train_jsonl: str,
    valid_jsonl: str,
    model_id: str = "Qwen/Qwen3.5-9B",
    max_seq_len: int = 8192,
    epochs: int = 3,
    lr: float = 1e-4,
    rank: int = 16,
    grad_accum: int = 4,
) -> dict[str, bytes]:
    import time
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.time()
    print(f"[H100] Loading {model_id} in bf16...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def build_split(raw_jsonl: str) -> list[tuple[list[int], list[int]]]:
        items = []
        for line in raw_jsonl.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            ids, lbls = _format_and_mask(tokenizer, row["messages"], max_seq_len)
            if any(x != -100 for x in lbls):
                items.append((ids, lbls))
        return items

    train_data = build_split(train_jsonl)
    valid_data = build_split(valid_jsonl)
    lens = [len(x[0]) for x in train_data]
    print(
        f"[H100] Loaded in {time.time() - t0:.1f}s | train={len(train_data)} valid={len(valid_data)} | "
        f"seq_len min={min(lens)} med={sorted(lens)[len(lens)//2]} max={max(lens)}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(train_data) / grad_accum) * epochs)
    warmup_steps = max(2, int(total_steps * 0.08))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    def eval_loss() -> float:
        model.eval()
        tot_loss = 0.0
        tot_toks = 0
        with torch.no_grad():
            for ids, lbls in valid_data:
                x = torch.tensor([ids], dtype=torch.long, device=model.device)
                y = torch.tensor([lbls], dtype=torch.long, device=model.device)
                n_asst = int((y != -100).sum().item())
                if n_asst == 0:
                    continue
                out = model(input_ids=x, labels=y)
                tot_loss += float(out.loss.item()) * n_asst
                tot_toks += n_asst
        model.train()
        return tot_loss / max(1, tot_toks)

    init_val = eval_loss()
    print(f"[H100] epoch=0 val_loss={init_val:.4f}", flush=True)

    best_val = init_val
    best_dir = Path("/vol/best_adapter")
    best_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_dir)

    import random
    rng = random.Random(42)

    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_data)))
        rng.shuffle(order)
        optimizer.zero_grad()
        ep_loss = 0.0
        ep_n = 0

        for step_idx, idx in enumerate(order, 1):
            ids, lbls = train_data[idx]
            x = torch.tensor([ids], dtype=torch.long, device=model.device)
            y = torch.tensor([lbls], dtype=torch.long, device=model.device)
            out = model(input_ids=x, labels=y)
            loss = out.loss / grad_accum
            loss.backward()
            ep_loss += float(out.loss.item())
            ep_n += 1

            if step_idx % grad_accum == 0 or step_idx == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        val = eval_loss()
        train_avg = ep_loss / max(1, ep_n)
        marker = ""
        if val < best_val:
            best_val = val
            model.save_pretrained(best_dir)
            marker = " *BEST*"
        print(
            f"[H100] epoch={ep}/{epochs} train_loss={train_avg:.4f} val_loss={val:.4f} "
            f"elapsed={time.time() - t0:.1f}s{marker}",
            flush=True,
        )

    vol.commit()
    files: dict[str, bytes] = {}
    for fname in ("adapter_config.json", "adapter_model.safetensors"):
        p = best_dir / fname
        if p.exists():
            files[fname] = p.read_bytes()
    print(
        f"[H100] Done in {time.time() - t0:.1f}s | best_val={best_val:.4f} | "
        f"adapter_size={len(files.get('adapter_model.safetensors', b'')) / 1024 / 1024:.2f} MB",
        flush=True,
    )
    return files


@app.local_entrypoint()
def main(
    train_path: str = "data/sft-h100-dataset/train.jsonl",
    valid_path: str = "data/sft-h100-dataset/valid.jsonl",
    out_dir: str = "adapters/qwen3.5-9b-h100-peft",
    model_id: str = "Qwen/Qwen3.5-9B",
    max_seq_len: int = 8192,
    epochs: int = 3,
    lr: float = 1e-4,
    rank: int = 16,
) -> None:
    train_jsonl = Path(train_path).read_text("utf-8")
    valid_jsonl = Path(valid_path).read_text("utf-8")
    print(f"Uploading {len(train_jsonl.splitlines())} train + {len(valid_jsonl.splitlines())} valid trajectories to Modal H100...")
    files = train_lora_h100.remote(
        train_jsonl=train_jsonl,
        valid_jsonl=valid_jsonl,
        model_id=model_id,
        max_seq_len=max_seq_len,
        epochs=epochs,
        lr=lr,
        rank=rank,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for fname, data in files.items():
        (out / fname).write_bytes(data)
    print(f"Saved PEFT adapter to {out}/ ({list(files.keys())})")
