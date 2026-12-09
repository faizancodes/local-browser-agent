#!/usr/bin/env python3
"""
Steered MLX HTTP Server for local-browser-agent (Apple Silicon).

Drop-in OpenAI-compatible server wrapping `mlx-lm` with mechanistic interpretability interventions:
  1. Exact-prefix hybrid KV-cache reuse (preserves Qwen3.5 empty `<think>` turns; 82–97% cache hits).
  2. Native PEFT LoRA adapter loading (`--adapter-path`, compatible with `scripts/export_lora.py`).
  3. Per-request gated residual-stream steering & orthogonal directional ablation (`steering`, `ablate`).
  4. Memory-safe PASTA attention-logit steering on causal grounding heads (`pasta_alpha`, 192 KB mask).
  5. Surgical per-head `o_proj` scaling (`--heads steering/qwen3.5-9b-heads.json`, zero overhead).
  6. Decoding interventions: DoLa (`dola_layer`, `dola_alpha`), KV-cached Best-of-N (`best_of_n`),
     bounded thinking (`thinking_budget`), and entropy-gated adaptive thinking (`adaptive_thinking`).
  7. Zero-decode Token-0 linear probes (`POST /v1/probe`, `probe_gate`) & activation capture (`POST /v1/activations`).

Usage:
  .venv/bin/python scripts/steered_mlx_server.py \
      --model mlx-community/Qwen3.5-9B-MLX-4bit \
      --steering steering/qwen3.5-9b.json \
      --heads steering/qwen3.5-9b-heads.json \
      --port 8080
"""
from __future__ import annotations

import argparse
import json
import math
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler


def get_decoder_layers(model: nn.Module) -> list[nn.Module]:
    """Finds the transformer decoder layer list across Qwen, Gemma, Llama, and VLM wrappers."""
    for path in (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("layers",),
    ):
        cur: Any = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, list) and len(cur) > 0:
            return cur
    raise RuntimeError("Could not locate decoder layers on the loaded MLX model.")


class ActiveSteering:
    """Thread-safe container for per-request residual-stream steering, ablation, DoLa, PASTA, and capture."""

    def __init__(self) -> None:
        self.layer_pushes: dict[int, mx.array] = {}
        self.layer_ablations: dict[int, list[mx.array]] = {}
        self.capture_layers: set[int] = set()
        self.captured: dict[int, np.ndarray] = {}
        self.dola_layer: int | None = None
        self.dola_hidden: mx.array | None = None
        self.pasta_heads: dict[int, list[int]] = {}
        self.pasta_n_heads: int = 16
        self.pasta_positions: list[int] = []
        self.pasta_alpha: float = 0.0

    def clear(self) -> None:
        self.layer_pushes.clear()
        self.layer_ablations.clear()
        self.capture_layers.clear()
        self.captured.clear()
        self.dola_layer = None
        self.dola_hidden = None
        self.pasta_heads.clear()
        self.pasta_positions = []
        self.pasta_alpha = 0.0


class SteeredLayer(nn.Module):
    """Lightweight wrapper around a single transformer decoder layer for residual steering & probing."""

    def __init__(self, inner: nn.Module, idx: int, state: ActiveSteering) -> None:
        super().__init__()
        self.inner = inner
        self.idx = idx
        self._state = state

    def __getattr__(self, name: str) -> Any:
        # Delegate attributes (like `is_linear`, `use_sliding`, etc.) required by mlx_lm cache builders
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "inner":
                raise
            inner = dict.get(self, "inner")
            if inner is not None:
                return getattr(inner, name)
            raise

    def __call__(self, x: mx.array, *args: Any, **kwargs: Any) -> mx.array:
        # Memory-safe PASTA attention-logit steering on causal grounding heads (only on q_len == 1, ~192 KB!)
        p_heads = self._state.pasta_heads.get(self.idx)
        if p_heads and self._state.pasta_alpha != 0.0 and self._state.pasta_positions and x.shape[1] == 1:
            cache = kwargs.get("cache") if "cache" in kwargs else (args[1] if len(args) > 1 else None)
            if cache is not None and hasattr(cache, "offset"):
                kv_len = int(cache.offset) + 1
                valid_pos = [p for p in self._state.pasta_positions if 0 <= p < kv_len]
                if valid_pos:
                    bias_np = np.zeros((1, self._state.pasta_n_heads, 1, kv_len), dtype=np.float16)
                    for h_idx in p_heads:
                        if 0 <= h_idx < self._state.pasta_n_heads:
                            bias_np[0, h_idx, 0, valid_pos] = self._state.pasta_alpha
                    pasta_mask = mx.array(bias_np, dtype=x.dtype)
                    if "mask" in kwargs:
                        kwargs = {**kwargs, "mask": pasta_mask}
                    elif len(args) >= 1:
                        args = (pasta_mask, *args[1:])
                    else:
                        kwargs = {**kwargs, "mask": pasta_mask}

        out = self.inner(x, *args, **kwargs)
        # Orthogonal directional ablation: h <- h - (h . u) u (zero-op when direction is inactive)
        abl = self._state.layer_ablations.get(self.idx)
        if abl:
            for u in abl:
                u_cast = u.astype(out.dtype)
                proj = mx.sum(out * u_cast, axis=-1, keepdims=True)
                out = out - proj * u_cast
        push = self._state.layer_pushes.get(self.idx)
        if push is not None:
            out = out + push.astype(out.dtype)
        if self._state.dola_layer == self.idx:
            self._state.dola_hidden = out[:, -1:, :]
        if self.idx in self._state.capture_layers:
            # Capture last-token residual vector [d_model] as float32 numpy array
            last = out[:, -1, :].astype(mx.float32)
            mx.eval(last)
            self._state.captured[self.idx] = np.array(last[0], dtype=np.float32)
        return out


class SteeringPack:
    """Loads Lodestar-compatible steering directions and Token-0 linear probes from JSON + NPZ."""

    def __init__(self, json_path: Path | None) -> None:
        self.directions: dict[str, dict[str, Any]] = {}
        self.probes: dict[str, dict[str, Any]] = {}
        if not json_path or not json_path.exists():
            return
        meta = json.loads(json_path.read_text("utf-8"))
        npz_path = json_path.with_suffix(".npz")
        arrays = np.load(npz_path) if npz_path.exists() else {}

        for name, spec in meta.get("directions", {}).items():
            key = spec["vector_key"]
            if key not in arrays:
                continue
            arr = arrays[key].astype(np.float32)
            norm = float(np.linalg.norm(arr))
            unit = arr / norm if norm > 1e-8 else arr
            self.directions[name] = {
                "layers": [int(l) for l in spec["layers"]],
                "dose": float(spec.get("dose", 1.0)),
                "contrast_norm": float(spec.get("contrast_norm", 1.0)),
                "vec": mx.array(arr),
                "unit": mx.array(unit),
            }

        for name, spec in meta.get("probes", {}).items():
            key = spec["weight_key"]
            if key not in arrays:
                continue
            self.probes[name] = {
                "layer": int(spec["layer"]),
                "bias": float(spec.get("bias", 0.0)),
                "threshold": float(spec.get("threshold", 0.5)),
                "weight": arrays[key].astype(np.float32),
            }

    def build_pushes(self, names: list[str], scale: float = 1.0) -> dict[int, mx.array]:
        pushes: dict[int, mx.array] = {}
        for name in names:
            d = self.directions.get(name)
            if not d or not d["layers"]:
                continue
            per_layer = (d["dose"] * scale * d["contrast_norm"] / len(d["layers"])) * d["vec"]
            for layer in d["layers"]:
                pushes[layer] = pushes[layer] + per_layer if layer in pushes else per_layer
        return pushes


class _HeadScaledOProj(nn.Module):
    """Surgical per-head scaling wrapper around self_attn.o_proj (zero latency/memory overhead)."""

    def __init__(self, inner: nn.Module, mask: mx.array) -> None:
        super().__init__()
        self["inner"] = inner
        self["mask"] = mask

    def __call__(self, x: mx.array) -> mx.array:
        return self["inner"](x * self["mask"].astype(x.dtype))

    def __getattr__(self, name: str) -> Any:
        if name not in ("inner", "mask"):
            inner = dict.get(self, "inner")
            if inner is not None:
                return getattr(inner, name)
        raise AttributeError(name)


DEFAULT_PASTA_HEADS: dict[int, list[int]] = {3: [4], 11: [0], 15: [1, 2, 11]}


class SteeredMLXEngine:
    """Thread-safe MLX inference engine with residual steering, PASTA, head scaling, and Token-0 probing."""

    def __init__(
        self,
        model_id: str,
        adapter_path: str | None = None,
        steering_path: Path | None = None,
        heads_path: Path | None = None,
        kv_bits: int | None = 4,
    ) -> None:
        self.model_id = model_id
        self.kv_bits = kv_bits
        self.lock = threading.Lock()
        self.state = ActiveSteering()
        # Prefix KV cache (max 2 entries to stay memory-safe on 32 GB): cache_key -> (token_ids, prompt_cache)
        self._kv_cache: dict[tuple[str, ...], tuple[list[int], Any]] = {}

        print(f"Loading MLX model: {model_id}" + (f" (adapter: {adapter_path})" if adapter_path else ""))
        t0 = time.time()
        self.model, self.tokenizer = load(model_id, adapter_path=adapter_path)
        self.layers = get_decoder_layers(self.model)
        for i in range(len(self.layers)):
            self.layers[i] = SteeredLayer(self.layers[i], i, self.state)
        lm = getattr(self.model, "language_model", self.model)
        inner_lm = getattr(lm, "model", lm)
        self._final_norm = getattr(inner_lm, "norm", None) or getattr(lm, "norm", None)
        self._lm_head = getattr(lm, "lm_head", None) or getattr(self.model, "lm_head", None)
        if self._lm_head is None:
            embed = getattr(inner_lm, "embed_tokens", None)
            if embed is not None and hasattr(embed, "as_linear"):
                self._lm_head = embed.as_linear
        self.pack = SteeringPack(steering_path)
        self.head_scales: dict[str, float] = {}
        self.n_heads: int = 16
        self.default_pasta_heads: dict[int, list[int]] = {k: list(v) for k, v in DEFAULT_PASTA_HEADS.items()}
        if heads_path and heads_path.exists():
            self._load_heads(heads_path)
        print(
            f"Ready in {time.time() - t0:.1f}s | {len(self.layers)} layers | "
            f"directions: {list(self.pack.directions.keys())} | probes: {list(self.pack.probes.keys())} | "
            f"heads: {len(self.head_scales)} | pasta_heads: {self.default_pasta_heads}"
        )

    def _load_heads(self, heads_path: Path) -> None:
        """Loads causal attention-head map: applies surgical o_proj scales and sets default PASTA heads."""
        hdata = json.loads(heads_path.read_text("utf-8"))
        self.n_heads = int(hdata.get("n_heads", 16))
        head_dim = int(hdata.get("head_dim", 256))
        self.head_scales = {str(k): float(v) for k, v in (hdata.get("surgical_scales") or {}).items()}
        by_layer: dict[int, dict[int, float]] = {}
        for hid, sc in self.head_scales.items():
            m = re.match(r"^L(\d+)\.H(\d+)$", hid)
            if m:
                by_layer.setdefault(int(m.group(1)), {})[int(m.group(2))] = sc
        for l_idx, hmap in by_layer.items():
            if not (0 <= l_idx < len(self.layers)):
                continue
            inner_layer = dict.get(self.layers[l_idx], "inner")
            attn = getattr(inner_layer, "self_attn", None)
            if attn is not None and hasattr(attn, "o_proj"):
                mask_np = np.ones((self.n_heads, head_dim), dtype=np.float32)
                for h_idx, sc in hmap.items():
                    if 0 <= h_idx < self.n_heads:
                        mask_np[h_idx, :] = sc
                attn.o_proj = _HeadScaledOProj(attn.o_proj, mx.array(mask_np.reshape(1, 1, -1)))

        # Derive default PASTA grounding heads from explicit `pasta_heads` or unanimous top grounding heads
        explicit = hdata.get("pasta_heads")
        if isinstance(explicit, dict) and explicit:
            self.default_pasta_heads = {int(k): [int(h) for h in v] for k, v in explicit.items()}
        else:
            unanimous = [
                h for h in (hdata.get("top_grounding_heads") or [])
                if int(h.get("cat_agree", 0)) >= 3 and float(h.get("mean_delta", 0.0)) > 0
            ][:5]
            if unanimous:
                derived: dict[int, list[int]] = {}
                for h in unanimous:
                    derived.setdefault(int(h["layer"]), []).append(int(h["head"]))
                self.default_pasta_heads = {k: sorted(v) for k, v in sorted(derived.items())}

    def format_prompt(self, messages: list[dict[str, Any]], thinking: bool = False) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            # Qwen3.5 strips empty <think>\n\n</think>\n\n from historical assistant turns when
            # enable_thinking=False, which breaks exact-prefix KV-cache reuse on hybrid GatedDeltaNet
            # layers. Keep the empty think block on historical assistant turns so Turn N+1 is an exact
            # token extension of Turn N.
            if not thinking and prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
                prompt = re.sub(
                    r"(<\|im_start\|>assistant\n)(?!<think>)",
                    r"\1<think>\n\n</think>\n\n",
                    prompt,
                )
            return prompt
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def _find_pasta_positions(self, prompt: str, tokens: list[int]) -> list[int]:
        """Finds token indices of high-signal grounding spans (<task>, <last_step_results>, <form>,
        Passage/Context/Question, and keyword-matched <page> lines) for PASTA attention biasing."""
        spans: list[tuple[int, int]] = []
        # 1. Explicit structural tags in browser prompts
        for tag in ("task", "last_step_results", "warning", "form"):
            for m in re.finditer(rf"<{tag}\b[^>]*>([\s\S]*?)</{tag}>", prompt, re.IGNORECASE):
                spans.append((m.start(), m.end()))
        # 2. Keyword-matched lines inside <page> using words from <task>
        task_m = re.search(r"<task>([\s\S]*?)</task>", prompt, re.IGNORECASE)
        if task_m:
            kws = {
                w.lower()
                for w in re.findall(r"[A-Za-z0-9]{4,}", task_m.group(1))
                if w.lower() not in {"what", "when", "where", "which", "with", "from", "that", "this", "find", "page", "site", "their", "there", "have", "about", "into", "many"}
            }
            if kws:
                for page_m in re.finditer(r"<page\b[^>]*>([\s\S]*?)</page>", prompt, re.IGNORECASE):
                    base = page_m.start()
                    pos = 0
                    for line in page_m.group(0).splitlines(keepends=True):
                        low = line.lower()
                        if sum(1 for kw in kws if kw in low) >= 1 and len(line.strip()) > 3:
                            spans.append((base + pos, base + pos + len(line)))
                        pos += len(line)
        # 3. General QA / reading / coding prompts (Passage / Context / Question / user content)
        if not spans:
            for pat in (r"(?:Passage|Context|Question):[^\n]+", r"<\|im_start\|>user\n([\s\S]*?)<\|im_end\|>"):
                for m in re.finditer(pat, prompt, re.IGNORECASE):
                    spans.append((m.start(), m.end()))
                if spans:
                    break
        if not spans:
            return []

        # Merge overlapping char spans and map proportionally/accurately via incremental token offsets
        spans.sort()
        merged: list[tuple[int, int]] = []
        for s, e in spans:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))

        # Fast exact token-span localization (decode token pieces once -> cumulative char offset)
        positions: list[int] = []
        char_pos = 0
        span_idx = 0
        # Limit emphasized tokens to at most 35% of prompt so PASTA sharpens attention instead of flattening it
        max_pos = max(16, int(len(tokens) * 0.35))
        for ti, tid in enumerate(tokens):
            piece = self.tokenizer.decode([tid])
            next_char = char_pos + len(piece)
            while span_idx < len(merged) and merged[span_idx][1] <= char_pos:
                span_idx += 1
            if span_idx < len(merged) and next_char > merged[span_idx][0] and char_pos < merged[span_idx][1]:
                positions.append(ti)
                if len(positions) >= max_pos:
                    break
            char_pos = next_char
        return positions

    def _prefill_activations(self, prompt: str, layers: list[int]) -> tuple[dict[int, np.ndarray], int]:
        tokens = self.tokenizer.encode(prompt)
        x = mx.array([tokens])
        self.state.clear()
        self.state.capture_layers = set(layers)
        try:
            logits = self.model(x)
            mx.eval(logits)
            return dict(self.state.captured), len(tokens)
        finally:
            self.state.clear()

    def probe(self, messages: list[dict[str, Any]], probe_name: str, thinking: bool = False) -> dict[str, Any]:
        spec = self.pack.probes.get(probe_name)
        if spec is None:
            raise KeyError(f"Unknown probe '{probe_name}'. Loaded: {list(self.pack.probes.keys())}")
        prompt = self.format_prompt(messages, thinking=thinking)
        with self.lock:
            acts, n_toks = self._prefill_activations(prompt, [spec["layer"]])
        h = acts[spec["layer"]]
        logit = float(np.dot(h, spec["weight"]) + spec["bias"])
        prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))
        return {
            "probe": probe_name,
            "layer": spec["layer"],
            "score": round(logit, 4),
            "prob": round(prob, 4),
            "threshold": spec["threshold"],
            "pass": prob >= spec["threshold"],
            "prompt_tokens": n_toks,
        }

    def activations(self, messages: list[dict[str, Any]], layers: list[int] | None = None) -> dict[str, Any]:
        prompt = self.format_prompt(messages, thinking=False)
        target_layers = layers if layers is not None else list(range(len(self.layers)))
        with self.lock:
            acts, n_toks = self._prefill_activations(prompt, target_layers)
        return {
            "prompt_tokens": n_toks,
            "num_layers": len(self.layers),
            "activations": {str(k): v.tolist() for k, v in acts.items()},
        }

    def _get_or_create_cache(
        self, tokens: list[int], cache_key: tuple[str, ...]
    ) -> tuple[Any, list[int], int]:
        """Reuses prefix KV cache on exact prefix match (works even on non-trimmable hybrid layers)."""
        entry = self._kv_cache.get(cache_key)
        if entry is not None:
            cached_toks, pcache = entry
            # Exact prefix hit: cached_toks is a strict prefix of tokens (no trimming needed!)
            if 0 < len(cached_toks) < len(tokens) and tokens[: len(cached_toks)] == cached_toks:
                return pcache, tokens[len(cached_toks) :], len(cached_toks)
            # Partial prefix hit when cache is trimmable
            if can_trim_prompt_cache(pcache):
                lcp = 0
                limit = min(len(cached_toks), len(tokens) - 1)
                while lcp < limit and cached_toks[lcp] == tokens[lcp]:
                    lcp += 1
                if lcp > 64:
                    trim_prompt_cache(pcache, len(cached_toks) - lcp)
                    return pcache, tokens[lcp:], lcp
        # Fresh cache (evict oldest if > 2 entries to bound RAM)
        if len(self._kv_cache) >= 2 and cache_key not in self._kv_cache:
            self._kv_cache.pop(next(iter(self._kv_cache)))
        return make_prompt_cache(self.model), tokens, 0

    def _save_kv_cache(self, cache_key: tuple[str, ...], tokens: list[int], gen_ids: list[int], pcache: Any) -> None:
        """Persists updated prompt cache synced to actual KVCache.offset for exact-prefix reuse."""
        all_toks = tokens + gen_ids
        kv_offsets = [getattr(c, "offset", None) for c in pcache]
        cache_len = next(
            (o for o in kv_offsets if isinstance(o, int) and o > 0),
            len(tokens) + max(0, len(gen_ids) - 1),
        )
        if 0 < cache_len <= len(all_toks):
            self._kv_cache[cache_key] = (all_toks[:cache_len], pcache)
        else:
            self._kv_cache.pop(cache_key, None)

    def _build_dola_processor(self, dola_layer: int, dola_alpha: float) -> Any:
        """Builds a GPU-native DoLa (Layer-Contrastive Decoding) logits processor with 0.1 plausibility cutoff."""
        self.state.dola_layer = dola_layer
        plaus_log = math.log(0.1)

        def _dola_proc(_toks: mx.array, lg: mx.array) -> mx.array:
            h_e = self.state.dola_hidden
            if h_e is None:
                return lg
            lg_e = self._lm_head(self._final_norm(h_e))[:, -1, :].astype(mx.float32)
            lg_f = lg.astype(mx.float32)
            lp_f = lg_f - mx.logsumexp(lg_f, axis=-1, keepdims=True)
            lp_e = lg_e - mx.logsumexp(lg_e, axis=-1, keepdims=True)
            cutoff = mx.max(lp_f, axis=-1, keepdims=True) + plaus_log
            contrasted = lp_f - dola_alpha * lp_e
            return mx.where(lp_f >= cutoff, contrasted, mx.array(-1e9, dtype=mx.float32)).astype(lg.dtype)

        return _dola_proc

    def _generate_best_of_n(
        self,
        messages: list[dict[str, Any]],
        feed_tokens: list[int],
        pcache: Any,
        gen_kwargs: dict[str, Any],
        best_of_n: int,
        stop_words: list[str],
    ) -> tuple[str, list[int]]:
        """KV-Cached Best-of-N: single prefill + snapshot/restore + self-consistency/logprob/anti-repeat critic."""
        def _clone_state(obj: Any) -> Any:
            if isinstance(obj, mx.array):
                return mx.array(obj)
            if isinstance(obj, tuple):
                return tuple(_clone_state(x) for x in obj)
            if isinstance(obj, list):
                return [_clone_state(x) for x in obj]
            return obj

        if len(feed_tokens) > 1:
            pre_logits = self.model(mx.array([feed_tokens[:-1]]), cache=pcache)
            mx.eval(pre_logits)
            for c in pcache:
                mx.eval(c.state)
            seed_toks = [feed_tokens[-1]]
        else:
            seed_toks = feed_tokens

        base_snap = [_clone_state(c.state) for c in pcache]
        last_asst = next(
            (str(m.get("content", "")).strip() for m in reversed(messages) if m.get("role") == "assistant"),
            "",
        )
        candidates: list[dict[str, Any]] = []
        cand_temps = [0.0] + [0.55] * (best_of_n - 1)
        base_kwargs = {k: v for k, v in gen_kwargs.items() if k not in ("kv_bits", "quantized_kv_start")}

        for ci, c_temp in enumerate(cand_temps):
            if ci > 0:
                for c, st in zip(pcache, base_snap):
                    c.state = _clone_state(st)
            c_sampler = make_sampler(temp=c_temp, top_p=0.9 if c_temp > 0 else 1.0)
            c_kwargs = {**base_kwargs, "sampler": c_sampler, "prompt_cache": pcache}
            c_text = ""
            c_ids: list[int] = []
            c_logps: list[float] = []
            for resp in stream_generate(self.model, self.tokenizer, seed_toks, **c_kwargs):
                c_text += resp.text
                c_ids.append(resp.token)
                if hasattr(resp, "logprobs") and resp.logprobs is not None:
                    c_logps.append(float(resp.logprobs[resp.token].item()))
                if stop_words:
                    hit = next((sw for sw in stop_words if sw in c_text), None)
                    if hit is not None:
                        c_text = c_text[: c_text.index(hit)]
                        break
            candidates.append({
                "text": c_text,
                "ids": c_ids,
                "norm": re.sub(r"\s+", " ", c_text.strip().lower()),
                "mean_lp": sum(c_logps) / max(1, len(c_logps)),
                "snap": [_clone_state(c.state) for c in pcache],
            })

        counts: dict[str, int] = {}
        for cand in candidates:
            counts[cand["norm"]] = counts.get(cand["norm"], 0) + 1
        best_cand = None
        best_score = -1e9
        for ci, cand in enumerate(candidates):
            score = cand["mean_lp"]
            if counts[cand["norm"]] > 1 and cand["norm"]:
                score += 2.0 * (counts[cand["norm"]] - 1)
            if not cand["norm"]:
                score -= 5.0
            if last_asst and cand["text"].strip() == last_asst:
                score -= 1.5
            if ci == 0:
                score += 0.05
            if score > best_score:
                best_score = score
                best_cand = cand

        assert best_cand is not None
        for c, st in zip(pcache, best_cand["snap"]):
            c.state = st
        text, gen_ids = best_cand["text"], best_cand["ids"]
        del base_snap, candidates
        mx.clear_cache()
        return text, gen_ids

    def chat_completion(self, req: dict[str, Any]) -> dict[str, Any]:
        messages = req.get("messages", [])
        max_tokens = int(req.get("max_tokens", 600))
        temperature = float(req.get("temperature", 0.0))
        stop_words: list[str] = req.get("stop") or []
        if isinstance(stop_words, str):
            stop_words = [stop_words]
        thinking = bool(req.get("chat_template_kwargs", {}).get("enable_thinking", False))
        adaptive_thinking = bool(req.get("adaptive_thinking", False))
        entropy_threshold = float(req.get("entropy_threshold", 0.65))
        dola_layer = req.get("dola_layer")
        dola_layer = int(dola_layer) if dola_layer is not None else None
        dola_alpha = float(req.get("dola_alpha", 0.5))
        pasta_alpha = float(req.get("pasta_alpha", 0.0))
        best_of_n = max(1, min(5, int(req.get("best_of_n", 1))))
        ablate_names: list[str] = [str(x) for x in (req.get("ablate") or [])]
        probe_gate = req.get("probe_gate")

        steering_cfg = req.get("steering")
        recipe_names: list[str] = []
        scale = 1.0
        if isinstance(steering_cfg, list):
            recipe_names = [str(x) for x in steering_cfg]
        elif isinstance(steering_cfg, dict):
            recipe_names = [str(x) for x in steering_cfg.get("recipes", [])]
            scale = float(steering_cfg.get("scale", 1.0))

        prompt = self.format_prompt(messages, thinking=thinking)
        tokens = self.tokenizer.encode(prompt)
        sampler = make_sampler(temp=temperature)
        t0 = time.time()

        with self.lock:
            self.state.clear()
            if recipe_names:
                self.state.layer_pushes = self.pack.build_pushes(recipe_names, scale=scale)
            if ablate_names:
                for name in ablate_names:
                    spec = self.pack.directions.get(name)
                    if spec is not None:
                        u = spec["unit"]
                        for layer in spec["layers"]:
                            self.state.layer_ablations.setdefault(int(layer), []).append(u)
            if pasta_alpha != 0.0:
                req_pasta_heads = req.get("pasta_heads")
                if isinstance(req_pasta_heads, dict) and req_pasta_heads:
                    self.state.pasta_heads = {int(k): [int(h) for h in v] for k, v in req_pasta_heads.items()}
                else:
                    self.state.pasta_heads = {k: list(v) for k, v in self.default_pasta_heads.items()}
                self.state.pasta_n_heads = self.n_heads
                self.state.pasta_alpha = pasta_alpha
                self.state.pasta_positions = self._find_pasta_positions(prompt, tokens)
            try:
                text = ""
                prompt_tokens = len(tokens)
                cached_tokens = 0
                gen_tokens = 0
                gen_ids: list[int] = []
                finish_reason = "stop"
                probe_info: dict[str, Any] | None = None
                token0_entropy: float | None = None
                adaptive_triggered = False

                # Single-pass probe_gate: prefill ONCE, check Token-0 probe, and reuse the same KV cache if it passes
                if probe_gate and probe_gate in self.pack.probes:
                    spec = self.pack.probes[probe_gate]
                    pcache = make_prompt_cache(self.model)
                    self.state.capture_layers = {spec["layer"]}
                    logits = self.model(mx.array([tokens]), cache=pcache)
                    mx.eval(logits)
                    h = self.state.captured[spec["layer"]]
                    self.state.capture_layers.clear()
                    score = float(np.dot(h, spec["weight"]) + spec["bias"])
                    prob = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, score))))
                    probe_info = {"probe": probe_gate, "prob": round(prob, 4), "pass": prob >= spec["threshold"]}
                    if prob < spec["threshold"]:
                        return {
                            "id": f"chatcmpl-{int(t0 * 1000)}",
                            "object": "chat.completion",
                            "created": int(t0),
                            "model": req.get("model", self.model_id),
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "NO"}, "finish_reason": "stop"}],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": 0,
                                "total_tokens": prompt_tokens,
                                "prompt_tokens_details": {"cached_tokens": 0},
                            },
                            "probe_gate": probe_info,
                        }
                    # Probe passed: sample token 0 from already-computed logits and continue decoding with the same cache
                    first_tok = int(mx.argmax(logits[0, -1, :]).item())
                    eos_ids = getattr(self.tokenizer, "eos_token_ids", set())
                    if first_tok not in eos_ids:
                        gen_ids.append(first_tok)
                        text = self.tokenizer.decode([first_tok])
                        gen_tokens = 1
                        if max_tokens > 1:
                            gen_kwargs: dict[str, Any] = {
                                "max_tokens": max_tokens - 1,
                                "sampler": sampler,
                                "prompt_cache": pcache,
                            }
                            for resp in stream_generate(self.model, self.tokenizer, [first_tok], **gen_kwargs):
                                text += resp.text
                                gen_ids.append(resp.token)
                                gen_tokens += 1
                                if stop_words:
                                    hit = next((sw for sw in stop_words if sw in text), None)
                                    if hit is not None:
                                        text = text[: text.index(hit)]
                                        break
                else:
                    cache_key = tuple(sorted(recipe_names)) + tuple(f"!{a}" for a in sorted(ablate_names))
                    pcache, feed_tokens, cached_tokens = self._get_or_create_cache(tokens, cache_key)
                    logits_processors: list[Any] = []
                    if dola_layer is not None and self._final_norm is not None and self._lm_head is not None:
                        logits_processors.append(self._build_dola_processor(dola_layer, dola_alpha))

                    gen_kwargs: dict[str, Any] = {
                        "max_tokens": max_tokens,
                        "sampler": sampler,
                        "prompt_cache": pcache,
                    }
                    if logits_processors:
                        gen_kwargs["logits_processors"] = logits_processors
                    if self.kv_bits is not None and pasta_alpha == 0.0:
                        gen_kwargs["kv_bits"] = self.kv_bits
                        gen_kwargs["quantized_kv_start"] = 2048

                    # If PASTA is active, prefill tokens[:-1] first so Token 0 runs at q_len==1 with PASTA mask!
                    if pasta_alpha != 0.0 and len(feed_tokens) > 1 and not adaptive_thinking and best_of_n == 1:
                        pre_logits = self.model(mx.array([feed_tokens[:-1]]), cache=pcache)
                        mx.eval(pre_logits)
                        feed_tokens = [feed_tokens[-1]]

                    # KV-Cached Best-of-N with Self-Consistency + Logprob + Anti-Repeat Critic
                    if best_of_n > 1 and not adaptive_thinking and not thinking:
                        text, gen_ids = self._generate_best_of_n(
                            messages, feed_tokens, pcache, gen_kwargs, best_of_n, stop_words
                        )
                        gen_tokens = len(gen_ids)
                        self._save_kv_cache(cache_key, tokens, gen_ids, pcache)
                    else:
                        # Entropy-Gated Adaptive Thinking: prefill ONCE, measure Token-0 entropy H;
                        # only branch into bounded <think> when H >= entropy_threshold!
                        if adaptive_thinking and not thinking:
                            logits = self.model(mx.array([feed_tokens]), cache=pcache)
                            probs = mx.softmax(logits[0, -1, :].astype(mx.float32), axis=-1)
                            ent = -mx.sum(probs * mx.log(mx.clip(probs, 1e-12, 1.0)))
                            first_tok_mx = mx.argmax(logits[0, -1, :])
                            mx.eval(ent, first_tok_mx)
                            token0_entropy = float(ent.item())
                            if token0_entropy >= entropy_threshold:
                                adaptive_triggered = True
                                thinking = True
                                think_prompt = self.format_prompt(messages, thinking=True)
                                tokens = self.tokenizer.encode(think_prompt)
                                prompt_tokens = len(tokens)
                                pcache = make_prompt_cache(self.model)
                                feed_tokens = tokens
                                cached_tokens = 0
                                gen_kwargs["prompt_cache"] = pcache
                                gen_kwargs["max_tokens"] = max(max_tokens, 640)
                            else:
                                # Confident turn: reuse already-computed Token 0 and continue directly!
                                first_tok = int(first_tok_mx.item())
                                eos_ids = getattr(self.tokenizer, "eos_token_ids", set())
                                if first_tok not in eos_ids:
                                    gen_ids.append(first_tok)
                                    text = self.tokenizer.decode([first_tok])
                                    gen_tokens = 1
                                    feed_tokens = [first_tok]
                                    gen_kwargs["max_tokens"] = max(1, max_tokens - 1)
                                else:
                                    feed_tokens = []

                        stopped_early = False
                        thinking_budget = int(req.get("thinking_budget", 256 if adaptive_triggered else 384)) if thinking else 0
                        forced_close = False
                        if feed_tokens:
                            for resp in stream_generate(self.model, self.tokenizer, feed_tokens, **gen_kwargs):
                                text += resp.text
                                gen_ids.append(resp.token)
                                gen_tokens += 1
                                if thinking_budget and gen_tokens >= thinking_budget and "</think>" not in text:
                                    forced_close = True
                                    break
                                if stop_words and (not thinking or "</think>" in text):
                                    hit = next((sw for sw in stop_words if sw in text), None)
                                    if hit is not None:
                                        text = text[: text.index(hit)]
                                        stopped_early = True
                                        break
                            else:
                                if gen_tokens >= max_tokens:
                                    finish_reason = "length"

                        # If bounded thinking hit its budget before </think>, close the think block and decode the action
                        if forced_close:
                            close_str = "\n</think>\n\n"
                            text += close_str
                            close_ids = self.tokenizer.encode(close_str, add_special_tokens=False)
                            gen_ids.extend(close_ids)
                            rem_max = max(64, min(256, max_tokens - gen_tokens))
                            cont_kwargs = {**gen_kwargs, "max_tokens": rem_max}
                            for resp in stream_generate(self.model, self.tokenizer, close_ids, **cont_kwargs):
                                text += resp.text
                                gen_ids.append(resp.token)
                                gen_tokens += 1
                                if stop_words:
                                    hit = next((sw for sw in stop_words if sw in text), None)
                                    if hit is not None:
                                        text = text[: text.index(hit)]
                                        stopped_early = True
                                        break

                        # Save updated cache for exact-prefix reuse on the next turn.
                        self._save_kv_cache(cache_key, tokens, gen_ids, pcache)
            finally:
                self.state.clear()

        dt = time.time() - t0
        hit_pct = int(100 * cached_tokens / max(1, prompt_tokens))
        ent_tag = f" H={token0_entropy:.2f}({'THINK' if adaptive_triggered else 'DIRECT'})" if token0_entropy is not None else ""
        pasta_tag = f" pasta={pasta_alpha:g}" if pasta_alpha != 0.0 else ""
        print(
            f"[mlx] prompt={prompt_tokens} cached={cached_tokens} ({hit_pct}%) gen={gen_tokens} "
            f"dt={dt:.1f}s steer={recipe_names}{pasta_tag}{ent_tag}",
            flush=True,
        )

        return {
            "id": f"chatcmpl-{int(t0 * 1000)}",
            "object": "chat.completion",
            "created": int(t0),
            "model": req.get("model", self.model_id),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": gen_tokens,
                "total_tokens": prompt_tokens + gen_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
            "steering_applied": recipe_names,
            **({"probe_gate": probe_info} if probe_info else {}),
        }


def make_handler(engine: SteeredMLXEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # keep terminal clean

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "directions": list(engine.pack.directions.keys()),
                                "probes": list(engine.pack.probes.keys()),
                                "heads": len(engine.head_scales),
                                "pasta_heads": {str(k): v for k, v in engine.default_pasta_heads.items()},
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown GET path: {self.path}"})

        def do_POST(self) -> None:
            path = self.path.rstrip("/")
            try:
                body = self._read_json()
                if path == "/v1/chat/completions":
                    self._send_json(200, engine.chat_completion(body))
                elif path == "/v1/probe":
                    res = engine.probe(
                        body.get("messages", []),
                        body.get("probe", "answerable"),
                        thinking=bool(body.get("thinking", False)),
                    )
                    self._send_json(200, res)
                elif path == "/v1/activations":
                    self._send_json(200, engine.activations(body.get("messages", []), body.get("layers")))
                else:
                    self._send_json(404, {"error": f"Unknown POST path: {self.path}"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Steered MLX OpenAI-compatible server")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    parser.add_argument("--adapter-path", default=None)
    parser.add_argument("--steering", default=None, help="Path to steering JSON pack")
    parser.add_argument("--heads", default=None, help="Path to surgical attention-head scales JSON")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--kv-bits", type=int, default=4)
    args = parser.parse_args()

    engine = SteeredMLXEngine(
        model_id=args.model,
        adapter_path=args.adapter_path,
        steering_path=Path(args.steering) if args.steering else None,
        heads_path=Path(args.heads) if args.heads else None,
        kv_bits=args.kv_bits if args.kv_bits > 0 else None,
    )
    server = HTTPServer((args.host, args.port), make_handler(engine))
    print(f"Listening on http://{args.host}:{args.port}/v1 (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")


if __name__ == "__main__":
    main()
