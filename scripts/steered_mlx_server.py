#!/usr/bin/env python3
"""
Steered MLX HTTP Server for local-browser-agent (Apple Silicon).

Drop-in OpenAI-compatible server wrapping `mlx-lm` with Lodestar-style mechanistic interpretability:
  1. Native PEFT LoRA adapter loading (`--adapter-path`, compatible with Lodestar's `interp/lora_export.py`).
  2. Per-request gated residual-stream steering (`steering: ["action_only", "form_fill"]` in `/v1/chat/completions`).
  3. Zero-decode Token-0 linear probes (`POST /v1/probe`) for fast answerability gating.
  4. Last-token residual activation extraction (`POST /v1/activations`) for fitting new directions/probes.

Usage:
  .venv/bin/python scripts/steered_mlx_server.py \
      --model mlx-community/Qwen3.5-9B-MLX-4bit \
      --steering steering/qwen3.5-9b.json \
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
    """Thread-safe container for per-request residual-stream steering vectors and activation capture."""

    def __init__(self) -> None:
        self.layer_pushes: dict[int, mx.array] = {}
        self.capture_layers: set[int] = set()
        self.captured: dict[int, np.ndarray] = {}

    def clear(self) -> None:
        self.layer_pushes.clear()
        self.capture_layers.clear()
        self.captured.clear()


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
        out = self.inner(x, *args, **kwargs)
        push = self._state.layer_pushes.get(self.idx)
        if push is not None:
            out = out + push.astype(out.dtype)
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
            vec = mx.array(arrays[key].astype(np.float32))
            self.directions[name] = {
                "layers": [int(l) for l in spec["layers"]],
                "dose": float(spec.get("dose", 1.0)),
                "contrast_norm": float(spec.get("contrast_norm", 1.0)),
                "vec": vec,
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


class SteeredMLXEngine:
    """Thread-safe MLX inference engine with residual steering and Token-0 probing."""

    def __init__(
        self,
        model_id: str,
        adapter_path: str | None = None,
        steering_path: Path | None = None,
        kv_bits: int | None = 4,
    ) -> None:
        self.model_id = model_id
        self.kv_bits = kv_bits
        self.lock = threading.Lock()
        self.state = ActiveSteering()
        # Prefix KV cache (max 2 entries to stay memory-safe on 32 GB): steering_key -> (token_ids, prompt_cache)
        self._kv_cache: dict[tuple[str, ...], tuple[list[int], Any]] = {}

        print(f"Loading MLX model: {model_id}" + (f" (adapter: {adapter_path})" if adapter_path else ""))
        t0 = time.time()
        self.model, self.tokenizer = load(model_id, adapter_path=adapter_path)
        self.layers = get_decoder_layers(self.model)
        for i in range(len(self.layers)):
            self.layers[i] = SteeredLayer(self.layers[i], i, self.state)
        self.pack = SteeringPack(steering_path)
        print(
            f"Ready in {time.time() - t0:.1f}s | {len(self.layers)} layers | "
            f"directions: {list(self.pack.directions.keys())} | probes: {list(self.pack.probes.keys())}"
        )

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

    def chat_completion(self, req: dict[str, Any]) -> dict[str, Any]:
        messages = req.get("messages", [])
        max_tokens = int(req.get("max_tokens", 600))
        temperature = float(req.get("temperature", 0.0))
        stop_words: list[str] = req.get("stop") or []
        if isinstance(stop_words, str):
            stop_words = [stop_words]
        thinking = bool(req.get("chat_template_kwargs", {}).get("enable_thinking", False))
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
            try:
                text = ""
                prompt_tokens = len(tokens)
                cached_tokens = 0
                gen_tokens = 0
                gen_ids: list[int] = []
                finish_reason = "stop"
                probe_info: dict[str, Any] | None = None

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
                    cache_key = tuple(sorted(recipe_names))
                    pcache, feed_tokens, cached_tokens = self._get_or_create_cache(tokens, cache_key)
                    gen_kwargs = {
                        "max_tokens": max_tokens,
                        "sampler": sampler,
                        "prompt_cache": pcache,
                    }
                    if self.kv_bits is not None:
                        gen_kwargs["kv_bits"] = self.kv_bits
                        gen_kwargs["quantized_kv_start"] = 2048

                    stopped_early = False
                    for resp in stream_generate(self.model, self.tokenizer, feed_tokens, **gen_kwargs):
                        text += resp.text
                        gen_ids.append(resp.token)
                        gen_tokens += 1
                        if stop_words:
                            hit = next((sw for sw in stop_words if sw in text), None)
                            if hit is not None:
                                text = text[: text.index(hit)]
                                stopped_early = True
                                break
                    else:
                        if gen_tokens >= max_tokens:
                            finish_reason = "length"

                    # Save updated cache for exact-prefix reuse on the next turn.
                    # Use the actual KV cache offset (stream_generate does not feed the final sampled token).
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
            finally:
                self.state.clear()

        dt = time.time() - t0
        hit_pct = int(100 * cached_tokens / max(1, prompt_tokens))
        print(
            f"[mlx] prompt={prompt_tokens} cached={cached_tokens} ({hit_pct}%) gen={gen_tokens} "
            f"dt={dt:.1f}s steer={recipe_names}",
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
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--kv-bits", type=int, default=4)
    args = parser.parse_args()

    engine = SteeredMLXEngine(
        model_id=args.model,
        adapter_path=args.adapter_path,
        steering_path=Path(args.steering) if args.steering else None,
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
