#!/usr/bin/env python3
"""
Subscription-only Claude Code Teacher Proxy for leak-free local-brain.ts trajectory harvesting.

Exposes an OpenAI-compatible `/v1/chat/completions` endpoint that delegates each turn to
`claude -p --tools "" --output-format json --no-session-persistence` (stripping ANTHROPIC_API_KEY
so it strictly uses Claude Max subscription auth) and records every exact `(messages, reply)`
pair to `--trace-out` for downstream `mlx_lm.lora` SFT distillation.

Usage:
  .venv/bin/python scripts/claude_teacher_proxy.py --port 8089 --trace-out data/sft-harvest/raw_turns.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any


def format_history_for_claude(messages: list[dict[str, Any]]) -> tuple[str, str]:
    sys_parts: list[str] = []
    conv_parts: list[str] = []
    for m in messages:
        role = str(m.get("role", "user"))
        content = str(m.get("content", ""))
        if role == "system":
            sys_parts.append(content)
        elif role == "user":
            conv_parts.append(f"[USER]\n{content}")
        elif role == "assistant":
            conv_parts.append(f"[ASSISTANT]\n{content}")
    sys_prompt = "\n\n".join(sys_parts).strip() or "You are a concise browser agent."
    if len(conv_parts) == 1:
        user_prompt = conv_parts[0].removeprefix("[USER]\n")
    else:
        user_prompt = (
            "Below is the conversation so far. Reply ONLY as the next [ASSISTANT] turn "
            "following the system instructions exactly (no [ASSISTANT] prefix, no markdown fences).\n\n"
            + "\n\n".join(conv_parts)
        )
    return sys_prompt, user_prompt


def call_claude_teacher(messages: list[dict[str, Any]], model: str | None = None) -> tuple[str, dict[str, Any]]:
    sys_prompt, user_prompt = format_history_for_claude(messages)
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    cmd = [
        "claude",
        "-p",
        user_prompt,
        "--system-prompt",
        sys_prompt,
        "--tools",
        "",
        "--output-format",
        "json",
        "--no-session-persistence",
    ]
    if model:
        cmd.extend(["--model", model])
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90)
    if proc.returncode != 0 and not proc.stdout.strip():
        raise RuntimeError(f"claude exited {proc.returncode}: {proc.stderr[:300]}")
    data = json.loads(proc.stdout.strip())
    reply = str(data.get("result") or "").strip()
    # Strip accidental markdown code fences
    if reply.startswith("```"):
        lines = reply.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            reply = "\n".join(lines[1:-1]).strip()
    usage = data.get("usage") or {}
    return reply, {
        "prompt_tokens": int(usage.get("input_tokens", 0)),
        "completion_tokens": int(usage.get("output_tokens", 0)),
        "total_tokens": int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0)),
    }


def make_handler(trace_path: Path, model: str | None) -> type[BaseHTTPRequestHandler]:
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/models"):
                self._send_json(200, {"status": "ok", "teacher": model or "claude-default"})
            else:
                self._send_json(404, {"error": f"Unknown GET: {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": f"Unknown POST: {self.path}"})
                    return
                messages = req.get("messages", [])
                t0 = time.time()
                reply, usage = call_claude_teacher(messages, model=model)
                dt = time.time() - t0
                # Record exact turn for SFT dataset building
                record = {
                    "ts": time.time(),
                    "n_messages": len(messages),
                    "messages": messages,
                    "reply": reply,
                    "dt": round(dt, 2),
                }
                with trace_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"[teacher] msgs={len(messages)} dt={dt:.1f}s reply={reply[:70]!r}", flush=True)
                self._send_json(
                    200,
                    {
                        "id": f"teacher-{int(t0 * 1000)}",
                        "object": "chat.completion",
                        "created": int(t0),
                        "model": req.get("model", "claude-teacher"),
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                        "usage": usage,
                    },
                )
            except Exception as exc:
                print(f"[teacher] ERROR: {exc}", flush=True)
                self._send_json(500, {"error": str(exc)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Claude subscription teacher proxy for local-brain.ts")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8089)
    parser.add_argument("--model", default=None, help="Optional claude --model override (default: subscription default)")
    parser.add_argument("--trace-out", default="data/sft-harvest/raw_turns.jsonl")
    args = parser.parse_args()

    server = HTTPServer((args.host, args.port), make_handler(Path(args.trace_out), args.model))
    print(f"Teacher proxy listening on http://{args.host}:{args.port}/v1 -> {args.trace_out}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down teacher proxy.")


if __name__ == "__main__":
    main()
