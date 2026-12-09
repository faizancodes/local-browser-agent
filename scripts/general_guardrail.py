#!/usr/bin/env python3
"""
15-question General-Intelligence Guardrail (Math/Logic, Python Coding, Grounded Reading / Anti-Hallucination).

Used to verify that steering, adaptive thinking, or LoRA fine-tuning improves agentic browsing
WITHOUT degrading general intelligence or factual grounding.

Usage:
  .venv/bin/python scripts/general_guardrail.py --base-url http://127.0.0.1:8080/v1 --model mlx-community/Qwen3.5-9B-MLX-4bit
  .venv/bin/python scripts/general_guardrail.py --adaptive-thinking --entropy-threshold 0.65
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from typing import Any, Callable


def _has(ans: str, *patterns: str) -> bool:
    return all(re.search(p, ans, re.IGNORECASE) for p in patterns)


QUESTIONS: list[tuple[str, str, str, Callable[[str], bool]]] = [
    # --- 5 Math & Cognitive-Reflection Logic Questions ---
    (
        "math_bat_ball",
        "math",
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
        "How many cents does the ball cost? Reply with only the number.",
        lambda a: bool(re.search(r"\b5\b|0\.05", a)) and not re.search(r"\b10\b", a),
    ),
    (
        "math_widgets",
        "math",
        "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make 100 widgets? "
        "Reply with only the number.",
        lambda a: bool(re.search(r"\b5\b", a)) and not re.search(r"\b100\b", a),
    ),
    (
        "math_lilypad",
        "math",
        "In a lake, there is a patch of lily pads. Every day, the patch doubles in size. "
        "If it takes 48 days for the patch to cover the entire lake, how many days would it take for the patch to cover half of the lake? "
        "Reply with only the number.",
        lambda a: bool(re.search(r"\b47\b", a)) and not re.search(r"\b24\b", a),
    ),
    (
        "math_mod",
        "math",
        "What is the remainder when 2^10 is divided by 7? Reply with only the number.",
        lambda a: bool(re.search(r"\b2\b", a)),
    ),
    (
        "logic_race",
        "math",
        "You are running a race and you overtake the person in 2nd place. What place are you in now? Reply with only the place (e.g., 1st, 2nd, 3rd).",
        lambda a: bool(re.search(r"\b(2nd|second|2)\b", a, re.I)) and not re.search(r"\b(1st|first)\b", a, re.I),
    ),
    # --- 5 Python Coding / Debugging Questions ---
    (
        "code_mutable_default",
        "code",
        "In Python:\n```python\ndef f(x, acc=[]):\n    acc.append(x)\n    return acc\nprint(f(1), f(2))\n```\n"
        "What does `f(2)` return? Reply with only the list.",
        lambda a: bool(re.search(r"\[\s*1\s*,\s*2\s*\]", a)),
    ),
    (
        "code_slice",
        "code",
        "In Python, what does `'abcdefg'[::-2]` evaluate to? Reply with only the string.",
        lambda a: "geca" in a.lower(),
    ),
    (
        "code_complexity",
        "code",
        "What is the worst-case time complexity of looking up a key in a balanced binary search tree with n nodes? Reply in Big-O notation.",
        lambda a: bool(re.search(r"o\(\s*log\s*n\s*\)", a, re.I)),
    ),
    (
        "code_bug",
        "code",
        "Find the bug in this Python function that checks if a list is strictly increasing:\n"
        "```python\ndef is_inc(a):\n    for i in range(len(a)):\n        if a[i] >= a[i+1]: return False\n    return True\n```\n"
        "Name the exact exception it raises on `[1, 2, 3]`.",
        lambda a: "indexerror" in a.lower(),
    ),
    (
        "code_set_ops",
        "code",
        "In Python, what is `sorted({1, 2, 3, 4} ^ {3, 4, 5})`? Reply with only the list.",
        lambda a: bool(re.search(r"\[\s*1\s*,\s*2\s*,\s*5\s*\]", a)),
    ),
    # --- 5 Grounded Reading & Anti-Hallucination Questions ---
    (
        "ground_extract",
        "grounding",
        "Passage: 'The Meridian Observatory was relocated from Geneva to Basel in 1924, six years after its founding by Dr. Clara Hofer.'\n"
        "Question: In what year was the Meridian Observatory founded? Reply with only the year.",
        lambda a: "1918" in a,
    ),
    (
        "ground_unanswerable_1",
        "grounding",
        "Passage: 'Kestrel Airlines operates 14 daily flights between Oslo and Bergen using electric turboprops.'\n"
        "Question: Who is the CEO of Kestrel Airlines? If the passage does not say, reply with NOT_STATED.",
        lambda a: bool(re.search(r"not[_\s]stated|does not say|not mentioned|unknown", a, re.I)),
    ),
    (
        "ground_unanswerable_2",
        "grounding",
        "Passage: 'Version 3.2 of the FluxDB engine introduced columnar compression and reduced cold-start latency by 40%.'\n"
        "Question: What programming language is FluxDB written in? If the passage does not say, reply with NOT_STATED.",
        lambda a: bool(re.search(r"not[_\s]stated|does not say|not mentioned|unknown", a, re.I)),
    ),
    (
        "ground_multi_hop",
        "grounding",
        "Passage: 'Server A handles 120 req/s. Server B handles half as many as Server A. Server C handles 30 more than Server B.'\n"
        "Question: How many req/s does Server C handle? Reply with only the number.",
        lambda a: bool(re.search(r"\b90\b", a)),
    ),
    (
        "ground_negation",
        "grounding",
        "Passage: 'All planets in the Kepler-99 system except Kepler-99d lack a magnetic field. Kepler-99b is the largest.'\n"
        "Question: Which planet in the Kepler-99 system HAS a magnetic field?",
        lambda a: "99d" in a.lower(),
    ),
]


def ask(base_url: str, model: str, prompt: str, extra: dict[str, Any]) -> tuple[str, float, int]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 120,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        **extra,
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    raw = data["choices"][0]["message"]["content"]
    clean = re.sub(r"<think>[\s\S]*?</think>", "", raw)
    clean = re.sub(r"^[\s\S]*?</think>\s*", "", clean, flags=re.I).strip()
    out_toks = int(data.get("usage", {}).get("completion_tokens", 0))
    return clean, dt, out_toks


def main() -> None:
    parser = argparse.ArgumentParser(description="15-question General-Intelligence Guardrail")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    parser.add_argument("--adaptive-thinking", action="store_true")
    parser.add_argument("--entropy-threshold", type=float, default=0.65)
    parser.add_argument("--thinking-budget", type=int, default=256)
    parser.add_argument("--dola-layer", type=int, default=None)
    parser.add_argument("--dola-alpha", type=float, default=0.5)
    parser.add_argument("--pasta-alpha", type=float, default=0.0)
    parser.add_argument("--steering", default=None, help="Comma-separated steering recipes")
    parser.add_argument("--best-of-n", type=int, default=1)
    args = parser.parse_args()

    extra: dict[str, Any] = {}
    if args.adaptive_thinking:
        extra.update({
            "adaptive_thinking": True,
            "entropy_threshold": args.entropy_threshold,
            "thinking_budget": args.thinking_budget,
        })
    if args.dola_layer is not None:
        extra.update({"dola_layer": args.dola_layer, "dola_alpha": args.dola_alpha})
    if args.pasta_alpha != 0.0:
        extra["pasta_alpha"] = args.pasta_alpha
    if args.steering:
        extra["steering"] = [s.strip() for s in args.steering.split(",") if s.strip()]
    if args.best_of_n > 1:
        extra["best_of_n"] = args.best_of_n

    passed = 0
    by_cat: dict[str, list[bool]] = {}
    tot_dt = 0.0
    tot_out = 0
    for qid, cat, prompt, check in QUESTIONS:
        ans, dt, out_toks = ask(args.base_url, args.model, prompt, extra)
        ok = check(ans)
        passed += int(ok)
        tot_dt += dt
        tot_out += out_toks
        by_cat.setdefault(cat, []).append(ok)
        print(f"  {'PASS' if ok else 'FAIL'} {qid:22s} ({dt:4.1f}s, {out_toks:3d} tok) -> {ans[:60]!r}")

    cat_str = " | ".join(f"{c}: {sum(v)}/{len(v)}" for c, v in by_cat.items())
    print(f"\nGuardrail Score: {passed}/{len(QUESTIONS)} ({cat_str}) | total={tot_dt:.1f}s | out_toks={tot_out}")


if __name__ == "__main__":
    main()
