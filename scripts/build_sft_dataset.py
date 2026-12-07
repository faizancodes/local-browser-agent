#!/usr/bin/env python3
"""
Builds a leak-free `mlx_lm.lora` chat SFT dataset (`train.jsonl` + `valid.jsonl`) from
verified PASS trajectories harvested by `scripts/claude_teacher_proxy.py`.

Strictly filters:
  1. Only tasks with `pass === true` in `results.jsonl` (verified DOM/fact pass).
  2. Only main `local-brain.ts` action turns (has `LOCAL_SYSTEM_PROMPT`, excludes helper calls).
  3. Zero overlap with frozen `test16` or `webvoyager` test task IDs.
  4. Clips ultra-long user prompts so training stays well within 32 GB Apple Silicon RAM.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

# Hard-coded frozen test IDs — abort if any ever appear in training data!
FROZEN_TEST_IDS: set[str] = {
    "t2-bonigarcia-web-form", "t2-httpbin-pizza", "t2-qavbox-signup", "t2-blazedemo-purchase",
    "h24-primeng-multiselect", "h24-softui-choices", "h26-preline-select", "h26-devextreme-tagbox",
    "h30-porsche-multiselect", "h30-material-select", "h31-spectrum-picker", "h31-calcite-combobox",
    "h18-naoj-history", "h18-bnc-cronologia", "h19-ncl-history", "h19-orst-history",
    "wv-arxiv-10", "wv-arxiv-11", "wv-arxiv-17", "wv-github-3", "wv-github-7", "wv-github-8",
    "wv-cambridge-0", "wv-cambridge-17", "wv-cambridge-21", "wv-espn-15",
}


def extract_task_text(messages: list[dict[str, Any]]) -> str:
    for m in messages:
        if m.get("role") == "user":
            hit = re.search(r"<task>([\s\S]*?)</task>", str(m.get("content", "")))
            if hit:
                return hit.group(1).strip()
    return ""


def is_main_brain_turn(messages: list[dict[str, Any]]) -> bool:
    if len(messages) < 2:
        return False
    sys_txt = str(messages[0].get("content", "")) if messages[0].get("role") == "system" else ""
    return "control a web browser" in sys_txt.lower() or "reply with 1 to 6 action lines" in sys_txt.lower()


def clip_message_content(content: str, max_chars: int) -> str:
    if len(content) <= max_chars:
        return content
    head = int(max_chars * 0.72)
    tail = max_chars - head - 30
    return f"{content[:head]}\n...(clipped)...\n{content[-tail:]}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free mlx_lm.lora SFT dataset from harvested PASS traces")
    parser.add_argument("--raw-turns", required=True, help="JSONL produced by claude_teacher_proxy.py")
    parser.add_argument("--results", required=True, help="results.jsonl from npm run bench")
    parser.add_argument("--out-dir", default="data/sft-mlx")
    parser.add_argument("--max-chars", type=int, default=12000, help="Max total chars per training example")
    args = parser.parse_args()

    results = [json.loads(l) for l in Path(args.results).read_text("utf-8").splitlines() if l.strip()]
    for r in results:
        if r.get("task") in FROZEN_TEST_IDS:
            raise SystemExit(f"LEAKAGE DETECTED: frozen test task '{r.get('task')}' found in {args.results}!")

    # Map each task run to its time window using `at` timestamp (ISO) and `secs`
    from datetime import datetime

    task_windows: list[tuple[float, float, str, bool]] = []
    for r in results:
        end_ts = datetime.fromisoformat(r["at"].replace("Z", "+00:00")).timestamp()
        start_ts = end_ts - float(r.get("secs", 0)) - 2.0
        task_windows.append((start_ts, end_ts + 0.5, str(r["task"]), bool(r.get("pass"))))

    raw_turns = [json.loads(l) for l in Path(args.raw_turns).read_text("utf-8").splitlines() if l.strip()]

    # Group turns by task and keep ONLY turns from verified PASS tasks
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in raw_turns:
        ts = float(row.get("ts", 0))
        msgs = row.get("messages") or []
        reply = str(row.get("reply") or "").strip()
        if not reply or not is_main_brain_turn(msgs):
            continue
        matched_task: tuple[str, bool] | None = None
        for start_ts, end_ts, tid, passed in task_windows:
            if start_ts <= ts <= end_ts:
                matched_task = (tid, passed)
                break
        if matched_task is None or not matched_task[1]:
            continue
        tid = matched_task[0]
        # Keep [system, latest user turn, assistant reply] capped cleanly so every example fits in <= 1024 tokens
        # without ever truncating the assistant reply at the end.
        sys_msg = next((m for m in msgs if m.get("role") == "system"), None)
        last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), None)
        if not last_user:
            continue
        clean_msgs: list[dict[str, str]] = []
        if sys_msg:
            clean_msgs.append({"role": "system", "content": str(sys_msg["content"])})
        user_cap = max(800, args.max_chars - (len(str(sys_msg["content"])) if sys_msg else 0) - len(reply))
        clean_msgs.append({"role": "user", "content": clip_message_content(str(last_user["content"]), user_cap)})
        clean_msgs.append({"role": "assistant", "content": reply})
        by_task.setdefault(tid, []).append({"messages": clean_msgs})

    passed_tasks = sorted(by_task.keys())
    if not passed_tasks:
        raise SystemExit("No verified PASS task turns found! Check raw_turns.jsonl and results.jsonl.")

    # Hold out 2 passing tasks for validation, rest for training (task-level split)
    val_tasks = set(passed_tasks[-max(2, len(passed_tasks) // 6):])
    train_examples: list[dict[str, Any]] = []
    valid_examples: list[dict[str, Any]] = []
    for tid, exs in by_task.items():
        if tid in val_tasks:
            valid_examples.extend(exs)
        else:
            train_examples.extend(exs)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in train_examples) + "\n", encoding="utf-8"
    )
    (out_dir / "valid.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in valid_examples) + "\n", encoding="utf-8"
    )
    print(
        f"Built leak-free SFT dataset in {out_dir}: "
        f"{len(passed_tasks)}/{len(results)} PASS tasks | "
        f"train={len(train_examples)} turns ({len(passed_tasks) - len(val_tasks)} tasks) | "
        f"valid={len(valid_examples)} turns ({len(val_tasks)} tasks)"
    )


if __name__ == "__main__":
    main()
