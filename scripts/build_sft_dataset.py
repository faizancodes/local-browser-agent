#!/usr/bin/env python3
"""
Builds a leak-free full-context multi-turn SFT dataset (`train.jsonl` + `valid.jsonl`)
for H100 QLoRA/LoRA distillation (or MLX LoRA) from one or more harvested shard directories.

Strictly enforces:
  1. Only tasks with `pass === true` in `results.jsonl` (verified DOM/fact pass).
  2. Only main `local-brain.ts` action conversations (excludes helper/reader calls).
  3. Zero overlap with frozen `test16` or `webvoyager` test task IDs (hard abort on violation).
  4. Full multi-turn trajectories (`--full-multiturn`): keeps the complete `[system, u1, a1, ..., uK, aK]`
     conversation per passing task so every assistant turn is trained with true multi-turn context!
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

FROZEN_TEST_IDS: set[str] = {
    "t2-bonigarcia-web-form", "t2-httpbin-pizza", "t2-qavbox-signup", "t2-blazedemo-purchase",
    "h24-primeng-multiselect", "h24-softui-choices", "h26-preline-select", "h26-devextreme-tagbox",
    "h30-porsche-multiselect", "h30-material-select", "h31-spectrum-picker", "h31-calcite-combobox",
    "h18-naoj-history", "h18-bnc-cronologia", "h19-ncl-history", "h19-orst-history",
    "wv-arxiv-10", "wv-arxiv-11", "wv-arxiv-17", "wv-github-3", "wv-github-7", "wv-github-8",
    "wv-cambridge-0", "wv-cambridge-17", "wv-cambridge-21", "wv-espn-15",
}


def is_main_brain_turn(messages: list[dict[str, Any]]) -> bool:
    if len(messages) < 2:
        return False
    sys_txt = str(messages[0].get("content", "")) if messages[0].get("role") == "system" else ""
    return "control a web browser" in sys_txt.lower() or "reply with 1 to 6 action lines" in sys_txt.lower()


def clip_text(content: str, max_chars: int) -> str:
    if len(content) <= max_chars:
        return content
    head = int(max_chars * 0.75)
    tail = max_chars - head - 24
    return f"{content[:head]}\n...(clipped)...\n{content[-tail:]}"


def load_shard(shard_dir: Path) -> tuple[dict[str, list[list[dict[str, str]]]], int]:
    results_path = shard_dir / "results.jsonl"
    raw_path = shard_dir / "raw_turns.jsonl"
    if not results_path.exists() or not raw_path.exists():
        return {}, 0

    results = [json.loads(l) for l in results_path.read_text("utf-8").splitlines() if l.strip()]
    for r in results:
        if r.get("task") in FROZEN_TEST_IDS:
            raise SystemExit(f"LEAKAGE DETECTED: frozen test task '{r.get('task')}' found in {results_path}!")

    windows: list[tuple[float, float, str, bool]] = []
    for r in results:
        end_ts = datetime.fromisoformat(r["at"].replace("Z", "+00:00")).timestamp()
        start_ts = end_ts - float(r.get("secs", 0)) - 2.0
        windows.append((start_ts, end_ts + 0.5, str(r["task"]), bool(r.get("pass"))))

    raw_turns = [json.loads(l) for l in raw_path.read_text("utf-8").splitlines() if l.strip()]
    by_task: dict[str, list[list[dict[str, str]]]] = {}

    for row in raw_turns:
        ts = float(row.get("ts", 0))
        msgs = row.get("messages") or []
        reply = str(row.get("reply") or "").strip()
        if not reply or not is_main_brain_turn(msgs):
            continue
        matched: tuple[str, bool] | None = None
        for s_ts, e_ts, tid, passed in windows:
            if s_ts <= ts <= e_ts:
                matched = (tid, passed)
                break
        if matched is None or not matched[1]:
            continue
        tid = matched[0]
        convo = [{"role": str(m["role"]), "content": str(m["content"])} for m in msgs]
        convo.append({"role": "assistant", "content": reply})
        by_task.setdefault(tid, []).append(convo)

    return by_task, len(results)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free full-context multi-turn SFT dataset")
    parser.add_argument("--shards", nargs="+", required=True, help="One or more shard directories containing results.jsonl + raw_turns.jsonl")
    parser.add_argument("--out-dir", default="data/sft-h100-dataset")
    parser.add_argument("--max-chars", type=int, default=28000, help="Max total chars per multi-turn conversation (~7.5k tokens)")
    args = parser.parse_args()

    all_by_task: dict[str, list[list[dict[str, str]]]] = {}
    total_tasks_run = 0
    for sd in args.shards:
        by_task, n_run = load_shard(Path(sd))
        total_tasks_run += n_run
        for tid, convos in by_task.items():
            # Keep the longest (complete) multi-turn trajectory per passing task
            best = max(convos, key=len)
            if tid not in all_by_task or len(best) > len(all_by_task[tid][0]):
                all_by_task[tid] = [best]

    passed_tasks = sorted(all_by_task.keys())
    if not passed_tasks:
        raise SystemExit("No verified PASS trajectories found across shards!")

    # Build clean full-context multi-turn conversations (and count total assistant turns)
    examples_by_task: dict[str, dict[str, Any]] = {}
    total_assistant_turns = 0
    for tid in passed_tasks:
        convo = all_by_task[tid][0]
        total_len = sum(len(m["content"]) for m in convo)
        if total_len > args.max_chars:
            # Gently clip only oversized user observations while preserving system + all assistant turns verbatim
            user_indices = [i for i, m in enumerate(convo) if m["role"] == "user"]
            fixed_len = sum(len(m["content"]) for i, m in enumerate(convo) if m["role"] != "user")
            user_budget = max(2000, (args.max_chars - fixed_len) // max(1, len(user_indices)))
            convo = [
                {"role": m["role"], "content": clip_text(m["content"], user_budget) if m["role"] == "user" else m["content"]}
                for m in convo
            ]
        total_assistant_turns += sum(1 for m in convo if m["role"] == "assistant")
        examples_by_task[tid] = {"task_id": tid, "messages": convo}

    # Hold out ~12% of passing tasks (deterministic stride) for validation
    val_tasks = {tid for i, tid in enumerate(passed_tasks) if i % 8 == 7}
    if not val_tasks:
        val_tasks = {passed_tasks[-1]}

    train_rows = [examples_by_task[t] for t in passed_tasks if t not in val_tasks]
    valid_rows = [examples_by_task[t] for t in passed_tasks if t in val_tasks]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "valid.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in valid_rows) + "\n", encoding="utf-8"
    )
    print(
        f"Built leak-free full-context SFT dataset in {out_dir}:\n"
        f"  PASS tasks: {len(passed_tasks)}/{total_tasks_run} | total assistant turns: {total_assistant_turns}\n"
        f"  train.jsonl: {len(train_rows)} full multi-turn trajectories\n"
        f"  valid.jsonl: {len(valid_rows)} full multi-turn trajectories"
    )


if __name__ == "__main__":
    main()
