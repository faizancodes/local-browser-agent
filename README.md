# local-browser-agent

A browser agent that drives a real Chromium browser with every decision made by a local model — defaulting to **Qwen3.5-9B-MLX-4bit** (5.6 GB RAM) on a custom **MLX server with Lodestar-style mechanistic activation steering**, exact-prefix hybrid KV-cache reuse (82–97% cache hit rate on follow-up turns), and Token-0 linear probes. No page, screenshot, or prompt leaves the machine, and runs cost \$0 per task.

It ships with:
- A **110-task benchmark suite** partitioned into a strict, zero-leakage **3-way split** (`train` 82 / `dev` 12 / `test` 16) across public forms, complex JS widgets, and multi-fact lookups.
- **WebVoyager-10** (`webvoyager` + disjoint `wv-train`), a timeless golden subset from `MinorJerry/WebVoyager` for open-web evaluation.
- **Identical-harness frontier CLI runners** (`claude-cli`, `codex-cli`, and `local-ab`) driving live Chromium via `agent-browser --cdp` with per-task session isolation and subscription-only auth.

---

## Quick start

Requirements: Node 22+, Python 3.10+ (for MLX steering server), and macOS Apple Silicon (tested on 32 GB M4; `Qwen3.5-9B-MLX-4bit` uses 5.6 GB RAM with `--kv-bits 4`).

```bash
# 1. Install dependencies, Chromium, .env, and optional macOS OCR helper
npm install
npm run setup

# 2. Verify your environment
npm run doctor
npm run smoke
```

### Start the Steered MLX Server (recommended)

```bash
# List memory-safe presets for 32 GB Apple Silicon
npm run serve -- --list

# Start default preset (Qwen3.5-9B-MLX-4bit, 5.6 GB) with Lodestar steering + 4-bit KV cache
npm run serve -- --steered --steering steering/qwen3.5-9b.json

# Or serve the compiled zero-overhead rank-1 Surgical LoRA (no runtime hooks)
.venv/bin/python scripts/steered_mlx_server.py \
  --model mlx-community/Qwen3.5-9B-MLX-4bit \
  --adapter-path steering/qwen3.5-9b-lora \
  --port 8080 --kv-bits 4
```

### Run tasks & benchmarks

```bash
# Ad-hoc task on any URL
AGENT_STEERING=1 npm run task -- --url https://example.com --task "Summarize what this site is for"

# List all brains and suites (train, dev, test, webvoyager, forms, widgets1..4, lookups1..2)
npm run bench:list

# Run with Lodestar steering on the locked unseen test split
AGENT_STEERING=1 npm run bench -- local test --max-steps 6

# Run identical-harness comparison on WebVoyager-10 (agent-browser --cdp)
npm run bench -- local-ab webvoyager --timeout 90
npm run bench -- claude-cli webvoyager --timeout 90
npm run bench -- codex-cli webvoyager --timeout 90

# Refit generic contrastive steering directions + Token-0 answerability probe (~15s on M4)
.venv/bin/python scripts/fit_steering.py --model mlx-community/Qwen3.5-9B-MLX-4bit --out steering/qwen3.5-9b.json

# Compile steering pack into a zero-overhead MLX PEFT LoRA adapter (~6s on M4)
.venv/bin/python scripts/export_lora.py --model mlx-community/Qwen3.5-9B-MLX-4bit --steering steering/qwen3.5-9b.json --out steering/qwen3.5-9b-lora

# Summarize results (table, markdown, or JSON)
npm run summary
npm run summary -- --markdown
```

Run `npm run bench -- --help` for all CLI flags (`--brain`, `--suite`, `--model`, `--base-url`, `--out`, `--max-steps`, `--timeout`, `--url`, `--task`, `--sites`).

---

## Benchmark results

All local runs below use **Qwen3.5-9B-MLX-4bit** (5.6 GB, \$0/run) with **100% generic synthetic steering pairs** (zero overlap with `dev`, `test`, or `webvoyager`).

### 1. Locked Held-Out `test16` (16 completely unseen tasks, 0 overlap with `dev` or `train`)

| Model / Runner | Forms (4) | Widgets (8) | Lookups (4) | **Total** | Median Time | Input / Output Tokens |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Local `Qwen3.5-9B` Base** (`local-brain.ts`, \$0) | 4 / 4 | 1 / 8 | 3 / 4 | **8 / 16 (50.0%)** | **49.9s** | 387.7k / 2,769 |
| **Local `Qwen3.5-9B` Steered** (`AGENT_STEERING=1`, \$0) | **4 / 4** | 2 / 8 | **4 / 4** | **10 / 16 (62.5%)** | 75.7s | 309.8k / 3,354 |
| **Local `Qwen3.5-9B` H100 8k LoRA** (pure, unfused, \$0) | 3 / 4 | 2 / 8 | **4 / 4** | **9 / 16 (56.3%)** *(3 med steps)* | 90.2s | **299.8k** / 3,560 |
| **Local `Qwen3.5-9B` Fused H100 LoRA + Steered** (\$0) | **4 / 4** | **3 / 8** | 2 / 4† | **9 / 16** *(9/15 reachable)* | 80.9s | 315.0k / **2,245** |
| **Claude Code CLI** (`claude-opus-5-5`, `agent-browser`) | 4 / 4 | 5 / 8 | 3 / 4\* | **12 / 16 (75.0%)** | 52.6s | 671.2k / 25,880 |
| **Codex CLI** (`gpt-6.2-sol` high, `agent-browser`) | 4 / 4 | **7 / 8** | **4 / 4** | **15 / 16 (93.8%)** | 57.3s | 9,977.6k / 16,715 |

*\*`orst.go.th` timed out on `page.goto` during Claude's run; †`bnc.cat` timed out on `page.goto` during Fused+Steered's run. On `h24-primeng-multiselect`, both Claude and Codex timed out at 90s while Local 9B passed (in 3 steps on H100 LoRA).*

- **Paired `dev12` (12 tasks):** Base **6/12 (50.0%)** → Generic Steered **8/12 (66.7%, +16.7 pts, −18.8% total time, −28.8% input tokens)**.
- **Combined across 28 tasks (`dev12` + `test16`):** Base **14/28 (50.0%)** → Generic Steered **18/28 (64.3%)** — **+4 tasks flipped PASS, 0 regressions out of 14**.

### 2. Apples-to-Apples WebVoyager-10 (Harness vs. Model Gap)

All `agent-browser --cdp` runs use the exact same prompt, isolated per-task `AGENT_BROWSER_SESSION`, and 90s timeout. Excluding the 3 Cambridge Dictionary tasks blocked by Cloudflare for all runners (`0/3` across every model):

| System | Harness | Reachable (7) | Median Time | Input / Output Tokens |
| --- | --- | :---: | :---: | :---: |
| **`Qwen3.5-9B` Base** | `agent-browser --cdp` (`local-ab`) | **1 / 7 (14%)** | 44.5s | 359.9k / 2,599 |
| **`Qwen3.5-9B` Steered** | `agent-browser --cdp` (`local-ab`) | **1 / 7 (14%)** | 38.3s (−14%) | 314.8k (−13%) / 2,460 |
| **`Qwen3.5-9B` Steered** | **`local-brain.ts`** (compact DSL) | **3 / 7 (43%, 3×)** | 42.2s | 200.8k / **1,078** |
| **`Qwen3.5-9B` H100 8k Distilled LoRA** | **`local-brain.ts`** (pure, zero hooks) | **4 / 7 (57%, 4×)** | 63.9s | **188.1k** / 1,364 |
| **Codex CLI (`gpt-6.2-sol`)** | `agent-browser --cdp` | **6 / 7 (86%)** | 63.1s | 5,575.0k / 9,213 |
| **Claude Code CLI (`claude-opus-5-5`)** | `agent-browser --cdp` | **6 / 7 (86%)** | **14.6s** | 511.1k / 9,482 |

### 3. Key Research Findings: Steering vs. Local 1k SFT vs. Full-8k H100 Distillation

- **Small-data 1k-clipped local SFT regressed:** Training `mlx_lm.lora` locally on 51 single-turn snippets clipped to 1,024 tokens (to fit 32 GB Metal RAM) caused short-output collapse (`10/16 → 8/16` on `test16`, `3/7 → 1/7` on `webvoyager`). In the low-data regime, **Lodestar activation steering** (65 KB vector pack, zero weight drift) clearly beats small-data SFT (+12.5 to +16.7 pts, 0 regressions).
- **Full-8k multi-turn H100 distillation works:** Harvesting **113 verified PASS tasks (358 full multi-turn assistant turns)** from disjoint `train` + WebVoyager-train tasks and training `Qwen/Qwen3.5-9B` at full **8,192-token context** in bf16 on an isolated Modal H100 (`scripts/modal_sft.py`, 7.8 min, ~\$0.50, `val_loss: 0.5561 → 0.3478`) pushed cold `WebVoyager` accuracy from **3/7 → 4/7 (57.1%)** (unlocking `wv-arxiv-17` in 2 steps/27.7s and `wv-espn-15` in 5 steps) and cut `test16` median steps in half (**6 → 3**).
- **Fusing + steering basis note:** Fusing the H100 LoRA via `mlx_lm.fuse` (4.7 GB) restores native 4-bit latency; stacking *base-model* `form_fill` steering on top reached a new **3/8 unseen widgets** high on `test16` (`primeng`, `softui-choices`, `calcite`), while open-web lookups perform best with the pure H100 LoRA (or steering vectors re-fit on the fused model).

---

## Why it works on a local 9B model

The core design rule is: **code does everything that doesn't need judgment, and the model reads as few new tokens as possible each step.**

- **Exact-prefix hybrid KV-cache reuse ([steered_mlx_server.py](scripts/steered_mlx_server.py)):** Preserves Qwen3.5's empty `<think>` block on historical assistant turns and syncs cached tokens to `KVCache.offset` on a single-threaded Metal server, achieving **82–97% KV-cache hits** and **4.7×–18.8× faster** follow-up prefills (2–7s vs 35–50s).
- **Gated Lodestar residual steering ([fit_steering.py](scripts/fit_steering.py), [export_lora.py](scripts/export_lora.py)):** Contrastive directions filtered by half-split cosine consistency (`action_only` L10 `cos=0.794`, `form_fill` L20 `cos=0.771`, `stuck_explore` L26 `cos=0.613`) plus a single-pass Token-0 `answerable` probe (L11, held-out `AUROC=1.0`), optionally compiled into a zero-hook rank-1 MLX PEFT LoRA via dual ridge constant-functional calibration on `mlp.down_proj`.
- **Compressed page view & code-driven forms ([view.ts](agent/view.ts), [form.ts](agent/form.ts)):** Trimmed accessibility snapshots, DOM-cached form reading across iframes and open Shadow DOM (capped at 4,000 nodes), and `SET_WIDGET` adapters for native/custom selects, Select2/Chosen/Tom Select/Virtual Select, date pickers, sliders, and tag inputs.
- **Learned dropdown detector ([boxfeat.ts](agent/boxfeat.ts)):** Boosted-tree model (`agent/boxmodel.json`) detecting custom `<div>` dropdowns that lack ARIA roles.
- **HTTP site search & lookup reader ([crawl.ts](agent/crawl.ts), [reader.ts](agent/reader.ts)):** Background BM25 crawl + standalone reader with plan-vs-answer and missing-fact guards.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for details.

---

## Project layout

```text
run.ts                           CLI for benchmarks and ad-hoc tasks
agent/
  local-brain.ts                 Local conversational decider + per-step steering gating
  cloud-brain.ts                 OpenAI Responses API baseline
  cli-runner.ts                  Unified agent-browser --cdp runner (claude-cli, codex-cli, local-ab)
  configs.ts                     Brain registry (local, cloud)
  loop.ts                        Task runner loop (session, snapshot, decide, act, check)
  exec.ts                        Resilient action executor (stale refs, dropdowns, tables, fills)
  form.ts                        Form field reader & setter across iframes & Shadow DOM
  boxfeat.ts                     Feature extraction for hidden dropdown detection (+ boxmodel.json)
  view.ts                        Page view compression, BM25 focus, name resolution, OCR fallback
  parser.ts                      Action-line parser, ref mending, loop detection
  reader.ts                      Standalone lookup page reader & answer guards
  crawl.ts                       Background HTTP site crawler & BM25 passage ranker
  compress.ts                    Accessibility snapshot compressor
  consent.ts                     Automated cookie banner dismissal
  tools.ts                       Deterministic list collection (API + DOM) & passage selection
  llm.ts                         OpenAI-compatible local chat completions + /v1/probe client
steering/
  qwen3.5-9b.json / .npz         Generic Lodestar steering pack + Token-0 answerability probe
  qwen3.5-9b-lora/               Compiled zero-overhead rank-1 MLX PEFT LoRA adapter
tasks/
  index.ts                       Suite registry with strict train (82) / dev (12) / test (16) splits
  webvoyager.ts                  WebVoyager-10 golden test suite + disjoint wv-train tasks
  helpers.ts                     Shared assertion and frame helpers
  lookups1..2, widgets1..4, forms
scripts/
  steered_mlx_server.py          MLX OpenAI server with residual hooks, Token-0 probe, hybrid KV cache
  fit_steering.py                Contrastive direction & Token-0 linear probe trainer
  export_lora.py                 MLX-native Lodestar exact PEFT LoRA compiler (mlp.down_proj)
  claude_teacher_proxy.py        Subscription-only Claude teacher proxy for disjoint SFT harvesting
  harvest_h100_sft.ts            Parallel 3-shard teacher harvester (82 train + 59 disjoint WebVoyager)
  build_sft_dataset.py           Leak-free full-8k multi-turn SFT dataset builder (with frozen-test guard)
  modal_sft.py                   Isolated ephemeral Modal H100 full-8k bf16 LoRA trainer (lba-qwen35-sft)
  convert_peft_to_mlx.py         Bit-exact HuggingFace PEFT LoRA -> native MLX LoRA converter
  serve.ts / quantize.py         Memory-safe 32 GB MLX server presets & custom quantizer
  compare.ts / summary.ts        Multi-brain benchmark comparison & reporting
  setup.ts / doctor.ts / smoke.ts
```

## License

MIT
