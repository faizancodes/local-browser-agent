# local-browser-agent

A browser agent that drives a real Chromium browser with every decision made by a local model — defaulting to **Qwen3.5-9B-MLX-4bit** (5.6 GB RAM) on a custom **MLX server with mechanistic interpretability interventions**: **PASTA attention-logit steering on causally discovered grounding heads** (`L3.H4, L11.H0, L15.H1/H2/H11`), task-gated residual-stream steering, exact-prefix hybrid KV-cache reuse (82–97% cache hit rate), and Token-0 linear probes. No page, screenshot, or prompt leaves the machine, and runs cost \$0 per task.

It ships with:
- A **110-task benchmark suite** partitioned into a strict, zero-leakage **3-way split** (`train` 82 / `dev` 12 / `test` 16) across public forms, complex JS widgets, and multi-fact lookups.
- **WebVoyager** suites (`webvoyager` 10-task golden set, `webvoyager50`, held-out `wv25-test`, and disjoint `wv-train`) from `MinorJerry/WebVoyager` for open-web evaluation.
- **Local mechanistic interpretability toolkit** (`scripts/head_patching.py`, `scripts/fit_steering.py`, `scripts/fit_bipo.py`, `scripts/logit_lens.py`, `scripts/export_lora.py`, and a 15-question **General-Intelligence Guardrail** in `scripts/general_guardrail.py`).
- **Identical-harness frontier CLI runners** (`claude-cli`, `codex-cli`, and `local-ab`) driving live Chromium via `agent-browser --cdp` with per-task session isolation and subscription-only auth.

---

## Quick start

Requirements: Node 22+, Python 3.10+ (for MLX steering server), and macOS Apple Silicon (tested on 32 GB M4; `Qwen3.5-9B-MLX-4bit` uses 5.6 GB RAM).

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

# Start default preset (Qwen3.5-9B-MLX-4bit, 5.6 GB) with steering pack + causal grounding head map
npm run serve -- --steered \
  --steering steering/qwen3.5-9b.json \
  --heads steering/qwen3.5-9b-heads.json

# Or serve the compiled zero-overhead rank-1 Surgical LoRA (no runtime hooks)
npm run serve -- --steered --adapter steering/qwen3.5-9b-lora
```

### Run tasks, benchmarks & mech-interp tools

```bash
# Ad-hoc task with PASTA grounding-head steering + task-gated residual steering
AGENT_PASTA_ALPHA=1.5 AGENT_STEERING=1 npm run task -- \
  --url https://example.com --task "Summarize what this site is for"

# List all brains and suites (train, dev, test, webvoyager, webvoyager50, wv25-test, forms, widgets1..4, lookups1..2)
npm run bench:list

# Run locked unseen test splits
AGENT_STEERING=1 npm run bench -- local test --max-steps 6
AGENT_PASTA_ALPHA=1.5 npm run bench -- local wv25-test --max-steps 8

# Run the 15-question General-Intelligence Guardrail (Base vs PASTA)
npm run eval:guardrail
npm run eval:guardrail -- --pasta-alpha 1.5

# Run identical-harness comparison on WebVoyager-10 (agent-browser --cdp)
npm run bench -- local-ab webvoyager --timeout 90
npm run bench -- claude-cli webvoyager --timeout 90
npm run bench -- codex-cli webvoyager --timeout 90

# Re-run causal head patching, steering fitting, Subspace-BiPO, Logit Lens, or LoRA compilation locally
npm run fit:heads -- --model mlx-community/Qwen3.5-9B-MLX-4bit --out steering/qwen3.5-9b-heads.json
npm run fit:steering -- --model mlx-community/Qwen3.5-9B-MLX-4bit --out steering/qwen3.5-9b.json
npm run fit:bipo -- --model mlx-community/Qwen3.5-9B-MLX-4bit --base-pack steering/qwen3.5-9b.json --out steering/qwen3.5-9b-bipo.json
npm run export:lora -- --model mlx-community/Qwen3.5-9B-MLX-4bit --steering steering/qwen3.5-9b.json --out steering/qwen3.5-9b-lora
npm run inspect:logit-lens -- --model mlx-community/Qwen3.5-9B-MLX-4bit

# Summarize results (table, markdown, or JSON)
npm run summary
npm run summary -- --markdown
```

Run `npm run bench -- --help` for all CLI flags (`--brain`, `--suite`, `--model`, `--base-url`, `--out`, `--max-steps`, `--timeout`, `--url`, `--task`, `--sites`). All inference & mech-interp environment variables are centralized in [`src/config.ts`](src/config.ts) and documented in [`.env.example`](.env.example).

---

## Benchmark results

All local runs below use **Qwen3.5-9B-MLX-4bit** (5.6 GB, \$0/run) with **100% generic synthetic probes/pairs** (zero overlap with `dev`, `test`, `webvoyager`, or `wv25-test`). See **[`docs/MECH_INTERP.md`](docs/MECH_INTERP.md)** for the full 128-head causal ablation map, Logit Lens analysis, Subspace-BiPO, DoLa, Best-of-3, and adaptive thinking ablations.

### 1. General-Intelligence Guardrail & Held-Out Open-Web `wv25-test` (Modest / Within Noise)

Causal zero-ablation across all 128 full-attention heads ([`scripts/head_patching.py`](scripts/head_patching.py)) identified **5 unanimous grounding/recovery heads** (`L3.H4`, `L11.H0`, `L15.H1`, `L15.H2`, `L15.H11` — clustering in **Layer 15**) and a late-layer interference head (`L23.H14`, `−3.13` anti-hallucination margin).

Testing **PASTA attention-logit steering** (`AGENT_PASTA_ALPHA=1.5`, 192 KB single-token decode mask) on those 5 heads was the only inference-time intervention that avoided regressions on both benchmarks, though the net accuracy gain was **+1 item on each (within single-run noise)**:

| Configuration (`Qwen3.5-9B-MLX-4bit`, \$0) | General Guardrail (15 Qs) | Guardrail Time | Held-Out `wv25-test` (25 Tasks) | `wv25-test` Median Time |
| :--- | :---: | :---: | :---: | :---: |
| **Base (`thinking=False`)** | 12 / 15 *(4M · 3C · 5G)* | 22.8s | 10 / 25 (40.0%) | 82.0s |
| **Task-Gated Residual Steering** (`persist_search` + `drill_down`) | 12 / 15 | — | 10 / 25 (40.0%) *(−12.3% out tok)* | 84.8s *(5 med steps)* |
| **PASTA (`α=1.5` on `L3.H4, L11.H0, L15.H1/H2/H11`)** | 13 / 15 *(+1; 0 regressions)* | 23.0s | 11 / 25 (44.0%) *(+2 / −1; within noise)* | 81.1s |

*Note on task gating:* On a 50-task paired A/B (`webvoyager50`), ungated `action_only` steering hurt open-web lookups (`21/50 → 16/50`, `−10 pts`) by pushing premature give-ups. Restricting `action_only` + `form_fill` strictly to form/widget tasks in [`agent/local-brain.ts`](agent/local-brain.ts) removed that regression (`10/25` vs `10/25`).

### 2. Locked Held-Out `test16` & Paired `dev12` (Forms, Complex Widgets, Multi-Fact Lookups)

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
- **Combined across 28 unseen tasks (`dev12` + `test16`):** Base **14/28 (50.0%)** → Generic Steered **18/28 (64.3%, +14.3 pts, 0 regressions)**.

### 3. Apples-to-Apples WebVoyager-10 (Harness vs. Model Gap)

All `agent-browser --cdp` runs use the exact same prompt, isolated per-task `AGENT_BROWSER_SESSION`, and 90s timeout. Excluding the 3 Cambridge Dictionary tasks blocked by Cloudflare for all runners (`0/3` across every model):

| System | Harness | Reachable (7) | Median Time | Input / Output Tokens |
| --- | --- | :---: | :---: | :---: |
| **`Qwen3.5-9B` Base** | `agent-browser --cdp` (`local-ab`) | **1 / 7 (14%)** | 44.5s | 359.9k / 2,599 |
| **`Qwen3.5-9B` Steered** | `agent-browser --cdp` (`local-ab`) | **1 / 7 (14%)** | 38.3s (−14%) | 314.8k (−13%) / 2,460 |
| **`Qwen3.5-9B` Steered** | **`local-brain.ts`** (compact DSL) | **3 / 7 (43%, 3×)** | 42.2s | 200.8k / **1,078** |
| **`Qwen3.5-9B` H100 8k Distilled LoRA** | **`local-brain.ts`** (pure, zero hooks) | **4 / 7 (57%, 4×)** | 63.9s | **188.1k** / 1,364 |
| **Codex CLI (`gpt-6.2-sol`)** | `agent-browser --cdp` | **6 / 7 (86%)** | 63.1s | 5,575.0k / 9,213 |
| **Claude Code CLI (`claude-opus-5-5`)** | `agent-browser --cdp` | **6 / 7 (86%)** | **14.6s** | 511.1k / 9,482 |

### 4. Honest Takeaways: What Moved the Needle vs. What Stayed Flat

- **Structured habits & speed (clear wins):** Exact-prefix KV-cache reuse delivered **82–97% cache hits** (`4.7×–18.8×` faster follow-up prefills), and task-gated residual steering improved structured forms/widgets/lookups by **+14.3 pts** across 28 unseen tasks (`14/28 → 18/28`, 4 gains / 0 losses) when restricted to its target regime.
- **Open-web research via inference-time mech interp (flat / within noise):** Across every zero-training intervention we tested on `Qwen3.5-9B` (residual steering, Subspace-BiPO, DoLa, Best-of-3, surgical head scaling, adaptive thinking, and PASTA), open-web `wv25-test` accuracy stayed around **40–44%** (PASTA was `+1/25` — 2 gains vs. 1 loss — and `+1/15` on the General Guardrail, zero latency overhead, but statistically within noise). Inference-time activation edits can reliably steer tool/formatting habits, not invent multi-step web research capabilities missing from the 9B weights.
- **Weight training vs. 1k-clipped local SFT:** Clipping SFT trajectories to 1,024 tokens locally caused short-output collapse (`10/16 → 8/16`), whereas full **8,192-token** multi-turn distillation on 113 disjoint teacher tasks (`scripts/modal_sft.py`, 7.8 min H100, ~\$0.50) moved cold `WebVoyager-7` from **3/7 → 4/7** and halved `test16` median steps (**6 → 3**), though still well behind frontier models (`6/7`).

---

## Why it works on a local 9B model

The core design rule is: **code does everything that doesn't need judgment, and the model reads as few new tokens as possible each step.**

- **Exact-prefix hybrid KV-cache reuse ([steered_mlx_server.py](scripts/steered_mlx_server.py)):** Preserves Qwen3.5's empty `<think>` block on historical assistant turns and syncs cached tokens to `KVCache.offset` on a single-threaded Metal server, achieving **82–97% KV-cache hits** and **4.7×–18.8× faster** follow-up prefills (2–7s vs 35–50s).
- **PASTA & Causal Head Map ([head_patching.py](scripts/head_patching.py), [steered_mlx_server.py](scripts/steered_mlx_server.py)):** Dynamically sharpens attention in Qwen3.5-9B's 5 unanimous grounding heads (`L3.H4, L11.H0, L15.H1/H2/H11`) onto task-relevant evidence at decode time without touching weights or adding latency.
- **Task-Gated Residual Steering & Rank-1 LoRA Export ([fit_steering.py](scripts/fit_steering.py), [export_lora.py](scripts/export_lora.py)):** Contrastive directions filtered by half-split cosine consistency (`action_only`, `form_fill`, `stuck_explore`, `persist_search`, `drill_down`) plus a Token-0 `answerable` probe (L11, `AUROC=1.0`), optionally compiled into a zero-hook rank-1 MLX PEFT LoRA on `mlp.down_proj`.
- **Compressed page view & code-driven forms ([view.ts](agent/view.ts), [form.ts](agent/form.ts)):** Trimmed accessibility snapshots, DOM-cached form reading across iframes and open Shadow DOM (capped at 4,000 nodes), and `SET_WIDGET` adapters for native/custom selects, Select2/Chosen/Tom Select/Virtual Select, date pickers, sliders, and tag inputs.
- **Learned dropdown detector ([boxfeat.ts](agent/boxfeat.ts)):** Boosted-tree model (`agent/boxmodel.json`) detecting custom `<div>` dropdowns that lack ARIA roles.
- **HTTP site search & lookup reader ([crawl.ts](agent/crawl.ts), [reader.ts](agent/reader.ts)):** Background BM25 crawl + standalone reader with plan-vs-answer and missing-fact guards.

See **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** and **[`docs/MECH_INTERP.md`](docs/MECH_INTERP.md)** for full details.

---

## Project layout

```text
run.ts                           CLI for benchmarks and ad-hoc tasks
src/
  config.ts                      Centralized typed config (server, mech-interp flags, browser options)
  browser/                       Playwright Chromium session, aria snapshot, actions, network log
agent/
  local-brain.ts                 Local conversational decider + task/state-gated steering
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
  compress.ts / consent.ts / tools.ts
  llm.ts                         OpenAI-compatible local chat completions + /v1/probe client
steering/
  qwen3.5-9b.json / .npz         Generic residual steering pack + Token-0 answerability probe
  qwen3.5-9b-heads.json          Causal 128-head ablation map (L3/L11/L15 grounding hub, L23.H14)
  qwen3.5-9b-bipo.json / .npz    Forward-only Subspace-BiPO Token-0 steering pack
  qwen3.5-9b-lora/               Compiled zero-overhead rank-1 MLX PEFT LoRA adapter
tasks/
  index.ts                       Suite registry with strict train (82) / dev (12) / test (16) splits
  webvoyager.ts                  WebVoyager-10, WebVoyager-50, held-out wv25-test, and wv-train
  helpers.ts / lookups1..2 / widgets1..4 / forms
scripts/
  steered_mlx_server.py          MLX OpenAI server (PASTA, residual steering, head scaling, DoLa, Best-of-N, adaptive thinking, KV cache)
  head_patching.py               Causal zero-ablation scanner across all 128 full-attention heads
  fit_steering.py                Contrastive direction & Token-0 linear probe trainer
  fit_bipo.py                    Forward-only Subspace-BiPO Token-0 steering optimizer
  logit_lens.py                  Layer-by-layer Logit Lens & entropy inspector
  general_guardrail.py           15-question General-Intelligence Guardrail (math, Python, grounding)
  export_lora.py                 MLX-native exact rank-1 PEFT LoRA compiler (mlp.down_proj)
  claude_teacher_proxy.py        Subscription-only Claude teacher proxy for disjoint SFT harvesting
  harvest_h100_sft.ts            Parallel 3-shard teacher harvester (82 train + 59 disjoint WebVoyager)
  build_sft_dataset.py           Leak-free full-8k multi-turn SFT dataset builder (with frozen-test guard)
  modal_sft.py                   Isolated ephemeral Modal H100 full-8k bf16 LoRA trainer
  convert_peft_to_mlx.py         Bit-exact HuggingFace PEFT LoRA -> native MLX LoRA converter
  serve.ts / quantize.py         Memory-safe 32 GB MLX server presets & custom quantizer
  compare.ts / summary.ts        Multi-brain benchmark comparison & reporting
  setup.ts / doctor.ts / smoke.ts
docs/
  ARCHITECTURE.md                Browser harness & agent loop architecture
  MECH_INTERP.md                 Full mechanistic interpretability methodology & benchmark ablations
```

## License

MIT
