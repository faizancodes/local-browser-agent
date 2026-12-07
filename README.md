# local-browser-agent

A browser agent that drives a real Chromium browser with every decision made by a local model — **Qwen3.6-35B-A3B** (4-bit) on `mlx_lm.server` (or any OpenAI-compatible server like Ollama or vLLM). No page, screenshot, or prompt leaves the machine, and runs cost nothing per task.

It ships with a 110-task benchmark suite (information lookups, complex JS widgets, and public web forms) plus a cloud baseline (**OpenAI GPT-6 Luna**) running on the exact same browser layer for side-by-side comparison.

## Quick start

Requirements: Node 22+ and an OpenAI-compatible local model server (macOS Apple silicon with `mlx-lm` recommended; ~20 GB RAM for the 4-bit 35B model).

```bash
# 1. Install dependencies, Chromium, .env, and optional macOS OCR helper
npm install
npm run setup

# 2. Verify your environment
npm run doctor
npm run smoke
```

Start the local MLX model server in another terminal (with safe 4-bit KV cache & 32 GB presets):

```bash
# List memory-safe presets for 32 GB Apple Silicon
npm run serve -- --list

# Start default preset (gemma-4-26B-A4B-it-qat-4bit, 14.6 GB) or a lighter preset
npm run serve
npm run serve -- --preset qwen3.5-9b    # 5.6 GB ultra-safe
npm run serve -- --preset nemotron      # 15.6 GB Mamba2-MoE hybrid

# Or custom-quantize any Hugging Face model to 3-bit / 4-bit / mixed_3_4 / mxfp4 MLX:
npm run quantize -- openbmb/MiniCPM5-15B-A2.5B --bits 4 --out models/minicpm5-15b-4bit
npm run serve -- --model models/minicpm5-15b-4bit
```

## Run a task or benchmark

Run the agent on any URL and prompt:

```bash
npm run task -- --url https://example.com --task "Summarize what this site is for"
```

List all available brains and benchmark suites:

```bash
npm run bench:list
```

Run a benchmark suite, specific tasks, or compare against the cloud baseline:

```bash
# Run a suite with the local model
npm run bench -- local widgets3

# Run specific task IDs
npm run bench -- local h30-multiselect-dropdown,h24-shoelace-select

# Test a different local model or server without editing code
npm run bench -- --brain local --suite lookups1 --model my-model --base-url http://127.0.0.1:11434/v1

# Run the cloud API baseline (requires OPENAI_API_KEY in .env)
npm run bench -- cloud widgets3

# Run subscription-based CLI baselines via agent-browser (no API keys used)
npm run bench -- claude-cli h30-multiselect-dropdown
npm run bench -- codex-cli h30-multiselect-dropdown

# Head-to-head comparison across local LLM, Claude Code CLI, and Codex CLI
npm run compare -- --brains local,claude-cli,codex-cli --suite h30-multiselect-dropdown,h18-lilypond-authors --local-model qwen3:8b --local-url http://127.0.0.1:11434/v1

# Summarize results (table, markdown, or JSON)
npm run summary
npm run summary -- --markdown
```

Run `npm run bench -- --help` for all CLI flags (`--brain`, `--suite`, `--model`, `--base-url`, `--out`, `--max-steps`, `--url`, `--task`, `--sites`).

## Adding your own benchmark tasks

1. Add tasks implementing the `Task` interface in [tasks/types.ts](tasks/types.ts) (using shared matchers in [tasks/helpers.ts](tasks/helpers.ts) if helpful).
2. Register your suite in [tasks/index.ts](tasks/index.ts).
3. Run it with `npm run bench -- local <your-suite>` and inspect results with `npm run summary`.

## Why it works on a local model

A 35B model on a laptop prefills at ~350–400 tokens/s and decodes at ~25–40 ms/token, so the design rule is: **code does everything that doesn't need judgment, and the model reads as few new tokens as possible each step.**

- **Compressed page view:** Playwright's accessibility snapshot, trimmed to actionable and readable lines, links grouped by name, and diffs on same-page steps.
- **Code-driven form layer:** Native and custom selects, Select2/Chosen/Tom Select, date pickers, sliders, and tag inputs — including inside iframes — are read and set by code (`fill "Size" "Large"`).
- **Learned dropdown detector:** A small boosted-tree model (`agent/boxfeat.ts`, `agent/boxmodel.json`) detects custom `<div>` dropdowns that lack ARIA roles.
- **HTTP site search & lookup reader:** Lookup tasks crawl the site over HTTP in the background while the browser opens, ranking passages BM25-style; a short standalone reader call extracts grounded facts from each new page.
- **Single growing conversation:** Short line-based actions keep every earlier turn in the server's prompt cache.
- **Guards:** Loop detection, plan-vs-answer checks, hedge/missing-fact checks, and evidence checks for collected lists.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for details.

## Benchmark results

Latest run of each task across the 85 tasks run by both brains (full tables in [results/summary.md](results/summary.md)):

| | Local (`local`) | Cloud (GPT-6 Luna) |
|---|---:|---:|
| Tasks passed | 64 / 85 | 74 / 85 |
| Median steps | **3** | 7 |
| Median seconds | 40.7 | **27.2** |
| Cost per run | **$0** | API usage |
| Page data sent off-device | **none** | every step |

## Project layout

```text
run.ts                 CLI for benchmarks and ad-hoc tasks
agent/
  local-brain.ts       Local conversational decider
  cloud-brain.ts       OpenAI Responses API baseline
  configs.ts           Brain registry (local, cloud)
  loop.ts              Task runner loop (session, snapshot, decide, act, check)
  exec.ts              Resilient action executor (stale refs, dropdowns, tables, fills)
  form.ts              Form field reader & setter across iframes
  boxfeat.ts           Feature extraction for hidden dropdown detection (+ boxmodel.json)
  view.ts              Page view compression, BM25 focus, name resolution, OCR fallback
  parser.ts            Action-line parser, ref mending, loop detection
  reader.ts            Standalone lookup page reader & answer guards
  crawl.ts             Background HTTP site crawler & BM25 passage ranker
  compress.ts          Accessibility snapshot compressor
  consent.ts           Automated cookie banner dismissal
  tools.ts             Deterministic list collection (API + DOM) & passage selection
  llm.ts               OpenAI-compatible local chat completions client
src/
  browser/             Playwright session, site guard, snapshot, base actions, network log
  config.ts            Environment configuration
  openai.ts, prompt.ts, schema.ts, retry.ts, sites.ts, types.ts
tasks/
  index.ts             Central benchmark suite registry
  helpers.ts           Shared assertion and frame helpers
  lookups1..2, widgets1..4, forms
scripts/
  setup.ts             One-command setup (Chromium, .env, optional OCR)
  doctor.ts            Environment and model server health check
  smoke.ts             Model-free end-to-end smoke test
  summary.ts           Benchmark results table / markdown / JSON report
```

## License

MIT
