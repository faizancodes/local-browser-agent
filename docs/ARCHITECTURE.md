# Architecture

A browser agent whose every step is decided by a local model (default: Qwen3.6-35B-A3B, 4-bit, on `mlx_lm.server`),
measured against the same browser layer driven by a cloud model. The design rule throughout: the local model
reads slowly (prefill of roughly 350 to 400 tokens/s on an M4), so code does everything that doesn't need
judgment, and the model reads as few new tokens per step as possible.

```text
run.ts                  benchmark & ad-hoc task CLI
agent/loop.ts           one task start to finish: session, snapshot, decide, act, check
agent/configs.ts        brain registry (local, cloud) with model/server overrides
agent/local-brain.ts    local decider as one growing conversation
agent/cloud-brain.ts    cloud baseline (OpenAI Responses API)
agent/llm.ts            local OpenAI-compatible chat completions client & usage accounting
agent/parser.ts         action-line reply parser, ref mending, loop detection
agent/view.ts           compressed page view, BM25 focus, name-to-ref resolution, OCR fallback
agent/reader.ts         dedicated lookup page reader & answer quality guards
agent/exec.ts           resilient action executor: stale refs, dropdowns, tables, fills
agent/compress.ts       accessibility snapshot compressor
agent/form.ts           form layer: fields read and set by code, across iframes
agent/boxfeat.ts        features for the box model; agent/boxmodel.json holds its trees
agent/crawl.ts          HTTP site search: best-first crawl, passages ranked BM25-style
agent/consent.ts        cookie banners closed by code
agent/tools.ts          collect (lists, via the site's API when available) and relevant passages
src/browser/            session (Chromium + site guard), snapshot (Playwright aria snapshot), actions, network log
src/                    config.ts, openai.ts, prompt.ts, retry.ts, schema.ts, sites.ts, types.ts
tasks/                  benchmark suites (lookups, widgets, forms), shared helpers, and central registry
scripts/                setup.ts, doctor.ts, smoke.ts, summary.ts
```

## The decider loop

`runTask` (`agent/loop.ts`) opens a `Session`, loads the task's start page, and repeats up to the step limit:
settle the page, dismiss cookie banners (`prepare`), take an accessibility snapshot, ask the brain for a decision
(a goal and a list of actions), execute the actions, and optionally record the step in `steps.jsonl`. It stops on
`done`, `ask_user`, or `request_takeover`, then runs the task's `check` against the answer (lookups) or the live
page (forms) — never trusting the model's own claim.

The session (`src/browser/session.ts`) is a fresh Chromium process and profile per run. Every request passes a
route guard: top-level navigation only to the task's allowed sites (and sign-in pages), never to private
network addresses unless `AGENT_ALLOW_LOCALHOST=1`, with trackers and media blocked. Hosts that fail
(certificate, DNS, refused twice) are marked unreachable. With `AGENT_NETWORK=1`, `NetLog` records the site's
read-only API calls so `collect` can replay them directly.

## The local decider (`agent/local-brain.ts`)

- **One conversation per task.** Each step appends one user message (the new view and what the last actions
  did), so earlier steps stay in the server's prompt cache and only the new message is prefilled. Conversations
  reset cleanly if they exceed 40,000 characters.
- **Line replies.** The model outputs short action lines (`click "Poetry"`, `fill "Email" "a@b.c"`, `done "..."`)
  parsed by `parseCompact` (`agent/parser.ts`), with stop sequences terminating the reply before hallucinated
  follow-up blocks.
- **Names instead of refs.** Links are shown by name only; `resolveName` (`agent/view.ts`) maps the name to an
  element ref, falling back to Apple Vision OCR (`tools/ocrfind.swift`) when text is not an accessible element.
- **Guards.** Blind-start self-navigates become an immediate look; four identical steps terminate a loop; a `done`
  that is a plan, claims an unperformed change, hedges about missing facts, or omits requested years is sent back.

`agent/exec.ts` runs actions resiliently so mid-reply DOM changes don't break subsequent actions: stale refs are
remapped by role and name, snapshots refresh between actions that can re-render, `select` drives both native and
custom dropdowns, `table` reads data tables whole, and unresponsive links are followed via their `href`.

## Compressed page view (`agent/compress.ts`, `agent/view.ts`)

`src/browser/snapshot.ts` captures Playwright's AI-mode accessibility snapshot (`ariaSnapshotJSON` with
`boxes: true`). `compress` strips structural wrappers, icon glyphs, and duplicate unnamed links. `view.ts`
builds on top of that:

- `namesView`: groups links by name on single lines while keeping refs on inputs and buttons.
- `focusView`: trims views above 6,000 characters by BM25 relevance while preserving headings and form controls.
- Same-page steps send only changed lines (`withRowContext` expands changed table cells to their full row).
- Data tables are ranked row-by-row against the task (`bestRows`), and hidden DOM text (collapsed tabs/accordions)
  is surfaced when relevant.

## Form layer & dropdown detector (`agent/form.ts`, `agent/boxfeat.ts`, `agent/boxmodel.json`)

`fields` inspects the page and up to 16 visible iframes (numbering iframe fields from 101, 201, etc.), returning
each control with its inferred label, kind, choices, and current value. `setField` handles native selects, date
pickers, sliders, Select2, Chosen, Choices.js, Selectize, Tom Select, Tagify, and generic custom dropdowns, then
reads the resulting value back.

For custom `<div>` dropdowns with no ARIA role, `boxfeat.ts` extracts visual and markup features (dimensions,
borders, caret icon, chips, placeholder, tag/class signals) and scores them in-page against the boosted-tree model
in `boxmodel.json`.

## HTTP site search & lookup reader (`agent/crawl.ts`, `agent/reader.ts`)

- **Site search:** For lookup tasks, `siteSearch` starts crawling the target site over HTTP as soon as the task
  begins (in parallel with Chromium startup), prioritizing links and sitemap URLs matching the task and ranking
  passages BM25-style. Non-English sites translate key task terms in one short model call.
- **Reader:** On each newly visited page of a lookup task, `readPageForAnswer` makes a short standalone call
  (whole page up to 16k chars, else top passages) that finishes immediately if every requested fact is stated and
  numerically grounded on the page.
- **Consent banners:** `agent/consent.ts` dismisses cookie banners before the snapshot, preferring refuse/reject.

## Cloud baseline (`agent/cloud-brain.ts`)

`cloudBrain` uses the same session, snapshot, action runner, and task checks, calling OpenAI's Responses API
(`src/openai.ts`) with the full prompt (`src/prompt.ts`), screenshot, strict JSON schema (`src/schema.ts`), and
transient-error retries (`src/retry.ts`).

## Configuration

Read once at startup by `src/config.ts` (see `.env.example`):

| Variable | Meaning |
|---|---|
| `LOCAL_BASE_URL` | Local OpenAI-compatible server URL (default `http://127.0.0.1:8080/v1`) |
| `LOCAL_MODEL` | Default local model ID (default `mlx-community/Qwen3.6-35B-A3B-4bit`) |
| `OPENAI_API_KEY` | API key for the `cloud` baseline |
| `CLOUD_MODEL` | Cloud model ID (default `gpt-6-luna`) |
| `AGENT_NETWORK` | `1`: record the site's API calls and allow reading them |
| `AGENT_ALLOW_LOCALHOST` | `1`: allow opening localhost and private addresses |
| `AGENT_RESULTS_DIR` | Directory for `results.jsonl` and `steps.jsonl` (default `results/`) |
| `AGENT_OCR_BIN` | Path to the optional Vision OCR binary (default `bin/ocrfind`) |
| `BROWSER_PROXY` | Optional egress proxy for Chromium |
