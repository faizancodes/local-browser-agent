# Architecture

A browser agent whose every step is decided by a local model (Qwen3.6-35B-A3B, 4-bit, on `mlx_lm.server`),
measured against the same browser layer driven by a cloud model. The design rule throughout: the local model
reads slowly (prefill of roughly 350 to 400 tokens/s on an M4), so code does everything that doesn't need
judgment, and the model reads as few new tokens per step as possible.

```
run.ts                  benchmark runner: a brain from agent/configs.ts, a suite from tasks/
agent/loop.ts           one task start to finish: session, snapshot, decide, act, check
agent/brains.ts         the cloud baseline, the first local brains, the reply parser
agent/chat.ts           chatBrain: the local decider as one growing conversation (every adv* option)
agent/exec.ts           runs a reply's actions robustly: stale refs, dropdowns, tables, fill
agent/compress.ts       the compressed page view
agent/form.ts           the form layer: fields read and set by code, across iframes
agent/boxfeat.ts        features for the box model; agent/boxmodel.json holds its trees
agent/crawl.ts          HTTP site search: best-first crawl, passages ranked BM25-style
agent/consent.ts        cookie banners closed by code
agent/tools.ts          collect (lists, via the site's API when it has one) and relevant (passages)
src/browser/            session (Chromium + site guard), snapshot (Playwright aria snapshot), actions, network log
src/prompt.ts, schema.ts, openai.ts, retry.ts, config.ts, sites.ts, types.ts
tasks/                  the benchmark suites (lookups, widgets, forms) and their checks
scripts/smoke.ts        a model-free test of the layers above on a local test site
scripts/summary.ts      a table of results/results.jsonl by brain
```

## The decider loop

`runTask` (agent/loop.ts) opens a `Session`, loads the task's start page and repeats, up to the task's step
limit: take a snapshot of the page, ask the brain for a decision (a goal and a list of actions), run the
actions, and record the step in `steps.jsonl`. It stops on `done`, `ask_user` or `request_takeover`, then runs
the task's `check` against the answer (lookups) or the live page (forms), never against the model's claim.

The session (src/browser/session.ts) is a fresh Chromium process and profile per run. Every request passes a
route guard: top-level navigation only to the task's allowed sites (and sign-in pages), never to private
network addresses unless `AGENT_ALLOW_LOCALHOST=1`, trackers and media blocked. Hosts that fail for good
(certificate, DNS, refused twice) are marked unreachable and the model is told not to return. With
`AGENT_NETWORK=1` a `NetLog` records the site's own API calls, redacted, so the agent can read or replay a
read-only call instead of scrolling a page; `isMutation` refuses any call that would change something.

The best local brain is `chatBrain` (agent/chat.ts), configured as `best` (`q35-adv25`) in agent/configs.ts:

- **One conversation per task.** Each step appends one user message (the new view and what the last actions
  did), so every earlier step stays in the server's prompt cache and only the new message is prefilled.
- **Line replies.** The model answers with short action lines (`click "Poetry"`, `fill "Email" "a@b.c"`,
  `done "..."`) parsed by `parseCompact`/`parseWithChecks`, not JSON. Stop sequences end a reply at the
  first complete action block.
- **Names instead of refs.** Links are shown by name only; code resolves the name the model writes to an
  element (`resolveName`), and text that is no element is found on the screenshot by Apple Vision OCR
  (`tools/ocrfind.swift`, built with `npm run build:ocr`).
- **Guards.** A blind first step is turned into a look at the page it is already on; a loop repeated a
  fourth time ends the task; a `done` that is a plan, that claims a change no action made, or that gives
  fewer facts than the task asked for goes back once; an answer is checked against what the pages showed.

agent/exec.ts runs the actions so the page changing in the middle of a reply doesn't break the rest: a ref
from an earlier view is found again by role and name, the element list is refreshed after anything that can
re-render, `select` works on native and custom dropdowns, `table` reads a data table whole, and a link
that ignores a click is followed by its address.

## The compressed page view

The snapshot (src/browser/snapshot.ts) is Playwright's aria snapshot in AI mode (`ariaSnapshotJSON` with
`boxes: true`), every actionable element tagged with a ref. agent/compress.ts then shrinks it without losing
anything that can be acted on or read: wrappers with no name or text lose their line and ref, icon glyphs
go, an unnamed link that duplicates a named one is dropped, and each line is written short
(`link "Poetry" e63 →catalogue/category/poetry_23/`). chat.ts builds its view on top of that:

- `namesView`: links by name only, grouped on one line; inputs and buttons keep their refs.
- `focusView`: when the view is over budget (6,000 characters), the lines that best match the task and the
  latest goal are kept, plus every form control, plus a count of what was left out.
- On the same page as the last step only the changed lines are sent; a changed table cell comes with its
  row. Data tables are ranked row by row against the task (`bestRows`), and `find` searches the whole page,
  hidden sections included, not only what is shown.

## The form layer

Native accessibility often doesn't name a field the way a person sees it. agent/form.ts reads the form by
code: `FIELDS` runs in the page and returns each control with the words that label it (aria, `<label>`,
the nearest text before it, the heading over its example), its kind (text, select, multiselect, radio group,
checkbox, slider, date, combo, tags, widget, list), its choices and its value. The model sees them as lines:

```
F3 select "Size" = "Choose" choices: Choose | Small | Medium | Large
F101 text "Delivery › City" = ""
```

`fill "Label" "value"` is handled by `setField`: `pick` finds the field by number or label (or a radio or
checkbox choice the value names), and each kind is set the way it takes a value. Native selects get
`selectOption`, date inputs and pickers get an ISO date or are driven through their own widget, native sliders by
setting their value and custom ones by arrow keys, Select2, Chosen, Choices.js, Selectize, Tom Select and Tagify
through their own APIs, other custom boxes by opening them and clicking the option by text (typing to filter long lists).
Multi-value boxes take `+add, -remove` changes. The value is read back and reported, so a whole form can be
filled in one reply.

**Iframes.** Many widget docs show each example in its own frame. `fields` also reads the visible frames
(the sixteen nearest the viewport, frames that never answer are skipped after 6 s), numbering their fields
from 101, 201 and so on, and labels each with the heading over the frame in the parent page. A field in a
frame is set through `framePage`, a proxy that acts as the page for that frame: its own elements, the page's
keyboard, and the page's mouse at coordinates offset by where the frame sits.

## The box model for hidden custom dropdowns

Many custom dropdowns are a `<div>` with a caret and a hidden `<input>`, with no role at all. The rules in
`FIELDS` find the ones their markup gives away (`role=combobox`, `aria-haspopup=listbox`, known library
classes). For the rest, agent/boxfeat.ts computes features for every candidate element in the page: what a
person sees (size, border, a caret at its right edge, chips, a placeholder) and what its markup says (role,
aria attributes, tag, class words). agent/boxmodel.json holds boosted trees trained offline on those
features; the trees are scored in the page and only confident hits (probability at least 0.9, `BOXTH`)
become `combo` fields. `BOXML=0` turns the model off.

## Crawl and reader (lookups)

Most lookups are answered faster by reading than by navigating.

- **Site search** (agent/crawl.ts, `advCrawl`): when the task is a question, code fetches the start site's
  pages over HTTP while the browser opens, best-first by how well a link's words (and its address) match the
  task, plus the pages the site's sitemap lists that match. Each page is cut into passages (a table row with
  its column names, short lines joined, a heading carried onto the lines under it) and all passages are
  ranked BM25-style, a word that is on most pages counting for less. The first model step waits for the
  first 4 seconds of results; the crawl goes on to 20 s and 80 pages and its new passages are shown at a
  later step. A site in another language is searched with the task's key words translated by one short
  model call.
- **Reader** (`advReader`): on each new page of a lookup a separate short call, with no conversation, gets
  the task and the page (whole up to 16k characters, else its best 30 passages) and either answers with every
  fact asked for or says it can't. A number in its answer must be on the page. A page is read once.
- Consent banners are closed by code before the model sees the page (agent/consent.ts), refusing first.

## The cloud baseline

`cloudBrain` (agent/brains.ts, config `cloud`) uses the same session, snapshot, action runner and checks. Each
step is one OpenAI Responses API call (src/openai.ts) with the full instructions (src/prompt.ts), the page and
a screenshot, and a strict JSON schema for the reply (src/schema.ts: goal, memory, actions). Retries for rate
limits and transient failures are in src/retry.ts. It needs `OPENAI_API_KEY`; local brains don't.

The difference between the two is therefore only the decider and what it is given: the cloud model gets the
plain snapshot and drives every widget itself, the local model gets the compressed views, the form layer,
the crawl and the reader. results/summary.md compares them.

## Configuration

Read once at startup by src/config.ts:

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` | the cloud baseline (and the optional cloud teacher, `TEACHER`) |
| `LOCAL_BASE_URL` | the local OpenAI-compatible server, default `http://127.0.0.1:8080/v1` |
| `LOCAL_MODEL` | overrides the model every local config asks for |
| `AGENT_NETWORK` | `1`: record the site's API calls and let the agent read them |
| `AGENT_ALLOW_LOCALHOST` | `1`: let the browser open localhost and private addresses |
| `AGENT_RESULTS_DIR` | where results and logs go, default `results/` |
| `AGENT_OCR_BIN` | the OCR helper, default `bin/ocrfind` |
| `BROWSER_PROXY` | an egress proxy for the browser, if any |

Debugging switches read where they are used: `CALL_LOG`, `DUMP_CHAT`, `READER_LOG`, `PLAN_LOG`, `TRAIN_LOG`
(write JSON lines to the file named), `DEBUG_CRAWL`, `DEBUG_COMBO`, `DEBUG_STACK`, `CRAWL_K`, `BOXML`,
`BOXMODEL`, `BOXTH`, `EYES_URL`/`EYES_MODEL` (the vision helper of the adv7/adv27 ablations).
