# Adversarial review of the local browser agent (2026-11-01)

Every component was treated as not optimal until shown otherwise. Numbers come from the run logs
(v6: `q35-chat4@v6-1..3`, cloud: `cloud@hard1..3`, v7: `q35-chat5@v7-1`; `run.ts` writes new ones to
`results/`), the model server's log, and new runs and model-free tests added for this review (listed at
the end). The task suites this review used (the "hard" set and its lookups) are not part of this
repository; their task names are kept as labels only. Verdicts: **KEEP** (proven), **REPLACE** (an alternative measured
better), **OPEN** (plausible, not proven; the test that settles it is given).

## Ranked findings (expected gain)

| # | Finding | Gain | Status |
|---|---------|------|--------|
| 1 | The `fast` stop words never fire: the server matches stop words as token sequences and `'<page '` is `<` `page` `␠` while the model writes `<` `page` `␠url`. The model keeps writing fake `<page>`, `<passages>` blocks (with invented facts) at 40 ms/token | measured: replayed over all v6/v7 replies, old stops cut 0 tokens, new stops cut 6,298 (v6, 3 runs) and 985 (v7-1), dropping 0 action lines. Live: stops-only run 733 s vs 835 s (v7-1), same 22/24, output tokens −22% | **REPLACE** (`advStops`) |
| 2 | In the benchmark, decode costs 40 ms/token, not 27: per-task regression over 99 tasks gives 2.67 ms/uncached input token + 40.5 ms/output token + 0.30 s/call (R² 0.935); controlled server requests: 31.5 ms/token at 2k context, 37.8 at 4k, ~45 with a 4k cached prefix. The same model alone in a fresh process decodes at 23.6–27 ms/token: the gap is memory pressure (swap) and long caches | output is ~35% of model time; every output token is worth 1.5× what the old cost model said; freeing memory is worth up to ~30% of decode time (user's call) | measured |
| 3 | Custom checkboxes show no state in the view (`checkbox "Select Private" e184`, no ticked/not), so the model toggles blindly: demoqa-checkbox-tree failed 3/3 (v6) + v7 + stops-only, 118–139 s each (14% of a run's time). Showing the state (`advBoxState`) passed 3/3 (17–24 s) | measured 3/3 pass, 17–24 s vs 0/6, 118–139 s | **REPLACE** (`advBoxState`) |
| 4 | The soft loop warning fired 36 times (all on checkbox-tree) and changed the next step 4 times, never ending a loop | a hard stop after the 4th identical step would have saved ~15 steps (~90 s) per run on that task at no accuracy cost (estimate from the logs; `advLoopStop` never triggered in the new runs, because box state ended the loop first; webtables' alternating loop in adv2 c1 is not caught by it) | **REPLACE** (`advLoopStop`) |
| 5 | The benchmark's text checks read the whole stored answer including every extract/collect dump; `wiki-river-lengths` was scored a fail in all 6 hard runs (local and cloud) whose summary was right, because the dump mentions other rivers the check rejects | fair score (lookups on the summary, lists on the data): local v6 68/72, cloud 69/72 (recorded 65 vs 67) | benchmark fix needed |
| 6 | `table_rows` ranks only the first 7,000 characters of a table (TABLES stops there): on List_of_river_systems_by_length it ranked 28 of 228 rows, so 2 of the country's 7 rows (and not the answer's row) could be shown. Ranking every row, without bestLines' "next line" (which in a table is an unrelated row), shows all 7 in 15 rows | model-free 2/7 → 7/7; live river-lengths 2/2 pass in 1 step, 13–14 s (was 3 steps, 35–51 s) | **REPLACE** (`advRowsAll`) |
| 7 | The trust skip (q35-chat6 `grounded()`) does not tell right from wrong: on 42 wrong answers on record it trusts 19 (45%), on 88 right answers 41 (47%). The trusted wrong ones are exactly the "right page, wrong row/person" errors the check exists for (12 minutes vs 1 working day; a father vs his son; 'default' branch) | do not ship `trust` as is | **REPLACE** (reject) |
| 8 | The evidence check changed 7 of 71 answers logged in this review (`results/checks.jsonl`), at most 1 of them in a way that can change a pass (a law's date); it confirmed every wrong answer (the wrong river ×2, "3.14"). It costs one call per task with the whole done line rewritten (~3 s) | ~70 s per 24-task run for ≤1 pass in 3 runs | **OPEN** (cheaper "ok" form or removal; test in §8) |
| 9 | Blind start: 33/72 first replies (v6) navigated to the page they were already on (a wasted call plus a reload), 21/72 asked to look (2 calls), 18/72 went elsewhere. Of the URL guesses, 13 in v6 landed on dead pages (books-mystery 9, gov-portal 4) and the head-of-state site's soft-404s cost 5 steps | `advBlindSelf` turns the self-navigate into a look in the same step | OPEN (see §6) |
| 10 | `focusView`/BM25 almost never acts: the snapshot is already cut to the viewport (mean namesView 2.6–4.6k chars), so focus6000 holds exactly what the full view holds (84 of 93 acted elements, 13 of 25 answer words); head-truncation, textbook Okapi BM25 and the current ranker tie at 6,000 and 9,000, and at 3,000 the current ranker beats truncation by 1 element in 93 | the ranker is not where accuracy or speed is lost | **KEEP** (irrelevant) |
| 11 | The decider: speculative decoding is impossible on this model in mlx_lm 0.32.2 (hybrid GatedDeltaNet layers use a non-trimmable ArraysCache; `speculative_generate_step` raises; the MTP head is stripped at load) | — | KEEP (forced) |
| 12 | The v7-1 run measured older code than is on disk: run started 20:06:22, chat.ts saved 20:07:13, exec.ts 20:08:12 (CHECK_LOG never written by it) | re-run v7 before comparing with it | benchmark hygiene |

Live summary (hard set, 24 tasks, one run each unless noted):

| setup | pass (recorded) | fair pass | total s | median s | mean s | calls | steps | output tokens |
|---|---|---|---|---|---|---|---|---|
| q35-chat4 v6 (3 runs, per run) | 21.7 | 22.7 | 1031 | 30.1 | 43.0 | 170 | 139 | 9,374 |
| q35-chat5 v7-1 (older code) | 22 | 23 | 835 | 24.6 | 34.8 | 138 | 107 | 7,817 |
| q35-adv-stops s1 (chat5 + stops) | 22 | 23 | 733 | 27.1 | 30.5 | 130 | 99 | 6,108 |
| q35-adv a1 (+ rows, blind-self, check verbs) | 20 | 20 | 553 | 19.9 | 23.1 | 121 | 81 | 4,218 |
| q35-adv2 c1 (stops, rows, blind-self, box state, loop stop) | 22 | 22 | 809 | 40.2 | 33.7 | 147 | 106 | 4,192 |
| q35-adv2 rows (5 table tasks, fixed bestRows) | 5/5 | 5/5 | 103 (5 tasks) | 14.3 | 20.5 | 18 | 8 | 898 |
| cloud (3 runs, per run) | 22.3 | 23 | 466 | 15.1 | 19.4 | 134 | 118 | 18,741 |

Wall-clock times are confounded by the machine: during q35-adv2 c1 the server ran 16% slower per token than
the token-based cost model predicts (637 s measured vs 551 s predicted), during q35-adv-stops 5% faster
(564 vs 595), because of swap (swap-ins grew by 2.8 M pages, ~45 GB, during this review). The
load-independent comparison is the **predicted model time from the tokens each run used**
(`0.00267 × uncached input + 0.0405 × output + 0.30 × calls`): v7-1 711 s, stops-only 595 s (−16%),
q35-adv a1 470 s (−34%), q35-adv2 c1 551 s (−23%).

q35-adv2 c1's two fails: wiki-river-lengths (the next-longest river for the answer: that run still had the first bestRows, which kept
each hit's next row; fixed afterwards, and the fixed version then passed **2/2 in 1 step, 13–14 s**, with
regions-area, city-rain and olympics passing too: `q35-adv2@rows`) and demoqa-webtables (25 steps
alternating a search box and a button; it passed in every other run: v6 3/3, v7-1, s1, a1; one sample).
demoqa-checkbox-tree passed in 8 steps / 17 s, and the practice form passed (without the check note).
**Candidate: q35-adv2** (as now on disk). Not yet confirmed over 3 runs; the settling run is three runs of
the hard set with q35-adv2 (`npx tsx run.ts q35-adv2 <task ids> --out results/q35-adv2-d1`, and d2, d3),
compared with three fresh q35-chat5 runs on fair passes and predicted model seconds.

---

## 1. Decider model

**Current:** Qwen3.6-35B-A3B 4-bit (MoE, 3B active, hybrid attention), thinking off.

**Challenge:** a dense 9B/4B or gemma-4-26B-A4B could be faster per call or as accurate.

**Evidence.** No run of q4/q9/g26 exists in the results directory (only q35 variants), so the choice was not
backed by recorded runs. Per-token speed on this Mac, measured with mlx_lm directly (server stopped, same
prompt, greedy): 

| model (4-bit) | prefill tok/s (3k prompt) | decode ms/token (3k) | decode ms/token (0.9k) | peak GB |
|---|---|---|---|---|
| Qwen3.6-35B-A3B (current) | **473** | **27.0** | **23.6** | 21.3 |
| Qwen3.5-4B dense | 372 | 33.2 | 36.2 | 3.9 |
| gemma-4-26B-A4B | 336 | 35.9 | 34.7 | 15.5 |
| Qwen3.5-9B dense | 208 | 54.3 | 55.8 | 6.6 |

(scratchpad `mbench.py`, mlx_lm 0.32.2 `stream_generate`, greedy, 120 output tokens, each model alone in
memory; the 35B's first 0.9k prompt read at 150 tok/s while its weights paged in.) The same 35B decodes at
31.5–45 ms/token inside the benchmark (server, long cached contexts, swap): **memory pressure costs it
~30–60% of its decode speed** — a bigger lever than any model swap, and the user's to pull (other apps'
memory, the GPU wired limit).

**Physics:** decode is memory-bound (bytes of active weights per token) and prefill compute-bound (active
FLOPs per token). The 35B-A3B reads ~3B active parameters per token; a dense 9B reads 3×, a dense 4B
~1.3×, gemma-26B-A4B ~1.3× and has no hybrid layers. Measured: the 35B-A3B is the fastest of the four in both prefill and decode,
so a smaller model can only win on accuracy, and none of the others has a recorded run that suggests it would.

Thinking off: KEEP. With it off the model already writes reasoning paragraphs in the action channel
(wiki-ruler-bio v7-1: 5,670 characters of "The task asks for…" in two replies, ~60 s); thinking on would add
hundreds of 40 ms tokens per call. 4-bit: KEEP (forced; 8-bit 35B is ~37 GB, over the 32 GB Mac).

**Verdict: KEEP 35B-A3B** (proven on speed: fastest per token of all four local candidates; accuracy of the others not run, and
not needed to reject them, since they are slower per token and the 35B is already within one task of the
cloud on fair passes).

## 2. Model serving

**Current:** mlx_lm.server 0.32.2, `--prompt-cache-size 4 --prompt-cache-bytes 1e9`, sequential requests.

**Cache hit rate (measured):** cached/input tokens per run: v6 0.864 / 0.871 / 0.875, v7-1 0.900;
uncached per call 772–865 (v6), 563 (v7-1). Server log (730 requests): processed tokens per request median
496, p90 2,216, max 4,427: no request re-read a whole long conversation, so the growing chat does hit. The
largest ones (9 requests of 4,096–4,427 tokens) are new conversations (step 1, the 40k-char restart). The
cache reached 1.28 GB against a 1 GB limit in 101 requests (trim_to evicts other sequences, not the active
one). **KEEP.**

**Cost model (measured):** regression over 99 task results (v6, orig6, v7-1):
`s = 0.00267 × uncached input + 0.0405 × output + 0.30 × calls`, R² 0.935 (the old
`0.0025 / 0.027 / 0.43` predicts 2,544 s of the 3,040 s measured). Controlled requests (scratchpad
`bench.py`): fresh prefill 413–426 tok/s; in-conversation prefill over a long cached context 327 tok/s
(median of 53 requests, server log); decode 31.5 ms/token at 2k context, 37.8 at 4k; a 1-token call on a
cached 4k prefix 0.12 s. **The first call after the server idles took 18.5 s for 537 tokens**: MLX's wired
weights (23.9 GB wired during the run, 3.6 GB after it) are paged back in, so the first task of each run is
penalised (stops-only run: heroku 46.6 s vs 15–21 s elsewhere).

**Speculative decoding:** not possible. `qwen3_5.py make_cache` gives `ArraysCache` for the linear
(GatedDeltaNet) layers, `ArraysCache.is_trimmable()` is False, and `speculative_generate_step` raises
"Speculative decoding requires a trimmable prompt cache". The 0.8B draft is the same hybrid family. The
model's own MTP head (the natural self-speculation) is dropped in `sanitize` (`"mtp." not in k`).
**KEEP (forced); OPEN:** a server that keeps the MTP head would be the only route; not testable here.

**Batching / concurrency:** the agent issues one request at a time; batching only helps concurrent tasks.
KEEP. `--kv-bits` disables batching and only shrinks memory; contexts here are < 12k tokens. KEEP.

**Memory:** swap 10–12.8 GB of 11–13 GB used during this review; another app's LLM backend ("Local Suite",
pid 60609, 3.4 GB) was resident the whole time. Not changed (the user's call).

## 3. One growing conversation vs a fresh prompt

**Current:** one conversation per task, diffs on the same page, restart at 40k characters.

**Evidence:** with the cache hitting (§2) the uncached input per call (563–865 tokens) is about one page
message. A fresh prompt per step would re-read task + history + the whole page (no diffs) each step;
mlx_lm caches the system prompt as its own segment, so only that is shared. The 40k restart showed up as
~9 requests of ~4.1–4.4k tokens over 4 runs (~10 s each). **KEEP** (estimated, not run: the fresh-prompt
variant would add roughly the diffed-away page lines per same-page step).

## 4. Page representation and the BM25 focus

**Current:** accessibility snapshot → namesView (links by name) → focusView at 6,000 chars by a BM25-like
line score; plus `<tables>`, `<table_rows>`, `<passages>`, `<section>` blocks.

**Test (model-free, `adv-views.ts`):** pages loaded fresh, views built exactly as agent/chat.ts builds them, and
checked for (a) the elements the agents actually acted on, on the first step they spent on each page
(cloud: 42 pages/51 elements; local: 30 pages/42 elements) and (b) the answer's words on 14 answer pages.

| view | cloud-acted elements | local-acted elements | answer words | mean chars |
|---|---|---|---|---|
| full namesView | 45/51 | 39/42 | 13/25 | 2,642 / 3,290 / 4,632 |
| focus 3000 (current ranker) | 44/51 | 36/42 | 11/25 | |
| head 3000 (no ranking) | 44/51 | 35/42 | 11/25 | |
| Okapi BM25 3000 | 44/51 | 36/42 | 11/25 | |
| focus / head / Okapi 6000 and 9000 | 45/51 | 39/42 | 13/25 | |
| `<table_rows>` alone | 0 | 0 | 12/25 | 64–1,444 |
| `<passages>` alone | 2 | 4 | 3/25 | 82–417 |
| focus 6000 + blocks (what the model gets) | 45/51 | 39/42 | 22/25 | |

**Findings.** (1) The snapshot is already cut to the viewport, so the 6,000 budget is rarely reached:
the ranker choice changes nothing at 6,000/9,000, and at 3,000 BM25 beats plain truncation by 1 element in
93. An embedding or cross-encoder reranker can't beat a tie; none is on disk anyway (no sentence-transformers,
no torch; downloading one was not done). **BM25 focus: KEEP (irrelevant).** (2) The answers live in the
blocks: 9 of the 22 answer words the model can see come only from `<table_rows>`/`<passages>`. **Blocks:
KEEP.** (3) The misses: a government portal's processing time (behind a collapsed section: the label guard's job), and
river-lengths' answer row (finding 6). (4) Checkbox state is missing from the snapshot for custom boxes
(finding 3).

**Learned ranker:** the logs give only ~100 acted elements on fresh pages, and the current view already
contains 84 of 93; there is nothing for a classifier to learn. **OPEN only if** the snapshot window is
widened (then rerun `adv-views.ts` with `snapChars` raised).

**Vision instead of the tree:** not re-tested; the OCR fallback was used 6 times in 3 v6 runs (click_at).
Earlier measurements (VLM pointing 77% at 6.7 s, Mage-VL 84% at ~50 s) vs a tree that already contains the
acted element 88–93% of the time at ~0 s. **KEEP.**

## 5. Tables, table_rows, passages, anchor sections

`<table_rows>` is the single most useful block (12 of 25 answer words), but **TABLES caps its text at 7,000
characters** and the rows are ranked after the cap: on List_of_river_systems_by_length 28 of 228 rows were
ranked, 2 of the country's 7 rows reachable (`adv-tablerows.ts`). Over all rows (`advRowsAll`) all 7 are
shown. bestLines also adds "the line after" each hit, which for a table is an unrelated row (Tobol came with
Alazeya); `bestRows` drops it. Live: with the first `bestRows` (which still kept each hit's next row, so the
country's 7 rows came interleaved with 22 others) the model answered the next-longest river (2,428 km) for the answer (2,450 km) in 2 of
2 runs (adv a1, adv2 c1). With `bestRows` fixed (15 rows, the country's 7 rows among them):
**river-lengths 2/2 in 1 step, 13–14 s** (every earlier local run: 3 steps, 35–51 s, recorded fail), and
regions-area, city-rain, olympics pass (`q35-adv2@rows`). **REPLACE** (`advRowsAll` with the fixed
`bestRows`); the neighbour row that bestLines adds is harmful for tables.

`<passages>`: 3/25 answer words, on a law database, docs.python.org and a Wikipedia biography, where nothing else shows them.
KEEP. `<section>` (#anchor): docs-python-zip went 7 steps → 2 in adv a1, but answered "3.14" (wrong) that
time; stops-only kept 7 steps and passed. OPEN.

## 6. Blind start

v6 (72 tasks): step 1 navigated to the start page itself 33 times (a call, a reload, an extra step),
looked 21 times (two calls in step 1), went elsewhere 18 times. Of all v6 navigates 33 were to the same
page, 13 to dead pages (books-mystery 9, gov-portal 4), 34 live; the head-of-state site's guesses were soft-404s (5,884
identical characters each time) that the dead-page check does not catch. The cloud made 20 navigates, all
live. Saving: ~4 s on the 18 useful guesses (no page read before leaving) ≈ 72 s per 72 tasks; cost: ~2.5 s
× 33 self-navigates + ~1.5 s × 21 looks ≈ 115 s, plus the dead-URL steps. Net slightly negative as built.
`advBlindSelf` removes the 33 wasted reloads (heroku: 3 steps instead of 4). **OPEN** — test: q35-adv2 vs
q35-adv-seen (blind start off, `agent/configs.ts`) over 3 runs each, compared on per-task paired time.

## 7. Action grammar, reply length, multi-action plans

The cloud took fewer steps overall (117 vs 140 median per run) but not because of plan length: local
already puts more actions in a step (forms in one reply). The step gap is in five tasks: checkbox-tree
(20 vs 9: finding 3), books-mystery (10 vs 3: URL guesses), gov-portal (11 vs 3: URL guesses), docs-python-zip
(13 vs 8: fake `<page>` continuations, chrome-error pages), president-bio (6 vs 2: URL guesses).

Reply length: 683 of 1,544 reply lines in v6 were not actions (commentary and reasoning), 8,246 tokens
(~330 s over 3 runs) plus 2,284 tokens of fake tags. Stops fix the tags (finding 1); the reasoning
paragraphs remain (OPEN: a streaming client that ends a reply whose first line is not an action and asks
again costs a call; test it on wiki-ruler-father and wiki-river-lengths, the two tasks with 80% of it).

`check`/`uncheck` verbs (idempotent, `setChecked` in agent/exec.ts): model-free they work — the exact v6 plan
(tick Private, untick Office, Documents, Home) repeated twice leaves "You have selected : private", where the
same plan as clicks selects everything (`adv-check.ts`). But live the model never used them on the
checkbox task, and **adding their note to the system prompt cost the practice form its date of birth in 2
of 2 runs** (passes 6/6 without it: v6 ×3, v7-1, s1, adv2 c1). **REPLACE: drop the verbs; show the state instead (finding 3).**

## 8. Guards and the evidence check

- Loop warning: fired on 36 steps (27 v6, 9 v7), only on checkbox-tree; the next step differed 4 times; no
  loop ended. Soft guard: REPLACE with `advLoopStop` (ends the task on the 4th identical step).
- Evidence check (`results/checks.jsonl`, 23 checks from q35-adv a1): 1 changed, cosmetically; both wrong answers
  of the run (the wrong river, 3.14) were confirmed. The check costs a call and a rewrite of the whole done line
  (40 ms/token). Earlier versions have no before/after logged, so its benefit can't be shown or ruled out.
  **OPEN** — test: run a config with the check replaced by "reply ok or a corrected done line" (`ok` costs
  1 token) and one with no check, 3 runs each; count fair passes. Over all 71 checks logged in this review (q35-adv, q35-adv-stops, q35-adv2, q35-adv-box), 7 changed the
answer: 3 cosmetic (#1 → #3 in a title), 2 rewrote a list summary into the full list (hundreds of tokens;
the list was already in the data), 1 reordered regions to smallest-first (the check doesn't test order),
1 completed a law's date (a law database; the only change that could flip a pass). So at most 1 pass in 71 checks,
for ~3 s each (~70 s per 24-task run).
- Trust skip: unsafe (finding 7). **REPLACE (do not use).**
- Label guard, allowed-site filter, same-page navigate filter, done-after-actions: their firings are not
  logged (they change the text before it is logged), so they can't be counted from the logs. OPEN — log a
  counter per guard in steps.jsonl.

## 9. Executor and network data

Failed action records: 22 in 3 v6 runs (15 stale refs, 6 "did not respond"), 18 in the cloud's 3 runs.
Stale-ref remap and the href fallback cover these; KEEP. Fill/select: practice form, webtables and select
menu pass 3/3 in v6 and in every new run without the check note; KEEP. Dead-URL bounce: catches HTTP ≥ 400
and empty pages but not the head-of-state site's 200-status "not found" pages; OPEN — compare a navigated page's text
with the previous dead page's (identical 5,884-char pages at different addresses).

Network/API collect: the benchmark never exercises it — books.toscrape and quotes.toscrape are static
HTML, so every collect in the logs came from the page. Whether more work could come from network responses
is untested by this benchmark. OPEN — add a JSON-API-backed list task (a site whose list loads by XHR).

## 10. Where vision, CUA or classical ML would beat the current pieces

- Vision/CUA for element finding: no — the tree holds 88–93% of what the agents acted on, at no model cost
  (§4); a VLM call costs 6.7–50 s.
- A learned line ranker: no signal to learn (§4).
- Classical code that would beat the model: reading checkbox state (finding 3), the stop matcher
  (finding 1), the loop stop (finding 4), the soft-404 detector (§9). These are where code beat the model in
  this review.

## 11. The benchmark

- Scoring: text checks read the dumps (finding 5). Use the summary for lookups and the data for list tasks
  (`adv-rescore.ts` prints both).
- Power: local run medians over 3 runs were 30.6, 25.5, 34.5 s (bootstrap 95% CI of the 72-task median
  23.2–34.7 s); per-task time CV across runs median 0.17, max 0.47. The run total varies less (sd 47 s on
  1,031 s, 4.5%). A median difference under ~5 s cannot be resolved with 3 runs; pass counts 68 vs 69 of 72
  are indistinguishable. Compare setups on the paired per-task total time and fair passes, not the median.
- Cold start: the first task of each run pays the weights' page-in (18 s on the first call); warm the
  server with one request before a run.
- Code drift: v7-1 ran older code than is on disk (finding 12).
- Time share: five tasks take half of local time (checkbox-tree 14%, ruler-bio 11%, docs-python-zip 11%,
  president-bio 7%, gov-portal 6%); improvements there dominate the mean.

---

## What was added (all default off; existing configs unchanged)

Options in `chatBrain` (agent/chat.ts): `advStops`, `advRowsAll` (+ `bestRows`, `TABLES_ALL`), `advBlindSelf`,
`advCheck` (+ `parseWithChecks`, `CHECK_NOTE`; not recommended), `advBoxState`, `advLoopStop`. In agent/exec.ts:
the `check` action branch (only reached by a `check` action, which only `advCheck` produces), `setChecked`,
`boxState`.

`bestRows` was fixed after the a1/c1 runs (see §5); `bestLines`, `grounded`, `parseWithChecks` and
`bestRows` are exported for the model-free tools.

Configs (agent/configs.ts): `q35-adv`, `q35-adv-stops`, `q35-adv-seen` (not run), `q35-adv-box`, `q35-adv2` (the
candidate).

Model-free tools (not included in this repository; they read the original suites): `adv-rescore.ts`
(fair scoring), `adv-views.ts` (view recall per ranker and budget), `adv-tablerows.ts` (table_rows
coverage), `adv-check.ts` (checkbox semantics), `adv-wrong.ts` + `adv-grounded.ts` (trust-skip safety).
Scratchpad scripts (not in the repo either): server-log parser, stop-word token replay, controlled timing,
per-model speed.

Runs: `q35-adv@a1`, `q35-adv-stops@s1`, `q35-adv-box@b1` (checkbox ×2, practice form), `q35-adv2@c1`,
`q35-adv2@rows` (river-lengths ×2 and three table tasks, fixed bestRows). The model server was stopped once for
the per-model speed test and restarted with its original command line (log appended to its earlier log).
