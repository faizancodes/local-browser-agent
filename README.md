# local-browser-agent

A computer-use agent that drives a real Chromium browser with every decision made by a model running on the
machine itself: **Qwen3.6-35B-A3B** (an open mixture-of-experts model, 4-bit) on `mlx_lm.server` on Apple
silicon. No page, screenshot or prompt leaves the device, and a run costs nothing per task.

It ships with a benchmark that runs the same browser layer under a cloud model, **OpenAI GPT-6 Luna**, so the
two deciders can be compared task for task.

From the benchmark logs, one task that sets two multiselect dropdowns:

```
PASS h30-multiselect-dropdown q35-adv25 steps=2 8.2s calls=4 in=14957 out=117
PASS h30-multiselect-dropdown cloud-gpt-6-luna steps=8 53s calls=11 in=49794 out=5061
```

## Why it works on a local model

A 35B model on a laptop reads at a few hundred tokens a second and writes at ~25–40 ms a token, so the design
rule is: **code does everything that doesn't need judgment, and the model reads as little as possible each step.**

- **A compressed page view.** Playwright's accessibility snapshot, cut down to what can be read or acted on,
  links by name, and on the same page only the lines that changed.
- **A form layer.** Fields are read and set by code — native and custom selects, Select2/Chosen/Tom Select,
  date pickers, sliders, tag inputs — **including inside iframes**. The model writes `fill "Size" "Large"`;
  code works out how that widget takes a value and reads it back.
- **A learned detector for hidden dropdowns.** Many custom dropdowns are a `<div>` with no role at all. A small
  boosted-tree model trained on what a person sees (caret, border, chips, placeholder) and what the markup says
  finds them, so they become fillable fields (`agent/boxfeat.ts`, `agent/boxmodel.json`).
- **Site search and a reader for lookups.** Pages are crawled over HTTP while the browser opens and ranked
  BM25-style; a short separate call reads each new page and answers only with facts the page states.
- **One conversation per task** with short action lines instead of JSON, so the server's prompt cache holds
  every earlier step and only the new message is prefilled.
- **Guards** for the ways a small model goes wrong: loops, a "done" that is really a plan, answers that claim
  more than the pages showed.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes each piece.

## Results

Latest run of each task, on the suites in this repo (85 tasks run by both). Full tables:
[results/summary.md](results/summary.md).

| | Local (`best`) | Cloud (GPT-6 Luna) |
|---|---:|---:|
| Tasks passed | 64 / 85 | 74 / 85 |
| Median steps | **3** | 7 |
| Median seconds | 40.7 | **27.2** |
| Cost per run | **$0** | API usage |
| Page data sent off the device | **none** | every step |

What the numbers say, plainly:

- **Fewer steps.** Because the form layer and reader do the mechanical work, the local agent usually finishes
  in two or three steps where the cloud model takes six to fifteen. On widget tasks it often wins outright:
  `h30-multiselect-dropdown` 2 steps / 8.2 s vs 8 / 53 s, `h24-shoelace-select` 2 / 25.9 s vs 14 / 53.6 s.
- **On simpler tasks it is on par.** On the 24-task set used in the adversarial review, scored fairly, the
  local agent passed 68 of 72 runs and the cloud model 69 of 72 ([ADVERSARIAL.md](docs/ADVERSARIAL.md)).
- **It is not yet as strong overall.** The cloud model passes more of the harder tasks, and each local step is
  slower, so its median time is higher.

## The adversarial review

[docs/ADVERSARIAL.md](docs/ADVERSARIAL.md) treats every component as unproven until measured. Among its
findings: the stop sequences meant to end a reply never fired (the server matches them as token sequences the
model never produces), so the model kept generating for nothing; decode costs 40 ms/token under real memory
pressure, not the 27 ms it measures alone; custom checkboxes showed no ticked state, so the model toggled
blindly. Each fix is a named config in `agent/configs.ts`, so its effect can be measured on its own.

## Run it

Requirements: macOS on Apple silicon (for MLX), Node 22+, and enough free memory for the 4-bit model (about 20 GB of weights).

```bash
npm install
npm run setup          # installs Chromium for Playwright
npm run build:ocr      # optional: the Apple Vision OCR helper
cp .env.example .env
```

Start the local model server (in another terminal):

```bash
pip install mlx-lm
mlx_lm.server --model mlx-community/Qwen3.6-35B-A3B-4bit --port 8080
```

Then run a suite or single tasks:

```bash
npm run bench -- best widgets3
npm run bench -- best h30-multiselect-dropdown,h24-shoelace-select
npm run bench -- cloud widgets3        # needs OPENAI_API_KEY
npm run summary
```

`npm run smoke` checks the browser, form and search layers on a local test page without a model, and
`npm run typecheck` runs the TypeScript compiler.

## Layout

```
run.ts          benchmark runner
agent/          the agent: loop, deciders (local and cloud), page view, form layer, crawl, guards
src/            browser session and snapshot, prompt and schema, config
tasks/          benchmark suites: lookups, widgets, forms, each with its own check
docs/           ARCHITECTURE.md, ADVERSARIAL.md
results/        summary.md, summary.json
```

## License

MIT
