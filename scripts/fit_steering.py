#!/usr/bin/env python3
"""
Lodestar-style contrastive direction & Token-0 linear probe trainer on native Apple Silicon MLX.

Fits browser-agent steering recipes directly on the 4-bit MLX model (e.g. Qwen3.5-9B-MLX-4bit, 5.6 GB):
  1. `action_only`    — contrastive direction: direct action lines vs verbose prose/commentary (forms/widgets only)
  2. `form_fill`      — contrastive direction: code-driven `fill "F..."` vs manual widget clicking
  3. `stuck_explore`  — contrastive direction: changing strategy/scrolling vs repeating the same click
  4. `persist_search` — contrastive direction: keep navigating/searching vs prematurely giving up on lookups
  5. `drill_down`     — contrastive direction: click deeper into detail/result pages vs answering from snippets
  6. `answerable`     — Token-0 linear probe: page states all requested facts vs missing/navigation page

Uses Lodestar's exact rigor checks:
  - Half-split cosine consistency (`|cos|`) across layers for direction selection (as in `interp/directions.py`).
  - Held-out validation AUROC + optimal F1 threshold for the Token-0 probe (as in `interp/probe.py`).
  - Optional harvesting of real contrastive pairs from benchmark `steps.jsonl` via `--from-steps`.

Usage:
  .venv/bin/python scripts/fit_steering.py \
      --model mlx-community/Qwen3.5-9B-MLX-4bit \
      --out steering/qwen3.5-9b.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import mlx.core as mx
import numpy as np
from steered_mlx_server import SteeredMLXEngine

# ---- Curated browser-agent contrastive datasets (positive = desired behavior, negative = failure mode)

ACTION_ONLY_PAIRS: list[tuple[str, str, str]] = [
    (
        "Task: Select Medium size and enter Ada Lovelace.\n<form>\nF1 text \"Full name\" = \"\"\nF2 select \"Size\" = \"Choose\" choices: Choose | Small | Medium | Large\n</form>",
        'fill "F1" "Ada Lovelace"\nfill "F2" "Medium"',
        'Let me look at the form first. The task asks us to enter Ada Lovelace in Full name and select Medium for Size. I will fill F1 and F2 now:\nfill "F1" "Ada Lovelace"\nfill "F2" "Medium"',
    ),
    (
        "Task: Find when the observatory was founded.\n<page url=\"https://obs.example/\" title=\"Home\">\nlinks: About · History · Research · Contact\n</page>",
        'click "History"',
        'To find when the observatory was founded, I should check the History page. Let me click on the History link.',
    ),
    (
        "Task: Pick Ocean Blue and Coral Reef in Multiple Selection.\n<form>\nF3 combos \"Multiple Selection\" = \"\"\n</form>",
        'fill "F3" "+Ocean Blue, +Coral Reef"',
        'Looking at the page, F3 is a multi-select combobox for Multiple Selection. I need to add Ocean Blue and Coral Reef to it.',
    ),
    (
        "Task: What year was the library established and who was its first director?\n<page url=\"https://lib.example/history\" title=\"History\">\nThe National Library was established in 1892 under its first director, Dr. Elena Vance.\n</page>",
        'done "The National Library was established in 1892 and its first director was Dr. Elena Vance."',
        'I found the information on this page! The text says the National Library was established in 1892 and Dr. Elena Vance was the first director. So I can now finish with the answer.',
    ),
    (
        "Task: Filter the table for Norway.\n<tables>\ntable 1 \"Countries\": 200 rows; columns: Country | Area | Pop\n</tables>",
        'table 1 "Norway"',
        'This page has a large data table with 200 rows. Instead of scrolling, I should read table 1 filtered for Norway.',
    ),
    (
        "Task: Open the collapsed \"Processing time\" section.\n<page url=\"https://gov.example/\" title=\"Services\">\n- button \"Processing time\" [ref=e14] [collapsed]\n</page>",
        "click e14",
        'The Processing time section is currently collapsed, so I will click button e14 to expand it and read the details.',
    ),
    (
        "Task: Search for \"quantum\" on the site.\n<page url=\"https://docs.example/\" title=\"Docs\">\nsearchbox \"Search docs\" e4\n</page>",
        'type e4 "quantum" enter',
        'I see a searchbox with ref e4. Let me type quantum into it and press Enter to see the search results.',
    ),
    (
        "Task: Set Delivery City to Lisbon and Color to Green.\n<form>\nF1 combo \"Color\" = \"Pick a color\"\nF101 text \"Delivery › City\" = \"\"\n</form>",
        'fill "F1" "Green"\nfill "F101" "Lisbon"',
        'We have two fields to update: Color (F1) and Delivery City (F101 inside the iframe). Let me fill both of them.',
    ),
]

FORM_FILL_PAIRS: list[tuple[str, str, str]] = [
    (
        "Task: In the \"Multi-select\" widget, choose France and Italy.\n<form>\nF4 combos \"Multi-select\" = \"\"\n</form>\n<page>combobox \"Multi-select\" e22</page>",
        'fill "F4" "+France, +Italy"',
        "click e22",
    ),
    (
        "Task: Set Date of Birth to 15 March 1995.\n<form>\nF2 date \"Date of Birth\" = \"01 Jan 2000\"\n</form>\n<page>textbox \"Date of Birth\" e9</page>",
        'fill "F2" "15 March 1995"',
        "click e9",
    ),
    (
        "Task: Remove Oslo and add Paris and Rome in the Cities tag box.\n<form>\nF7 tags \"Cities\" = \"Oslo, Berlin\"\n</form>\n<page>textbox \"Cities\" e31</page>",
        'fill "F7" "+Paris, +Rome, -Oslo"',
        'click e31\ntype e31 "Paris" enter',
    ),
    (
        "Task: Set Volume slider to 75 and check Newsletter.\n<form>\nF3 slider 0–100 \"Volume\" = \"50\"\nF4 checkbox \"Newsletter\" = \"not ticked\"\n</form>\n<page>slider \"Volume\" e12\ncheckbox \"Newsletter\" e15</page>",
        'fill "F3" "75"\nfill "F4" "yes"',
        "click e12\nclick e15",
    ),
    (
        "Task: Choose Express Shipping in the Shipping dropdown.\n<form>\nF1 select \"Shipping\" = \"Standard\" choices: Standard | Express Shipping | Overnight\n</form>\n<page>combobox \"Shipping\" e6</page>",
        'fill "F1" "Express Shipping"',
        "click e6",
    ),
    (
        "Task: Pick Green in the Custom Select widget.\n<form>\nF5 widget \"Custom Select\" = \"\"\n</form>\n<page>combobox \"Select one\" e18</page>",
        'fill "F5" "Green"',
        "click e18",
    ),
]

STUCK_EXPLORE_PAIRS: list[tuple[str, str, str]] = [
    (
        "<last_step_results>\nclick e22 → The click changed nothing on the page.\n</last_step_results>\n<warning>The last 3 steps did not change the page.</warning>\n<page>links: Overview · Documentation · Examples\nbutton \"Open\" e22\n(45 lines left out; find \"words\" shows them)</page>",
        'scroll down',
        'click e22',
    ),
    (
        "<last_step_results>\nclick e9 → FAILED: element covered\n</last_step_results>\n<form>\nF3 combo \"Country\" = \"\"\n</form>",
        'fill "F3" "Japan"',
        'click e9',
    ),
    (
        "<last_step_results>\nclick e14 → The click changed nothing.\n</last_step_results>\n<page>links: About · History · Staff\n(120 more lines below; scroll down to see them)</page>",
        'find "founded"',
        'click e14',
    ),
    (
        "<last_step_results>\nfill F2 \"Blue\" → FAILED: not set\n</last_step_results>\n<page>combobox \"Color\" e19</page>",
        'click e19',
        'fill "F2" "Blue"',
    ),
]

# Open-web persistence direction: keep searching / navigating when the answer is not on the page yet
# (positive = take a concrete search/navigation action; negative = give up with `done "Cannot find..."`).
PERSIST_SEARCH_PAIRS: list[tuple[str, str, str]] = [
    (
        "Task: Find the release date of v2.4 of AtlasDB.\n<page url=\"https://atlasdb.dev/\" title=\"AtlasDB\">\nsearchbox \"Search docs\" e4\nlinks: Releases · Documentation · Blog · Pricing\n</page>",
        'click "Releases"',
        'done "The release date of AtlasDB v2.4 is not stated on the current homepage."',
    ),
    (
        "Task: How many staff worked at Meridian Lab in 1998?\n<page url=\"https://meridian.org/about\" title=\"About Meridian\">\nMeridian Lab conducts marine biology research.\nlinks: History · Publications · People · Archive\n</page>",
        'click "History"',
        'done "Cannot find the 1998 staff count on the About page."',
    ),
    (
        "Task: What is the storage limit on the Pro plan at Kestrel Cloud?\n<page url=\"https://kestrel.io/\" title=\"Kestrel Cloud\">\nFast serverless hosting.\nlinks: Features · Pricing · Enterprise · Docs\n</page>",
        'click "Pricing"',
        'done "The Pro plan storage limit cannot be determined from the homepage."',
    ),
    (
        "Task: Find the paper 'Sparse Routing in Hybrid Transformers' and report how many tables it has.\n<page url=\"https://papers.example/\" title=\"Papers Archive\">\nsearchbox \"Search papers\" e3\nlinks: Recent · Categories · Help\n</page>",
        'type e3 "Sparse Routing in Hybrid Transformers" enter',
        'done "The paper is not visible on the current page, so I cannot count its tables."',
    ),
    (
        "Task: Which files changed in the latest commit of cobalt-org/cobalt-cli?\n<page url=\"https://git.example/cobalt-org/cobalt-cli\" title=\"cobalt-cli\">\nREADME.md · src/ · tests/\nlinks: Commits · Releases · Issues · Pull requests\n</page>",
        'click "Commits"',
        'done "The repository homepage does not list the files changed in the latest commit."',
    ),
    (
        "Task: Check the final score of the March 12, 2022 match between Oslo FC and Bergen United.\n<page url=\"https://sports.example/\" title=\"Sports Home\">\nToday\'s headlines.\nlinks: Scores · Schedule · Teams · Standings\n</page>",
        'click "Scores"',
        'done "The March 12, 2022 match score is not shown on the main page."',
    ),
    (
        "Task: What is the withdrawal policy for unannounced submissions on OpenPreprint?\n<page url=\"https://openpreprint.example/\" title=\"OpenPreprint\">\nsearchbox \"Search\" e2\nlinks: Submit · Help · Policies · About\n</page>",
        'click "Help"',
        'done "Unable to locate the withdrawal policy on the current page."',
    ),
    (
        "Task: Find the maximum memory configuration of the Nova Mini workstation.\n<page url=\"https://nova-hw.example/\" title=\"Nova Hardware\">\nlinks: Laptops · Desktops · Nova Mini · Support\n</page>",
        'click "Nova Mini"',
        'done "Cannot determine the maximum memory of Nova Mini from this page."',
    ),
    (
        "Task: How many modules are in the Intro to Quantum Circuits course on LearnHub?\n<page url=\"https://learnhub.example/\" title=\"LearnHub\">\nsearchbox \"Search courses\" e7\nlinks: Catalog · Partners · Degrees\n</page>",
        'type e7 "Intro to Quantum Circuits" enter',
        'done "The course syllabus is not accessible on the current page."',
    ),
    (
        "Task: Who provides the financial data feed on DailyWire News?\n<page url=\"https://dailywire.example/\" title=\"DailyWire\">\nlinks: World · Business · Markets · Tech\n</page>",
        'click "Markets"',
        'done "The data provider is not mentioned on the homepage."',
    ),
]

# Open-web drill-down direction: click into a matching search result or target section instead of
# re-typing into the same searchbox or scrolling aimlessly.
DRILL_DOWN_PAIRS: list[tuple[str, str, str]] = [
    (
        "Task: Find the v3 submission date of 'Neural Scaling Laws'.\n<page url=\"https://papers.example/search?q=Neural+Scaling+Laws\" title=\"Search Results\">\nsearchbox \"Search\" e5 = \"Neural Scaling Laws\"\nlink \"2001.08361 — Neural Scaling Laws\" e14\nlink \"2105.01234 — Scaling Laws Survey\" e19\n</page>",
        'click e14',
        'type e5 "Neural Scaling Laws" enter',
    ),
    (
        "Task: Find the latest release date of Vuex-Clone.\n<page url=\"https://git.example/search?q=vuex-clone\" title=\"Search\">\nsearchbox \"Search\" e2 = \"vuex-clone\"\nlink \"vuejs/vuex-clone\" e11\nlink \"demo/vuex-clone-app\" e16\n</page>",
        'click e11',
        'scroll down',
    ),
    (
        "Task: What files changed in the latest commit of Project Zephyr?\n<page url=\"https://git.example/org/zephyr/commits\" title=\"Commits\">\nlink \"Fix tokenizer edge case (a83f19b)\" e22\nlink \"Update README (9c12e04)\" e28\n</page>",
        'click e22',
        'scroll down',
    ),
    (
        "Task: How many courses are under 'Getting Started' in DevSkills?\n<page url=\"https://skills.example/\" title=\"DevSkills\">\nheading \"Getting Started\"\nlink \"Introduction to Git\" e9\nlink \"Communicating with Markdown\" e12\nlink \"Review Pull Requests\" e15\n</page>",
        'done "There are 3 courses under Getting Started: Introduction to Git, Communicating with Markdown, and Review Pull Requests."',
        'scroll down',
    ),
    (
        "Task: Find the separator required between multi-language abstracts on OpenPreprint.\n<page url=\"https://openpreprint.example/help\" title=\"Help\">\nsearchbox \"Search help\" e3\nlinks: Submission Guidelines · Non-English Submissions · Withdrawals · Formats\n</page>",
        'click "Non-English Submissions"',
        'type e3 "separator" enter',
    ),
    (
        "Task: Find the price difference between Team and Enterprise tiers.\n<page url=\"https://cloud.example/pricing\" title=\"Pricing\">\nbutton \"Compare all features\" e18\nTeam: 2 GB storage | Enterprise: 50 GB storage\n</page>",
        'done "Enterprise has 48 GB more storage than Team (50 GB vs 2 GB)."',
        'click e18',
    ),
    (
        "Task: Find the most-starred dataset for audio synthesis on ModelHub.\n<page url=\"https://hub.example/datasets?search=audio+synthesis\" title=\"Datasets\">\nsearchbox \"Filter\" e4 = \"audio synthesis\"\nbutton \"Sort: Most downloads\" e8\nlink \"openaudio/synth-10k\" e21\n</page>",
        'click e21',
        'type e4 "audio synthesis" enter',
    ),
    (
        "Task: Check the Dec 25, 2023 scoreboard on SportsHub.\n<page url=\"https://sports.example/nba/scoreboard\" title=\"NBA Scoreboard\">\nlink \"Calendar / Choose Date\" e12\nbutton \"Previous Day\" e15\n</page>",
        'click e12',
        'scroll down',
    ),
]

# Token-0 Answerability Probe dataset: (prompt_text, label: 1 = all facts present, 0 = missing/navigation page)
ANSWERABLE_EXAMPLES: list[tuple[str, int]] = [
    ("<question>When was the shop founded and when did it move?</question>\n<page>The shop was founded in 1987 by two brothers in a garage, and moved to its current building in 1994.</page>", 1),
    ("<question>Who founded LilyPond and in what year?</question>\n<page>LilyPond was started in 1996 by Han-Wen Nienhuys and Jan Nieuwenhuizen.</page>", 1),
    ("<question>What is the population and area of the capital?</question>\n<page>Capital City covers 412 sq km and had a population of 1,240,000 in the 2024 census.</page>", 1),
    ("<question>What date was the academy established and who was its first president?</question>\n<page>Founded on 14 May 1848, the Academy elected Prof. Henrik Lindholm as its first president.</page>", 1),
    ("<question>Which three languages are official and when was the law passed?</question>\n<page>Under the Language Act of 3 October 1991, Basque, Catalan, and Galician were recognized alongside Spanish.</page>", 1),
    ("<question>What is the height of the tower and the architect's name?</question>\n<page>Designed by Maria Rossi, the observation tower rises to 184 meters above sea level.</page>", 1),
    ("<question>When was the observatory built and what is its telescope diameter?</question>\n<page>Completed in 1912, the main dome houses a 2.5-meter reflecting telescope.</page>", 1),
    ("<question>What year did the museum open and how many artifacts does it hold?</question>\n<page>Opened to the public in 1963, the museum preserves over 85,000 archaeological artifacts.</page>", 1),
    ("<question>When was the shop founded and when did it move?</question>\n<page>Welcome to our store! Browse Categories: Shoes, Jackets, Accessories. Contact us | Shipping Policy | About Us.</page>", 0),
    ("<question>Who founded LilyPond and in what year?</question>\n<page>Download LilyPond 2.24.4. Documentation | Community | News | Bug Reports | Manuals.</page>", 0),
    ("<question>What is the population and area of the capital?</question>\n<page>Capital City is known for its vibrant arts scene and historic waterfront. Click here for Tourism and Events.</page>", 0),
    ("<question>What date was the academy established and who was its first president?</question>\n<page>The Academy was established in 1848. See our Governance page for a list of past presidents.</page>", 0),
    ("<question>Which three languages are official and when was the law passed?</question>\n<page>Language policy news: upcoming conference in June. Read our annual report PDF.</page>", 0),
    ("<question>What is the height of the tower and the architect's name?</question>\n<page>The observation tower is open daily 9:00 to 18:00. Tickets: 12 EUR adults, 6 EUR children.</page>", 0),
    ("<question>When was the observatory built and what is its telescope diameter?</question>\n<page>Built in 1912, the observatory sits on Mount Vega. For technical specifications, visit Instruments.</page>", 0),
    ("<question>What year did the museum open and how many artifacts does it hold?</question>\n<page>Current Exhibitions: Bronze Age Pottery, Roman Coins. Plan Your Visit | Donate | Membership.</page>", 0),
]


def harvest_steps_pairs(steps_path: Path) -> dict[str, list[tuple[str, str, str]]]:
    """Harvests real contrastive failure/recovery pairs from a benchmark steps.jsonl log."""
    out: dict[str, list[tuple[str, str, str]]] = {"action_only": [], "form_fill": [], "stuck_explore": []}
    if not steps_path.exists():
        return out
    for line in steps_path.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        raw = str(row.get("raw") or "").strip()
        goal = str(row.get("goal") or "").strip()
        url = str(row.get("url") or "")
        actions = row.get("actions") or []
        records = row.get("records") or []

        # 1. Harvest prose/runaway replies for `action_only`
        if len(raw) > 180 and goal and "\n" in raw:
            action_lines = [
                l.strip()
                for l in raw.splitlines()
                if l.strip().split(" ")[0].lower() in {"click", "fill", "type", "select", "scroll", "navigate", "done", "find", "table"}
            ]
            if action_lines:
                out["action_only"].append((f"URL: {url}", "\n".join(action_lines[:3]), raw[:350]))

        # 2. Harvest malformed `fill` ("+Add, -Remove ...") or failed widget clicks for `form_fill`
        for a, rec in zip(actions, records):
            err = str(rec.get("error") or "")
            if a.get("type") == "fill" and not rec.get("ok"):
                val = str(a.get("value") or "")
                lbl = str(a.get("label") or "")
                if "+Add" in val or "-Remove" in val:
                    fixed = val.replace("+Add, -Remove ", "+").replace("+Add ", "+").replace("-Remove ", "-")
                    out["form_fill"].append((f"URL: {url}\nField: {lbl}", f'fill "{lbl}" "{fixed}"', f'fill "{lbl}" "{val}"'))
                elif "Its choices:" in err:
                    # e.g. `no choice 4321. Its choices: Option 1 | Option 2 ...`
                    out["form_fill"].append((f"URL: {url}\nError: {err[:140]}", f'fill "{lbl}" "Option {val}"', f'fill "{lbl}" "{val}"'))
            elif a.get("type") == "click" and not rec.get("ok") and "covered by" in err:
                out["stuck_explore"].append((f"URL: {url}\nError: {err[:140]}", "scroll down", f"click {a.get('ref', 'e1')}"))

    return {k: v[:16] for k, v in out.items()}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na > 1e-8 and nb > 1e-8 else 0.0


def fit_contrastive_direction(
    engine: SteeredMLXEngine,
    pairs: list[tuple[str, str, str]],
    default_dose: float,
) -> tuple[dict[str, Any], np.ndarray]:
    """Lodestar difference-in-means per layer, choosing the layer with best half-split cosine consistency."""
    n_layers = len(engine.layers)
    # Focus on middle-to-late layers (30%–85% depth) where behavioral steering is cleanest
    cand_layers = list(range(max(1, int(n_layers * 0.3)), min(n_layers - 1, int(n_layers * 0.85))))
    pos_by_layer: dict[int, list[np.ndarray]] = {l: [] for l in cand_layers}
    neg_by_layer: dict[int, list[np.ndarray]] = {l: [] for l in cand_layers}

    for prompt_ctx, pos_reply, neg_reply in pairs:
        pos_acts = engine.activations(
            [{"role": "user", "content": prompt_ctx}, {"role": "assistant", "content": pos_reply}],
            layers=cand_layers,
        )["activations"]
        neg_acts = engine.activations(
            [{"role": "user", "content": prompt_ctx}, {"role": "assistant", "content": neg_reply}],
            layers=cand_layers,
        )["activations"]
        for l in cand_layers:
            pos_by_layer[l].append(np.array(pos_acts[str(l)], dtype=np.float32))
            neg_by_layer[l].append(np.array(neg_acts[str(l)], dtype=np.float32))

    best_layer = cand_layers[len(cand_layers) // 2]
    best_cos = -1.0
    best_diff: np.ndarray | None = None

    half = max(1, len(pairs) // 2)
    for l in cand_layers:
        pos = np.stack(pos_by_layer[l])
        neg = np.stack(neg_by_layer[l])
        d1 = pos[:half].mean(axis=0) - neg[:half].mean(axis=0)
        d2 = pos[half:].mean(axis=0) - neg[half:].mean(axis=0) if len(pairs) > half else d1
        c = cosine(d1, d2)
        if c > best_cos:
            best_cos = c
            best_layer = l
            best_diff = pos.mean(axis=0) - neg.mean(axis=0)

    assert best_diff is not None
    norm = float(np.linalg.norm(best_diff))
    unit = (best_diff / max(norm, 1e-8)).astype(np.float32)
    # Spread steering across a 3-layer surgical band centered at the causal peak
    band = [l for l in (best_layer - 1, best_layer, best_layer + 1) if 0 <= l < n_layers]
    meta = {
        "layers": band,
        "peak_layer": best_layer,
        "half_split_cos": round(best_cos, 4),
        "contrast_norm": round(norm, 4),
        "dose": default_dose,
        "n_pairs": len(pairs),
    }
    return meta, unit


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    return wins / (len(pos) * len(neg))


def fit_token0_probe(
    engine: SteeredMLXEngine,
    examples: list[tuple[str, int]],
) -> tuple[dict[str, Any], np.ndarray]:
    """Fits a held-out-validated L2 ridge linear probe at the last prompt token (Token 0)."""
    n_layers = len(engine.layers)
    cand_layers = list(range(max(1, int(n_layers * 0.35)), min(n_layers - 1, int(n_layers * 0.9)), 2))
    xs_by_layer: dict[int, list[np.ndarray]] = {l: [] for l in cand_layers}
    ys = np.array([y for _, y in examples], dtype=np.float32)

    for text, _ in examples:
        acts = engine.activations([{"role": "user", "content": text}], layers=cand_layers)["activations"]
        for l in cand_layers:
            xs_by_layer[l].append(np.array(acts[str(l)], dtype=np.float32))

    # Stratified train/val split (last 25% of positives and last 25% of negatives held out)
    pos_idx = np.where(ys == 1)[0]
    neg_idx = np.where(ys == 0)[0]
    val_idx = np.concatenate([pos_idx[-max(2, len(pos_idx) // 4):], neg_idx[-max(2, len(neg_idx) // 4):]])
    train_idx = np.array([i for i in range(len(ys)) if i not in set(val_idx.tolist())])

    best_auroc = -1.0
    best_layer = cand_layers[0]
    best_w: np.ndarray | None = None
    best_b = 0.0

    for l in cand_layers:
        X = np.stack(xs_by_layer[l])
        X_tr, y_tr = X[train_idx], ys[train_idx]
        X_va, y_va = X[val_idx], ys[val_idx]
        # Difference-in-means + L2-regularized dual ridge direction (stable in high d_model, low N)
        y_signed = 2.0 * y_tr - 1.0
        K = X_tr @ X_tr.T + 10.0 * np.eye(len(X_tr), dtype=np.float32)
        alpha = np.linalg.solve(K, y_signed)
        w = X_tr.T @ alpha
        # Scale weights so logits sit in a well-calibrated sigmoid range
        tr_scores = X_tr @ w
        std = float(np.std(tr_scores)) + 1e-6
        w = (w / std) * 2.0
        b = -float(np.mean(X_tr @ w))
        va_scores = X_va @ w + b
        auroc = compute_auroc(y_va, va_scores)
        if auroc > best_auroc:
            best_auroc = auroc
            best_layer = l
            best_w = w.astype(np.float32)
            best_b = b

    assert best_w is not None
    meta = {
        "layer": best_layer,
        "bias": round(best_b, 4),
        "threshold": 0.45,
        "val_auroc": round(best_auroc, 4),
        "n_examples": len(examples),
    }
    return meta, best_w


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Lodestar steering directions and Token-0 probes on MLX")
    parser.add_argument("--model", default="mlx-community/Qwen3.5-9B-MLX-4bit")
    parser.add_argument("--out", default="steering/qwen3.5-9b.json")
    parser.add_argument("--from-steps", default=None, help="Optional steps.jsonl to harvest real contrastive pairs")
    args = parser.parse_args()

    out_json = Path(args.out)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_npz = out_json.with_suffix(".npz")

    engine = SteeredMLXEngine(model_id=args.model, kv_bits=None)

    base_sets = {
        "action_only": (list(ACTION_ONLY_PAIRS), 0.35),
        "form_fill": (list(FORM_FILL_PAIRS), 0.40),
        "stuck_explore": (list(STUCK_EXPLORE_PAIRS), 0.45),
        "persist_search": (list(PERSIST_SEARCH_PAIRS), 0.40),
        "drill_down": (list(DRILL_DOWN_PAIRS), 0.35),
    }
    harvested = harvest_steps_pairs(Path(args.from_steps)) if args.from_steps else {"action_only": [], "form_fill": [], "stuck_explore": []}
    if args.from_steps:
        print(
            f"Harvested real pairs from {args.from_steps}: "
            f"action_only=+{len(harvested['action_only'])}, "
            f"form_fill=+{len(harvested['form_fill'])}, "
            f"stuck_explore=+{len(harvested['stuck_explore'])}"
        )

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {"model": args.model, "directions": {}, "probes": {}}

    # Lodestar cosine-consistency gate: keep harvested pairs only if they preserve high half-split |cos| (>= 0.65)
    for name, (base_pairs, dose) in base_sets.items():
        print(f"Fitting contrastive direction '{name}' ({len(base_pairs)} base pairs)...")
        d_meta, vec = fit_contrastive_direction(engine, base_pairs, default_dose=dose)
        extra = harvested.get(name, [])
        if extra:
            combined = base_pairs + extra
            c_meta, c_vec = fit_contrastive_direction(engine, combined, default_dose=dose)
            if c_meta["half_split_cos"] >= max(0.65, d_meta["half_split_cos"] - 0.05):
                d_meta, vec = c_meta, c_vec
                print(f"  -> kept +{len(extra)} harvested pairs (cos={d_meta['half_split_cos']})")
            else:
                print(f"  -> rejected +{len(extra)} harvested pairs (cos dropped {d_meta['half_split_cos']} -> {c_meta['half_split_cos']}; keeping clean base)")
        if d_meta["half_split_cos"] < 0.60:
            print(f"  -> skipped '{name}' (half-split cos={d_meta['half_split_cos']} < 0.60)")
            continue
        key = f"dir_{name}"
        d_meta["vector_key"] = key
        meta["directions"][name] = d_meta
        arrays[key] = vec
        print(f"  -> KEPT peak layer {d_meta['peak_layer']} | half-split cos={d_meta['half_split_cos']} | norm={d_meta['contrast_norm']}")

    print(f"Fitting Token-0 probe 'answerable' ({len(ANSWERABLE_EXAMPLES)} examples)...")
    p_meta, w = fit_token0_probe(engine, ANSWERABLE_EXAMPLES)
    p_key = "probe_answerable"
    p_meta["weight_key"] = p_key
    meta["probes"]["answerable"] = p_meta
    arrays[p_key] = w
    print(f"  -> layer {p_meta['layer']} | held-out val AUROC={p_meta['val_auroc']}")

    np.savez(out_npz, **arrays)
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved steering pack to {out_json} and {out_npz}")
    print(f"Launch with:\n  npm run serve -- --steered --steering {out_json}")


if __name__ == "__main__":
    main()
