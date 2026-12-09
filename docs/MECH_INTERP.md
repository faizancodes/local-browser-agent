# Mechanistic Interpretability on Local Qwen3.5-9B (Apple Silicon MLX)

This document records the full set of **zero-leakage, locally reproducible mechanistic interpretability experiments** run on `mlx-community/Qwen3.5-9B-MLX-4bit` (5.6 GB RAM on a 32 GB Apple M4) inside [`scripts/steered_mlx_server.py`](../scripts/steered_mlx_server.py).

Every intervention is evaluated against **both**:
1. A deterministic **15-question General-Intelligence Guardrail** ([`scripts/general_guardrail.py`](../scripts/general_guardrail.py): 5 cognitive-reflection math/logic traps, 5 Python debugging/coding questions, 5 grounded reading/anti-hallucination questions) to verify we never overfit to browser syntax at the expense of general reasoning.
2. **Held-out, zero-overlap live browser benchmarks** (`test16`, `dev12`, `webvoyager`, `webvoyager50`, and held-out `wv25-test`).

---

## 1. Key Discovery: Causal Attention-Head Patching (All 128 Full-Attention Heads)

Qwen3.5-9B is a 32-layer hybrid architecture: 24 GatedDeltaNet linear layers interleaved with **8 full-attention GQA layers** (`L3, L7, L11, L15, L19, L23, L27, L31`, 16 query heads × 4 KV heads × `head_dim=256`).

Running single-head causal zero-ablation across all 128 full-attention heads right before `self_attn.o_proj` ([`scripts/head_patching.py`](../scripts/head_patching.py)) on 3 domain-general probe families (**In-Context Grounding**, **Anti-Hallucination**, **Anti-Loop Recovery**, zero benchmark overlap) revealed a remarkably sharp functional circuit saved in [`steering/qwen3.5-9b-heads.json`](../steering/qwen3.5-9b-heads.json):

### Unanimous 3/3 Causal Grounding & Recovery Heads (`delta > 0` across all 3 families)

Ablating these heads *hurts* grounded reading, refusal of unstated facts, and loop recovery:

| Head | Mean Logit Margin Δ | Grounding | Anti-Hallucination | Anti-Loop | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`L3.H4`** | **+1.32** | +0.08 | +2.88 | +1.63 | Early grounding & refusal gate |
| **`L15.H2`** | **+0.68** | +0.67 | +0.81 | +0.56 | Core Layer-15 grounding head |
| **`L11.H0`** | **+0.55** | +0.54 | +0.69 | +0.44 | Mid-layer context retrieval head |
| **`L15.H1`** | **+0.54** | +0.67 | +0.44 | +0.44 | Core Layer-15 grounding head |
| **`L15.H11`** | **+0.48** | +0.42 | +0.56 | +0.50 | Core Layer-15 grounding head |

**Layer 15 is Qwen3.5-9B's primary grounding hub** — three of the five unanimous grounding heads live in Layer 15 alone.

### Unanimous 3/3 Causal Interference / Hallucination Heads (`delta < 0` across all 3 families)

Ablating these heads *improves* factual grounding and reduces guessing:

| Head | Mean Logit Margin Δ | Grounding | Anti-Hallucination | Anti-Loop | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`L23.H14`** | **−0.96** | −0.08 | **−3.13** | −0.13 | Strong late-layer parametric guessing / hallucination driver |
| **`L15.H9`** | **−0.43** | −0.33 | −0.75 | −0.25 | Intra-layer interference head in Layer 15 |
| **`L15.H5`** | **−0.34** | −0.29 | −0.50 | −0.25 | Intra-layer interference head in Layer 15 |

---

## 2. PASTA Attention-Logit Steering on Causal Grounding Heads

Rather than adding a static vector to every token in the residual stream, **PASTA** (Post-hoc Attention Steering, implemented in [`scripts/steered_mlx_server.py`](../scripts/steered_mlx_server.py)) adds a small additive bias `pasta_alpha` (default `1.5`) directly to the pre-softmax attention logits of only the **5 causally discovered grounding heads (`L3.H4, L11.H0, L15.H1, L15.H2, L15.H11`)** on high-signal prompt spans:
- Browser turns: `<task>`, `<last_step_results>`, `<warning>`, `<form>`, and keyword-matched `<page>` lines (capped at 35% of prompt tokens so attention sharpens rather than flattens).
- General prompts: `Passage:`, `Context:`, `Question:`, or user spans.

### Why it stays fast and memory-safe on 32 GB Apple Silicon
- **192 KB mask (never quadratic OOM):** PASTA runs strictly at `q_len == 1` decode steps (prefilling `tokens[:-1]` first so Token 0 also gets the PASTA mask), allocating a `[1, 16, 1, kv_len]` fp16 bias tensor (~192 KB at 6,000 tokens).
- **Fused FlashAttention compatibility:** Because Qwen3.5-9B only has 8 full-attention GQA layers (4 KV heads), skipping 4-bit KV quantization when `pasta_alpha != 0` uses only ~196 MB for 6,000 tokens and keeps all 8 layers on MLX's fused scaled dot-product attention kernel — **0% latency overhead**.

---

## 3. General-Intelligence Guardrail (`scripts/general_guardrail.py`, 15 Questions)

| Configuration (Qwen3.5-9B-MLX-4bit) | Math / Logic (5) | Python Code (5) | Grounding (5) | **Total** | Wall Time | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Base (`thinking=False`)** | 4 / 5 | 3 / 5 | 5 / 5 | **12 / 15** | 22.8s | Clean baseline |
| **PASTA (`α=1.5` on `L3/L11/L15` grounding heads)** | 4 / 5 | 4 / 5 | 5 / 5 | **13 / 15** | 23.0s | +1 (`code_bug`), 0 regressions, +0.2s overhead |
| Surgical Attention-Head Scaling (`--heads`) | 3 / 5 | 4 / 5 | 5 / 5 | 12 / 15 | 21.6s | Zero latency cost |
| KV-Cached Best-of-3 | 4 / 5 | 3 / 5 | 5 / 5 | 12 / 15 | 70.6s | 0 regressions, 3× slower |
| DoLa (`L26, α=0.5`) + Best-of-3 | 3 / 5 | 4 / 5 | 5 / 5 | 12 / 15 | 68.5s | Fixes `code_bug` |
| Entropy-Gated Adaptive Thinking (`H>=0.65`) | 4 / 5 | 3 / 5 | 5 / 5 | 12 / 15 | 77.7s | Solved `math_bat_ball` (`H=0.825`), lost `math_mod` to 256-tok cap |
| DoLa (`L26, α=0.5`) alone | 3 / 5 | 3 / 5 | 5 / 5 | 11 / 15 | 26.0s | Fixes `code_bug`, minor math slip |
| Subspace-BiPO (`bipo_openweb`) | 3 / 5 | 3 / 5 | 5 / 5 | 11 / 15 | 22.1s | Forward-only SPSA at Token 0 |

---

## 4. Open-Web Live Browsing: WebVoyager-50 & Held-Out `wv25-test`

### Diagnostic Finding on WebVoyager-50 (50 CAPTCHA-free tasks across 6 sites)
Running a 50-task paired A/B exposed a critical failure mode in **ungated** residual steering:
- **Base (`Qwen3.5-9B`)**: **21 / 50 (42.0%)**
- **Old Ungated Steered (`action_only` on all tasks)**: **16 / 50 (32.0%, −10.0 pts)**

Root cause: `action_only` pushed terse action emission on open-web lookup tasks, causing the model to give up prematurely or emit incomplete answers before drilling into detail pages.

### Fix & Held-Out Verification on `wv25-test` (25 Held-Out Odd-Indexed Tasks across 6 Sites)

We fixed gating in [`agent/local-brain.ts`](../agent/local-brain.ts) (`action_only` + `form_fill` fire **only** on non-question form/widget tasks; open-web lookups use `persist_search` + `drill_down`) and tested **Pure PASTA** cold on the exact same 25 held-out tasks:

| System (`Qwen3.5-9B-MLX-4bit`, `local-brain.ts`) | Held-Out `wv25-test` | Median Time | Median Steps | Key Effect |
| :--- | :---: | :---: | :---: | :--- |
| **Base** | 10 / 25 (40.0%) | 82.0s | 6 | Baseline |
| **Task-Gated Residual Steering** (`persist_search` + `drill_down`) | 10 / 25 (40.0%) | 84.8s | 5 | Removed −10 pt regression; −12.3% output tokens |
| **Pure PASTA (`α=1.5` on `L3.H4, L11.H0, L15.H1/H2/H11`)** | 11 / 25 (44.0%) | 81.1s | 6 | +1 net (gained `arxiv-12`, `bbcnews-28`; lost `github-8`) — directional / within noise |

**Takeaway on the ceiling of inference-time mech interp:**
Residual steering reliably fixes structural habits like *"always use `fill "F..."` on forms"* (**+14.3 pts, 4 gains / 0 losses across 28 unseen tasks**). On open-web research (`wv25-test`), however, **every inference-time intervention stayed effectively flat (40–44%, +0 to +1 task out of 25)** — even PASTA's `+1/25` (2 gains vs. 1 loss) is within single-run noise. Most open-web failures on a 9B model come from multi-step search planning and query formulation limits in the base weights rather than simple attention or formatting errors, so large jumps on open-web browsing require either weight-level training (scaled multi-turn SFT/RL) or a stronger base model.

---

## 5. Additional Local Ablations on Reachable WebVoyager-7 (`local-brain.ts`)

| Configuration (`Qwen3.5-9B-MLX-4bit`) | Reachable (7) | Median Time | Input / Output Tokens | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `local-ab` Base (`thinking=False`) | 1 / 7 (14%) | 44.5s | 359.9k / 2,599 | Raw `agent-browser --cdp` harness |
| `local-ab` Steered (`thinking=False`) | 1 / 7 (14%) | 38.3s | 314.8k / 2,460 | −14% latency, −13% tokens |
| `local-ab` Base (`thinking=True`) | 0 / 7 (0%) | 120.0s | — | 7/7 timed out at 120s |
| `local-brain.ts` + DoLa (`L26`) + Best-of-3 + Steering | 2 / 7 (29%) | 65.3s | **118.4k / 820** | Lowest token footprint |
| `local-brain.ts` + Surgical Heads (`--heads`) + Steering | 2 / 7 (29%) | 66.7s | — | Fast `wv-arxiv-10` in 19.9s |
| `local-brain.ts` + Bounded Thinking (`384` tok) | 3 / 7 (43%) | 165.6s | — | 4× slower, 13× output tokens |
| `local-brain.ts` + Adaptive Thinking (`H>=0.65`) + Steering | 3 / 7 (43%) | 236.7s | — | 62% trigger rate |
| `local-brain.ts` + Generic Residual Steering | 3 / 7 (43%) | **42.2s** | 200.8k / 1,078 | Fast & reliable |
| `local-brain.ts` + Modal H100 Full-8k Distilled LoRA (pure) | **4 / 7 (57%)** | 63.9s | 188.1k / 1,364 | Trained on 113 disjoint tasks (7.8 min H100, ~\$0.50) |

---

## 6. Reproducing Every Experiment Locally

All tools run natively on Apple Silicon MLX (`< 7 GB` peak RAM on 32 GB M4) with zero external API keys:

```bash
# 1. Start the recommended server (Steering pack + Causal head map + 4-bit KV cache)
npm run serve -- --steered --steering steering/qwen3.5-9b.json --heads steering/qwen3.5-9b-heads.json

# 2. Run the 15-question General-Intelligence Guardrail (Base vs PASTA)
npm run eval:guardrail
npm run eval:guardrail -- --pasta-alpha 1.5

# 3. Run live browser tasks with PASTA + task-gated steering
AGENT_PASTA_ALPHA=1.5 AGENT_STEERING=1 npm run bench -- local test --max-steps 6
AGENT_PASTA_ALPHA=1.5 npm run bench -- local wv25-test --max-steps 8

# 4. Re-discover causal grounding & interference heads across all 128 full-attention heads (~2 min)
npm run fit:heads -- --model mlx-community/Qwen3.5-9B-MLX-4bit --out steering/qwen3.5-9b-heads.json

# 5. Refit generic contrastive residual directions & Token-0 answerability probe (~15s)
npm run fit:steering -- --model mlx-community/Qwen3.5-9B-MLX-4bit --out steering/qwen3.5-9b.json

# 6. Inspect layer-by-layer token probabilities & entropy with Logit Lens
npm run inspect:logit-lens -- --model mlx-community/Qwen3.5-9B-MLX-4bit

# 7. Optimize Token-0 steering directions via forward-only Subspace-BiPO (~60s)
npm run fit:bipo -- --model mlx-community/Qwen3.5-9B-MLX-4bit --base-pack steering/qwen3.5-9b.json --out steering/qwen3.5-9b-bipo.json

# 8. Compile residual steering directions into a zero-hook rank-1 MLX PEFT LoRA (~6s)
npm run export:lora -- --model mlx-community/Qwen3.5-9B-MLX-4bit --steering steering/qwen3.5-9b.json --out steering/qwen3.5-9b-lora
```
