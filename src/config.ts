// Settings, from the environment (see .env.example)
import { mkdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const e = process.env

function optNumEnv(raw: string | undefined): number | undefined {
  if (raw == null || raw.trim() === '') return undefined
  const n = Number(raw)
  return Number.isFinite(n) ? n : undefined
}

function numEnv(raw: string | undefined, fallback: number): number {
  return optNumEnv(raw) ?? fallback
}

export const DEFAULT_LOCAL_MODEL = 'mlx-community/Qwen3.5-9B-MLX-4bit'
export const DEFAULT_CLOUD_MODEL = 'gpt-6-luna'

export const config = {
  // the cloud baseline (cloud-brain.ts): OpenAI's Responses API
  openaiKey: e.OPENAI_API_KEY ?? '',
  cloudModel: e.CLOUD_MODEL ?? DEFAULT_CLOUD_MODEL,
  // the local model: an OpenAI-compatible chat completions server (e.g. mlx_lm.server, ollama, vllm)
  localBaseUrl: (e.LOCAL_BASE_URL ?? 'http://127.0.0.1:8080/v1').replace(/\/$/, ''),
  localModel: e.LOCAL_MODEL ?? DEFAULT_LOCAL_MODEL,
  // mechanistic interpretability & inference controls (for scripts/steered_mlx_server.py)
  steering: e.AGENT_STEERING === '1',
  steeringScale: optNumEnv(e.AGENT_STEERING_SCALE),
  useBipo: e.AGENT_USE_BIPO === '1',
  pastaAlpha: optNumEnv(e.AGENT_PASTA_ALPHA),
  dolaLayer: optNumEnv(e.AGENT_DOLA_LAYER),
  dolaAlpha: numEnv(e.AGENT_DOLA_ALPHA, 0.5),
  bestOfN: Math.max(1, Math.min(5, Math.round(numEnv(e.AGENT_BEST_OF_N, 1)))),
  thinking: e.AGENT_THINKING === '1',
  thinkingMaxTokens: Math.round(numEnv(e.AGENT_THINKING_MAX_TOKENS, 900)),
  adaptiveThinking: e.AGENT_ADAPTIVE_THINKING === '1',
  entropyThreshold: numEnv(e.AGENT_ENTROPY_THRESHOLD, 0.65),
  thinkingBudget: Math.round(numEnv(e.AGENT_THINKING_BUDGET, 256)),
  // the agent sees and uses the site's own API calls (network.ts): off unless AGENT_NETWORK=1
  network: e.AGENT_NETWORK === '1',
  // let the browser open localhost and private addresses (a fixture site under test)
  allowLocalhost: e.AGENT_ALLOW_LOCALHOST === '1',
  // an egress proxy for the browser, if any
  proxy: e.BROWSER_PROXY,
  // log every cloud model request body to this file
  logModelRequests: e.AGENT_LOG_MODEL_REQUESTS,
  // where results and logs go
  resultsDir: e.AGENT_RESULTS_DIR ?? fileURLToPath(new URL('../results', import.meta.url)),
  // the Vision OCR helper (tools/ocrfind.swift, built with `npm run build:ocr`)
  ocrBin: e.AGENT_OCR_BIN ?? fileURLToPath(new URL('../bin/ocrfind', import.meta.url)),
}

// a file in the results directory, the directory made if it isn't there yet
export function resultsFile(name: string): string {
  mkdirSync(config.resultsDir, { recursive: true })
  return `${config.resultsDir}/${name}`
}
