// Settings, from the environment (see .env.example)
import { mkdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const e = process.env

export const config = {
  // the cloud baseline (brains.ts cloudBrain): OpenAI's Responses API
  openaiKey: e.OPENAI_API_KEY ?? '',
  // the local models: an OpenAI-compatible chat completions server (mlx_lm.server)
  localBaseUrl: (e.LOCAL_BASE_URL ?? 'http://127.0.0.1:8080/v1').replace(/\/$/, ''),
  // the agent sees and uses the site's own API calls (network.ts): off unless AGENT_NETWORK=1
  network: e.AGENT_NETWORK === '1',
  // let the browser open localhost and private addresses (a fixture site under test)
  allowLocalhost: e.AGENT_ALLOW_LOCALHOST === '1',
  // an egress proxy for the browser, if any
  proxy: e.BROWSER_PROXY,
  // log every cloud model request body to this file
  logModelRequests: e.AGENT_LOG_MODEL_REQUESTS,
  // where results and the agent's own logs (checks.jsonl, unstuck.jsonl) go
  resultsDir: e.AGENT_RESULTS_DIR ?? fileURLToPath(new URL('../results', import.meta.url)),
  // the Vision OCR helper (tools/ocrfind.swift, built with `npm run build:ocr`)
  ocrBin: e.AGENT_OCR_BIN ?? fileURLToPath(new URL('../bin/ocrfind', import.meta.url)),
}

// a file in the results directory, the directory made if it isn't there yet
export function resultsFile(name: string): string {
  mkdirSync(config.resultsDir, { recursive: true })
  return `${config.resultsDir}/${name}`
}
