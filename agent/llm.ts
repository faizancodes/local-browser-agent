// Local OpenAI-compatible chat completions client (mlx_lm.server, Ollama, vLLM, etc.)
// and shared token/cost usage accounting.
import { config } from '../src/config.ts'
import type { Usage } from './loop.ts'

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant'
  content: string
}

export interface ChatOptions {
  model: string
  server?: string
  thinking?: boolean
  maxTokens?: number
  stop?: string[]
  temperature?: number
  /** Optional Lodestar steering recipe names for steered_mlx_server.py (e.g. ["action_only", "form_fill"]). */
  steering?: string[]
  /** Optional Token-0 probe gate (single-pass prefill + cache reuse on steered_mlx_server.py). */
  probeGate?: string
}

interface ChatCompletionResponse {
  choices: { message: { content: string; reasoning?: string } }[]
  usage?: {
    prompt_tokens: number
    completion_tokens: number
    prompt_tokens_details?: { cached_tokens?: number }
  }
}

export function addUsage(
  usage: Usage,
  tokensIn: number,
  tokensOut: number,
  cached: number,
  ms: number,
  costUsd = 0,
): void {
  usage.calls++
  usage.tokensIn += tokensIn
  usage.tokensOut += tokensOut
  usage.cached += cached
  usage.ms += ms
  usage.costUsd += costUsd
}

export async function chat(opts: ChatOptions, messages: ChatMessage[], usage: Usage): Promise<string> {
  const started = Date.now()
  const baseUrl = (opts.server ?? config.localBaseUrl).replace(/\/$/, '')
  const res = await fetch(`${baseUrl}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      model: opts.model,
      messages,
      max_tokens: opts.maxTokens ?? 2000,
      temperature: opts.temperature ?? 0,
      ...(opts.stop ? { stop: opts.stop } : {}),
      ...(opts.steering?.length
        ? {
            steering: process.env.AGENT_STEERING_SCALE
              ? { recipes: opts.steering, scale: Number(process.env.AGENT_STEERING_SCALE) || 1 }
              : opts.steering,
          }
        : {}),
      ...(opts.probeGate ? { probe_gate: opts.probeGate } : {}),
      think: Boolean(opts.thinking),
      chat_template_kwargs: { enable_thinking: Boolean(opts.thinking) },
    }),
    signal: AbortSignal.timeout(300_000),
  })
  if (!res.ok) {
    throw new Error(`local model ${res.status}: ${(await res.text()).slice(0, 300)}`)
  }
  const data = (await res.json()) as ChatCompletionResponse
  addUsage(
    usage,
    data.usage?.prompt_tokens ?? 0,
    data.usage?.completion_tokens ?? 0,
    data.usage?.prompt_tokens_details?.cached_tokens ?? 0,
    Date.now() - started,
  )
  return (data.choices[0]?.message.content ?? '').replace(/<think>[\s\S]*?<\/think>/g, '').trim()
}

export interface ProbeResult {
  probe: string
  layer: number
  score: number
  prob: number
  threshold: number
  pass: boolean
}

/**
 * Runs a zero-decode Token-0 linear probe on `steered_mlx_server.py` (`POST /v1/probe`).
 * Returns null gracefully when talking to a standard server that does not expose `/v1/probe`.
 */
export async function runProbe(
  opts: { server?: string; probe?: string },
  messages: ChatMessage[],
): Promise<ProbeResult | null> {
  const baseUrl = (opts.server ?? config.localBaseUrl).replace(/\/$/, '')
  try {
    const res = await fetch(`${baseUrl}/probe`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ probe: opts.probe ?? 'answerable', messages }),
      signal: AbortSignal.timeout(15_000),
    })
    if (!res.ok) return null
    return (await res.json()) as ProbeResult
  } catch {
    return null
  }
}
