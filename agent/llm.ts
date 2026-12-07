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
