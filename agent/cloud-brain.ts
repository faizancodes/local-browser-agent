// Cloud baseline brain: OpenAI Responses API with the full prompt, screenshot, and strict JSON schema.
import { config } from '../src/config.ts'
import { respond } from '../src/openai.ts'
import { EXTRACT_INSTRUCTIONS, INSTRUCTIONS, markerNonce, stepInput, untrusted } from '../src/prompt.ts'
import { EXTRACT_SCHEMA, STEP_SCHEMA, type StepReply } from '../src/schema.ts'
import { addUsage } from './llm.ts'
import type { Brain, Obs } from './loop.ts'

const today = () => new Date().toISOString().slice(0, 10)

function toStepContext(o: Obs) {
  return {
    task: o.task,
    startUrl: o.start,
    allowedSites: o.sites,
    step: o.step,
    maxSteps: o.maxSteps,
    memory: o.memory,
    history: o.history,
    messages: [],
    instructions: [],
    plan: null,
    progress: null,
    notes: o.session.takeNotes(),
    nudge: null,
    decision: null,
    approvals: false,
    url: o.url,
    title: o.title,
    tabs: [`${o.title} (${o.url.slice(0, 100)}) [current]`],
    page: o.page,
    hiddenAbove: o.hiddenAbove,
    hiddenBelow: o.hiddenBelow,
    today: today(),
    network: o.network,
    lastResults: o.lastResults,
    files: [],
  }
}

export function cloudBrain(model = config.cloudModel): Brain {
  return {
    name: `cloud-${model}`,
    async decide(o, usage) {
      const started = Date.now()
      const res = await respond<StepReply>({
        model,
        instructions: INSTRUCTIONS,
        input: stepInput(toStepContext(o), process.env.CLOUD_NO_IMAGE ? null : o.shot),
        format: STEP_SCHEMA,
        maxOutputTokens: 4000,
        effort: 'low',
        cacheKey: `bench-${o.task.slice(0, 40).replace(/\W+/g, '-')}`,
      })
      addUsage(
        usage,
        res.usage.tokensIn,
        res.usage.tokensOut,
        res.usage.cachedIn ?? 0,
        Date.now() - started,
        res.usage.costUsd,
      )
      return { goal: res.value.next_goal, actions: res.value.actions, memory: res.value.memory }
    },
    async extract(instruction, text, url, usage) {
      const started = Date.now()
      const res = await respond<{ found: boolean; json: string }>({
        model,
        instructions: EXTRACT_INSTRUCTIONS,
        input: [
          {
            role: 'user',
            content: [
              {
                type: 'input_text',
                text: `<instruction>${instruction}</instruction>\n<page_url>${url}</page_url>\n<page_text>\n${untrusted(markerNonce(), text)}\n</page_text>`,
              },
            ],
          },
        ],
        format: EXTRACT_SCHEMA,
        maxOutputTokens: 8000,
      })
      addUsage(
        usage,
        res.usage.tokensIn,
        res.usage.tokensOut,
        res.usage.cachedIn ?? 0,
        Date.now() - started,
        res.usage.costUsd,
      )
      if (!res.value.found) throw new Error(`Nothing on this page matched "${instruction.slice(0, 100)}".`)
      try {
        return JSON.parse(res.value.json)
      } catch {
        return res.value.json
      }
    },
  }
}
