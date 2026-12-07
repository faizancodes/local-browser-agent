// Dedicated lookup page reader and answer quality guards (hedges, plans, missing years).
import { chat } from './llm.ts'
import type { Usage } from './loop.ts'
import { bestLines } from './view.ts'

const READER_PROMPT =
  'You check whether text from a web page answers a question. If the text states every fact the question asks for, reply with one line: done "the answer as one or two English sentences that say what each fact is". Copy names, dates and numbers exactly as the text gives them. A date asked for is a full date with its year (take the year from nearby text if needed); a person asked for is their name, not their title. If any fact the question asks for is missing or unclear in the text, reply NO. Reply nothing else.'

export const PLAN_PATTERN = /\b(I will|I'll|I am going to|I'm going to|let me|I need to|I should|I must)\b/i

export const HEDGE_PATTERN =
  /\b(does|do|did|is|are|was|were)\s*n[o']t\s+(provide|state|show|list|give|mention|include|specif|contain|appear|visible|available|found|listed|shown|stated|given|mentioned|specified|present)|\bnot\s+(visible|available|found|listed|shown|stated|given|mentioned|specified|provided|included)\b|\b(could|can)\s*n[o']t\s+(find|be found|determine|locate)|\bunable to (find|determine|locate)\b/i

/** True when a task is an information lookup rather than a form/widget interaction task. */
export function isQuestion(task: string): boolean {
  return (
    /^\s*(on [^,]+,\s*)?(find|what|which|who|when|where|how|look up)\b/i.test(task) ||
    !/\b(fill|choose|pick|select|set|tick|untick|check|uncheck|type|enter|submit|add|remove|move|switch|drag|upload|sign|log ?in|book|order)\b/i.test(
      task,
    )
  )
}

/** True when an answer gives at least two fewer distinct years than the task asks for. */
export function hasTooFewYears(task: string, answer: string): boolean {
  const asked =
    task.match(/\b(which|what) (year|date|month)\b|\bsince when\b|\bwhen (was|were|did|is|does)\b/gi)?.length ?? 0
  const given = new Set(answer.match(/(?<!\d)(1\d{3}|20[0-3]\d)(?!\d)/g) ?? []).size
  return asked >= 2 && given < asked - 1
}

export interface ReaderState {
  readPages: Set<string>
  wholeRead: boolean
}

export interface ReaderParams {
  model: string
  server?: string
  task: string
  url: string
  startUrl: string
  pageText: string
  translatedTerms: string
  state: ReaderState
  usage: Usage
}

export interface ReaderResult {
  answer: string
  raw: string
}

const stripThousands = (s: string): string => s.replace(/(\d)[\s\u00a0\u202f.,'’](?=\d{3}(?!\d))/g, '$1')

/**
 * Reads a newly visited page with a short standalone call and returns a grounded answer if the page
 * states every requested fact, or null otherwise.
 */
export async function readPageForAnswer(params: ReaderParams): Promise<ReaderResult | null> {
  const { model, server, task, url, startUrl, pageText, translatedTerms, state, usage } = params
  const pageKey = `${url.split('#')[0]} ${pageText.length}`
  if (state.readPages.has(pageKey)) return null
  state.readPages.add(pageKey)

  const all = pageText
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean)
  const paras = all
    .map((p, i) => (p.length < 60 ? all.slice(i, i + 4).join(' · ') : p))
    .filter((p) => p.length > 8)

  const readWhole = pageText.length <= 16_000
  const selectLongPassages = (): string[] => {
    const out: string[] = []
    let chars = 0
    for (const h of bestLines(paras, `${task} ${translatedTerms}`, 30, 1200)) {
      if (chars + h.length > 14_000) break
      out.push(h)
      chars += h.length
    }
    return out
  }

  const queryLines = async (lines: string[]): Promise<ReaderResult | null> => {
    const raw = await chat(
      { model, server, maxTokens: 250 },
      [
        { role: 'system', content: READER_PROMPT },
        { role: 'user', content: `<question>${task}</question>\n<page url="${url}">\n${lines.join('\n')}\n</page>` },
      ],
      usage,
    )
    const m = raw.match(/^\s*done\s+["“]?([\s\S]+?)["”]?\s*$/i)
    if (!m) return null
    const answer = m[1]
    const source = lines.join('\n')
    const nums = (answer.match(/\d[\d.,]*\d|\d/g) ?? []).map((n) => n.replace(/[.,]+$/, ''))
    const grounded = nums.every((n) => source.includes(n) || stripThousands(source).includes(stripThousands(n)))
    if (!grounded || HEDGE_PATTERN.test(answer) || hasTooFewYears(task, answer)) return null
    return { answer, raw }
  }

  const hits = readWhole ? all : selectLongPassages()
  let result = hits.length ? await queryLines(hits) : null

  // Fallback: read one long non-start page whole (up to 40k chars) per task if passages didn't answer
  const isStartPage = url.split('#')[0].replace(/\/$/, '') === startUrl.replace(/\/$/, '')
  if (!result && !readWhole && !state.wholeRead && pageText.length <= 40_000 && !isStartPage) {
    state.wholeRead = true
    result = await queryLines(all)
  }
  return result
}
