// Dedicated lookup page reader with structured fact verification, partial-fact carry-over,
// and answer quality guards (hedges, plans, missing years).
import { config } from '../src/config.ts'
import { chat } from './llm.ts'
import type { Usage } from './loop.ts'
import { bestLines } from './view.ts'

const READER_PROMPT = `Check whether the web page text answers every part of the question.
First list each requested fact on its own line:
- <fact>: <exact value from text, or MISSING>
Then:
- If NO line is MISSING, end with one line: done "<1-2 English sentences stating every fact with full dates (including year) and full names>"
- If ANY line is MISSING, end with: NO
Copy names, dates, and numbers verbatim from the text (translate non-English words to English). Reply nothing else.`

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
  knownFacts?: string[]
  state: ReaderState
  usage: Usage
}

export interface ReaderResult {
  /** Complete grounded answer if all facts were found, else null. */
  answer: string | null
  /** Non-missing facts extracted from this page (carried forward for multi-page lookups). */
  foundFacts: string[]
  raw: string
}

const stripThousands = (s: string): string => s.replace(/(\d)[\s\u00a0\u202f.,'’](?=\d{3}(?!\d))/g, '$1')

function parseChecklist(raw: string): { hasMissing: boolean; foundFacts: string[]; doneLine: string | null } {
  const lines = raw.split('\n').map((l) => l.trim()).filter(Boolean)
  const foundFacts: string[] = []
  let hasMissing = false
  let doneLine: string | null = null

  for (const line of lines) {
    if (/^[-*]\s+/.test(line)) {
      if (/:\s*MISSING\b/i.test(line)) {
        hasMissing = true
      } else if (/:/.test(line)) {
        foundFacts.push(line.replace(/^[-*]\s+/, ''))
      }
    } else if (/^done\s+/i.test(line)) {
      doneLine = line
    }
  }
  return { hasMissing, foundFacts, doneLine }
}

/**
 * Reads a newly visited page with a short standalone call. Returns a grounded complete answer when
 * every requested fact is present, or partial extracted facts to carry forward across pages.
 */
export async function readPageForAnswer(params: ReaderParams): Promise<ReaderResult | null> {
  const { model, server, task, url, startUrl, pageText, translatedTerms, knownFacts, state, usage } = params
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

  const priorBlock = knownFacts?.length
    ? `\n<already_found>\n${knownFacts.join('\n')}\n</already_found>`
    : ''

  const queryLines = async (lines: string[]): Promise<ReaderResult> => {
    const userContent = `<question>${task}</question>${priorBlock}\n<page url="${url}">\n${lines.join('\n')}\n</page>`
    // Single-pass Token-0 probe gate: prefills once, skips decode if below threshold, or reuses the same KV cache
    const raw = await chat(
      { model, server, maxTokens: 350, ...(config.steering ? { probeGate: 'answerable' } : {}) },
      [
        { role: 'system', content: READER_PROMPT },
        { role: 'user', content: userContent },
      ],
      usage,
    )
    const { hasMissing, foundFacts, doneLine } = parseChecklist(raw)
    if (hasMissing || !doneLine) return { answer: null, foundFacts, raw }

    const m = doneLine.match(/^\s*done\s+["“]?([\s\S]+?)["”]?\s*$/i)
    if (!m) return { answer: null, foundFacts, raw }

    const answer = m[1]
    const source = `${lines.join('\n')}\n${(knownFacts ?? []).join('\n')}`
    const nums = (answer.match(/\d[\d.,]*\d|\d/g) ?? []).map((n) => n.replace(/[.,]+$/, ''))
    const grounded = nums.every((n) => source.includes(n) || stripThousands(source).includes(stripThousands(n)))
    if (!grounded || HEDGE_PATTERN.test(answer) || hasTooFewYears(task, answer)) {
      return { answer: null, foundFacts, raw }
    }
    return { answer, foundFacts, raw }
  }

  const hits = readWhole ? all : selectLongPassages()
  if (!hits.length) return null
  let result = await queryLines(hits)

  // Fallback: read one long non-start page whole (up to 40k chars) per task if passages didn't answer
  const isStartPage = url.split('#')[0].replace(/\/$/, '') === startUrl.replace(/\/$/, '')
  if (!result.answer && !readWhole && !state.wholeRead && pageText.length <= 40_000 && !isStartPage) {
    state.wholeRead = true
    const wholeRes = await queryLines(all)
    result = {
      answer: wholeRes.answer,
      foundFacts: [...new Set([...result.foundFacts, ...wholeRes.foundFacts])],
      raw: wholeRes.raw,
    }
  }
  return result
}
