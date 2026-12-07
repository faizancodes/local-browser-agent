import { appendFileSync } from 'node:fs'
// The decision-makers compared: a cloud model (the baseline), and local models behind an
// OpenAI-compatible server (mlx_lm.server), with the full agent prompt or a compact one.
import { config } from '../src/config.ts'
import { respond } from '../src/openai.ts'
import { EXTRACT_INSTRUCTIONS, INSTRUCTIONS, markerNonce, stepInput, untrusted } from '../src/prompt.ts'
import { EXTRACT_SCHEMA, STEP_SCHEMA, type StepReply } from '../src/schema.ts'
import type { AgentAction } from '../src/types.ts'
import type { Brain, Decision, Obs, Usage } from './loop.ts'
import { collect, relevant } from './tools.ts'

const today = () => new Date().toISOString().slice(0, 10)

function context(o: Obs) {
  return {
    task: o.task, startUrl: o.start, allowedSites: o.sites, step: o.step, maxSteps: o.maxSteps, memory: o.memory, history: o.history, messages: [], instructions: [], plan: null, progress: null,
    notes: o.session.takeNotes(), nudge: null, decision: null, approvals: false, url: o.url, title: o.title, tabs: [`${o.title} (${o.url.slice(0, 100)}) [current]`], page: o.page,
    hiddenAbove: o.hiddenAbove, hiddenBelow: o.hiddenBelow, today: today(), network: o.network, lastResults: o.lastResults, files: [],
  }
}

// ---- the cloud baseline: GPT-6 Luna with the full prompt and its strict schema
export function cloudBrain(model = 'gpt-6-luna'): Brain {
  return {
    name: `cloud-${model}`,
    async decide(o, u) {
      const t0 = Date.now()
      const r = await respond<StepReply>({ model, instructions: INSTRUCTIONS, input: stepInput(context(o), process.env.CLOUD_NO_IMAGE ? null : o.shot), format: STEP_SCHEMA, maxOutputTokens: 4000, effort: 'low', cacheKey: `bench-${o.task.slice(0, 40).replace(/\W+/g, "-")}` /* OpenAI answers 500 to a key ending in a space */ })
      add(u, r.usage.tokensIn, r.usage.tokensOut, r.usage.cachedIn ?? 0, Date.now() - t0, r.usage.costUsd)
      return { goal: r.value.next_goal, actions: r.value.actions, memory: r.value.memory }
    },
    async extract(instruction, text, url, u) {
      const t0 = Date.now()
      const r = await respond<{ found: boolean; json: string }>({ model, instructions: EXTRACT_INSTRUCTIONS, input: [{ role: 'user', content: [{ type: 'input_text', text: `<instruction>${instruction}</instruction>\n<page_url>${url}</page_url>\n<page_text>\n${untrusted(markerNonce(), text)}\n</page_text>` }] }], format: EXTRACT_SCHEMA, maxOutputTokens: 8000 })
      add(u, r.usage.tokensIn, r.usage.tokensOut, r.usage.cachedIn ?? 0, Date.now() - t0, r.usage.costUsd)
      if (!r.value.found) throw new Error(`Nothing on this page matched "${instruction.slice(0, 100)}".`)
      try {
        return JSON.parse(r.value.json)
      } catch {
        return r.value.json
      }
    },
  }
}

function add(u: Usage, i: number, o: number, c: number, ms: number, cost = 0) {
  u.calls++
  u.tokensIn += i
  u.tokensOut += o
  u.cached += c
  u.ms += ms
  u.costUsd += cost
}

// ---- local models
export interface LocalOptions {
  name?: string
  model: string
  server?: string
  prompt: 'full' | 'compact' | 'rules' // rules: the full instructions and input, with the short line reply
  vision?: boolean // send the screenshot when the loop took one
  thinking?: boolean
  maxTokens?: number
  extractChars?: number
  // shrinks the element list before the model sees it (filters.ts)
  filter?: (o: Obs) => Promise<string> | string
  // deterministic tools: collect reads lists without the model, extract reads only the passages that matter
  tools?: boolean
  // reason first (thinking mode) only when the agent is going round in circles or its last step failed
  thinkWhenStuck?: boolean
  // the page before the history: an unchanged page (a form filled over several steps, a retry) is
  // then still in the server's prompt cache, and only the newest history line is read again
  pageFirst?: boolean
  // may finish in the same reply as its last action, when it doesn't need to see the result
  finishEarly?: boolean
  // the element list's size before compressing (the snapshot's budget)
  snapChars?: number
}

// a teacher run: the local agent's own prompt answered by the cloud model, each call logged as a training example
// (TEACHER=gpt-6-luna, TRAIN_LOG=file.jsonl); the local model is not called
const REPLY_TEXT = { type: 'json_schema' as const, name: 'reply', strict: true as const, schema: { type: 'object', additionalProperties: false, required: ['reply'], properties: { reply: { type: 'string' } } } }
async function teach(opts: { maxTokens?: number }, messages: { role: string; content: unknown }[], u: Usage): Promise<string> {
  const t0 = Date.now()
  const text = (c: unknown) => typeof c === 'string' ? c : Array.isArray(c) ? c.map((p) => (p as { text?: string }).text ?? '').join('') : String(c ?? '')
  const instructions = messages.filter((m) => m.role === 'system').map((m) => text(m.content)).join('\n\n')
  const input = messages.filter((m) => m.role !== 'system').map((m) => m.role === 'assistant' ? { role: 'assistant', content: [{ type: 'output_text', text: text(m.content) }] } : { role: 'user', content: [{ type: 'input_text', text: text(m.content) }] })
  const r = await respond<{ reply: string }>({ model: process.env.TEACHER!, instructions, input, format: REPLY_TEXT, maxOutputTokens: Math.max(2000, opts.maxTokens ?? 2000), effort: 'low' })
  add(u, r.usage.tokensIn, r.usage.tokensOut, r.usage.cachedIn ?? 0, Date.now() - t0, r.usage.costUsd)
  const reply = r.value.reply.trim()
  if (process.env.TRAIN_LOG) appendFileSync(process.env.TRAIN_LOG, JSON.stringify({ task: process.env.TRAIN_TASK ?? '', from: new Error().stack?.split('\n').slice(2, 4).map((l) => l.trim().replace(/^at /, '').replace(/\(.*\/(\w+\.ts):(\d+).*\)/, '$1:$2')).join(' < '), messages: messages.map((m) => ({ role: m.role, content: text(m.content) })), reply }) + '\n')
  return reply
}

export async function chat(opts: { server?: string; model: string; thinking?: boolean; maxTokens?: number; stop?: string[]; temperature?: number }, messages: unknown[], u: Usage): Promise<string> {
  if (process.env.TEACHER && !opts.server) return teach(opts, messages as { role: string; content: unknown }[], u)
  const t0 = Date.now()
  if (process.env.CALL_LOG) appendFileSync(process.env.CALL_LOG, JSON.stringify({ start: new Date().toISOString(), max: opts.maxTokens ?? 2000, chars: JSON.stringify(messages).length, from: new Error().stack?.split('\n').slice(2, 5).map((l) => l.trim().replace(/^at /, '').replace(/\(.*\/(\w+\.ts):(\d+).*\)/, '$1:$2')).join(' < ') }) + '\n')
  const res = await fetch(`${opts.server ?? config.localBaseUrl}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ model: opts.model, messages, max_tokens: opts.maxTokens ?? 2000, temperature: opts.temperature ?? 0, ...(opts.stop ? { stop: opts.stop } : {}), chat_template_kwargs: { enable_thinking: Boolean(opts.thinking) } }),
    signal: AbortSignal.timeout(300_000),
  })
  if (!res.ok) throw new Error(`local model ${res.status}: ${(await res.text()).slice(0, 300)}`)
  const j = (await res.json()) as { choices: { message: { content: string; reasoning?: string } }[]; usage?: { prompt_tokens: number; completion_tokens: number; prompt_tokens_details?: { cached_tokens?: number } } }
  add(u, j.usage?.prompt_tokens ?? 0, j.usage?.completion_tokens ?? 0, j.usage?.prompt_tokens_details?.cached_tokens ?? 0, Date.now() - t0)
  if (process.env.CALL_LOG) appendFileSync(process.env.CALL_LOG, JSON.stringify({ in: j.usage?.prompt_tokens, cached: j.usage?.prompt_tokens_details?.cached_tokens, out: j.usage?.completion_tokens, ms: Date.now() - t0, max: opts.maxTokens }) + '\n')
  const out = (j.choices[0]?.message.content ?? '').replace(/<think>[\s\S]*?<\/think>/g, '').trim()
  // a local run's calls kept as training examples too (its passing tasks are as good as the teacher's)
  if (process.env.TRAIN_LOG && !opts.server) appendFileSync(process.env.TRAIN_LOG, JSON.stringify({ task: process.env.TRAIN_TASK ?? '', local: true, messages: (messages as { role: string; content: unknown }[]).map((m) => ({ role: m.role, content: typeof m.content === 'string' ? m.content : JSON.stringify(m.content) })), reply: out }) + '\n')
  return out
}

// the full prompt asks for a strict schema the local server can't enforce: say it in words
const JSON_REPLY = `
<reply_format>
Reply with only one JSON object, no other text:
{"next_goal": "...", "needs_approval": false, "actions": [ ... ], "memory": "..."}
Each action is an object with a "type" and its fields:
{"type":"navigate","url":"..."} {"type":"click","ref":"e12"} {"type":"type","ref":"e5","text":"...","submit":true} {"type":"select","ref":"e7","values":["..."]}
{"type":"press","key":"Enter"} {"type":"scroll","direction":"down","ref":""} {"type":"hover","ref":"e3"} {"type":"back"} {"type":"wait","seconds":2}
{"type":"extract","instruction":"..."} {"type":"find","text":"..."} {"type":"look"} {"type":"click_at","x":100,"y":200}
{"type":"done","success":true,"summary":"...","data":""}
</reply_format>`

const TOOL_LINES = `collect                   reads every item of the main list on this page (results, products, documents) into the results, including what loads as you scroll
collect all               the same, following the Next links through every page of the list
`

// the full instructions with the short reply instead of JSON
const LINE_REPLY = `Reply with a GOAL line, then 1 to 6 action lines, then optionally a remember line; nothing else. Write each action on its own line:
click e12              (click e12 double for a double-click)
type e5 "text"         (type e5 "text" enter to press Enter after typing)
select e7 "option"
press Escape
scroll down            (scroll up; scroll e9 down to scroll a panel)
hover e3
navigate https://...
back
switch_tab 2
wait 2
click_at 640 300       (a point on the latest screenshot)
look
find "words"
extract "what to read"
collect
ask_user "question"
request_takeover "why"
done "the summary: the answer with the facts the task asked for"     (done with no actions before it in the same reply unless they don't change what you report)
fail "why it can't be done"
remember "what to keep for later steps"`

export const RULES_INSTRUCTIONS = INSTRUCTIONS.replace(/Reply with your next goal[^<]*/, 'Reply as <reply_format> says.\n').replace('</rules>', `</rules>\n\n<reply_format>\n${LINE_REPLY}\n</reply_format>`)

export const COMPACT_RULES = `You control a web browser to carry out a task. Each turn you get the task, your earlier steps, and the current page as a list of elements; an element you can act on has a ref like [ref=e12]. Reply with a GOAL line and then 1 to 5 action lines, nothing else.

Actions, one per line:
click e12
type e5 "text"            (add enter at the end to press Enter after typing: type e5 "text" enter)
select e7 "option text"
hover e3
scroll down               (or: scroll up; scroll e9 down to scroll a panel)
press Escape
navigate https://...
back
wait 2
find "words"              lines anywhere on the page with these words (the list shows only what's near the screen)
extract "what to read"    reads that from the whole page's text into the results (long lists, tables, details)
done "the answer"         the task is complete: give the facts the task asked for
fail "why"                it can't be done
remember "a fact"         optional: something to keep for later steps

Rules:
- Use refs from the current page only; they change when the page changes. An action that changes the page (navigate, a link, a submit) goes last.
- Do as much as you can in one step: fill every field of a form, then click its button.
- When you know the address of the page you need, navigate to it directly.
- Report only what the pages showed you; never guess facts. For a list of many items, extract it, then done.{{TOOLS_RULE}}
- Close cookie banners and pop-ups that cover the page.`

// the same actions three steps running, with nothing to show for it
export function looping(history: string[]): boolean {
  const last = history.slice(-4).map((h) => h.replace(/^Step \d+: /, '').split(' → ')[1] ?? h)
  const [a, b, c, d] = last.length === 4 ? last : ['', ...last]
  // the same step three times, or two steps taking turns (open a menu, click its item, back where it began)
  return (last.length >= 3 && b === c && c === d) || (last.length === 4 && a === c && b === d && a !== b)
}

// a ref the model garbled ("f4e97" for e97) is mended when only its end is on the page
export function mendRefs(d: Decision, targets: Map<string, unknown>): Decision {
  for (const a of d.actions as { ref?: string }[]) {
    if (!a.ref || targets.has(a.ref)) continue
    const tail = a.ref.match(/e\d+$/)?.[0]
    if (tail && targets.has(tail)) a.ref = tail
  }
  return d
}

function compactInput(o: Obs, page: string, pageFirst = false): string {
  const pageBlock = `PAGE ${o.url} "${o.title}"\n${o.hiddenAbove ? `(${o.hiddenAbove} more lines above)\n` : ''}${page}${o.hiddenBelow ? `\n(${o.hiddenBelow} more lines below; scroll or find to see them)` : ''}`
  return [
    pageFirst ? `TASK: ${o.task}\nALLOWED SITES: ${o.sites.join(', ')}. Today is ${today()}.\n\n${pageBlock}` : '',
    pageFirst ? '' : `TASK: ${o.task}`,
    pageFirst ? '' : `ALLOWED SITES: ${o.sites.join(', ')}. Today is ${today()}.`,
    `EARLIER STEPS:\n${o.history.length ? o.history.join('\n') : '(none: this is the first step)'}`,
    o.memory ? `REMEMBERED: ${o.memory}` : '',
    o.lastResults ? `LAST STEP RESULTS:\n${o.lastResults.slice(0, 3000)}` : '',
    looping(o.history) ? 'WARNING: your last three steps did the same thing and it got you no further. Do something different now: another element, scroll, navigate, or finish with what you have.' : '',
    `STEP ${o.step} of at most ${o.maxSteps}.`,
    pageFirst ? '' : pageBlock,
  ]
    .filter(Boolean)
    .join('\n\n')
}

const unq = (s: string) => s.trim().replace(/^["“'](.*)["”']$/s, '$1')

// the compact reply as actions; lines that don't parse are skipped
export function parseCompact(text: string, memory: string): Decision {
  let goal = ''
  // a GOAL line on its own, its words on the next line: those words are the goal, not an action
  // reply "the answer" is how the model sometimes finishes: it is a done
  text = text.replace(/^(\s*)reply\s+(["“])/im, '$1done $2')
  // a reply that starts by naming itself ("reply: click e3")
  text = text.replace(/^\s*reply:?\s*/i, '')
  text = text.replace(/^(\s*goal:?)\s*\n+\s*(?!(?:click|type|select|done|fail)\b)([^\n]+)/im, '$1 $2')
  const actions: AgentAction[] = []
  // a line can hold several actions: "extract "x"; click e97"
  // and several on one line with only spaces between ("click e8 click e22", "click f301 select f301 "x""), split
  // where a new one starts outside quotes
  const runOn = (l: string) => {
    const out: string[] = []; let from = 0
    for (const m of l.matchAll(/\s+(?=(?:click|fill|type|select|hover)\s+\[?(?:[a-z]*\d*e\d+|F\d+)\b|fill\s+["“])/gi)) {
      const head = l.slice(from, m.index)
      if (((head.match(/"/g) ?? []).length % 2) === 0 && /^\s*\w+\s+\S/.test(head)) { out.push(head); from = m.index! + m[0].length }
    }
    out.push(l.slice(from))
    return out
  }
  const segments = text.split('\n').flatMap((l) => l.split(/;\s*(?=(?:click_at|click|fill|type|select|hover|scroll|press|navigate|back|wait|find|collect|extract|done|fail|remember|look|switch_tab|ask_user|request_takeover)\b)/i)).flatMap(runOn)
  // done and fail take everything after them, over several lines (a long answer, a list)
  const finish = text.match(/^\s*(?:[-*]\s*)?(done|fail)\b:?\s*([\s\S]*)$/im)
  for (const raw of finish ? text.slice(0, finish.index).split('\n').flatMap((l) => l.split(/;\s*(?=(?:click_at|click|fill|type|select|hover|scroll|press|navigate|back|wait|find|collect|extract|remember|look|switch_tab|ask_user|request_takeover)\b)/i)).flatMap(runOn) : segments) {
    const line = raw.trim().replace(/^[-*\d.)\s]+(?=[a-z])/i, '').replace(/^`+|`+$/g, '')
    if (!line) continue
    const m = line.match(/^(\w+):?\s*(.*)$/s)
    if (!m) continue
    const verb = m[1].toLowerCase()
    const rest = m[2].trim()
    const ref = rest.match(/^\[?(?:ref=)?([a-z]*\d*e\d+)\]?/i)?.[1] ?? ''
    const quoted = rest.match(/"((?:[^"\\]|\\.)*)"|“([^”]*)”/)
    const q = quoted ? (quoted[1] ?? quoted[2]).replace(/\\"/g, '"') : ''
    // a field's number with a value after click, select or type is a fill (set 31: "click F7 "Godlike"",
    // "select f301 "Directory Server"" were dropped, and the model waited until it gave up)
    const fid = /^(click|select|type)$/.test(verb) ? rest.match(/^\[?(F\d+)\]?\s+["“]/i) : null
    if (verb === 'goal') goal = rest
    else if (fid && q) actions.push({ type: 'fill', label: fid[1].toUpperCase(), value: q } as unknown as AgentAction)
    else if (verb === 'click' && ref) actions.push({ type: 'click', ref, ...(/\bdouble\b/i.test(rest) ? { double: true } : {}) })
    else if (verb === 'type' && ref) actions.push({ type: 'type', ref, text: q, submit: /\benter\s*$/i.test(rest) })
    else if (verb === 'select' && ref) actions.push({ type: 'select', ref, values: [q] })
    else if (verb === 'hover' && ref) actions.push({ type: 'hover', ref })
    else if (verb === 'scroll') actions.push({ type: 'scroll', direction: /up/i.test(rest) ? 'up' : 'down', ref: ref || '' })
    else if (verb === 'press') actions.push({ type: 'press', key: rest.split(/\s/)[0] || 'Enter' })
    else if (verb === 'navigate') actions.push({ type: 'navigate', url: unq(rest) })
    else if (verb === 'back') actions.push({ type: 'back' })
    else if (verb === 'wait') actions.push({ type: 'wait', seconds: Math.min(Number(rest) || 2, 10) })
    else if (verb === 'find') actions.push({ type: 'find', text: q || unq(rest) })
    else if (verb === 'collect') actions.push({ type: 'collect', ...(/\ball\b/i.test(rest.replace(/"[^"]*"/g, '')) ? { all: true } : {}), ...(q ? { filter: q } : {}) } as AgentAction)
    else if (verb === 'extract') actions.push({ type: 'extract', instruction: q || unq(rest) })
    else if (verb === 'done') actions.push({ type: 'done', success: true, summary: q || unq(rest) })
    else if (verb === 'fail') actions.push({ type: 'done', success: false, summary: q || unq(rest) })
    else if (verb === 'remember') memory = q || unq(rest)
    else if (verb === 'look') actions.push({ type: 'look' })
    else if (verb === 'fill') {
      const qs = [...rest.matchAll(/"((?:[^"\\]|\\.)*)"|“([^”]*)”/g)].map((m) => (m[1] ?? m[2]).replace(/\\"/g, '"'))
      // a field named by its number needs no quotes: fill F1 "Audi" (set 21: every such line was dropped, so
      // the model's right fills became waits)
      const id = rest.match(/^\s*(F\d+)\s+["“]/i)
      if (qs.length >= 2) actions.push({ type: 'fill', label: qs[0], value: qs[1] } as unknown as AgentAction)
      else if (id && qs.length === 1) actions.push({ type: 'fill', label: id[1].toUpperCase(), value: qs[0] } as unknown as AgentAction)
    }
    else if (verb === 'table') actions.push({ type: 'table', index: parseInt(rest) || 0, filter: q } as unknown as AgentAction)
    else if (verb === 'switch_tab') actions.push({ type: 'switch_tab', index: Number(rest) || 1 })
    else if (verb === 'click_at') {
      const [x, y] = rest.match(/-?\d+(\.\d+)?/g)?.map(Number) ?? []
      if (x !== undefined && y !== undefined) actions.push({ type: 'click_at', x, y, ...(/double/i.test(rest) ? { double: true } : {}) })
    } else if (verb === 'ask_user') actions.push({ type: 'ask_user', question: q || unq(rest) })
    else if (verb === 'request_takeover') actions.push({ type: 'request_takeover', reason: q || unq(rest) })
  }
  if (finish) actions.push({ type: 'done', success: finish[1].toLowerCase() === 'done', summary: unq(finish[2].trim()) })
  // nothing usable: wait a moment rather than fail (the history shows the model it said nothing)
  if (!actions.length) actions.push({ type: 'wait', seconds: 1 })
  return { goal: goal || '(no goal given)', actions, memory, raw: text }
}

function parseJson(text: string, memory: string): Decision {
  const start = text.indexOf('{')
  const end = text.lastIndexOf('}')
  try {
    const v = JSON.parse(text.slice(start, end + 1)) as StepReply
    return { goal: v.next_goal ?? '', actions: Array.isArray(v.actions) && v.actions.length ? v.actions : [{ type: 'wait', seconds: 1 }], memory: v.memory ?? memory, raw: text }
  } catch {
    return { goal: '(reply was not JSON)', actions: [{ type: 'wait', seconds: 1 }], memory, raw: text }
  }
}

function rulesFor(opts: LocalOptions) {
  const base = opts.finishEarly ? COMPACT_RULES.replace('- Close cookie banners', "- When your actions finish the task and you don't need to see their result (an option chosen, a box ticked), end the same reply with done.\n- Close cookie banners") : COMPACT_RULES
  return opts.tools
    ? base.replace('remember "a fact"', `${TOOL_LINES.trimEnd()}\nremember "a fact"`).replace('{{TOOLS_RULE}}', '\n- For a list of items (a table, results, every X), use collect (or collect all for every page), not extract: it reads them without mistakes. Then done with a short summary.')
    : base.replace('{{TOOLS_RULE}}', '')
}

export function localBrain(opts: LocalOptions): Brain {
  let all = false
  return {
    name: opts.name ?? `local-${opts.model.split('/').pop()}-${opts.prompt}${opts.vision ? '-vision' : ''}`,
    snapChars: opts.snapChars,
    async decide(o, u) {
      const page = opts.filter ? await opts.filter(o) : o.page
      const image = opts.vision && o.shot ? [{ type: 'image_url', image_url: { url: `data:image/jpeg;base64,${o.shot.toString('base64')}` } }] : []
      if (opts.prompt === 'rules') {
        const input = stepInput({ ...context(o), page }, null) as { content: { text: string }[] }[]
        const text = await chat(opts, [{ role: 'system', content: RULES_INSTRUCTIONS }, { role: 'user', content: [...image, { type: 'text', text: input[0].content[0].text }] }], u)
        return mendRefs(parseCompact(text, o.memory), o.session.targets)
      }
      if (opts.prompt === 'full') {
        const input = stepInput({ ...context(o), page }, null) as { content: { text: string }[] }[]
        const text = await chat(opts, [{ role: 'system', content: INSTRUCTIONS + JSON_REPLY }, { role: 'user', content: [...image, { type: 'text', text: input[0].content[0].text }] }], u)
        return mendRefs(parseJson(text, o.memory), o.session.targets)
      }
      const stuck = opts.thinkWhenStuck && (looping(o.history) || /FAILED/.test(o.history.at(-1) ?? ''))
      const text = await chat({ ...opts, ...(stuck ? { thinking: true, maxTokens: 3000 } : {}) }, [{ role: 'system', content: rulesFor(opts) }, { role: 'user', content: [...image, { type: 'text', text: compactInput(o, page, opts.pageFirst) }] }], u)
      const d = mendRefs(parseCompact(text, o.memory), o.session.targets)
      all = d.actions.some((a) => a.type === 'collect' && (a as { all?: boolean }).all)
      return d
    },
    collect: opts.tools
      ? async (s) => {
          const r = await collect(s, all)
          const store = ((s as unknown as { collected?: unknown[] }).collected ??= [])
          store.push(...r.rows)
          if (!r.rows.length) return 'Found no list of items on this page.'
          return `Collected ${r.rows.length} items from ${r.how}, now in the results. First: ${JSON.stringify(r.rows.slice(0, 3)).slice(0, 600)}${r.rows.length > 3 ? ` … last: ${JSON.stringify(r.rows.at(-1)).slice(0, 200)}` : ''}`
        }
      : undefined,
    async extract(instruction, text, url, u) {
      const body = opts.tools ? relevant(text, instruction, 8000) : text.slice(0, opts.extractChars ?? 24_000)
      const reply = await chat({ ...opts, maxTokens: 4000 }, [{ role: 'system', content: 'Read the page text and return what the instruction asks for as JSON: an object, or an array of objects for a list, with short English keys. Copy values exactly as the page shows them. If the page does not have it, return null. Reply with only the JSON.' }, { role: 'user', content: `INSTRUCTION: ${instruction}\nPAGE: ${url}\n\n${body}` }], u)
      const s = reply.replace(/^```(json)?|```$/gm, '').trim()
      try {
        return JSON.parse(s)
      } catch {
        return s
      }
    },
  }
}
