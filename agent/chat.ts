// The step loop as one growing conversation, built so the local model reads as few new tokens per
// step as possible (its reading speed, ~400 tokens/s on an M4, is the bottleneck):
// - one conversation per task: each step adds a message, so every earlier step is in the server's
//   prompt cache and only the new message is read (a fresh prompt per step re-reads all but the
//   system prompt, since the hybrid model's cache can't be cut back to a shared prefix)
// - the page with links by name only ("links: Travel · Mystery · Poetry"), no refs or addresses:
//   code finds the link the model names; inputs and buttons keep their refs
// - on the same page as the last step, only the lines that changed
// - text the model names that isn't an element on the page is found on the screenshot (Vision OCR)
// - action lines only, no goal or memory: the conversation is the history
import { execFileSync } from 'node:child_process'
import { appendFileSync, mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import type { Target } from '../src/browser/snapshot.ts'
import { config, resultsFile } from '../src/config.ts'
import { chat, looping, mendRefs, parseCompact, RULES_INSTRUCTIONS, type LocalOptions } from './brains.ts'
import { compress } from './compress.ts'
import type { Brain, Obs, Usage } from './loop.ts'
import { collect, relevant } from './tools.ts'
import { boxState, capped, executor, TABLES } from './exec.ts'
import { closeConsent } from './consent.ts'
import { fields, fieldsView, setField } from './form.ts'
import { siteSearch } from './crawl.ts'

const OCR = config.ocrBin
const NAMED = /^(\s*)(link|option|menuitem|tab)\s+"((?:[^"\\]|\\.)*)"[^:]*?(?::\s*(.*))?$/

// a tree row as one line: its label, whether it is open, and the ref of its arrow (clicking the
// label of a checkbox tree does nothing, the arrow opens it); its checkbox stays a line of its own
function trees(page: string): string {
  const lines = page.split('\n')
  const out: string[] = []
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(/^(\s*)- treeitem\b.*?(\[expanded=true\])?$/)
    if (!m) {
      out.push(lines[i])
      continue
    }
    const kids: string[] = []
    while (i + 1 < lines.length && lines[i + 1].match(/^\s*/)![0].length > m[1].length && !/^\s*- treeitem\b/.test(lines[i + 1])) kids.push(lines[++i])
    const arrow = kids.find((k) => /^\s*- (generic|button|img) \[ref=/.test(k))?.match(/\[ref=(\w+)\]/)?.[1]
    const label = kids.find((k) => /^\s*- (generic|text|button)\b.*"[^"]+"/.test(k) && !/checkbox/.test(k))
    const name = label?.match(/"([^"]+)"/)?.[1] ?? lines[i].match(/"([^"]+)"/)?.[1] ?? ''
    const state = m[2] ? ' (open)' : /\[collapsed\]/.test(label ?? '') ? ' (closed, click to open)' : ''
    out.push(`${m[1]}- treeitem "${name}${state}"${arrow ? ` [ref=${arrow}]` : ''}`)
    for (const k of kids) if (/^\s*- checkbox\b/.test(k)) out.push(k)
  }
  return out.join('\n')
}

// links (and options, menu items, tabs) of one run on one line, by name
export function namesView(page: string): string {
  const out: string[] = []
  let run: string[] = []
  let ind = ''
  let role = ''
  // a dropdown's options are chosen with select, not clicked like links
  const flush = () => {
    if (run.length) out.push(role === 'option' ? `${ind}options: ${run.join(' · ')} (choose one with select and the dropdown's ref)` : `${ind}links: ${run.join(' · ')}`)
    run = []
  }
  // a named link's own lines (its text in pieces) say what its name says: they go with it
  let inside = -1
  for (const l of compress(/- treeitem\b/.test(page) ? trees(page) : page, { urls: false }).split('\n')) {
    const depth = l.match(/^\s*/)![0].length
    if (inside >= 0 && depth > inside) continue
    inside = -1
    const m = l.match(NAMED)
    if (m && m[3]) {
      if (run.length && (m[2] === 'option') !== (role === 'option')) flush()
      if (!run.length) (ind = m[1]), (role = m[2])
      run.push(m[3] + (m[4] ? ` (${m[4]})` : ''))
      inside = depth
      continue
    }
    flush()
    // a dropdown with no name is named by the text before it (its label, its current value)
    const box = l.match(/^(\s*)combobox(?: "([^"]*)")? (\w+)\s*$/)
    if (box) {
      const before = out.slice(-4).reverse().filter((x) => !/^(log|links:|options:|status|combobox)\b/.test(x.trim())).slice(0, 2).map((x) => x.trim().replace(/\s+\w*e\d+$/, '')).reverse()
      out.push(`${box[1]}combobox "${box[2] || before.join(' / ')}" ${box[3]} (a dropdown: select ${box[3]} "option text")`)
      continue
    }
    // an unnamed link keeps its ref: there's no name to click it by
    out.push(l)
  }
  flush()
  return out.join('\n')
}

// a long page cut to a budget by relevance to the task (BM25 over its lines): headings, fields
// and landmarks stay, every other line (text, a run of links, a button) competes on how well it
// matches; what's left out is counted in place so the model knows find shows it
const words = (t: string): string[] => t.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []
export function focusView(view: string, query: string, budget: number): string {
  if (view.length <= budget) return view
  const lines = view.split('\n')
  const fixed = (l: string) => /^\s*(#|\[\w+\]|textbox|searchbox|combobox|checkbox|radio|spinbutton|slider|switch)/.test(l)
  const docs = lines.map(words)
  const df = new Map<string, number>()
  for (const d of docs) for (const w of new Set(d)) df.set(w, (df.get(w) ?? 0) + 1)
  const q = [...new Set(words(query))].filter((w) => w.length > 2)
  const score = (i: number) => q.reduce((a, w) => (docs[i].includes(w) ? a + Math.log(1 + lines.length / (df.get(w) ?? 1)) : a), 0) / Math.sqrt(1 + docs[i].length / 12)
  const keep = new Set(lines.map((_, i) => i).filter((i) => fixed(lines[i])))
  let size = [...keep].reduce((a, i) => a + lines[i].length + 1, 0)
  const order = lines.map((_, i) => i).filter((i) => !keep.has(i)).sort((a, b) => score(b) - score(a) || a - b)
  for (const i of order) {
    // the best matches and the lines right after them (a label's value is often the next line)
    for (const j of [i, i + 1]) {
      if (j >= lines.length || keep.has(j) || size + lines[j].length > budget) continue
      keep.add(j)
      size += lines[j].length + 1
    }
    if (size >= budget * 0.97) break
  }
  const out: string[] = []
  let gap = 0
  for (let i = 0; i < lines.length; i++) {
    if (keep.has(i)) {
      if (gap) out.push(`(${gap} line${gap > 1 ? 's' : ''} left out; find "words" shows them)`), (gap = 0)
      out.push(lines[i])
    } else gap++
  }
  if (gap) out.push(`(${gap} line${gap > 1 ? 's' : ''} left out; find "words" shows them)`)
  return out.join('\n')
}

// advFoldTables: a table with nothing to type into or press is written as text rows ("| 13 | Trixie |
// 2025-08-09 |") instead of a line and a ref per cell: on a release table that was half the page's tokens
export function foldTables(view: string): string {
  const lines = view.split('\n')
  const out: string[] = []
  const depth = (l: string) => l.length - l.trimStart().length
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(/^(\s*)table\b/)
    if (!m) {
      out.push(lines[i])
      continue
    }
    const d = depth(lines[i])
    let j = i + 1
    while (j < lines.length && lines[j].trim() && depth(lines[j]) > d) j++
    const body = lines.slice(i + 1, j)
    const rows: string[][] = []
    for (const l of body) {
      const t = l.trim()
      if (/^row\b/.test(t)) rows.push([])
      else if (/^(cell|columnheader|rowheader)\b/.test(t)) {
        if (!rows.length) rows.push([])
        rows.at(-1)!.push(t.match(/^\w+ "(.*)"/)?.[1] ?? '')
      } else if (/^links: /.test(t) && rows.length) {
        const row = rows.at(-1)!
        const names = t.slice(7).replace(/ \(choose.*$/, '')
        if (row.length && row.at(-1) === '') row[row.length - 1] = names
        else row.push(names)
      }
    }
    if (rows.length < 3 || body.some((l) => /^\s*(button|textbox|searchbox|checkbox|combobox|radio|spinbutton|switch|slider)\b/.test(l))) {
      out.push(...lines.slice(i, j))
    } else {
      out.push(`${lines[i]} (as text, one row per line)`)
      for (const r of rows) if (r.some(Boolean)) out.push(`${m[1]}| ${r.join(' | ')} |`)
    }
    i = j - 1
  }
  return out.join('\n')
}

// icon-font glyphs (private-use characters) are not part of a name as the model reads it
const norm = (s: string) => s.toLowerCase().replace(/[\ue000-\uf8ff]/g, '').replace(/\s+/g, ' ').trim()

// the element a quoted name means: exact name first, then one that starts with or contains it;
// links and buttons before other roles; near "x": the first match after the element named x
export function resolveName(targets: Map<string, Target>, name: string, near = ''): string | null {
  const all = [...targets.entries()].filter(([, t]) => t.role !== 'text')
  const want = norm(name)
  const rank = (t: Target) => (['link', 'button', 'tab', 'menuitem', 'option'].includes(t.role) ? 0 : 1)
  for (const test of [(n: string) => n === want, (n: string) => n.startsWith(want) || want.startsWith(n.replace(/\.\.\.$|…$/, '')), (n: string) => n.includes(want)]) {
    // a name of icon glyphs alone is empty once they are dropped, and every name starts with "" (pandi.id: "PANDI" went to the search icon)
    let hits = all.filter(([, t]) => norm(t.name ?? '') && test(norm(t.name)))
    if (!hits.length) continue
    if (near) {
      const anchor = all.findIndex(([, t]) => norm(t.name).includes(norm(near)))
      if (anchor >= 0) {
        const after = hits.filter(([ref]) => all.findIndex(([r]) => r === ref) > anchor)
        if (after.length) hits = after
      }
    }
    hits.sort((a, b) => rank(a[1]) - rank(b[1]))
    return hits[0][0]
  }
  return null
}

let shotDir = ''
function ocrFind(shot: Buffer, text: string): [number, number] | null {
  shotDir ||= mkdtempSync(`${tmpdir()}/ocr-`)
  const f = `${shotDir}/shot.jpg`
  writeFileSync(f, shot)
  try {
    const out = execFileSync(OCR, [f, text], { timeout: 10_000 }).toString().trim()
    const [x, y] = out.split(/\s+/).map(Number)
    return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null
  } catch {
    return null
  }
}

const REPLY = `Reply with 1 to 6 action lines and nothing else: no goal line, no explanation. Write each action on its own line:
click "Poetry"          (a link by its name, as the page lists it; click "Add to basket" near "Soumission" when several share a name)
click e12               (an element with a ref: a button, a field, a box)
type e5 "text"          (type e5 "text" enter to press Enter after typing)
select e7 "option"
press Escape
scroll down             (scroll up; scroll e9 down to scroll a panel)
hover e3
navigate https://...
back
switch_tab 2
wait 2
click_at 640 300        (a point on the latest screenshot)
look
find "words"
extract "what to read"
collect                 (every item of the page's main list; collect all for every page of it)
ask_user "question"
request_takeover "why"
done "the summary: the answer with the facts the task asked for"     (done with no actions before it in the same reply unless they don't change what you report)
fail "why it can't be done"`

// the full instructions with this reply (the last <reply_format> block is the reply's)
const at = RULES_INSTRUCTIONS.lastIndexOf('<reply_format>\n')
export const CHAT_INSTRUCTIONS = `${RULES_INSTRUCTIONS.slice(0, at)}<reply_format>\n${REPLY}\n</reply_format>${RULES_INSTRUCTIONS.slice(RULES_INSTRUCTIONS.indexOf('</reply_format>', at) + '</reply_format>'.length)}` +
  `\n\n<conversation>This is one conversation: the first message is the task and the first page, each later message is what your last actions did and the page now, and your own earlier replies are your history. In a page, links are listed by name on "links:" lines (separated by ·) without refs: click a link by its name. When the page is the same as in the last message, only the lines that changed are shown; the rest is as it was.</conversation>`

// a fresh conversation once it passes this many characters (~25k tokens): the history is then
// kept as lines in the first message
const MAX_CHARS = 90_000

// inlineExtract: an extract is first asked inside the conversation, about the page it already
// holds (in the server's cache, so only the question is read); only when that page doesn't have it
// does a separate call read the passages of the page's full text that match the instruction
// blindStart: the first message has the task and start address but not the page: the model goes
// straight where it knows to go, or says look and gets the page in the same step
// focus: the page's budget in characters, over which it is cut to what matches the task
// guards: a warning when the last three steps did the same thing, and the rule that a label the
// task names is the one to read (opened first when it's collapsed)
// exec: actions run one at a time by exec.ts (old refs found again, any dropdown, tables)
// ground: a type line with no ref goes into the page's search box or only text field (it used to
// become a wait, silently, and the model typed the same thing again and again); and a done is
// checked once against the lines it rests on: the lines of every page seen this task that best
// match the answer go back to the model, which confirms its answer or corrects it
const EXEC_NOTE = '\n\n<more_actions>fill "Label" "value"  sets the field with that label, whatever its kind (text, a date, a dropdown, a radio or checkbox group; for several boxes give "A, B"): fill a form this way, one fill line per field, all in one reply, then submit; never open a date picker or a dropdown by clicking: fill "Date of Birth" "15 March 1995" sets it\ntable               lists the page\'s data tables; table 2 reads every row of the second one; table 2 "Norway" only its rows that have that word (read a table this way, not by scrolling)\ncollect "Mark Twain"  collects only the items on the page that mention that\nselect e7 "option"  works on any dropdown, a native one or a custom one: give the option\'s text\n</more_actions>'
const LABEL_RULE = '\n\n<labels>When the task names a field, section or label (often in quotes), the answer is what that exact label shows: find it on the page and, if it is collapsed or behind a tab, open it before answering. A heading or summary elsewhere on the page that looks similar is not the answer.</labels>'
// a label the task quotes (in quotes) that the page shows closed, with the ref to open it
const label = (t: string) => t.toLowerCase().replace(/[‘’ʻʼ`´]/g, "'").replace(/\s+/g, ' ').trim()
function closedLabel(task: string, page: string): { name: string; ref: string } | null {
  const quoted = [...task.matchAll(/["“«„]([^"”»“]{3,80})["”»“]/g)].map((m) => label(m[1]))
  if (!quoted.length) return null
  for (const l of page.split('\n')) {
    if (!/\[collapsed\]|\[expanded=false\]/.test(l)) continue
    const name = l.match(/"([^"]+)"/)?.[1] ?? l.match(/- text:\s*(.*?)\s*\[ref=/)?.[1] ?? ''
    const ref = l.match(/\[ref=(\w+)\]/)?.[1]
    if (ref && name && quoted.some((q) => label(name).includes(q) || (label(name).length > 3 && q.includes(label(name))))) return { name, ref }
  }
  return null
}

// the lines that best match a query (BM25-like: rare words count more, long lines less), each
// with the line after it (a label's value is often on the next line)
export function bestLines(lines: string[], query: string, k: number, cut = 400): string[] {
  const q = new Set(words(query))
  const toks = lines.map((l) => new Set(words(l)))
  const df = new Map<string, number>()
  for (const t of toks) for (const w of t) if (q.has(w)) df.set(w, (df.get(w) ?? 0) + 1)
  const score = toks.map((t, i) => {
    let s = 0
    for (const w of t) if (df.has(w)) s += Math.log(1 + lines.length / df.get(w)!)
    return [s / Math.sqrt(1 + t.size), i] as const
  })
  const top = score.filter(([s]) => s > 0).sort((a, b) => b[0] - a[0]).slice(0, k).map(([, i]) => i).sort((a, b) => a - b)
  const out: string[] = []
  for (const i of top) for (const j of [i, i + 1]) if (lines[j] && !out.includes(lines[j])) out.push(lines[j].slice(0, cut))
  return out
}

// every check's answer before and after, to see how often the check changes one
const CHECK_LOG = () => resultsFile('checks.jsonl')

// trust: an answer whose every number, and nearly every name, is on a page seen this task needs
// no check by the model: the check is for facts the pages don't show
export function grounded(answer: string, seen: Set<string>): boolean {
  const text = [...seen].join('\n').toLowerCase()
  const nums = answer.match(/\d[\d.,]*\d|\d/g) ?? []
  const names = (answer.match(/\p{Lu}[\p{L}'’-]{2,}/gu) ?? []).filter((w) => !/^(The|This|That|There|These|In|On|It|Its|He|She|They|And|But|Of)$/.test(w))
  if (!nums.length && names.length < 2) return false
  if (!nums.every((n) => text.includes(n.toLowerCase()))) return false
  return names.filter((w) => text.includes(w.toLowerCase())).length >= Math.ceil(names.length * 0.9)
}

const READER = 'You check whether text from a web page answers a question. If the text states every fact the question asks for, reply with one line: done "the answer, with every fact the question asks for, in English". Copy names, dates and numbers exactly as the text gives them. If any fact the question asks for is missing or unclear in the text, reply NO. Reply nothing else.'
// adv19: the reader answers in sentences that say what each fact is, with full dates and names; adv18's terse
// lists dropped the year a page wrote apart from the day, and gave a president's title for his name
// an answer that says a fact it was asked for is missing (set 13: the reader and the main call both finished with
// "the text does not provide …", where the rest was a link or a section away)
// fewer distinct years in an answer than the task asks years and dates, by two or more (in past runs: 28 wrong
// answers, 5 right ones)
function fewYears(task: string, answer: string): boolean {
  const asked = task.match(/\b(which|what) (year|date|month)\b|\bsince when\b|\bwhen (was|were|did|is|does)\b/gi)?.length ?? 0
  const given = new Set(answer.match(/(?<!\d)(1\d{3}|20[0-3]\d)(?!\d)/g) ?? []).size
  return asked >= 2 && given < asked - 1
}
const PLAN = /\b(I will|I'll|I am going to|I'm going to|let me|I need to|I should|I must)\b/i
const HEDGE = /\b(does|do|did|is|are|was|were)\s*n[o']t\s+(provide|state|show|list|give|mention|include|specif|contain|appear|visible|available|found|listed|shown|stated|given|mentioned|specified|present)|\bnot\s+(visible|available|found|listed|shown|stated|given|mentioned|specified|provided|included)\b|\b(could|can)\s*n[o']t\s+(find|be found|determine|locate)|\bunable to (find|determine|locate)\b/i

export const READER2 = 'You check whether text from a web page answers a question. If the text states every fact the question asks for, reply with one line: done "the answer as one or two English sentences that say what each fact is". Copy names, dates and numbers exactly as the text gives them. A date asked for is a full date with its year (take the year from nearby text if needed); a person asked for is their name, not their title. If any fact the question asks for is missing or unclear in the text, reply NO. Reply nothing else.'
// adv24: the reader lists each fact asked for, or MISSING, before it answers; code refuses an answer with a MISSING
// line. On 91 answer pages (sets 12–16) it answered 81 with none wrong, against 76 with 4 wrong (half answers)
export const READER3 = 'You check whether text from a web page answers a question. First list every fact the question asks for, one per line, as: - the fact asked: its value as the text gives it, or MISSING if the text does not state it. Then, if no line is MISSING, end with one line: done "the answer as one or two English sentences that say what each fact is". Copy names, dates and numbers exactly as the text gives them, translated into English where they are words. A date asked for is a full date with its year; a person asked for is their full name. If any line is MISSING, end with the line NO instead.'

// ---- adversarial options (default off)
const ADV_STOPS = ['<page', '<pass', '<last_step', '<check', '<section', '</page', '<tables', '<table_', '<warning', '<extract']
const TABLES_ALL = TABLES.replace('> 7000', '> 400000')
// the rows that best match the task, without the row after each (a table's next row is another item)
// (scored as bestLines scores lines; the first version went through bestLines and so still took each
// hit's next row: the q35-adv a1 and q35-adv2 c1 runs had that version)
export function bestRows(rows: string[], query: string, k: number): string[] {
  const q = new Set(words(query))
  const toks = rows.map((l) => new Set(words(l)))
  const df = new Map<string, number>()
  for (const t of toks) for (const w of t) if (q.has(w)) df.set(w, (df.get(w) ?? 0) + 1)
  const score = toks.map((t) => {
    let s = 0
    for (const w of t) if (df.has(w)) s += Math.log(1 + rows.length / df.get(w)!)
    return s / Math.sqrt(1 + t.size)
  })
  const picked = new Set(score.map((s, i) => [s, i] as const).filter(([s]) => s > 0).sort((a, b) => b[0] - a[0]).slice(0, k).map(([, i]) => i))
  return rows.filter((_, i) => picked.has(i))
}
// advEyes: the decider can't see, so it says what to click in words and a small vision model finds it
// on the screenshot (Qwen3.5-4B, 4 of 6 widget points at ~4.4 s; OCR still takes anything with text)
const EYES_NOTE = '\n\n<eyes>You can\'t see the screen, so never write click_at with numbers. To click something that has no ref and no name to click by (a day in an open calendar, a slider handle, an arrow icon, an item in an open custom list), write click_on "what it is and where", e.g. click_on "the day 5 of March 2018 in the left calendar": it is found on the screenshot and clicked. For a slider or a date field, fill "Label" "value" sets it directly.</eyes>'
export async function eyes(png: Buffer, what: string): Promise<[number, number] | null> {
  const body = { model: process.env.EYES_MODEL ?? 'mlx-community/Qwen3.5-4B-MLX-4bit', max_tokens: 40, temperature: 0, chat_template_kwargs: { enable_thinking: false },
    messages: [{ role: 'user', content: [{ type: 'image_url', image_url: { url: `data:image/jpeg;base64,${png.toString('base64')}` } }, { type: 'text', text: `This is a 1280x800 screenshot of a web page. Give the point to click on ${what}. Reply with only JSON: {"point": [x, y]} with x and y on a 0 to 1000 scale across the width and height of the image.` }] }] }
  const r = await fetch(`${process.env.EYES_URL ?? 'http://127.0.0.1:8081'}/v1/chat/completions`, { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), signal: AbortSignal.timeout(60_000) }).then((x) => x.json()).catch(() => null)
  const n = String(r?.choices?.[0]?.message?.content ?? '').replace(/point_2d/g, 'point').match(/-?\d+(\.\d+)?/g)
  return n && n.length >= 2 ? [Math.round((Number(n[0]) * 1280) / 1000), Math.round((Number(n[1]) * 800) / 1000)] : null
}
const CHECK_NOTE = '\n\n<boxes>check e12 / uncheck e12  set a checkbox (or a tree\'s box) to ticked / not ticked: it is clicked only when it is not that way already, and the result says its state. Use these, never click, for boxes: a click flips a box each time.</boxes>'
// the reply's lines as actions, with check / uncheck lines as their own actions, in order
export function parseWithChecks(text: string, memory: string) {
  if (!/^\s*(un)?check\s/im.test(text)) return parseCompact(text, memory)
  const lines = text.split('\n')
  const end = lines.findIndex((l) => /^\s*(?:[-*]\s*)?(done|fail)\b/i.test(l))
  const head = end < 0 ? lines : lines.slice(0, end)
  const actions: ReturnType<typeof parseCompact>['actions'] = []
  for (const l of head) {
    const m = l.match(/^\s*(?:[-*\d.)\s]+)?(un)?check\s+\[?(?:ref=)?([a-z]*\d*e\d+)\]?/i)
    if (m) actions.push({ type: 'check', ref: m[2], on: !m[1] } as never)
    else if (l.trim()) actions.push(...parseCompact(l, memory).actions.filter((a) => !(a.type === 'wait' && (a as { seconds?: number }).seconds === 1 && !/^\s*wait/i.test(l))))
  }
  const rest = end < 0 ? null : parseCompact(lines.slice(end).join('\n'), memory)
  if (rest) actions.push(...rest.actions)
  if (!actions.length) actions.push({ type: 'wait', seconds: 1 })
  return { goal: '', actions, memory: rest?.memory ?? memory, raw: text }
}

// the lines that changed, each changed line inside a table row bringing the rest of that row
function withRows(lines: string[], before: Set<string>): string[] {
  const depth = (l: string) => l.length - l.trimStart().length
  const keep = new Set<number>()
  lines.forEach((l, i) => {
    if (before.has(l)) return
    keep.add(i)
    for (let j = i - 1; j >= 0 && depth(lines[j]) < depth(l) + 2; j--) {
      if (/^\s*row\b/.test(lines[j]) && depth(lines[j]) < depth(l)) {
        for (let k = j; k < lines.length && (k === j || depth(lines[k]) > depth(lines[j])); k++) keep.add(k)
        break
      }
      if (depth(lines[j]) < depth(l) - 2) break
    }
  })
  return [...keep].sort((x, y) => x - y).map((i) => lines[i])
}

export function chatBrain(opts: LocalOptions & { diffs?: boolean; inlineExtract?: boolean; blindStart?: boolean; focus?: number; guards?: boolean; exec?: boolean; ground?: boolean; fast?: boolean; trust?: boolean; advStops?: boolean; advRowsAll?: boolean; advBlindSelf?: boolean; advCheck?: boolean; advBoxState?: boolean; advLoopStop?: boolean; advRowCtx?: boolean; noCheck?: boolean; advFind?: boolean; advFoldTables?: boolean; advCheckGate?: boolean; advDedupRows?: boolean; advWidgets?: boolean; advEyes?: boolean; advForm?: boolean; advCrawl?: boolean; advCrawlX?: boolean; advHidden?: boolean; advCrawlBg?: boolean; advSpeed?: boolean; advLean?: boolean; advNoCheckQ?: boolean; advEffect?: boolean; advScrollRead?: boolean; advReader?: boolean; advReader2?: boolean; advHedge?: boolean; advReaderWhole?: boolean; advConsent?: boolean; advReaderLong?: boolean; advReaderFacts?: boolean; advPlan?: boolean; advYears?: boolean; advPlanFill?: boolean; advUnstuck?: boolean; advDoneVote?: boolean; advNoRefuse?: boolean }): Brain {
  const ex = opts.exec ? executor(opts.snapChars, opts.fast, opts.advWidgets, opts.advForm, opts.advEffect, !opts.advNoRefuse) : null
  let formShown = '' // advForm: the form fields last shown
  let planFilled = '' // advPlanFill: the task whose fills were planned and run by code
  let translated = '' // advCrawlX: the task's words in the site's language
  let later: Promise<{ url: string; text: string }[]> | null = null // advCrawlBg: the crawl still going after step 1
  let shownPs = new Set<string>()
  // advSpeed: the crawl started with the task (before the browser opens), its first passages, and the
  // rendered links handed to it once the page is up
  let pre: { task: string; early: Promise<{ url: string; text: string }[]>; giveSeed: (ls: { href: string; text: string }[]) => void } | null = null
  let messages: { role: string; content: string }[] = []
  let lastUrl = ''
  let lastLines = new Set<string>()
  let moved = false // advFind: the last page showed lines the one before it didn't
  let all = false
  let only = '' // collect "words": only the items that have them
  let pending: string[] = [] // names the last reply used that matched nothing, told in the next message
  let seen = new Set<string>() // ground: every line of every page this task, and what tools returned
  let checked = false
  let acted = false // ground: a click, type or select has run this task
  let refusals = 0
  let hedges = 0 // advHedge: answers sent back for saying a fact is missing
  let plans = 0 // advPlan: answers sent back for being a plan
  let shorts = 0 // advYears: answers sent back for giving fewer years than asked
  let boxOwed = false, boxBacks = 0 // advForm: a widget click was refused and no fill has set a box since
  let readPages = new Set<string>() // advReaderLong: pages the reader has read, by address and length
  let wholeRead = false // advReaderLong: a long page read whole this task
  let opened = new Set<string>()
  let listed = new Set<string>() // exec: pages whose tables were listed
  let passaged = new Set<string>() // ground: long pages whose matching paragraphs were shown
  let parasShown = new Map<string, Set<string>>() // advScrollRead: per page, the paragraphs shown so far
  let anchored = new Set<string>() // fast: #anchors whose section was shown
  let checking = '' // the answer the evidence check was asked about, for its log
  let lastSig = '' // advLoopStop: the last step's actions
  const bad = new Set<string>() // advUnstuck: actions that failed or changed nothing this task
  let unstucks = 0, votes = 0
  const STEP_ACTS = /^\s*(click|click_at|fill|type|select|press|navigate|back|scroll|collect|table|find|look|check|uncheck|hover|wait)\b/im
  const isDone = (t: string) => /^\s*done\s/im.test(t) && !STEP_ACTS.test(t)
  // more replies to the step just asked (the last message is the model's reply), sampled at temperature 1
  const sample = async (k: number, u: Usage, replyOpts: Parameters<typeof chat>[0]) => {
    const base = messages.slice(0, -1)
    const outs: string[] = []
    for (let i = 0; i < k; i++) outs.push((await chat({ ...replyOpts, temperature: 1 }, base, u)).replace(/^(\s*)reply\s+(["“])/im, '$1done $2'))
    return outs
  }
  // actions as what they act on (role and name), not refs, which change between pages
  const named = (actions: unknown[], targets: Map<string, unknown>) => JSON.stringify(actions.map((a) => { const x = a as { ref?: string }; const t = x.ref ? (targets.get(x.ref) as { role?: string; name?: string } | undefined) : undefined; return t ? { ...x, ref: `${t.role}:${t.name}` } : x }))
  const sigOf = (t: string, o: Obs) => named(mendRefs(parseCompact(t, o.memory), o.session.targets).actions, o.session.targets)
  const mostCommon = (ts: string[], o: Obs) => {
    const n = new Map<string, number>()
    for (const t of ts) n.set(sigOf(t, o), (n.get(sigOf(t, o)) ?? 0) + 1)
    return [...ts].sort((a, b) => n.get(sigOf(b, o))! - n.get(sigOf(a, o))!)[0]
  }
  const UNSTUCK_LOG = () => resultsFile('unstuck.jsonl')
  const translator = (task: string, u: Usage) => (lang: string) => chat({ ...opts, maxTokens: 120 }, [{ role: 'user', content: `Translate the key words of this question into ${new Intl.DisplayNames(['en'], { type: 'language' }).of(lang) ?? lang}, as a page in that language would write them (names in its script too). Reply with only the translated words, separated by spaces.\n\n${task}` }], u).then((w) => (translated = w))
  // a task that opens by asking to find something is a question even when its facts mention a move or an order
  const isQuestion = (task: string) => /^\s*(on [^,]+,\s*)?(find|what|which|who|when|where|how|look up)\b/i.test(task) || !/\b(fill|choose|pick|select|set|tick|untick|check|uncheck|type|enter|submit|add|remove|move|switch|drag|upload|sign|log ?in|book|order)\b/i.test(task)
  return {
    name: opts.name ?? 'chat',
    snapChars: opts.snapChars,
    noEffect: opts.advUnstuck,
    // advSpeed: a question's crawl starts with the task, while the browser opens and loads the start page
    begin(t, u) {
      pre = null
      if (!(opts.advSpeed && opts.advCrawl && isQuestion(t.task))) return
      let giveSeed!: (ls: { href: string; text: string }[]) => void
      const seedLater = new Promise<{ href: string; text: string }[]>((r) => (giveSeed = r))
      let first!: (v: { url: string; text: string }[]) => void
      const early = new Promise<{ url: string; text: string }[]>((r) => (first = r))
      later = siteSearch(t.start, t.sites, t.task, { k: 8, translate: translator(t.task, u), seedLater, budget: 20_000, max: 80, early: { at: 4000, then: first } }).catch(() => [])
      pre = { task: t.task, early: Promise.race([early, later]), giveSeed }
    },
    async decide(o: Obs, u) {
      ex?.remember(o.session.targets)
      let full = namesView(o.page)
      if (opts.advFoldTables) full = foldTables(full)
      // advBoxState: a checkbox line says whether it is ticked (a custom box's state isn't in the snapshot)
      if (opts.advBoxState && /checkbox "/.test(full)) {
        const out: string[] = []
        for (const l of full.split('\n')) {
          const ref = /checkbox "/.test(l) ? l.match(/\b(f?\d*e\d+)\b\s*$/)?.[1] ?? l.match(/\[ref=(\w+)\]/)?.[1] : undefined
          const st = ref ? await boxState(o.session, ref) : ''
          out.push(st && st !== 'unknown' ? `${l} (${st === 'on' ? 'ticked' : st === 'half' ? 'partly ticked' : 'not ticked'})` : l)
        }
        full = out.join('\n')
      }
      if (o.step === 1) (formShown = ''), (translated = opts.advSpeed ? translated : ''), (later = opts.advSpeed ? later : null), (shownPs = new Set()), (seen = new Set()), (checked = false), (acted = false), (refusals = 0), (hedges = 0), (plans = 0), (shorts = 0), (boxOwed = false), (boxBacks = 0), (readPages = new Set()), (wholeRead = false), (opened = new Set()), (listed = new Set()), (passaged = new Set()), (parasShown = new Map()), (anchored = new Set())
      if (opts.advForm && o.lastResults) boxOwed = /Not done: that is the box F\d+|Couldn't set F\d+/.test(o.lastResults) || (boxOwed && !/→ now F\d+/.test(o.lastResults))
      if (opts.ground) for (const l of `${full}\n${o.lastResults ?? ''}`.split('\n')) if (l.trim().length > 2) seen.add(l.trim())
      const view = opts.focus ? focusView(full, `${o.task} ${messages.at(-1)?.role === 'assistant' ? messages.at(-1)!.content : ''}`, opts.focus) : full
      const lines = view.split('\n')
      const header = `<page url="${o.url}" title="${o.title}"${o.shot ? '' : ' screenshot="none"'}>`
      let page = `${header}\n${o.hiddenAbove ? `(${o.hiddenAbove} more lines above; scroll up to see them)\n` : ''}${view}${o.hiddenBelow ? `\n(${o.hiddenBelow} more lines below; scroll down to see them)` : ''}\n</page>`
      if (opts.diffs !== false && o.step > 1 && o.url === lastUrl) {
        // advRowCtx: a changed cell comes with its whole row (an edited row's other cells say whose it is)
        const changed = opts.advRowCtx ? withRows(lines, lastLines) : lines.filter((l) => !lastLines.has(l))
        if (changed.length < lines.length * 0.5) page = `${header} (the same page: ${changed.length ? 'only the lines that changed' : 'nothing changed'}; ${lines.length - changed.length} lines are as before)\n${changed.join('\n')}\n</page>`
      }
      // exec: a new page's data tables are listed with it, so a table is read whole, not scrolled through
      if (opts.exec && !listed.has(o.url)) {
        if (!(opts.blindStart && o.step === 1)) listed.add(o.url)
        const list = String(await capped(o.session.page.evaluate(`${TABLES}(0, '')`)).catch(() => ''))
        const kept = list.split('\n').filter((l) => /^table \d/.test(l) && !/: [0-4] rows;|columns: (show |hide )?vte\b/.test(l)).slice(0, 8)
        if (kept.length) {
          page += `\n<tables>This page has data tables; table N reads one whole, table N "word" only its rows with that word:\n${kept.join('\n')}</tables>`
          // the table that matches the task best comes with the page: whole when it is short, else
          // its rows that match the task (the model reads it without asking, or scrolling)
          const want = new Set(words(o.task).filter((w) => w.length > 3))
          let best = { score: 1, n: 0, text: '' }
          for (const l of kept) {
            const n = Number(l.match(/^table (\d+)/)![1])
            // advRowsAll: every row (TABLES stops at 7,000 characters, so a long table's later rows never competed)
            const text = String(await capped(o.session.page.evaluate(`${opts.advRowsAll ? TABLES_ALL : TABLES}(${n}, '')`)).catch(() => ''))
            const score = new Set(words(text).filter((w) => want.has(w))).size
            if (score > best.score) best = { score, n, text }
          }
          // advDedupRows: a table already in the view as text rows (advFoldTables) isn't sent again
          const asText = view.split('\n').filter((l) => /^\s*\| /.test(l)).length
          if (best.n && opts.advDedupRows && asText > best.text.split('\n').length - 1) best.n = 0
          if (best.n) {
            const [head, ...rows] = best.text.split('\n')
            const body = best.text.length <= 4500 ? rows : opts.advRowsAll ? bestRows(rows, o.task, 15) : bestLines(rows, o.task, 15).filter((r) => rows.includes(r))
            page += `\n<table_rows>${head.replace(/:$/, '')}${body.length < rows.length ? `, the ${body.length} rows that best match the task (table ${best.n} "word" finds others)` : ''}:\n${capText(body.join('\n'), opts.advLean ? 800 : 1e9)}</table_rows>`
          }
        }
      }
      // ground: a long document (far more text than the view holds) comes with its paragraphs that
      // best match the task, found over its whole text (numbers match across languages: "Article 15"
      // finds "§ 15"), each with the paragraph after it
      if (opts.ground && !passaged.has(o.url) && !(opts.blindStart && o.step === 1)) {
        passaged.add(o.url)
        const text = String(await capped(o.session.page.evaluate(() => document.body.innerText)).catch(() => ''))
        // advFind: any page with more text than the view holds (a 250-country list is 18k), and short
        // lines too ("Norway", "425 Too Early"), each with the lines after it (its values)
        if (opts.advFind ? text.length > 1.5 * view.length && text.length > 4000 : text.length > 3 * view.length && text.length > 20_000) {
          const all = text.split(/\n+/).map((p) => p.trim()).filter(Boolean)
          const paras = opts.advFind ? all.map((p, i) => (p.length < 60 ? all.slice(i, i + 4).join(' · ') : p)).filter((p) => p.length > 8) : all.filter((p) => p.length > 20)
          // only what the view doesn't already show
          const shown = view.toLowerCase()
          const hits = bestLines(paras.filter((p) => !shown.includes(p.slice(0, 60).toLowerCase())), `${o.task} ${translated}`, 3)
          if (hits.length) page += `\n<passages>The page's full text is long (${Math.round(text.length / 1000)}k characters); these paragraphs not shown above best match the task:\n${hits.map((h) => h.slice(0, 450)).join('\n')}</passages>`
          parasShown.set(o.url, new Set(hits))
        }
        // advHidden: text the page holds but hides (closed tabs, accordions, "read more"): its paragraphs that
        // best match the task, which clicking a heading may not reveal to the snapshot
        if (opts.advHidden) {
          const hidden = (await capped(o.session.page.evaluate(HIDDEN_TEXT)).catch(() => [])) as string[]
          const hits = bestLines(hidden.filter((p) => !text.includes(p.slice(0, 80))), `${o.task} ${translated}`, 3)
          if (hits.length) page += `\n<hidden_text>The page also holds text it doesn't show (closed tabs or sections); its paragraphs that best match the task:\n${capText(hits.map((h) => h.slice(0, 450)).join('\n'), opts.advLean ? 600 : 1e9)}</hidden_text>`
        }
      }
      // advScrollRead: a scroll on a lookup's page comes with the page's next best paragraphs for the task (a scroll
      // step showed one more screen; in the set 10 runs reading the same page took 43% of the time)
      else if (opts.advScrollRead && isQuestion(o.task) && /"type":"(scroll|find)"/.test(lastSig)) {
        const text = String(await capped(o.session.page.evaluate(() => document.body.innerText)).catch(() => ''))
        const all = text.split(/\n+/).map((p) => p.trim()).filter(Boolean)
        const paras = all.map((p, i) => (p.length < 60 ? all.slice(i, i + 4).join(' · ') : p)).filter((p) => p.length > 8)
        const had = parasShown.get(o.url) ?? new Set<string>()
        const shown = view.toLowerCase()
        const hits = bestLines(paras.filter((p) => !had.has(p) && !shown.includes(p.slice(0, 60).toLowerCase())), `${o.task} ${translated}`, 5)
        for (const h of hits) had.add(h)
        parasShown.set(o.url, had)
        if (hits.length) page += `\n<passages>More of this page's text that best matches the task, not shown before:\n${hits.map((h) => h.slice(0, 450)).join('\n')}</passages>`
      }
      // fast: an address with an #anchor (a link into a long page) comes with the text of that
      // section, which the view, cut to the task's words, may have left out
      const frag = o.url.split('#')[1]
      if (opts.fast && frag && !anchored.has(o.url)) {
        anchored.add(o.url)
        const sec = String(await capped(o.session.page.evaluate((id) => {
          const el = document.getElementById(decodeURIComponent(id)) ?? document.getElementsByName(decodeURIComponent(id))[0]
          if (!el) return ''
          const box = el.closest('dl, section, li, tr') ?? el.parentElement
          return ((box as HTMLElement | null)?.innerText ?? '').trim().slice(0, 2000)
        }, frag)).catch(() => ''))
        if (sec) page += `\n<section id="${frag}">The part of the page the address points to:\n${sec}</section>`
      }
      // advForm: a page with a form comes with its fields as code reads them (labels the page never gave
      // its boxes, a slider's range, a date input), each set by fill "Label" "value"; shown again when it changes
      if (opts.advForm) {
        const fs = (await capped(fields(o.session.page)).catch(() => [])).filter((f) => f.kind !== 'file')
        const v = fs.length >= 2 ? fieldsView(fs.slice(0, 40)) : ''
        // advPlanFill: plan, then execute. One call maps the task to fills over every field, code sets each and
        // reads it back, and the loop only gets what is left (set 27: the driver set what the model named
        // right, the model losing its way in raw clicks between fills)
        if (opts.advPlanFill && planFilled !== o.task && !(opts.blindStart && o.step === 1) && !isQuestion(o.task) && fs.some((f) => /^(widget|widgets|tags|combo|combos|select|multiselect|text|radio|checkbox)$/.test(f.kind))) {
          planFilled = o.task
          const view = fieldsView(fs.slice(0, 150))
          const reply = await chat({ ...opts, maxTokens: 1200 }, [{ role: 'system', content: 'You map a task to the form fields that carry it out. Reply with only a JSON array of ["F<number>", "value"] pairs, one for each field the task changes, in the task\'s order. A box holding several items takes its changes with + and - before each item, e.g. ["F7", "+Paris, +Rome, -Oslo"] adds Paris and Rome and removes Oslo. Example reply: [["F2", "Japan"], ["F7", "+Paris, -Oslo"]]. Pick each field by its label and the section it is under. A field the task does not name is left out. If no field fits a change, leave it out.' }, { role: 'user', content: `TASK: ${o.task}\n\nFIELDS:\n${view}` }], u).catch(() => '')
          let plan: [string, string][] = []
          try { plan = (JSON.parse((reply.match(/\[[\s\S]*\]/) ?? ['[]'])[0]) as unknown[]).filter((x): x is [string, string] => Array.isArray(x) && typeof x[0] === 'string' && typeof x[1] === 'string').slice(0, 12) } catch { plan = [] }
          // "+add X" / "-remove X" written out in words is "+X" / "-X"
          plan = plan.map(([id, val]) => [id.replace(/^\s*(F\d+).*$/i, '$1'), val.replace(/([+-])\s*(add|remove|delete)\s+/gi, '$1')])
          // a list of changes only goes to a box holding several items: typed into a search box it is garbage
          // (Smart: "+Bottom, -America" typed into "Search demos"); a single pick loses its "+"
          plan = plan.flatMap(([id, val]): [string, string][] => {
            const k = fs.find((f) => `F${f.id}` === id)?.kind ?? ''
            if (/^(widgets|combos|tags|multiselect)$/.test(k) || !/^\s*[+-]/.test(val)) return [[id, val]]
            const adds = val.split(/\s*,\s*/).filter((x) => x.startsWith('+')).map((x) => x.slice(1).trim())
            return k !== 'text' && adds.length === 1 ? [[id, adds[0]]] : []
          })
          const done: string[] = []
          for (const [id, val] of plan) {
            const r = await capped(setField(o.session.page, await capped(fields(o.session.page)).catch(() => []), id, val, async () => ({ ok: false })), 60_000).catch((e) => ({ ok: false, note: String(e).slice(0, 120) }))
            done.push(`fill "${id}" "${val}": ${r.ok ? 'done, ' + r.note : 'NOT done: ' + r.note}`)
            if (!r.ok) ((o.session as unknown as { refusedBoxes?: Set<string> }).refusedBoxes ??= new Set()).add(`${o.session.page.url()}#*`)
          }
          if (done.length) page += `\n<filled>Code already ran these fills for the task (check each; redo only what is NOT done, by fill or by clicking, then finish):\n${done.join('\n')}</filled>`
          if (process.env.PLAN_LOG) appendFileSync(process.env.PLAN_LOG, JSON.stringify({ task: o.task.slice(0, 80), kinds: [...new Set(fs.map((f) => f.kind))], reply: reply.slice(0, 400), plan, done }) + '\n')
          const fs2 = done.length ? (await capped(fields(o.session.page)).catch(() => [])).filter((f) => f.kind !== 'file') : fs
          const v2 = fs2.length >= 2 ? fieldsView(fs2.slice(0, 40)) : ''
          if (v2) page = page.replace(/\n?$/, '') + `\n<form>The page's form fields now (set each with fill "its label" "value", or fill "F3" "value"):\n${v2}</form>`
          formShown = v2
        }
        if (v && v !== formShown) page += `\n<form>The page's form fields (set each with fill "its label" "value", or fill "F3" "value"; a radio or select takes one of its choices, a checkbox yes or no, a slider a number, a date any date):\n${v}</form>`
        formShown = v
      }
      moved = o.url !== lastUrl || lines.filter((l) => !lastLines.has(l)).length > 3
      lastUrl = o.url
      lastLines = new Set(lines)
      // advCrawl: a question (no form to fill) starts with the site's passages that best match it, found by
      // code fetching the site's pages over HTTP, with their addresses: reading instead of navigating
      let found = ''
      if (opts.advCrawl && o.step === 1 && isQuestion(o.task)) {
        // advCrawlX: the crawl starts from the links the browser rendered (a page built by scripts has none in
        // its HTML), and a site in another language is searched with the task's words translated by the model
        const seed = opts.advCrawlX ? ((await capped(o.session.page.evaluate(() => [...document.links].slice(0, 400).map((a) => ({ href: a.href, text: (a.textContent ?? '').trim().slice(0, 80) })))).catch(() => [])) as { href: string; text: string }[]) : []
        const translate = translator(o.task, u)
        // advCrawlBg: the first 6 s of the crawl for this step, the crawl going on to 20 s (and 80 pages) for a
        // later step, so a page the first 6 s didn't reach can still be shown
        const crawlOpts = { k: 8, ...(opts.advCrawlX ? { seed, translate } : {}) }
        let ps: { url: string; text: string }[]
        if (opts.advSpeed && pre && pre.task === o.task) {
          pre.giveSeed(seed)
          ps = await pre.early
          pre = null
        } else if (opts.advCrawlBg) {
          let first!: (v: { url: string; text: string }[]) => void
          const early = new Promise<{ url: string; text: string }[]>((r) => (first = r))
          later = siteSearch(o.start, o.sites, o.task, { ...crawlOpts, budget: 20_000, max: 80, early: { at: 6000, then: first } }).catch(() => [])
          ps = await Promise.race([early, later])
        } else ps = await siteSearch(o.start, o.sites, o.task, { ...crawlOpts, budget: 6000 }).catch(() => [])
        for (const q of ps) shownPs.add(q.text)
        // what code read off the site counts as seen (the answer check accepts it as evidence)
        if (opts.ground) for (const q of ps) for (const l of q.text.split(' · ')) if (l.trim().length > 2) seen.add(l.trim())
        if (ps.length) found = `<site_search>Code searched the site's pages for the task; the passages that best match it, each with its page's address (they may not hold the answer; navigate to an address to read the page around a passage):\n${ps.map((p) => `[${p.url}] ${p.text.slice(0, 400)}`).join('\n')}</site_search>`
      }
      // advCrawlBg: once the longer crawl is done, its best passages not shown yet, once
      if (opts.advCrawlBg && later && o.step > 1) {
        const done = await Promise.race([later, new Promise<null>((r) => setTimeout(() => r(null), 0))])
        if (done) {
          later = null
          const fresh = done.filter((q) => !shownPs.has(q.text)).slice(0, 5)
          if (opts.ground) for (const q of fresh) for (const l of q.text.split(' · ')) if (l.trim().length > 2) seen.add(l.trim())
          if (fresh.length) page += `\n<site_search>The site search read more pages; its best passages not shown before, each with its page's address:\n${fresh.map((q) => `[${q.url}] ${q.text.slice(0, 400)}`).join('\n')}</site_search>`
        }
      }
      // advReader: a lookup's new page is read by a short call of its own (the task and the page's paragraphs that best match
      // it, no conversation) that finishes the task when they state every fact; a number it gives must be in them. In the
      // logs the long conversation said the page held the answer and went on clicking
      if (opts.advReader && o.step > 1 && moved && isQuestion(o.task)) {
        const text = String(await capped(o.session.page.evaluate(() => document.body.innerText)).catch(() => ''))
        // advReaderLong: a page read once is not read again when only its #section changed
        const key = `${o.url.split('#')[0]} ${text.length}`
        if (!(opts.advReaderLong && readPages.has(key))) {
          readPages.add(key)
          const all = text.split(/\n+/).map((p) => p.trim()).filter(Boolean)
          const paras = all.map((p, i) => (p.length < 60 ? all.slice(i, i + 4).join(' · ') : p)).filter((p) => p.length > 8)
          // advReaderWhole: a page up to 16k characters is read whole, a longer one by its 20 best passages; on the answer
          // pages of 71 solved lookups (sets 12–15) the reader answered 62 whole against 33 from 12 passages, 2 wrong against 6
          const whole = opts.advReaderWhole && text.length <= 16_000
          // advReaderLong: a longer page by its 30 best passages of up to 1,200 characters (400 cut facts from the long
          // paragraphs of netfilter.org's about page), 14,000 characters in all
          const long = (): string[] => { const out: string[] = []; let n = 0; for (const h of bestLines(paras, `${o.task} ${translated}`, 30, 1200)) { if (n + h.length > 14_000) break; out.push(h); n += h.length } return out }
          let hits = whole ? all : opts.advReaderLong ? long() : bestLines(paras, `${o.task} ${translated}`, opts.advReaderWhole ? 20 : 12).map((h) => h.slice(0, 400))
          const read = async (lines: string[]) => {
            const r0 = await chat({ model: opts.model, server: opts.server, maxTokens: opts.advReaderFacts ? 500 : 250 }, [{ role: 'system', content: opts.advReaderFacts ? READER3 : opts.advReader2 ? READER2 : READER }, { role: 'user', content: `<question>${o.task}</question>\n<page url="${o.url}">\n${lines.join('\n')}\n</page>` }], u)
            // advReaderFacts: a fact listed as MISSING is a NO, whatever the last line says; else the done line is the answer
            const r = opts.advReaderFacts ? (/:\s*MISSING\b/i.test(r0) ? 'NO' : (r0.match(/^\s*done\s+.*$/im)?.[0] ?? 'NO')) : r0
            const m = r.match(/^\s*done\s+["“]?([\s\S]+?)["”]?\s*$/i)
            const src = lines.join('\n')
            const nums = m ? (m[1].match(/\d[\d.,]*\d|\d/g) ?? []).map((n) => n.replace(/[.,]+$/, '')) : []
            // a number counts as on the page whatever its thousands separator: lnb.lt writes "18 000", the answer "18,000"
            const flat = (x: string) => x.replace(/(\d)[\s\u00a0\u202f.,'’](?=\d{3}(?!\d))/g, '$1')
            const ok = Boolean(m) && nums.every((n) => src.includes(n) || flat(src).includes(flat(n)))
            if (process.env.READER_LOG) appendFileSync(process.env.READER_LOG, JSON.stringify({ task: o.task.slice(0, 60), url: o.url, step: o.step, chars: src.length, reply: r0.slice(0, 800), grounded: ok }) + '\n')
            return { r, answer: ok && !(opts.advHedge && HEDGE.test(m![1])) && !(opts.advYears && fewYears(o.task, m![1])) ? m![1] : null }
          }
          let got = hits.length ? await read(hits) : null
          // advReaderLong: a long page (up to 40k characters, not the start page) whose passages didn't answer is read
          // whole, once a task: on garr.it's and mta.hu's 26k history pages only the whole text answered (about 26 s)
          if (opts.advReaderLong && !got?.answer && !whole && !wholeRead && text.length <= 40_000 && o.url.split('#')[0].replace(/\/$/, '') !== o.start.replace(/\/$/, '')) {
            wholeRead = true
            hits = all
            got = await read(hits)
          }
          if (got?.answer) {
            const d = parseCompact(`done "${got.answer.replace(/"/g, "'")}"`, o.memory)
            d.goal = `reader: done "${got.answer.slice(0, 100)}"`
            d.raw = got.r
            return d
          }
        }
      }
      const total = messages.reduce((a, m) => a + m.content.length, 0)
      // guards: a shorter conversation (its saved context is GPU memory, ~21.6 GB is the model's already)
      if (o.step === 1 || total > (opts.guards ? 40_000 : MAX_CHARS)) {
        messages = [
          { role: 'system', content: CHAT_INSTRUCTIONS + (opts.guards ? LABEL_RULE : '') + (opts.exec ? EXEC_NOTE : '') + (opts.advCheck ? CHECK_NOTE : '') + (opts.advEyes ? EYES_NOTE : '') },
          {
            role: 'user',
            content: [
              `<task>${o.task}</task>`,
              `<context>Today is ${new Date().toISOString().slice(0, 10)}. Allowed sites: ${o.sites.join(', ')}. The user does not need to approve steps.</context>`,
              o.history.length ? `<history>\n${o.history.join('\n')}\n</history>` : '',
              o.lastResults ? `<last_step_results>\n${o.lastResults}\n</last_step_results>` : '',
              `<step>${o.step} of at most ${o.maxSteps}</step>`,
              o.step === 1 ? found : '',
              o.step === 1 ? (opts.blindStart ? `<start_url>${o.url}</start_url>\nThe page isn't shown yet. If you know the address that has what the task needs, navigate there now; otherwise reply look and you get the page.` : page) : `${header}\n${view}\n</page>`,
            ].filter(Boolean).join('\n\n'),
          },
        ]
      } else {
        const warn = opts.guards && looping(o.history) ? '<warning>Your last three steps did the same thing and got you no further. Do something different now: another element, select an option, scroll, navigate, or finish with what you have.</warning>' : ''
        messages.push({ role: 'user', content: [`<last_step_results>\n${[...pending, o.lastResults].filter(Boolean).join('\n') || '(nothing)'}\n</last_step_results>`, warn, `<step>${o.step} of at most ${o.maxSteps}</step>`, page].filter(Boolean).join('\n\n') })
      }
      // guards: a reply is actions; 600 tokens stops one that repeats itself until it runs out of room
      // advStops: the server matches stop words as token sequences, and '<page ' is '<' 'page' ' ' while
      // the model writes '<' 'page' ' url': it never stops on it; these are the tags as the model writes them
      const replyOpts = opts.guards ? { ...opts, maxTokens: opts.maxTokens ?? 600, ...(opts.advStops ? { stop: ADV_STOPS } : opts.fast ? { stop: ['<page ', '<last_step_results>', '</page>'] } : {}) } : opts
      if (process.env.DUMP_CHAT) writeFileSync(`${process.env.DUMP_CHAT}-${o.step}.json`, JSON.stringify(messages, null, 1))
      // reply "the answer" is how the model sometimes finishes (9 times in the adv10–15 runs, each then lost): a done
      let text = (await chat(replyOpts, messages, u)).replace(/^(\s*)reply\s+(["“])/im, '$1done $2')
      messages.push({ role: 'assistant', content: text })
      // the blind first reply may only go somewhere: anything else (a ref it can't have seen) is a look
      // advBlindSelf: a blind reply that navigates to the page it is already on is a look (no reload, no extra step)
      const toSelf = opts.advBlindSelf && o.step === 1 && /^\s*navigate\s+(\S+)\s*$/i.test(text) && text.trim().split(/\s+/)[1].replace(/\/$/, '').split('#')[0] === o.url.replace(/\/$/, '').split('#')[0]
      if (opts.blindStart && o.step === 1 && (toSelf || !/^\s*navigate\s+\S+\s*$/i.test(text))) {
        if (!/^\s*look\s*$/i.test(text)) messages[messages.length - 1].content = 'look'
        messages.push({ role: 'user', content: page })
        text = await chat(replyOpts, messages, u)
        messages.push({ role: 'assistant', content: text })
      }
      // advDoneVote: a done stands only when three more samples of this step finish too (a lone done is often early);
      // otherwise the step takes the actions most samples chose, twice a task at most
      if (opts.advDoneVote && votes < 2 && isDone(text)) {
        votes++
        const alts = await sample(3, u, replyOpts)
        const acts = alts.filter((a) => !isDone(a) && STEP_ACTS.test(a) && !bad.has(sigOf(a, o)))
        appendFileSync(UNSTUCK_LOG(), JSON.stringify({ kind: 'vote', task: o.task.slice(0, 60), step: o.step, done: text.slice(0, 200), alts: alts.map((a) => a.slice(0, 200)), kept: !acts.length }) + '\n')
        if (acts.length) (text = mostCommon(acts, o)), (messages[messages.length - 1].content = text)
      }
      let refused = ''
      // ground: a done after actions in the same reply waits for their result: the actions run, and
      // the model finishes on the next step, having seen the page they left (and the check below)
      const ACTS = opts.advCheck ? /^\s*(click|fill|type|select|press|navigate|back|scroll|collect|table|find|look|check|uncheck)\b/im : /^\s*(click|fill|type|select|press|navigate|back|scroll|collect|table|find|look)\b/im
      if (opts.ground && /^\s*done\s/im.test(text) && ACTS.test(text)) {
        text = text.replace(/^\s*done\s[\s\S]*$/im, '')
        refused = 'Your done waits until you have seen what these actions did.'
      } else if (opts.ground && /^\s*done\s/im.test(text)) {
        const answer = text.match(/^\s*done\s+(.*)$/im)![1]
        // a done that says it changed the page when nothing has: refused, twice at most
        const claims = !acted && /\b(fill|set|select|tick|add|edit|submit|enter|type|choose|expand|delete|remove|click)\b/i.test(o.task) && /\b(set|filled|selected|ticked|checked|clicked|submitted|added|edited|changed|entered|typed)\b/i.test(answer)
        // a label the task quotes that is closed on the page: what it holds isn't shown yet
        const closed = closedLabel(o.task, o.page)
        let msg = ''
        const refuse = claims && refusals < 2
        if (refuse) (refusals++, (msg = '<check>Nothing has been done on the page yet: no click, type or select has run in this task. Do what the task asks first, then finish.</check>'))
        else if (closed && !opened.has(closed.ref)) opened.add(closed.ref), (msg = `<check>"${closed.name}", the label the task names, is closed on the page, so what it says isn't shown. Open it first: click ${closed.ref}.</check>`)
        // advHedge: a lookup's answer that says a fact is missing goes back once, to look for it
        else if (opts.advHedge && isQuestion(o.task) && HEDGE.test(answer) && hedges < 1 && o.step < o.maxSteps - 2) hedges++, (msg = '<check>Your answer says a fact the task asks for is missing. Look for it before you finish: further down this page, a section or tab to open, or another page of this site. Finish once you have every fact, or once you have looked and the site does not give it.</check>')
        // advForm: a done right after a widget click was refused, with no box set since (widgets set: the model
        // read the refusal, waited, and said it had chosen them all)
        else if (opts.advForm && boxOwed && boxBacks < 2 && o.step < o.maxSteps - 1) boxBacks++, (msg = '<check>Not every box is set: a click in a box was refused or a fill could not set it, and no fill has set it since (see the last results). Set each box the task names with fill "F…" "value" (the F numbers are in the page\'s form fields), then finish.</check>')
        // advPlan: a done that says what the model will do next isn't an answer (set 18, ju.edu.jo: "I will click it")
        else if (opts.advPlan && isQuestion(o.task) && PLAN.test(answer) && plans < 2 && o.step < o.maxSteps - 1) plans++, (msg = '<check>That is a plan, not an answer. Do it now, and finish only with the facts the task asks for.</check>')
        // advYears: an answer with fewer years than the task asks years and dates goes back once (bnc.cat, set 18: 1 of 4)
        else if (opts.advYears && isQuestion(o.task) && fewYears(o.task, answer) && shorts < 1 && o.step < o.maxSteps - 2) shorts++, (msg = '<check>The task asks for more years or dates than your answer gives. Find the missing ones (further down this page, or on another page of this site) and finish with every fact.</check>')
        else if (!checked && opts.trust && grounded(answer, seen)) checked = true
        else if (!checked && opts.noCheck) checked = true
        // advNoCheckQ: on lookups (adv10–14, 161 checks) the check fixed 3 answers, broke 2 and kept 21 wrong ones, for ~9 s
        // a task; it stays for a list built from collected items
        else if (!checked && opts.advNoCheckQ && isQuestion(o.task) && !((o.session as unknown as { collected?: unknown[] }).collected ?? []).length) checked = true
        // advCheckGate: in 401 logged checks, the only answers it set right were lists built from collected items
        // (6 of 326; it also turned one right list wrong); every other check cost a call and changed nothing
        else if (!checked && opts.advCheckGate && !((o.session as unknown as { collected?: unknown[] }).collected ?? []).length) checked = true
        else if (!checked) {
          checked = true
          checking = answer
          // the items collected that match the task (not the answer: the ones the answer left out too)
          const rows = [...new Set(((o.session as unknown as { collected?: unknown[] }).collected ?? []).map((r) => JSON.stringify(r).slice(0, 400)))]
          const items = rows.length ? `\nThe collected items that best match the task (${rows.length} collected in all):\n${bestLines(rows, o.task, 20).filter((l) => rows.includes(l)).join('\n')}` : ''
          msg = `<check>Before you finish: these are the lines of the pages you saw this task that best match your answer. Check every fact in your answer against them, word for word: the right person, row, column, date (born or died); for a list, that it has every item the task asks for and no others. ${opts.advSpeed ? 'Reply just ok if they support it' : 'Reply the same done line if they support it'}, a corrected done line if they don't, or actions to find what is missing.\n${bestLines([...seen], `${answer} ${o.task}`, 14).join('\n')}${items}</check>`
        }
        if (msg) {
          messages.push({ role: 'user', content: msg })
          text = await chat(replyOpts, messages, u)
          messages.push({ role: 'assistant', content: text })
          // advSpeed: "ok" keeps the answer the check was asked about
          if (opts.advSpeed && checking && /^\W*ok\W*$/i.test(text)) (text = `done ${checking}`), (messages[messages.length - 1].content = text)
          if (checking) appendFileSync(CHECK_LOG(), JSON.stringify({ task: o.task.slice(0, 80), brain: opts.name, before: checking, after: text.slice(0, 600) }) + '\n')
          checking = ''
        }
        if (refuse && /^\s*done\s/im.test(text) && !ACTS.test(text)) {
          text = text.replace(/^\s*done\s.*$/gim, '')
          refused = 'Your done was not accepted: nothing has been done on the page yet.'
        }
      }
      // names to refs (or to a point on the screenshot)
      const notes: string[] = (pending = [])
      if (refused) notes.push(refused)
      // ground: an address on a site this run doesn't allow is left out, not tried (it is blocked)
      if (opts.ground)
        text = text.replace(/^\s*navigate\s+(\S+)\s*$/gim, (m, url) => {
          let host = ''
          try {
            host = new URL(url).hostname.replace(/^www\./, '')
          } catch {
            return m
          }
          if (o.sites.some((site) => host === site.replace(/^www\./, '') || host.endsWith(`.${site.replace(/^www\./, '')}`))) return m
          notes.push(`Left out navigate ${url}: this run only allows ${o.sites.join(', ')}. Find the page through the links on ${o.sites.join(', ')}, starting from ${o.start}.`)
          return ''
        })
      // ground: navigating to the page it is on, after other actions, reloads it and undoes them
      if (opts.ground && ACTS.test(text.replace(/^\s*navigate\b.*$/gim, '')))
        text = text.replace(/^\s*navigate\s+(\S+)\s*$/gim, (m, url) => (url.replace(/\/$/, '') === o.url.replace(/\/$/, '') ? (notes.push('Left out navigate to this same page: it would reload it and undo your other actions.'), '') : m))
      // ground: type with no ref, into the search box (or the only text field)
      if (opts.ground)
        text = text.replace(/^(\s*)type\s+(".*)$/gim, (m, ind, rest) => {
          const fields = [...o.session.targets.entries()].filter(([, t]) => /searchbox|combobox|textbox/.test(t.role))
          const pick = fields.find(([, t]) => t.role === 'searchbox') ?? fields.find(([, t]) => /search/i.test(t.name)) ?? (fields.length === 1 ? fields[0] : null)
          if (pick) return `${ind}type ${pick[0]} ${rest}`
          notes.push(`type needs the ref of the field to type into; this page has ${fields.length} fields.`)
          return ''
        })
      if (opts.advEyes) {
        text = text.replace(/^\s*click_at\s+\d+.*$/gim, () => (notes.push("click_at isn't available: you can't see the screen. Use click_on \"what it is and where\"."), ''))
        const ons = [...text.matchAll(/^(\s*)click_on\s+"((?:[^"\\]|\\.)*)"(.*)$/gim)]
        for (const m of ons) {
          const shot = await o.session.page.screenshot({ type: 'jpeg', quality: 70, timeout: 5000 }).catch(() => null)
          const pt = shot ? await eyes(shot, m[2]) : null
          if (!pt) notes.push(`Couldn't find "${m[2]}" on the screen.`)
          text = text.replace(m[0], pt ? `${m[1]}click_at ${pt[0]} ${pt[1]}${m[3]}` : '')
        }
      }
      const ocrHits: { name: string; line: string; x: number; y: number }[] = []
      const mapped = text.replace(/^(\s*)click\s+"((?:[^"\\]|\\.)*)"(?:\s+near\s+"((?:[^"\\]|\\.)*)")?(.*)$/gim, (_m, ind, name, near, rest) => {
        const ref = resolveName(o.session.targets, name, near ?? '')
        if (ref) return `${ind}click ${ref}${rest}`
        const pt = o.shot ? ocrFind(o.shot, name) : null
        if (pt) return (ocrHits.push({ name, line: `${ind}click_at ${pt[0]} ${pt[1]}${rest}`, x: pt[0], y: pt[1] }), `${ind}click_at ${pt[0]} ${pt[1]}${rest}`)
        notes.push(`No element named "${name}" on the page.`)
        return ''
      })
      // advEffect: a name found only on the screenshot is clicked only where a link or button holding those words is (on
      // riksbank.se the words were in the logo's image, and each click went back to the home page, 20 steps)
      let checkedText = mapped
      if (opts.advEffect)
        for (const h of ocrHits) {
          const ok = await capped(o.session.page.evaluate(([x, y, name]) => {
            const c = document.elementFromPoint(x, y)?.closest('a,button,[role=button],[role=link],[role=tab],[role=menuitem],summary')
            if (!c) return false
            const own = `${(c as HTMLElement).innerText ?? ''} ${c.getAttribute('aria-label') ?? ''} ${c.getAttribute('title') ?? ''}`.toLowerCase().replace(/\s+/g, ' ')
            const ws = name.toLowerCase().split(/\s+/).filter((w) => w.length > 2)
            return ws.length > 0 && ws.filter((w) => own.includes(w)).length >= Math.ceil(ws.length / 2)
          }, [h.x, h.y, h.name] as [number, number, string])).catch(() => false)
          if (!ok) (checkedText = checkedText.replace(h.line, '')), notes.push(`No link or button named "${h.name}" on the page (the words are there, but not as something to click).`)
        }
      const d = mendRefs(opts.advCheck ? parseWithChecks(checkedText, o.memory) : parseCompact(checkedText, o.memory), o.session.targets)
      // advLean: a model's wait is a second at most (code already waits for the page to settle)
      if (opts.advLean) for (const a of d.actions) if (a.type === 'wait') (a as { seconds?: number }).seconds = Math.min((a as { seconds?: number }).seconds ?? 1, 1)
      if (d.actions.some((a) => ['click', 'click_at', 'type', 'select', 'press', 'fill', 'check'].includes(a.type as string))) acted = true
      d.goal = text.split('\n').find((l) => l.trim())?.trim().slice(0, 120) ?? ''
      // advLoopStop: the fourth step running with the same actions ends the task (in the logs the warning
      // changed the next step 4 times in 36 and never got out of a loop)
      let sig = opts.advUnstuck ? named(d.actions, o.session.targets) : JSON.stringify(d.actions)
      // advUnstuck: actions that failed or changed nothing are not run again; four fresh samples of the step give
      // another (a warning alone doesn't move a small model off a repeat; CANDID 2026 resamples instead)
      if (opts.advUnstuck) {
        if (lastSig && /FAILED|had no effect/.test(o.lastResults)) bad.add(lastSig)
        if (d.actions.length && (bad.has(sig) || (looping(o.history) && sig === lastSig)) && unstucks < 4) {
          unstucks++
          const alts = await sample(4, u, replyOpts)
          const ok = alts.filter((a) => { const g = sigOf(a, o); return g !== '[]' && g !== sig && !bad.has(g) })
          appendFileSync(UNSTUCK_LOG(), JSON.stringify({ kind: 'unstuck', task: o.task.slice(0, 60), step: o.step, was: text.slice(0, 200), alts: alts.map((a) => a.slice(0, 200)), found: ok.length }) + '\n')
          if (ok.length) {
            const pick = mostCommon(ok, o)
            messages[messages.length - 1].content = pick
            const d2 = mendRefs(parseCompact(pick, o.memory), o.session.targets)
            d.actions = d2.actions
            d.goal = pick.split('\n').find((l) => l.trim())?.trim().slice(0, 120) ?? ''
            d.raw = pick
            sig = named(d.actions, o.session.targets)
          }
        }
      }
      if (opts.advLoopStop && looping(o.history) && sig === lastSig && !(opts.advFind && moved && d.actions.every((a) => a.type === 'scroll'))) d.actions = [{ type: 'done', success: false, summary: `Stopped: the same actions four steps running (${d.goal.slice(0, 80)}) got no further.` }]
      lastSig = sig
      // fast: a task that says every page of a list gets them all from one collect
      all = d.actions.some((a) => a.type === 'collect' && (a as { all?: boolean }).all) || Boolean(opts.fast && /\b(every|all)\b[^.]{0,25}\bpages?\b/i.test(o.task))
      only = (d.actions.find((a) => a.type === 'collect') as { filter?: string } | undefined)?.filter ?? ''
      return d
    },
    // advConsent: a cookie banner is closed by code before the snapshot
    prepare: opts.advConsent ? async (s) => void (await closeConsent(s.page)) : undefined,
    act: ex ? (s, actions, ops) => ex.act(s, actions, ops) : undefined,
    collect: opts.tools
      ? async (s) => {
          const r = await collect(s, all)
          if (only) r.rows = r.rows.filter((x) => JSON.stringify(x).toLowerCase().includes(only.toLowerCase()))
          const store = ((s as unknown as { collected?: unknown[] }).collected ??= [])
          store.push(...r.rows)
          if (!r.rows.length) return 'Found no list of items on this page.'
          return `Collected ${r.rows.length} items from ${r.how}, now in the results. First: ${JSON.stringify(r.rows.slice(0, 3)).slice(0, 600)}${r.rows.length > 3 ? ` … last: ${JSON.stringify(r.rows.at(-1)).slice(0, 200)}` : ''}`
        }
      : undefined,
    async extract(instruction, text, url, u) {
      if (opts.inlineExtract && messages.length > 2) {
        messages.push({ role: 'user', content: `<extract>${instruction}</extract>\nReply with what <extract> asks for, read from the page in the conversation (its latest version), as JSON only: an object, or an array of objects for a list, with short English keys, values copied exactly as the page shows them. Reply null if the page as you have it doesn't show it.` })
        const reply = (await chat({ ...opts, maxTokens: 4000 }, messages, u)).replace(/^```(json)?|```$/gm, '').trim()
        if (reply && !/^null\.?$/i.test(reply)) {
          messages.push({ role: 'assistant', content: reply })
          try {
            return JSON.parse(reply)
          } catch {
            return reply
          }
        }
        // the page as shown doesn't have it: the question leaves the conversation
        messages.pop()
      }
      const body = relevant(text, instruction, 8000)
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

// the page's paragraphs that are in the DOM but not shown (an ancestor is display:none, a closed <details>, a
// hidden tab), each block's own text
const HIDDEN_TEXT = `(() => {
  const out = []
  for (const el of document.body.querySelectorAll('p, li, dd, dt, td, h1, h2, h3, h4, h5, h6, blockquote, div')) {
    if (el.closest('script, style, noscript, svg, template')) continue
    if (el.tagName === 'DIV' && el.querySelector('p, li, dd, td, div, h1, h2, h3, h4, h5, h6')) continue
    if (el.checkVisibility ? el.checkVisibility() : el.offsetParent) continue
    const t = (el.textContent || '').replace(/\\s+/g, ' ').trim()
    if (t.length > 20) out.push(t.slice(0, 600))
    if (out.length > 3000) break
  }
  return out
})()`

// text cut at a line end within n characters
function capText(t: string, n: number): string {
  if (t.length <= n) return t
  const cut = t.lastIndexOf('\n', n)
  return t.slice(0, cut > n / 2 ? cut : n)
}
