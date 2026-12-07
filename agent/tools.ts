// Deterministic tools the hybrid brain hands work to, so the model decides what and code does it:
// - collect: the page's list of items, read from the site's own API when it has one (paging
//   through it), else from the page's repeated elements (scrolling a feed, following Next links)
// - relevant: the passages of a long page that matter to an instruction (BM25), so extract reads
//   2k tokens instead of 15k
import type { Session } from '../src/browser/session.ts'
import { settle } from '../src/browser/actions.ts'
import { callApi } from '../src/browser/actions.ts'
import { nextRequest, pagingState, recordsOf, type NetEntry } from '../src/browser/network.ts'

type Row = Record<string, unknown>

// a record's plain fields, one level of nesting flattened ("author.name"), long or odd values left out
function flat(r: Row, prefix = '', out: Row = {}, depth = 0): Row {
  for (const [k, v] of Object.entries(r)) {
    const key = prefix ? `${prefix}.${k}` : k
    if (v === null || v === undefined) continue
    if (typeof v === 'string') out[key] = v.length > 400 ? `${v.slice(0, 400)}…` : v
    else if (typeof v === 'number' || typeof v === 'boolean') out[key] = v
    else if (Array.isArray(v) && v.every((x) => typeof x === 'string' || typeof x === 'number')) out[key] = v.slice(0, 10).join(', ')
    else if (typeof v === 'object' && !Array.isArray(v) && depth < 1) flat(v as Row, key, out, depth + 1)
  }
  return out
}

// ---- from the API

async function fromApi(s: Session, maxPages: number): Promise<{ rows: Row[]; how: string } | null> {
  if (!s.net) return null
  const here = s.page.url()
  // the biggest list the page itself loaded (latest wins a tie: a feed's newest page)
  const lists = s.net.entries.filter((e) => e.list && e.list.length >= 3 && !e.byAgent && e.pageUrl.split('#')[0] === here.split('#')[0])
  if (!lists.length) return null
  const family = (e: NetEntry) => `${e.method} ${new URL(e.rawUrl).pathname} ${e.list!.path}`
  const best = lists.reduce((a, b) => (b.list!.length >= a.list!.length ? b : a))
  const same = lists.filter((e) => family(e) === family(best))
  const seen = new Set<string>()
  const rows: Row[] = []
  const take = (e: NetEntry) => {
    for (const r of recordsOf(e)) {
      const f = flat(r)
      const k = JSON.stringify(f)
      if (!seen.has(k)) seen.add(k), rows.push(f)
    }
  }
  same.forEach(take)
  // page on from the furthest page the page itself got to
  let last = same[same.length - 1]
  let pages = same.length
  while (pages < maxPages && pagingState(last, rows.length) !== 'done') {
    const req = nextRequest(last)
    if (!req) break
    const r = await callApi(s, req).catch(() => null)
    if (!r?.entry || !recordsOf(r.entry).length) break
    const before = rows.length
    take(r.entry)
    pages++
    last = r.entry
    if (rows.length === before) break
  }
  return { rows, how: `the site's API (${pages} page${pages > 1 ? 's' : ''})` }
}

// ---- from the page

// the largest group of same-looking siblings with real text: the results, not the menu
const ITEMS_SCRIPT = `(() => {
  const sig = (el) => el.tagName + '.' + [...el.classList].filter((c) => !/active|selected|odd|even|first|last|\\d/.test(c)).sort().join('.')
  let best = null
  for (const p of document.querySelectorAll('body *')) {
    if (p.children.length < 3) continue
    const groups = {}
    for (const k of p.children) (groups[sig(k)] = groups[sig(k)] || []).push(k)
    for (const els of Object.values(groups)) {
      if (els.length < 3) continue
      const texts = els.map((e) => (e.innerText || '').trim()).filter(Boolean)
      if (texts.length < 3) continue
      const avg = texts.reduce((a, t) => a + Math.min(t.length, 400), 0) / texts.length
      if (avg < 15) continue
      const score = texts.length * avg * (els.some((e) => e.querySelector('a[href]')) ? 1.3 : 1)
      if (!best || score > best.score) best = { score, els }
    }
  }
  if (!best) return []
  return best.els.map((e) => {
    const lines = [...new Set((e.innerText || '').split('\\n').map((l) => l.trim()).filter(Boolean))]
    const a = e.querySelector('a[href]')
    const titled = [...e.querySelectorAll('a[title]')].map((x) => x.getAttribute('title')).find((t) => t && t.length > 3)
    const row = { text: lines.join(' | ').slice(0, 600) }
    if (titled) row.title = titled
    if (a) row.url = a.href
    return row
  }).filter((r) => r.text)
})()`

const NEXT_SCRIPT = `(() => {
  const rel = document.querySelector('a[rel~="next"], link[rel~="next"]')
  if (rel && rel.href) return rel.href
  const words = /^(next|next page|›|»|→|>|далее|следующая|вперед|вперёд|suivant|weiter)\\b|^(next|›|»)/i
  for (const a of document.querySelectorAll('a[href]')) {
    const t = ((a.innerText || '') + ' ' + (a.getAttribute('aria-label') || '')).trim()
    if (words.test(t) || /(^|\\s)next(\\s|$)/i.test(a.className)) return a.href
  }
  return null
})()`

async function fromPage(s: Session, allPages: boolean, maxPages: number): Promise<{ rows: Row[]; how: string }> {
  const rows: Row[] = []
  const seen = new Set<string>()
  let pages = 0
  for (;;) {
    // a feed that loads more as it scrolls: scroll until it stops growing
    let height = 0
    for (let i = 0; i < 25; i++) {
      const h = (await s.page.evaluate('document.body.scrollHeight')) as number
      if (h === height) break
      height = h
      await s.page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
      await s.page.waitForTimeout(700)
    }
    const items = (await s.page.evaluate(ITEMS_SCRIPT)) as Row[]
    for (const r of items) {
      const k = String(r.text)
      if (!seen.has(k)) seen.add(k), rows.push(r)
    }
    pages++
    if (!allPages || pages >= maxPages) break
    const next = (await s.page.evaluate(NEXT_SCRIPT)) as string | null
    if (!next || next === s.page.url()) break
    await s.page.goto(next, { waitUntil: 'domcontentloaded', timeout: 30_000 })
    await settle(s)
  }
  return { rows, how: `the page (${pages} page${pages > 1 ? 's' : ''})` }
}

export async function collect(s: Session, allPages: boolean, maxPages = 30): Promise<{ rows: Row[]; how: string }> {
  // a feed with no Next link is one page that loads more as it scrolls: its API is paged through
  // even when only this page is wanted
  const feed = !(await s.page.evaluate(NEXT_SCRIPT).catch(() => null))
  const api = await fromApi(s, allPages || feed ? maxPages : 1).catch(() => null)
  // the API's list, unless it's much shorter than what the page shows (a side widget's call)
  const page = await fromPage(s, allPages, maxPages)
  if (api && api.rows.length >= Math.min(page.rows.length, 10)) return api
  return page
}

// ---- passages of a long page that answer an instruction (BM25 over paragraphs)

const words = (t: string) => t.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []

export function relevant(text: string, query: string, budget = 6000): string {
  if (text.length <= budget) return text
  const lines = text.split('\n').map((l) => l.trim()).filter(Boolean)
  // passages of about 300 characters, in page order
  const chunks: string[] = []
  let cur = ''
  for (const l of lines) {
    if (cur.length + l.length > 300 && cur) chunks.push(cur), (cur = '')
    cur += (cur ? '\n' : '') + l
  }
  if (cur) chunks.push(cur)
  const docs = chunks.map(words)
  const avg = docs.reduce((a, d) => a + d.length, 0) / docs.length
  const df = new Map<string, number>()
  for (const d of docs) for (const w of new Set(d)) df.set(w, (df.get(w) ?? 0) + 1)
  const q = [...new Set(words(query))]
  const score = docs.map((d) => {
    const tf = new Map<string, number>()
    for (const w of d) tf.set(w, (tf.get(w) ?? 0) + 1)
    return q.reduce((s, w) => {
      const f = tf.get(w) ?? 0
      if (!f) return s
      const idf = Math.log(1 + (docs.length - (df.get(w) ?? 0) + 0.5) / ((df.get(w) ?? 0) + 0.5))
      return s + (idf * f * 2.2) / (f + 1.2 * (0.25 + 0.75 * (d.length / avg)))
    }, 0)
  })
  // the best passages and their neighbours, back in page order, up to the budget
  const order = score.map((s, i) => [s, i] as const).sort((a, b) => b[0] - a[0])
  const keep = new Set<number>([0])
  let size = chunks[0].length
  for (const [, i] of order) {
    for (const j of [i, i + 1, i - 1]) {
      if (j < 0 || j >= chunks.length || keep.has(j)) continue
      if (size + chunks[j].length > budget) break
      keep.add(j)
      size += chunks[j].length
    }
    if (size >= budget * 0.95) break
  }
  return [...keep].sort((a, b) => a - b).map((i, k, arr) => (k > 0 && arr[k - 1] !== i - 1 ? '…\n' : '') + chunks[i]).join('\n')
}
