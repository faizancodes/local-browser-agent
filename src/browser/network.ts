import type { BrowserContext, Page, Response } from 'playwright'

// The site's own data requests, as the page makes them: the XHR and fetch calls to JSON and GraphQL
// APIs on the allowed sites. The agent sees each one's address, status and the shape of what came
// back (never cookies or auth headers), can read one, and can call such an address itself from
// inside the page; collect reads a list straight from these responses instead of the page text.
//
// Kept in memory for the run, capped, and redacted as it's recorded: secret-looking query
// parameters and JSON fields are replaced before anything is stored.

const MAX_ENTRIES = 150
const MAX_BODY = 2_000_000 // bytes of a response worth keeping
const BUDGET = 30_000_000 // bytes of responses one run keeps in memory
const LIST_MIN = 3 // an array this long, of objects, is a list of records

// requests the agent has no business reading: signing in, tokens, bot checks
const PRIVATE_PATH = /(^|\/)(login|logout|signin|sign-in|signup|sign-up|auth|oauth2?|token|tokens|session|sessions|password|passwd|otp|2fa|mfa|captcha|recaptcha|csrf|verify|challenge)(\/|$|\.|\?)/i
export const isPrivatePath = (path: string) => PRIVATE_PATH.test(path)

const SECRET_WORDS = new Set(['token', 'tokens', 'secret', 'secrets', 'password', 'passwd', 'pwd', 'apikey', 'signature', 'sig', 'auth', 'authorization', 'session', 'sessionid', 'sid', 'cookie', 'cookies', 'csrf', 'xsrf', 'nonce', 'otp', 'jwt', 'bearer', 'credential', 'credentials'])
// a field or parameter that holds a secret, by its words: accessToken, session_id, api_key, X-CSRF
// (not keywords, passengers or monkey)
function isSecretKey(k: string): boolean {
  const words = keyWords(k)
  if (words.some((w) => SECRET_WORDS.has(w) || BODY_SECRET_WORDS.has(w))) return true
  return (words.includes('key') || words.includes('keys')) && words.some((w) => ['api', 'access', 'secret', 'private', 'client', 'auth', 'signing'].includes(w))
}

// in an address, short names are secrets too: ?key=AIza… (an API key), ?code=… (a sign-in code)
function isSecretParam(k: string): boolean {
  return isSecretKey(k) || keyWords(k).some((w) => URL_SECRET_WORDS.has(w))
}

const keyWords = (k: string) => k.replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase().split(/[^a-z0-9]+/).filter(Boolean)
// secrets in a JSON body (not "code" or "key", which name products and items there)
const BODY_SECRET_WORDS = new Set(['pin', 'passcode', 'pwd', 'cvv', 'cvc', 'ssn', 'refresh', 'hmac', 'mfa', 'totp'])
const URL_SECRET_WORDS = new Set(['key', 'keys', 'code', 'pin', 'pass', 'hash', 'state'])
const PAGING_KEY = /^(total|total_?count|total_?elements|total_?results|total_?hits|hits_?total|count|has_?more|has_?next(_?page)?|more_?results|next|next_?page|next_?url|link_next|next_?cursor|next_?page_?token|next_?token|continuation(_?token)?|cursor|end_?cursor|page|number|last|pages|page_?count|offset|limit|size|per_?page|nb_?hits|nb_?pages|hits_?per_?page|total_?pages)$/i

export interface NetEntry {
  id: number
  method: string
  url: string // secret query values redacted
  status: number
  graphql?: { operation: string; mutation: boolean }
  reqBody?: string // redacted, trimmed
  body?: unknown // parsed JSON, redacted
  list?: { path: string; length: number; keys: string[] } // the main list of records in it
  paging?: Record<string, unknown> // total, has_more, next… beside the list
  step: number // the agent step when it was seen
  pageUrl: string
  byAgent?: boolean
  collected?: boolean
  headers: Record<string, string> // what the page sent (not cookies): to call the same API the same way
  // the request as sent, secrets and all: never shown to the model, only used to call the same API
  // again (a redacted api_key in what the agent sees is filled back in from here)
  rawUrl: string
  rawBody?: string
  size: number // what it takes in memory, roughly
}

export class NetLog {
  entries: NetEntry[] = []
  // numbered from a different place in each browser session, so a request number from before a
  // worker restart (still in the agent's history) can't point at a new, different request
  private next = 100 * (1 + Math.floor(Math.random() * 90)) + 1
  step = 0 // the step the agent is on, advanced when it's shown the log
  shownUpTo = 0

  constructor(
    private allowed: (host: string) => boolean,
    private currentPage: () => string = () => ''
  ) {}

  attach(context: BrowserContext) {
    context.on('response', (r) => void this.record(r).catch(() => {}))
  }

  private async record(r: Response) {
    const req = r.request()
    const type = req.resourceType()
    if (type !== 'xhr' && type !== 'fetch') return
    let u: URL
    try {
      u = new URL(r.url())
    } catch {
      return
    }
    if (!/^https?:$/.test(u.protocol) || !this.allowed(u.hostname.toLowerCase()) || PRIVATE_PATH.test(u.pathname)) return
    const ct = (r.headers()['content-type'] ?? '').toLowerCase()
    if (!/json|graphql|javascript|text\/plain/.test(ct)) return
    const len = Number(r.headers()['content-length'] ?? 0)
    if (len > MAX_BODY) return
    const text = await r.text().catch(() => '')
    if (!text || text.length > MAX_BODY || !/^\s*[[{]/.test(text)) return
    let json: unknown
    try {
      json = JSON.parse(text)
    } catch {
      return
    }
    const post = req.postData() ?? ''
    let graphql: NetEntry['graphql']
    if (post && /"query"\s*:/.test(post)) {
      try {
        const q = JSON.parse(post) as { query?: string; operationName?: string }
        const m = q.query?.match(/^\s*(query|mutation|subscription)\s*(\w+)?/)
        graphql = { operation: q.operationName ?? m?.[2] ?? 'anonymous', mutation: m?.[1] === 'mutation' }
      } catch {}
    }
    const headers: Record<string, string> = {}
    for (const [k, v] of Object.entries(await req.allHeaders().catch(() => ({}) as Record<string, string>)))
      if (!/^(cookie|host|content-length|connection|accept-encoding|origin|referer|sec-|user-agent)/i.test(k)) headers[k] = v
    const body = redact(json)
    // where the list is and its paging, from the response as sent (a cursor has to be sent back as
    // it came); the body kept, and everything shown, is redacted
    const found = mainList(json)
    if (found) found.list.keys = mainList(body)?.list.keys ?? found.list.keys
    // paging some APIs send only in headers: a total count, and the next page's link
    if (found) {
      const h = r.headers()
      const total = Number(h['x-total-count'] ?? h['x-total'] ?? NaN)
      if (Number.isFinite(total) && !Object.keys(found.paging).some((k) => TOTAL.test(k))) found.paging.total = total
      const next = (h['link'] ?? '').match(/<([^>]+)>\s*;\s*rel="?next"?/i)?.[1]
      if (next && !('link_next' in found.paging)) {
        try {
          found.paging.link_next = new URL(next, u).href
        } catch {}
      }
    }
    const e: NetEntry = {
      id: this.next++,
      method: req.method(),
      url: redactUrl(u),
      status: r.status(),
      ...(graphql ? { graphql } : {}),
      ...(post ? { reqBody: trim(redactText(post), 2000) } : {}),
      body,
      ...(found ? { list: found.list, paging: found.paging } : {}),
      step: this.step,
      pageUrl: safePageUrl(r, this.currentPage),
      headers,
      rawUrl: u.href,
      ...(post ? { rawBody: post } : {}),
      size: text.length * 2 + post.length,
    }
    this.entries.push(e)
    if (this.entries.length > MAX_ENTRIES) this.entries.splice(0, this.entries.length - MAX_ENTRIES)
    this.keepWithinBudget()
  }

  // Past the budget, the oldest bodies go first: those already collected or with no list in them
  // (their address and shape stay, for the agent's list), then whole entries
  private keepWithinBudget() {
    let total = this.entries.reduce((n, e) => n + e.size, 0)
    for (const e of this.entries) {
      if (total <= BUDGET) return
      if (e.body === undefined || (e.list && !e.collected)) continue
      total -= e.size
      e.body = undefined
      e.size = 0
    }
    while (total > BUDGET && this.entries.length > 1) total -= this.entries.shift()!.size
  }

  get(id: number) {
    return this.entries.find((e) => e.id === id)
  }

  // The requests since the agent last looked, newest last, for its <network> block
  sinceLastShown(max = 8): string[] {
    const fresh = this.entries.filter((e) => e.id > this.shownUpTo)
    if (fresh.length) this.shownUpTo = fresh.at(-1)!.id
    const lines = fresh.slice(-max).map(describe)
    if (fresh.length > max) lines.unshift(`(${fresh.length - max} earlier requests not shown)`)
    return lines
  }

  // the latest call the page made to this API (same host and path pattern, and method when given)
  private sameEndpoint(url: URL, method?: string): NetEntry | undefined {
    return [...this.entries].reverse().find((e) => {
      if (method && e.method !== method.toUpperCase()) return false
      try {
        const x = new URL(e.rawUrl)
        return x.host === url.host && template(x.pathname) === template(url.pathname)
      } catch {
        return false
      }
    })
  }

  // the headers the page used for this API with the same method (an Authorization header its own
  // code set, say), so a call the agent makes is made the same way; a header sent with a read is
  // never lent to a change
  headersFor(url: URL, method: string): Record<string, string> {
    return this.sameEndpoint(url, method)?.headers ?? {}
  }

  // the page sizes the page's own calls to this API asked for (limit=20, per_page=10)
  pageSizeFor(url: URL): Record<string, number> {
    const out: Record<string, number> = {}
    for (const e of this.entries) {
      try {
        const x = new URL(e.rawUrl)
        if (x.host !== url.host || template(x.pathname) !== template(url.pathname)) continue
        for (const [k, v] of x.searchParams) if (/^(limit|size|per_?page|page_?size|hits_?per_?page|first|count|rows|take|num)$/i.test(k) && Number.isFinite(Number(v))) out[k] = Math.max(out[k] ?? 0, Number(v))
      } catch {}
    }
    return out
  }

  // A call as the agent wrote it, from the redacted view it has, with the secrets put back from the
  // page's own call to the same API: "[redacted]" query values and JSON body values
  unredact(url: URL, body: string): { url: URL; body: string } {
    const same = this.sameEndpoint(url)
    if (!same) return { url, body }
    const out = new URL(url.href)
    const raw = new URL(same.rawUrl)
    for (const [k, v] of out.searchParams) if (v === REDACTED && raw.searchParams.has(k)) out.searchParams.set(k, raw.searchParams.get(k)!)
    let b = body
    if (body.includes(REDACTED) && same.rawBody) {
      try {
        b = JSON.stringify(fillFrom(JSON.parse(body), JSON.parse(same.rawBody)))
      } catch {}
    }
    return { url: out, body: b }
  }
}

// ---- what the agent is shown

export function describe(e: NetEntry): string {
  const what = e.graphql ? `GraphQL ${e.graphql.mutation ? 'mutation' : 'query'} ${e.graphql.operation}` : `${e.method} ${shortUrl(e.url)}`
  return `#${e.id} ${what} → ${e.status} · ${shape(e)}${e.byAgent ? ' (your request)' : ''}`
}

function shape(e: NetEntry): string {
  const show = (v: unknown) => (typeof v === 'string' ? redactString(v) : v)
  const parts: string[] = []
  if (e.list) parts.push(`${e.list.path || '(the list)'}: ${e.list.length} × {${e.list.keys.slice(0, 12).join(', ')}${e.list.keys.length > 12 ? ', …' : ''}}`)
  else if (e.body && typeof e.body === 'object') parts.push(`{${Object.keys(e.body as object).slice(0, 12).join(', ')}}`)
  const paging = Object.entries(e.paging ?? {}).map(([k, v]) => `${k} ${JSON.stringify(show(v))}`)
  if (paging.length) parts.push(paging.join(', '))
  return parts.join(' · ') || 'no JSON body'
}

const shortUrl = (url: string) => {
  try {
    const u = new URL(url)
    return `${u.pathname}${u.search}`.slice(0, 160)
  } catch {
    return url.slice(0, 160)
  }
}

// A request or response body, trimmed, for inspect_request
export function preview(e: NetEntry, part: 'response' | 'request', max = 1500): string {
  if (part === 'request') return e.reqBody ? trim(e.reqBody, max) : '(no request body)'
  return trim(JSON.stringify(e.body), max)
}

// ---- the list of records in a response

// arrays that sit beside the results rather than being them
const NOT_RESULTS = /^(facets?|aggregations?|aggs|filters?|refinements?|suggestions?|suggest|breadcrumbs?|related|recommendations?|ads|sponsored|navigation|nav|menu|tags|categories|errors?|warnings?)$/i
const ID_KEY = /^(id|_id|uuid|slug|key|objectid|sku|url|link|href|permalink|title|name)$/i

// The array of objects that holds the records a results page shows: scored by how many there are,
// how much each holds, and whether they look like items (an id, a title, a link), so a list of
// facets or suggestions doesn't win over the results
function mainList(body: unknown): { list: { path: string; length: number; keys: string[] }; paging: Record<string, unknown> } | null {
  let best: { path: string; arr: Record<string, unknown>[]; parent: unknown; score: number } | null = null
  const walk = (v: unknown, path: string, parent: unknown, depth: number) => {
    if (depth > 6 || v === null || typeof v !== 'object') return
    if (Array.isArray(v)) {
      let objs = v.filter((x) => x && typeof x === 'object' && !Array.isArray(x)) as Record<string, unknown>[]
      // GraphQL connections: {edges: [{node: {…}}]}
      if (objs.length && objs.every((o) => o.node && typeof o.node === 'object')) objs = objs.map((o) => o.node as Record<string, unknown>)
      if (objs.length >= LIST_MIN && objs.length >= v.length * 0.8) {
        const keys = new Set(objs.slice(0, 10).flatMap((o) => Object.keys(o)))
        // how record-like it is counts for more than how long it is (60 facet values of {value,
        // count} lose to 10 results of {id, name, price}); anything under facets or filters loses
        const beside = path.split('.').some((seg) => NOT_RESULTS.test(seg))
        const score = Math.sqrt(objs.length) * Math.min(keys.size, 10) * ([...keys].some((k) => ID_KEY.test(k)) ? 2 : 1) * (beside ? 0.1 : 1)
        if (!best || score > best.score) best = { path, arr: objs, parent, score }
      }
      return
    }
    for (const [k, x] of Object.entries(v as Record<string, unknown>)) walk(x, path ? `${path}.${k}` : k, v, depth + 1)
  }
  walk(body, '', null, 0)
  if (!best) return null
  const b = best as { path: string; arr: Record<string, unknown>[]; parent: unknown }
  const keys = [...new Set(b.arr.slice(0, 20).flatMap((o) => Object.keys(o)))]
  return { list: { path: b.path, length: b.arr.length, keys }, paging: pagingHints(body, b.path) }
}

// paging hints beside the list, above it and at the top ("total": 80, "has_more": true,
// "pageInfo": {…}, "meta": {…}, Elasticsearch's "total": {"value": 80})
function pagingHints(body: unknown, listPath: string): Record<string, unknown> {
  const paging: Record<string, unknown> = {}
  const parts = listPath ? listPath.split('.') : []
  const holders: unknown[] = [body]
  let cur: unknown = body
  for (const k of parts.slice(0, -1)) {
    cur = cur && typeof cur === 'object' ? (cur as Record<string, unknown>)[k] : undefined
    if (cur && typeof cur === 'object' && !Array.isArray(cur)) holders.push(cur)
  }
  const take = (k: string, v: unknown) => {
    if (!PAGING_KEY.test(k) || k in paging) return
    if (v === null || typeof v !== 'object') paging[k] = v
    else if (/^total/i.test(k) && typeof (v as { value?: unknown }).value === 'number') paging[k] = (v as { value: number }).value
  }
  for (const holder of holders.reverse()) {
    for (const [k, v] of Object.entries(holder as Record<string, unknown>)) {
      take(k, v)
      if (/^(page_?info|meta|pagination|paging|pager|links|_links|page)$/i.test(k) && v && typeof v === 'object' && !Array.isArray(v))
        for (const [k2, v2] of Object.entries(v as object)) take(k2, v2 && typeof v2 === 'object' && typeof (v2 as { href?: unknown }).href === 'string' ? (v2 as { href: string }).href : v2)
    }
  }
  return paging
}

export function recordsOf(e: NetEntry): Record<string, unknown>[] {
  return e.list ? recordsAt(e.body, e.list.path) : []
}

// The records at a list's place in a response, however few (a last page of 1 or 2, an empty one)
function recordsAt(body: unknown, path: string): Record<string, unknown>[] {
  const v = path ? path.split('.').reduce<unknown>((o, k) => (o && typeof o === 'object' ? (o as Record<string, unknown>)[k] : undefined), body) : body
  if (!Array.isArray(v)) return []
  const objs = v.filter((x) => x && typeof x === 'object' && !Array.isArray(x)) as Record<string, unknown>[]
  return objs.length && objs.every((o) => o.node && typeof o.node === 'object') ? objs.map((o) => o.node as Record<string, unknown>) : objs
}

// ---- paging: is there more, and how to ask for it

const HAS_MORE = /^(has_?more|has_?next(_?page)?|more_?results)$/i
const NEXT = /^(next|next_?page|next_?url|link_next|next_?cursor|next_?page_?token|next_?token|continuation(_?token)?|end_?cursor)$/i
const PAGES = /^(nb_?pages|total_?pages|page_?count|pages)$/i
const TOTAL = /^(total|total_?count|total_?elements|total_?results|total_?hits|nb_?hits|hits_?total)$/i

// More, done, or unknown: done only on evidence (the API says so, the pages or total are
// reached, or a page came back empty); no hints at all is unknown, not done
export function pagingState(e: NetEntry, seenSoFar: number, records = recordsOf(e).length): 'more' | 'done' | 'unknown' {
  const p = e.paging ?? {}
  if (e.list && records === 0) return 'done'
  for (const [k, v] of Object.entries(p)) if (HAS_MORE.test(k) && typeof v === 'boolean') return v ? 'more' : 'done'
  if (typeof p.last === 'boolean') return p.last ? 'done' : 'more' // Spring's page
  for (const [k, v] of Object.entries(p)) {
    if (!NEXT.test(k) || /^end_?cursor$/i.test(k)) continue
    return v === null || v === undefined || v === '' || v === false ? 'done' : 'more'
  }
  const pages = Object.entries(p).find(([k]) => PAGES.test(k))?.[1]
  const pageKey = 'page' in p ? 'page' : 'number' in p ? 'number' : null
  const page = pageKey ? Number(p[pageKey]) : NaN
  if (typeof pages === 'number' && Number.isFinite(page)) {
    // zero-based: Algolia's nbPages, Spring's number, or a page 0 seen
    const zero = 'nbPages' in p || pageKey === 'number' || page === 0
    return (zero ? page + 1 : page) < pages ? 'more' : 'done'
  }
  const total = Object.entries(p).find(([k]) => TOTAL.test(k))?.[1]
  if (typeof total === 'number') return total > seenSoFar ? 'more' : 'done'
  return 'unknown'
}

const PAGE_PARAM = /^(page|p|pg|page_?number|pagenum|page_?no|page_?index)$/i
const OFFSET_PARAM = /^(offset|skip)$/i
const MAYBE_OFFSET = /^(start|from)$/i // a price range too: an offset only when it looks like one
const CURSOR_PARAM = /^(cursor|after|page_?token|next_?token|continuation(_?token)?|starting_?after|search_?after)$/i
const SIZE_PARAM = /^(limit|size|per_?page|page_?size|hits_?per_?page|first|count|rows|take|num)$/i

// the value that asks for the next page: the API's own next cursor, never its echo of this one
function nextCursor(p: Record<string, unknown>): string | undefined {
  const order = [/^next_?cursor$/i, /^next_?page_?token$/i, /^next_?token$/i, /^continuation(_?token)?$/i, /^end_?cursor$/i]
  for (const re of order) {
    const hit = Object.entries(p).find(([k, v]) => re.test(k) && typeof v === 'string' && v)
    if (hit) return hit[1] as string
  }
  return undefined
}

// A paging field in an address or a body, and what it is. from/start count as an offset only
// when they start at 0 or the response echoes them; otherwise they're a filter (a price from 500).
function pagingField(o: Record<string, unknown>, echo: Record<string, unknown>): { key: string; kind: 'page' | 'offset' | 'cursor' } | null {
  const keys = Object.keys(o)
  const page = keys.find((k) => PAGE_PARAM.test(k) && Number.isFinite(Number(o[k])))
  if (page) return { key: page, kind: 'page' }
  const off = keys.find((k) => OFFSET_PARAM.test(k) && Number.isFinite(Number(o[k])))
  if (off) return { key: off, kind: 'offset' }
  const maybe = keys.find((k) => MAYBE_OFFSET.test(k) && Number.isFinite(Number(o[k])) && (Number(o[k]) === 0 || echo[k] !== undefined))
  if (maybe) return { key: maybe, kind: 'offset' }
  const cur = keys.find((k) => CURSOR_PARAM.test(k))
  if (cur) return { key: cur, kind: 'cursor' }
  return null
}

const isPagingKey = (k: string, o: Record<string, unknown>, echo: Record<string, unknown>) =>
  PAGE_PARAM.test(k) || OFFSET_PARAM.test(k) || CURSOR_PARAM.test(k) || SIZE_PARAM.test(k) || (MAYBE_OFFSET.test(k) && (Number(o[k]) === 0 || echo[k] !== undefined))

type Req = { method: string; url: string; body: string }

// the fields paging changed, written back; everything else (repeated parameters too) untouched
function applyChanges(q: URLSearchParams, before: Record<string, unknown>, after: Record<string, unknown>) {
  for (const k of Object.keys(before)) if (!(k in after)) q.delete(k)
  for (const [k, v] of Object.entries(after)) if (before[k] !== v) q.set(k, String(v))
}

// The request for the page after this one: the API's own next link when it gives one, else the
// same call with its page, offset or cursor moved on (in the address, a JSON or GraphQL body, or a
// query string inside the body). null when it can't tell how.
export function nextRequest(e: NetEntry): Req | null {
  const p = e.paging ?? {}
  const len = recordsOf(e).length || e.list?.length || 0
  // a next link: absolute, or relative to this call ("?page=2", "/api/items?page=2")
  const link = Object.entries(p).find(([k, v]) => /^(next|next_?page|next_?url|link_next)$/i.test(k) && typeof v === 'string' && /^(https?:\/\/|\/|\?)/.test(v))?.[1] as string | undefined
  if (link && e.method === 'GET') {
    try {
      const raw = new URL(e.rawUrl)
      const u = new URL(link, raw)
      // what the page sent that the link leaves out or that's redacted in it (an api key), from the
      // page's own call; paging comes from the link
      for (const [k, v] of u.searchParams) if (v === REDACTED && raw.searchParams.has(k)) u.searchParams.set(k, raw.searchParams.get(k)!)
      for (const [k, v] of raw.searchParams) if (!u.searchParams.has(k) && !isPagingKey(k, Object.fromEntries(raw.searchParams), p)) u.searchParams.append(k, v)
      return { method: 'GET', url: u.href, body: '' }
    } catch {}
  }
  const cursor = nextCursor(p) ?? (typeof p.next === 'string' && !/^(https?:\/\/|\/|\?)/.test(p.next) ? p.next : undefined)
  // one object's paging field moved on, in place
  const advance = (o: Record<string, unknown>): boolean => {
    const f = pagingField(o, p)
    if (f?.kind === 'page') return (o[f.key] = typeof o[f.key] === 'number' ? (o[f.key] as number) + 1 : String(Number(o[f.key]) + 1)), true
    if (f?.kind === 'offset') {
      const size = Number(Object.entries(o).find(([k]) => SIZE_PARAM.test(k))?.[1]) || len
      return (o[f.key] = typeof o[f.key] === 'number' ? (o[f.key] as number) + size : String(Number(o[f.key]) + size)), true
    }
    if (f?.kind === 'cursor' && cursor) return (o[f.key] = cursor), true
    // GraphQL connections ask for the first page with "first" and no "after"
    if (cursor && 'first' in o && !('after' in o)) return (o.after = cursor), true
    return false
  }
  if (e.rawBody && e.method !== 'GET') {
    try {
      const body = JSON.parse(e.rawBody) as Record<string, unknown>
      const vars = (body.variables && typeof body.variables === 'object' ? body.variables : body) as Record<string, unknown>
      if (advance(vars)) return { method: e.method, url: e.rawUrl, body: JSON.stringify(body) }
      if (typeof body.params === 'string') {
        const q = new URLSearchParams(body.params)
        const o = Object.fromEntries(q) as Record<string, unknown>
        const before = { ...o }
        if (advance(o)) {
          applyChanges(q, before, o)
          return { method: e.method, url: e.rawUrl, body: JSON.stringify({ ...body, params: q.toString() }) }
        }
      }
    } catch {}
    return null
  }
  const u = new URL(e.rawUrl)
  const o = Object.fromEntries(u.searchParams) as Record<string, unknown>
  const before = { ...o }
  if (!advance(o)) return null
  // only the paging field changes: repeated parameters (brand=a&brand=b) stay as they were
  applyChanges(u.searchParams, before, o)
  return { method: e.method, url: u.href, body: '' }
}

// ---- whether a call changes something on the site

// When it can't tell, it's a change: the agent's request action only reads.
// a GraphQL document with its strings and comments taken out, so a keyword inside them doesn't count
const stripGraphql = (q: string) =>
  q
    .replace(/"""[\s\S]*?"""/g, ' ')
    .replace(/"(?:[^"\\\n]|\\.)*"/g, ' ')
    .replace(/#[^\n]*/g, ' ')

// a mutation or subscription anywhere in it: after a brace, a comma (GraphQL's whitespace) or
// anything else, and in any of several operations
const changesInGraphql = (q: string) => /(^|[^\w$])(mutation|subscription)(?![\w$])/.test(stripGraphql(q))

// a document that is only queries (and fragments): what a read looks like
const readsOnly = (q: string) => {
  const t = stripGraphql(q).trim()
  return t.length > 0 && /^(\{|query\b|fragment\b)/.test(t) && !changesInGraphql(q)
}

// words in an address's path that mean the call does something, not just reads
const ACTION_WORDS = /(^|[/_.-])(delete|remove|destroy|unsubscribe|subscribe|logout|log-out|signout|sign-out|cancel|confirm|approve|reject|archive|revoke|disable|activate|deactivate|reset|send|submit|purchase|checkout|pay|payment|transfer)([/_.-]|$)/i

const GRAPHQL_PATH = /(^|\/)(graphql|gql)(\/|$)/i

export function isMutation(a: { method: string; url: string; body: string }): boolean {
  let path = ''
  let query = ''
  try {
    const u = new URL(a.url, 'https://x.invalid')
    path = decodeURIComponent(u.pathname)
    query = u.searchParams.get('query') ?? ''
  } catch {
    path = a.url
  }
  const method = a.method.toUpperCase()
  if (method === 'GET' || method === 'HEAD') {
    // a GraphQL operation in the address, or a path that names an action
    if (query && changesInGraphql(query)) return true
    return ACTION_WORDS.test(path)
  }
  if (method !== 'POST') return true
  // a POST reads only as a GraphQL query document: to a GraphQL address, or with the operation's
  // name or variables beside it. A persisted query (a hash, no text), a REST call with a "query"
  // field, or anything else is a change.
  let body: unknown
  try {
    body = JSON.parse(a.body)
  } catch {
    return true
  }
  const ops = Array.isArray(body) ? body : [body]
  if (!ops.length) return true
  return !ops.every((o) => {
    if (!o || typeof o !== 'object') return false
    const op = o as { query?: unknown; operationName?: unknown; variables?: unknown }
    const looksGraphql = GRAPHQL_PATH.test(path) || 'operationName' in op || 'variables' in op
    return looksGraphql && typeof op.query === 'string' && readsOnly(op.query)
  })
}

// ---- redaction

const REDACTED = '[redacted]'

// secrets back into a redacted JSON value, from the original at the same place
function fillFrom(v: unknown, raw: unknown): unknown {
  if (v === REDACTED) return raw
  if (Array.isArray(v)) return v.map((x, i) => fillFrom(x, Array.isArray(raw) ? raw[i] : undefined))
  if (v && typeof v === 'object') return Object.fromEntries(Object.entries(v as object).map(([k, x]) => [k, fillFrom(x, raw && typeof raw === 'object' ? (raw as Record<string, unknown>)[k] : undefined)]))
  return v
}

// A value that is a secret whatever its field is called: a JWT, a bearer token, a long random
// string (a key, a session id)
const JWT = /^eyJ[\w-]{5,}\.[\w-]{5,}\.[\w-]*$/
const BEARER = /^(bearer|basic|token)\s+\S{8,}$/i
const LONG_TOKEN = /^(?=[^\s]*\d)(?=[^\s]*[a-zA-Z])[A-Za-z0-9+/_=.-]{40,}$/
const secretValue = (v: string) => JWT.test(v) || BEARER.test(v) || (LONG_TOKEN.test(v) && !/^(https?:|\/|data:)/.test(v) && !/^\d{4}-\d{2}-\d{2}/.test(v))

// a link inside a value ("next": "/api/items?page=2&api_key=…") has its secret parts replaced too
function redactLink(v: string): string {
  if (!/^(https?:\/\/|\/|\?)\S*$/.test(v)) return v
  try {
    const abs = /^https?:/.test(v)
    const u = new URL(v, 'https://x.invalid')
    const out = redactUrl(u)
    if (out === u.href.replace(/#.*$/, '')) return v
    const x = new URL(out)
    return abs ? out : `${v.startsWith('?') ? '' : x.pathname}${x.search}`
  } catch {
    return v
  }
}

// A string as the model may see it
function redactString(v: string): string {
  return secretValue(v) ? REDACTED : redactLink(v)
}

// Everything under a secret field: its strings hidden; numbers and yes/no kept (a
// "password_protected": true or "tokens_used": 120 is information, not a secret)
function redactAll(v: unknown, depth = 0): unknown {
  if (typeof v === 'string') return REDACTED
  if (depth > 12 || v === null || typeof v !== 'object') return v
  if (Array.isArray(v)) return v.map((x) => redactAll(x, depth + 1))
  return Object.fromEntries(Object.entries(v as Record<string, unknown>).map(([k, x]) => [k, redactAll(x, depth + 1)]))
}

function redact(v: unknown, depth = 0): unknown {
  if (typeof v === 'string') return redactString(v)
  if (depth > 12 || v === null || typeof v !== 'object') return v
  if (Array.isArray(v)) return v.map((x) => redact(x, depth + 1))
  const out: Record<string, unknown> = {}
  for (const [k, x] of Object.entries(v as Record<string, unknown>)) out[k] = isSecretKey(k) ? redactAll(x, depth + 1) : redact(x, depth + 1)
  return out
}

// a JSON value, redacted and trimmed, for a note
export function redactedPreview(v: unknown, max: number): string {
  return trim(JSON.stringify(redact(v)) ?? '', max)
}

function redactText(s: string): string {
  try {
    return JSON.stringify(redact(JSON.parse(s)))
  } catch {
    // a form body: its fields by name
    if (/^[^=&\s]+=[^&]*(&[^=&\s]+=[^&]*)*$/.test(s.trim())) {
      const q = new URLSearchParams(s)
      for (const [k, v] of [...q]) if (isSecretParam(k) || secretValue(v)) q.set(k, REDACTED)
      return q.toString()
    }
    return s.replace(/((?:token|secret|password|key|sig|auth|session|csrf)[^=&"]*[=:]\s*"?)[^&",\s]+/gi, '$1[redacted]')
  }
}

// An address as the model may see it: secret parameters, and secret-looking path parts (a token in
// a reset link), replaced
export function redactUrl(u: URL): string {
  const x = new URL(u.href)
  for (const [k, v] of [...x.searchParams]) if (isSecretParam(k) || secretValue(v)) x.searchParams.set(k, REDACTED)
  x.pathname = x.pathname
    .split('/')
    .map((seg) => (secretValue(decodeURIComponent(seg)) ? REDACTED : seg))
    .join('/')
  x.hash = ''
  return x.href
}

// /api/units/5012 and /api/units/5013 are the same endpoint
const template = (path: string) => path.replace(/\/\d+(?=\/|$)/g, '/{id}').replace(/\/[0-9a-f]{8}-[0-9a-f-]{27,}(?=\/|$)/gi, '/{id}')

const trim = (s: string, n: number) => (s.length > n ? `${s.slice(0, n)}…` : s)

function safePageUrl(r: Response, fallback: () => string): string {
  try {
    return (r.frame().page() as Page).url()
  } catch {
    return fallback()
  }
}
