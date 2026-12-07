// Site search without the browser: the start site's pages fetched over HTTP, best-first by how well a
// link's words match the task, each cut into passages (a table row with its column names), and the
// passages that best match the task across all of them, with their addresses. The model then reads
// the answer instead of navigating to it.

const UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36'
const STOP = new Set('the a an and or of in on at to for from by with what which who when where how is are was were be been this that these those it its as do does did on according website site page'.split(' '))
// words, lightly stemmed so "released" finds "Release date" and "maintained" finds "maintenance"
const stem = (w: string) => (w.length > 5 ? w.replace(/(ations?|ances?|ences?|ments?|ings?|ed|es|s)$/, '') : w.length > 4 ? w.replace(/(ed|es|s)$/, '') : w)
export const words = (t: string) => (t.toLowerCase().match(/[\p{L}\p{N}][\p{L}\p{N}.'’-]*/gu) ?? []).map((w) => w.replace(/[.'’-]+$/, '')).filter((w) => w && !STOP.has(w)).map(stem)

export interface Passage { url: string; text: string }

// a page's text: scripts and styles out, a newline at every block, a table row as "col: value" cells
export function pageText(html: string): { lines: string[]; links: { href: string; text: string }[]; title: string; heads: Set<number> } {
  const title = (html.match(/<title[^>]*>([\s\S]*?)<\/title>/i)?.[1] ?? '').replace(/\s+/g, ' ').trim()
  const links: { href: string; text: string }[] = []
  for (const m of html.matchAll(/<a\b[^>]*href\s*=\s*["']([^"'#]+)[^"']*["'][^>]*>([\s\S]*?)<\/a>/gi)) links.push({ href: m[1], text: strip(m[2]) })
  // the source's own line breaks are spaces (a paragraph wrapped at 80 columns is one passage), except in <pre>
  const body = html.replace(/<(script|style|noscript|svg|head)\b[\s\S]*?<\/\1>/gi, ' ').replace(/<pre\b[\s\S]*?<\/pre>/gi, (m) => m.replace(/\n/g, '<br>')).replace(/\s*\n\s*/g, ' ')
  const lines: string[] = []
  // tables: each row with its header's names
  // innermost tables first (a layout table can hold the data table)
  let rest = body
  for (let pass = 0; pass < 4 && /<table\b/i.test(rest); pass++) rest = rest.replace(/<table\b(?:(?!<table\b)[\s\S])*?<\/table>/gi, (t) => {
    const rows = [...t.matchAll(/<tr\b[\s\S]*?<\/tr>/gi)].map((r) => [...r[0].matchAll(/<t[hd]\b[^>]*>([\s\S]*?)<\/t[hd]>/gi)].map((c) => strip(c[1])))
    // a layout table (or one without closing tags, as lua.org writes them) stays as text
    if (rows.filter((r) => r.filter(Boolean).length >= 2).length < 2) return t.replace(/<\/?(table|tbody|thead|tr|td|th)\b[^>]*>/gi, '\n')
    const head = rows.find((r) => r.some(Boolean)) ?? []
    for (const r of rows.slice(1)) if (r.some(Boolean)) lines.push(r.map((c, i) => (head[i] && head[i] !== c ? `${head[i]}: ${c}` : c)).filter(Boolean).join(' | '))
    return '\n'
  })
  // a heading's line is marked (\u0002) on the way, so passages can stop at it and carry it
  const heads = new Set<number>()
  for (const l of rest.replace(/<h[1-6]\b[^>]*>/gi, '\n\u0002').replace(/<\/?(p|div|li|h[1-6]|br|tr|dt|dd|section|article|pre|blockquote|header|footer|ul|ol|dl|td|th|table)\b[^>]*>/gi, '\n').split('\n')) {
    const t = strip(l.replace(/\u0002/g, ''))
    if (!t) continue
    if (l.includes('\u0002')) heads.add(lines.length)
    lines.push(t)
  }
  return { lines, links, title, heads }
}
function strip(h: string): string {
  return h.replace(/<[^>]+>/g, ' ').replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;|&#x27;/g, "'").replace(/&#(\d+);/g, (_, n) => String.fromCharCode(+n)).replace(/\s+/g, ' ').trim()
}

// any text (robots.txt, a sitemap), '' when it fails
async function getText(url: string, ms: number): Promise<string> {
  try {
    const r = await fetch(url, { headers: { 'user-agent': UA }, signal: AbortSignal.timeout(ms), redirect: 'follow' })
    return r.ok ? (await r.text()).slice(0, 5_000_000) : ''
  } catch {
    return ''
  }
}

export async function get(url: string, ms: number): Promise<string> {
  const ac = new AbortController()
  const t = setTimeout(() => ac.abort(), ms)
  try {
    const r = await fetch(url, { headers: { 'user-agent': UA, accept: 'text/html,*/*' }, signal: ac.signal, redirect: 'follow' })
    if (!r.ok || !/html|text\/plain/.test(r.headers.get('content-type') ?? '')) return ''
    return (await r.text()).slice(0, 1_500_000)
  } catch {
    return ''
  } finally {
    clearTimeout(t)
  }
}

// crawls best-first within the task's sites for up to `budget` ms and `max` pages, and returns the k
// passages that best match the task (BM25-like over every passage of every page)
export async function siteSearch(start: string, sites: string[], task: string, o: { budget?: number; max?: number; k?: number; also?: string; seed?: { href: string; text: string }[]; translate?: (lang: string) => Promise<string>; early?: { at: number; then: (ps: Passage[]) => void }; seedLater?: Promise<{ href: string; text: string }[]> } = {}): Promise<Passage[]> {
  const budget = o.budget ?? 7000, max = o.max ?? 30, k = o.k ?? Number(process.env.CRAWL_K ?? 6)
  const until = Date.now() + budget
  // also: more words to search with (the task's words in the site's own language)
  let query = `${task} ${o.also ?? ''}`
  const want = new Set(words(query))
  const host = (u: string) => { try { return new URL(u).hostname.replace(/^www\./, '') } catch { return '' } }
  const allowed = (u: string) => sites.some((s) => host(u) === s.replace(/^www\./, '') || host(u).endsWith('.' + s.replace(/^www\./, '')))
  const prio = (href: string, text: string) => { let s = 0; for (const w of words(`${text} ${decodeURIComponent(href).replace(/[/_.-]+/g, ' ')}`)) if (want.has(w)) s++; return s }
  const queue: { url: string; p: number; depth: number; text: string }[] = [{ url: start, p: 99, depth: 0, text: '' }]
  const seen = new Set<string>([start.split('#')[0]])
  const add = (href: string, text: string, base: string, depth: number) => {
    let u: string
    try { u = new URL(href, base).href.split('#')[0] } catch { return }
    if (!/^https?:/.test(u) || !allowed(u) || /\.(png|jpe?g|gif|svg|zip|gz|tgz|xz|bz2|pdf|exe|dmg|tar|mp4|webp|ico|css|js|json|xml|asc|sig|sha\d+)$/i.test(u)) return
    if (seen.has(u)) return
    seen.add(u)
    const p = prio(href, text)
    if (p > 0 || depth === 1) queue.push({ url: u, p, depth, text })
  }
  // seed: the start page's links as the browser rendered them (a page built by scripts has none in its HTML)
  for (const a of o.seed ?? []) add(a.href, a.text, start, 1)
  // seedLater: the same, once the browser has the page (the crawl started before it)
  o.seedLater?.then((ls) => { for (const a of ls) add(a.href, a.text, start, 1) }).catch(() => {})
  let asked = false
  // sitemap: the site's own list of its pages (robots.txt names it, else /sitemap.xml), an index followed one
  // level; a page whose address matches the task is fetched without finding the menu that leads to it
  const sitemap = (async () => {
    const root = new URL(start).origin
    const robots = await getText(`${root}/robots.txt`, 2000)
    const maps = [...robots.matchAll(/^sitemap:\s*(\S+)/gim)].map((m) => m[1]).slice(0, 3)
    let locs: string[] = []
    for (const m of maps.length ? maps : [`${root}/sitemap.xml`]) {
      const xml = await getText(m, 2500)
      const found = [...xml.matchAll(/<loc>\s*([^<\s]+)\s*<\/loc>/gi)].map((x) => x[1].replace(/&amp;/g, '&'))
      if (/<sitemapindex/i.test(xml)) {
        // an index: its sitemaps whose names match the task first (pages, posts, news), at most three
        const subs = found.sort((a, b) => prio(b, '') - prio(a, '')).slice(0, 3)
        for (const x of await Promise.all(subs.map((u) => getText(u, 2500)))) locs.push(...[...x.matchAll(/<loc>\s*([^<\s]+)\s*<\/loc>/gi)].map((y) => y[1].replace(/&amp;/g, '&')))
      } else locs.push(...found)
      if (Date.now() > until - 3000) break
    }
    // only the pages that match the task, best first
    locs = locs.filter((u) => prio(u, '') > 0).sort((a, b) => prio(b, '') - prio(a, '')).slice(0, 15)
    for (const u of locs) add(u, '', start, 1)
  })().catch(() => {})
  const passages: Passage[] = []
  let fetched = 0
  const worker = async () => {
    while (Date.now() < until && fetched < max) {
      queue.sort((a, b) => b.p - a.p)
      const next = queue.shift()
      if (!next) { await new Promise((r) => setTimeout(r, 100)); if (!queue.length) return; continue }
      fetched++
      if (process.env.DEBUG_CRAWL) console.error(`fetch ${fetched} d${next.depth} ${next.p} ${next.url} | ${next.text.slice(0, 40)}`)
      const html = await get(next.url, Math.max(500, Math.min(4000, until - Date.now())))
      if (!html) continue
      const { lines, links, title, heads } = pageText(html)
      // translate: a site in another language is searched with the task's words in that language too
      const lang = html.match(/<html\b[^>]*\blang\s*=\s*["']?([a-z]{2})/i)?.[1]?.toLowerCase()
      if (o.translate && !asked && lang && lang !== 'en') {
        asked = true
        const more = await o.translate(lang).catch(() => '')
        query += ` ${more}`
        for (const w of words(more)) want.add(w)
        for (const q of queue) q.p = Math.max(q.p, prio(q.url, q.text))
      }
      // a run of short lines ("Norway", "425") joined into passages of four, without overlaps, as the page view does
      // a passage stops at the next heading, and one under a short heading starts with it ("1985: StarDivision
      // is formed in Lüneburg"), so a timeline's year stays with its events and not the next year's
      let head = ''
      const under = (i: number, t: string) => (head && !heads.has(i) && !t.includes(head) ? `${head}: ${t}` : t)
      for (let i = 0; i < lines.length; ) {
        if (heads.has(i)) head = lines[i].length < 60 ? lines[i] : ''
        if (lines[i].length >= 60) { passages.push({ url: next.url, text: under(i, lines[i]).slice(0, 500) }); i++; continue }
        let j = i + 1
        while (j < lines.length && j < i + 4 && lines[j].length < 60 && !heads.has(j)) j++
        passages.push({ url: next.url, text: under(i, lines.slice(i, j).join(' · ')).slice(0, 500) })
        i = j
      }
      if (title) passages.push({ url: next.url, text: title })
      if (next.depth >= 2) continue
      for (const a of links) add(a.href, a.text, next.url, next.depth + 1)
    }
  }
  // early: the best passages so far, handed over at `at` ms while the crawl goes on
  let timer: ReturnType<typeof setTimeout> | undefined
  if (o.early) timer = setTimeout(() => o.early!.then(rank(passages.slice(), query, k)), o.early.at)
  await Promise.all([...Array.from({ length: 6 }, worker), sitemap])
  if (timer) clearTimeout(timer)
  return rank(passages, query, k)
}

function rank(ps: Passage[], query: string, k: number): Passage[] {
  // the same passage on many pages (a menu, a footer) once
  const uniq = new Map<string, Passage>()
  for (const p of ps) if (!uniq.has(p.text)) uniq.set(p.text, p)
  const all = [...uniq.values()]
  const q = new Set(words(query))
  const toks = all.map((p) => new Set(words(p.text)))
  const df = new Map<string, number>()
  for (const t of toks) for (const w of t) if (q.has(w)) df.set(w, (df.get(w) ?? 0) + 1)
  // a task word on most of the site's pages (its name: "European Southern Observatory") says little about which
  // passage answers, so each word also counts by how few pages hold it
  const pages = new Map<string, number>(), seenOn = new Map<string, Set<string>>()
  if (!process.env.NO_PAGE_IDF) for (const p of ps) for (const w of words(p.text)) if (q.has(w)) (seenOn.get(w) ?? seenOn.set(w, new Set()).get(w)!).add(p.url)
  const nPages = new Set(ps.map((p) => p.url)).size
  for (const [w, us] of seenOn) pages.set(w, nPages >= 6 && us.size > nPages / 2 ? 0 : Math.log(1 + nPages / us.size) / Math.log(1 + nPages))
  const scored = toks
    .map((t, i) => { let s = 0; for (const w of t) if (df.has(w)) s += Math.log(1 + all.length / df.get(w)!) * (pages.get(w) ?? 1); return [s / Math.sqrt(1 + t.size), i] as const })
    .filter(([s]) => s > 0)
    .sort((a, b) => b[0] - a[0])
  // spread over pages and kinds of passage: at most three from a page while others match, and one of each shape (the same
  // words with other numbers: "Nim version 2.0.8 released", a diff's copyright line per version)
  const out: Passage[] = [], perPage = new Map<string, number>(), shapes = new Set<string>()
  const best = scored[0]?.[0] ?? 0
  for (const cap of [3, Infinity]) for (const [sc, i] of scored) {
    // then, when other pages run out (a one-page site), more from the same page; a passage nearly as good as the
    // best isn't held back by its page's share (a timeline's facts are three passages of one page)
    const p = all[i], shape = p.text.replace(/[\d.,:/-]+/g, '#').toLowerCase()
    if (out.length >= k || out.includes(p) || ((perPage.get(p.url) ?? 0) >= cap && !(sc >= best * 0.6)) || shapes.has(shape)) continue
    perPage.set(p.url, (perPage.get(p.url) ?? 0) + 1), shapes.add(shape), out.push(p)
  }
  return out
}
