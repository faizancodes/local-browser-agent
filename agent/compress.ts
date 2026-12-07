// Shrinks the element list without losing anything the agent can act on or read: wrappers with no
// name or text (list items, paragraphs, articles) lose their line and their ref, icon glyphs go,
// a link with no name that goes where a named link goes is dropped, and each line is written short:
//   link "Poetry" e63 →catalogue/category/books/poetry_23/index.html
// Prefill is the local model's bottleneck (~350 tokens/s on an M4), so every token counts.

interface Node {
  depth: number
  role: string
  name: string
  ref: string
  attrs: string[]
  text: string // inline text after a colon
  url: string
}

const STRUCTURAL = new Set(['listitem', 'list', 'paragraph', 'article', 'generic', 'group', 'none', 'presentation', 'section', 'complementary', 'contentinfo', 'banner', 'main', 'navigation', 'region', 'figure', 'definition', 'term', 'blockquote', 'rowgroup', 'document', 'strong', 'emphasis', 'code', 'time', 'superscript', 'subscript', 'Section', 'insertion', 'deletion', 'mark'])
// landmarks worth a one-word header so the model knows where it is
const LANDMARK: Record<string, string> = { banner: 'header', navigation: 'nav', main: 'main', complementary: 'aside', contentinfo: 'footer', dialog: 'dialog', form: 'form' }

const LINE = /^(\s*)- (?:(text): (.*)|([\w-]+)(?: "((?:[^"\\]|\\.)*)")?((?: \[[^\]]*\])*)(?::\s*(.*))?)$/

function parse(text: string): (Node | string)[] {
  return text.split('\n').map((l) => {
    const m = l.match(LINE)
    if (!m) return l
    const depth = m[1].length / 2
    if (m[2] === 'text') {
      const refm = m[3].match(/^(.*?)\s*\[ref=([^\]]+)\](.*)$/)
      return { depth, role: 'text', name: '', ref: refm?.[2] ?? '', attrs: refm ? (refm[3].match(/\[[^\]]*\]/g) ?? []) : [], text: (refm ? refm[1] : m[3]).trim(), url: '' }
    }
    const attrs = m[6].match(/\[[^\]]*\]/g) ?? []
    const ref = attrs.find((a) => a.startsWith('[ref='))?.slice(5, -1) ?? ''
    const url = attrs.find((a) => a.startsWith('[url='))?.slice(5, -1) ?? ''
    return { depth, role: m[4], name: (m[5] ?? '').replace(/\\"/g, '"'), ref, attrs: attrs.filter((a) => !a.startsWith('[ref=') && !a.startsWith('[url=')), text: (m[7] ?? '').trim(), url }
  })
}

// only letters or digits make a line worth reading (icon fonts are private-use glyphs)
const meaningful = (s: string) => /[\p{L}\p{N}]/u.test(s.replace(/[\u{E000}-\u{F8FF}]/gu, ''))

export interface CompressOptions {
  urls?: boolean // keep link addresses (lets the model navigate directly)
  maxUrl?: number
}

export function compress(text: string, opts: CompressOptions = {}): string {
  const nodes = parse(text)
  const named = new Set(nodes.filter((n): n is Node => typeof n !== 'string' && n.role === 'link' && Boolean(n.name) && Boolean(n.url)).map((n) => n.url))
  const out: string[] = []
  // the depth each kept line is shown at: a dropped wrapper doesn't indent its children
  const stack: { depth: number; shown: number }[] = []
  for (let i = 0; i < nodes.length; i++) {
    const n = nodes[i]
    if (typeof n === 'string') {
      if (n.trim()) out.push(n.trim())
      continue
    }
    while (stack.length && stack[stack.length - 1].depth >= n.depth) stack.pop()
    const shown = stack.length ? stack[stack.length - 1].shown + 1 : 0
    const ind = ' '.repeat(shown)
    const keep = (line: string) => {
      out.push(ind + line)
      stack.push({ depth: n.depth, shown })
    }
    const extra = n.attrs.length ? ` ${n.attrs.join(' ')}` : ''
    if (n.role === 'text') {
      if (meaningful(n.text)) out.push(`${ind}${n.text}${n.ref ? ` ${n.ref}` : ''}${extra}`)
      continue
    }
    // an unnamed link that goes where a named one goes (a product's picture): its title link is enough
    if (n.role === 'link' && !n.name && n.url && named.has(n.url)) {
      // skip its whole subtree
      let j = i + 1
      while (j < nodes.length && typeof nodes[j] !== 'string' && (nodes[j] as Node).depth > n.depth) j++
      i = j - 1
      continue
    }
    if (n.role === 'img' && !meaningful(n.name)) continue
    if ((STRUCTURAL.has(n.role) || n.role === 'heading') && !n.name) {
      if (LANDMARK[n.role] && shown < 2) {
        keep(`[${LANDMARK[n.role]}]`)
        continue
      }
      // its own text (a price in a paragraph) stays, as plain text
      if (meaningful(n.text)) out.push(`${ind}${n.text}`)
      stack.push({ depth: n.depth, shown: shown - 1 })
      continue
    }
    if (n.role === 'heading') {
      const level = n.attrs.find((a) => a.startsWith('[level='))?.slice(7, -1) ?? '2'
      keep(`${'#'.repeat(Number(level) || 2)} ${n.name}`)
      continue
    }
    const url = opts.urls !== false && n.url ? ` →${n.url.replace(/^https?:\/\/(www\.)?/, '').slice(0, opts.maxUrl ?? 80)}` : ''
    const label = n.name ? ` "${n.name}"` : ''
    const own = meaningful(n.text) ? `: ${n.text}` : ''
    keep(`${n.role}${label}${n.ref ? ` ${n.ref}` : ''}${extra.replace(/\[level=\d\]/, '')}${url}${own}`)
  }
  return out.join('\n')
}

// A long page cut to a budget by relevance (BM25 against the task and the latest goal): every
// line the agent can type into or press, every heading and every line of text stays; links are
// ranked and the least relevant go, each run of dropped lines shown as one count so the model
// knows to find them. Menus and footers of 200 links are what make a page long, and the task
// rarely needs more than a few of them.
const words = (t: string): string[] => t.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []
export function prune(text: string, query: string, budget = 5000): string {
  if (text.length <= budget) return text
  const lines = text.split('\n')
  const link = (l: string) => /^\s*(link|listitem|option|menuitem|tab|row|cell)\b/.test(l)
  const fixed = lines.reduce((a, l) => a + (link(l) ? 0 : l.length + 1), 0)
  const docs = lines.map(words)
  const df = new Map<string, number>()
  for (const d of docs) for (const w of new Set(d)) df.set(w, (df.get(w) ?? 0) + 1)
  const q = [...new Set(words(query))].filter((w) => w.length > 1)
  const score = (i: number) =>
    q.reduce((s, w) => (docs[i].includes(w) ? s + Math.log(1 + lines.length / (df.get(w) ?? 1)) : s), 0)
  const ranked = lines.map((l, i) => i).filter((i) => link(lines[i])).sort((a, b) => score(b) - score(a) || a - b)
  const keep = new Set(lines.map((l, i) => i).filter((i) => !link(lines[i])))
  let size = fixed
  for (const i of ranked) {
    if (size + lines[i].length > budget) continue
    keep.add(i)
    size += lines[i].length + 1
  }
  const out: string[] = []
  let gap = 0
  for (let i = 0; i < lines.length; i++) {
    if (keep.has(i)) {
      if (gap) out.push(`(${gap} more line${gap > 1 ? 's' : ''} here; find "words" shows them)`), (gap = 0)
      out.push(lines[i])
    } else gap++
  }
  if (gap) out.push(`(${gap} more line${gap > 1 ? 's' : ''} here; find "words" shows them)`)
  return out.join('\n')
}
