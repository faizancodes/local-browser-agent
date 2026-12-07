// Page view compression, relevance ranking, name-to-ref resolution, and OCR fallback.
import { execFileSync } from 'node:child_process'
import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import type { Target } from '../src/browser/snapshot.ts'
import { config } from '../src/config.ts'
import { compress } from './compress.ts'

const NAMED = /^(\s*)(link|option|menuitem|tab)\s+"((?:[^"\\]|\\.)*)"[^:]*?(?::\s*(.*))?$/

export const words = (text: string): string[] => text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []

// Strips icon-font private-use glyphs and normalizes whitespace.
const norm = (s: string): string => s.toLowerCase().replace(/[\ue000-\uf8ff]/g, '').replace(/\s+/g, ' ').trim()

const normalizeLabel = (s: string): string => s.toLowerCase().replace(/[‘’ʻʼ`´]/g, "'").replace(/\s+/g, ' ').trim()

// Collapses treeitem rows into one line with open/closed state and arrow ref; checkboxes stay separate.
function collapseTrees(page: string): string {
  const lines = page.split('\n')
  const out: string[] = []
  for (let i = 0; i < lines.length; i++) {
    const m = lines[i].match(/^(\s*)- treeitem\b.*?(\[expanded=true\])?$/)
    if (!m) {
      out.push(lines[i])
      continue
    }
    const kids: string[] = []
    while (
      i + 1 < lines.length &&
      lines[i + 1].match(/^\s*/)![0].length > m[1].length &&
      !/^\s*- treeitem\b/.test(lines[i + 1])
    ) {
      kids.push(lines[++i])
    }
    const arrow = kids.find((k) => /^\s*- (generic|button|img) \[ref=/.test(k))?.match(/\[ref=(\w+)\]/)?.[1]
    const label = kids.find((k) => /^\s*- (generic|text|button)\b.*"[^"]+"/.test(k) && !/checkbox/.test(k))
    const name = label?.match(/"([^"]+)"/)?.[1] ?? lines[i].match(/"([^"]+)"/)?.[1] ?? ''
    const state = m[2] ? ' (open)' : /\[collapsed\]/.test(label ?? '') ? ' (closed, click to open)' : ''
    out.push(`${m[1]}- treeitem "${name}${state}"${arrow ? ` [ref=${arrow}]` : ''}`)
    for (const k of kids) {
      if (/^\s*- checkbox\b/.test(k)) out.push(k)
    }
  }
  return out.join('\n')
}

/** Formats the compressed snapshot with consecutive links/options grouped by name on single lines. */
export function namesView(page: string): string {
  const out: string[] = []
  let run: string[] = []
  let indent = ''
  let role = ''

  const flush = () => {
    if (!run.length) return
    out.push(
      role === 'option'
        ? `${indent}options: ${run.join(' · ')} (choose one with select and the dropdown's ref)`
        : `${indent}links: ${run.join(' · ')}`,
    )
    run = []
  }

  let inside = -1
  const compressed = compress(/- treeitem\b/.test(page) ? collapseTrees(page) : page, { urls: false })
  for (const line of compressed.split('\n')) {
    const depth = line.match(/^\s*/)![0].length
    if (inside >= 0 && depth > inside) continue
    inside = -1

    const m = line.match(NAMED)
    if (m && m[3]) {
      if (run.length && (m[2] === 'option') !== (role === 'option')) flush()
      if (!run.length) {
        indent = m[1]
        role = m[2]
      }
      run.push(m[3] + (m[4] ? ` (${m[4]})` : ''))
      inside = depth
      continue
    }
    flush()

    const box = line.match(/^(\s*)combobox(?: "([^"]*)")? (\w+)\s*$/)
    if (box) {
      const before = out
        .slice(-4)
        .reverse()
        .filter((x) => !/^(log|links:|options:|status|combobox)\b/.test(x.trim()))
        .slice(0, 2)
        .map((x) => x.trim().replace(/\s+\w*e\d+$/, ''))
        .reverse()
      out.push(`${box[1]}combobox "${box[2] || before.join(' / ')}" ${box[3]} (a dropdown: select ${box[3]} "option text")`)
      continue
    }
    out.push(line)
  }
  flush()
  return out.join('\n')
}

/** Cuts a long view to a character budget by BM25-like relevance, keeping headings and form controls. */
export function focusView(view: string, query: string, budget: number): string {
  if (view.length <= budget) return view
  const lines = view.split('\n')
  const isFixed = (l: string) =>
    /^\s*(#|\[\w+\]|textbox|searchbox|combobox|checkbox|radio|spinbutton|slider|switch)/.test(l)
  const docs = lines.map(words)
  const df = new Map<string, number>()
  for (const doc of docs) {
    for (const w of new Set(doc)) df.set(w, (df.get(w) ?? 0) + 1)
  }
  const q = [...new Set(words(query))].filter((w) => w.length > 2)
  const score = (i: number) =>
    q.reduce((acc, w) => (docs[i].includes(w) ? acc + Math.log(1 + lines.length / (df.get(w) ?? 1)) : acc), 0) /
    Math.sqrt(1 + docs[i].length / 12)

  const keep = new Set(lines.map((_, i) => i).filter((i) => isFixed(lines[i])))
  let size = [...keep].reduce((acc, i) => acc + lines[i].length + 1, 0)
  const order = lines
    .map((_, i) => i)
    .filter((i) => !keep.has(i))
    .sort((a, b) => score(b) - score(a) || a - b)

  for (const i of order) {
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
      if (gap) {
        out.push(`(${gap} line${gap > 1 ? 's' : ''} left out; find "words" shows them)`)
        gap = 0
      }
      out.push(lines[i])
    } else {
      gap++
    }
  }
  if (gap) out.push(`(${gap} line${gap > 1 ? 's' : ''} left out; find "words" shows them)`)
  return out.join('\n')
}

/** Returns changed lines since the previous view, expanding any changed table cell to its full row. */
export function withRowContext(lines: string[], before: Set<string>): string[] {
  const depth = (l: string) => l.length - l.trimStart().length
  const keep = new Set<number>()
  lines.forEach((line, i) => {
    if (before.has(line)) return
    keep.add(i)
    for (let j = i - 1; j >= 0 && depth(lines[j]) < depth(line) + 2; j--) {
      if (/^\s*row\b/.test(lines[j]) && depth(lines[j]) < depth(line)) {
        for (let k = j; k < lines.length && (k === j || depth(lines[k]) > depth(lines[j])); k++) keep.add(k)
        break
      }
      if (depth(lines[j]) < depth(line) - 2) break
    }
  })
  return [...keep].sort((a, b) => a - b).map((i) => lines[i])
}

/** Ranks lines by IDF-weighted overlap with query, returning each hit along with its following line. */
export function bestLines(lines: string[], query: string, k: number, cut = 400): string[] {
  const q = new Set(words(query))
  const toks = lines.map((l) => new Set(words(l)))
  const df = new Map<string, number>()
  for (const t of toks) {
    for (const w of t) {
      if (q.has(w)) df.set(w, (df.get(w) ?? 0) + 1)
    }
  }
  const scored = toks.map((t, i) => {
    let s = 0
    for (const w of t) if (df.has(w)) s += Math.log(1 + lines.length / df.get(w)!)
    return [s / Math.sqrt(1 + t.size), i] as const
  })
  const top = scored
    .filter(([s]) => s > 0)
    .sort((a, b) => b[0] - a[0])
    .slice(0, k)
    .map(([, i]) => i)
    .sort((a, b) => a - b)

  const out: string[] = []
  for (const i of top) {
    for (const j of [i, i + 1]) {
      if (lines[j] && !out.includes(lines[j])) out.push(lines[j].slice(0, cut))
    }
  }
  return out
}

/** Ranks table rows by IDF-weighted overlap with query without pulling unrelated adjacent rows. */
export function bestRows(rows: string[], query: string, k: number): string[] {
  const q = new Set(words(query))
  const toks = rows.map((l) => new Set(words(l)))
  const df = new Map<string, number>()
  for (const t of toks) {
    for (const w of t) {
      if (q.has(w)) df.set(w, (df.get(w) ?? 0) + 1)
    }
  }
  const scores = toks.map((t) => {
    let s = 0
    for (const w of t) if (df.has(w)) s += Math.log(1 + rows.length / df.get(w)!)
    return s / Math.sqrt(1 + t.size)
  })
  const picked = new Set(
    scores
      .map((s, i) => [s, i] as const)
      .filter(([s]) => s > 0)
      .sort((a, b) => b[0] - a[0])
      .slice(0, k)
      .map(([, i]) => i),
  )
  return rows.filter((_, i) => picked.has(i))
}

/** Resolves a quoted element name (and optional `near` anchor) to its snapshot ref. */
export function resolveName(targets: Map<string, Target>, name: string, near = ''): string | null {
  const all = [...targets.entries()].filter(([, t]) => t.role !== 'text')
  const want = norm(name)
  const rank = (t: Target) => (['link', 'button', 'tab', 'menuitem', 'option'].includes(t.role) ? 0 : 1)
  const matchers = [
    (n: string) => n === want,
    (n: string) => n.startsWith(want) || want.startsWith(n.replace(/\.\.\.$|…$/, '')),
    (n: string) => n.includes(want),
  ]

  for (const test of matchers) {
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

let ocrTempDir = ''

/** Finds text coordinates on a screenshot using the optional macOS Vision OCR helper. */
export function ocrFind(shot: Buffer, text: string): [number, number] | null {
  ocrTempDir ||= mkdtempSync(`${tmpdir()}/ocr-`)
  const file = `${ocrTempDir}/shot.jpg`
  writeFileSync(file, shot)
  try {
    const out = execFileSync(config.ocrBin, [file, text], { timeout: 10_000 }).toString().trim()
    const [x, y] = out.split(/\s+/).map(Number)
    return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null
  } catch {
    return null
  }
}

/** Finds a collapsed section on the page matching a quoted label in the task. */
export function closedLabel(task: string, page: string): { name: string; ref: string } | null {
  const quoted = [...task.matchAll(/["“«„]([^"”»“]{3,80})["”»“]/g)].map((m) => normalizeLabel(m[1]))
  if (!quoted.length) return null
  for (const line of page.split('\n')) {
    if (!/\[collapsed\]|\[expanded=false\]/.test(line)) continue
    const name = line.match(/"([^"]+)"/)?.[1] ?? line.match(/- text:\s*(.*?)\s*\[ref=/)?.[1] ?? ''
    const ref = line.match(/\[ref=(\w+)\]/)?.[1]
    if (
      ref &&
      name &&
      quoted.some((q) => normalizeLabel(name).includes(q) || (normalizeLabel(name).length > 3 && q.includes(normalizeLabel(name))))
    ) {
      return { name, ref }
    }
  }
  return null
}

/** Browser-side script that extracts paragraphs present in the DOM but currently hidden (closed tabs, accordions). */
export const HIDDEN_TEXT = `(() => {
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
