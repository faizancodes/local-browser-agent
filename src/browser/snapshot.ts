import type { Page } from 'playwright'

// What the agent sees of a page: Playwright's accessibility snapshot for AI (roles, names, states
// and an element ref like "e12" that `aria-ref=e12` finds again), rendered as indented lines. It
// replaces the DOM trimming browser-use does by hand: hidden elements, scripts and styles are
// already gone, and wrappers with no meaning are folded away here.
//
// Long pages are trimmed to a budget: what is on screen comes first, then what is near it; the
// rest is counted so the agent knows to scroll.

export interface SnapNode {
  role?: string
  name?: string
  ref?: string
  text?: string
  url?: string
  placeholder?: string
  cursor?: string
  checked?: boolean | 'mixed'
  disabled?: boolean
  expanded?: boolean
  selected?: boolean
  pressed?: boolean | 'mixed'
  active?: boolean
  level?: number
  box?: { x: number; y: number; width: number; height: number }
  children?: (SnapNode | string)[]
}

export interface Target {
  role: string
  name: string
  nth: number // among elements with this role and name (or text), in page order (for replaying)
  frame: boolean // inside an iframe (not replayable by role)
  text?: string // its own short text, when it has no name (a custom dropdown's "India")
}

export interface PageSnapshot {
  text: string
  targets: Map<string, Target>
  hiddenAbove: number
  hiddenBelow: number
  truncated: boolean
  unnamedInView: number // buttons and links on screen with no name (icons): the screenshot says what they are
}

// What the accessibility tree leaves out but the agent needs to know is there: a control that's
// closed ([collapsed]) or opens a menu ([opens a menu]), and a label whose menu only shows on hover
// ([menu on hover]). Keyed by the element's name or text as the snapshot shows it.
export type Hints = Map<string, Set<string>>

const MAX_CHARS = 24_000 // about 6k tokens: long pages keep what's on screen and near it
const NEAR = 1.5 // viewports above and below that still count as near
const TEXT_CHARS = 120 // names and labels
const BODY_CHARS = 300 // text content (a price line, a description): longer text goes through extract
const LABEL_CHARS = 60 // plain text short enough to be a label (a menu, a tab) gets a ref: it can be hovered

const INTERACTIVE = new Set([
  'button', 'link', 'textbox', 'searchbox', 'combobox', 'listbox', 'option', 'checkbox', 'radio', 'switch', 'slider', 'spinbutton',
  'tab', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'treeitem', 'gridcell', 'columnheader',
])

interface Line {
  text: string
  y: number | null // viewport y of the element, when known
  interactive: boolean
}

function renderSnapshot(nodes: (SnapNode | string)[], viewport: { width: number; height: number }, maxChars = MAX_CHARS, hints: Hints = new Map(), previous?: Set<string>): PageSnapshot {
  const lines: Line[] = []
  let unnamedInView = 0
  const hintFor = (s: string | undefined) => (s ? [...(hints.get(norm(s)) ?? [])].map((h) => `[${h}]`) : [])
  const targets = new Map<string, Target>()
  const seen = new Map<string, number>()

  const walk = (list: (SnapNode | string)[], depth: number, dy: number, inFrame: boolean, parentY: number | null) => {
    for (const n of list) {
      if (typeof n === 'string') {
        const t = n.replace(/\s+/g, ' ').trim()
        if (t) lines.push({ text: `${'  '.repeat(depth)}- text: ${clip(t, BODY_CHARS)}${hintFor(t).map((h) => ` ${h}`).join('')}`, y: parentY, interactive: false })
        continue
      }
      const y = n.box ? n.box.y + dy : parentY
      const role = n.role ?? 'generic'
      const kids = n.children ?? []
      // a wrapper with no name and nothing to act on: fold it, its children move up
      const fold = (role === 'generic' || role === 'none' || role === 'presentation') && !n.name && n.cursor !== 'pointer'
      if (fold) {
        // its own text stays (most of a page's text is in plain divs and spans: "Price: $3,450"),
        // with a ref when it's short enough to be a label someone hovers or clicks
        const t = n.text?.replace(/\s+/g, ' ').trim()
        if (t) {
          const label = n.ref && (t.length <= LABEL_CHARS || hintFor(t).length > 0)
          if (label) {
            const key = `text|${t}`
            const nth = seen.get(key) ?? 0
            seen.set(key, nth + 1)
            targets.set(n.ref!, { role: 'text', name: t, nth, frame: inFrame })
          }
          const extra = [label && `[ref=${n.ref}]`, ...hintFor(t)].filter(Boolean)
          lines.push({ text: `${'  '.repeat(depth)}- text: ${clip(t, BODY_CHARS)}${extra.length ? ` ${extra.join(' ')}` : ''}`, y, interactive: Boolean(label && hintFor(t).length) })
        }
        walk(kids, depth, dy, inFrame, y)
        continue
      }
      // an element the page marks as closed or opening a menu is one to click, whatever its role
      const interactive = INTERACTIVE.has(role) || n.cursor === 'pointer' || (Boolean(n.ref) && hintFor(n.name).length > 0)
      if (n.ref && interactive) {
        // with no name, its own text tells it apart: otherwise every option of a custom dropdown is
        // "listitem" number 96, which a saved workflow replays onto whatever is 96th next time
        const text = n.name ? '' : ownText(n)
        const key = `${role}|${n.name ?? ''}|${text}`
        const nth = seen.get(key) ?? 0
        seen.set(key, nth + 1)
        targets.set(n.ref, { role, name: n.name ?? '', nth, frame: inFrame, ...(text ? { text } : {}) })
      }
      const states = [
        n.ref && `[ref=${n.ref}]`,
        n.checked !== undefined && `[checked=${n.checked}]`,
        n.disabled && '[disabled]',
        n.expanded !== undefined && `[expanded=${n.expanded}]`,
        n.selected && '[selected]',
        n.pressed !== undefined && `[pressed=${n.pressed}]`,
        n.level && `[level=${n.level}]`,
        n.active && '[focused]',
        n.placeholder && `[placeholder="${clip(n.placeholder, 60)}"]`,
        n.url && `[url=${clip(n.url, 100)}]`,
        // a hint keyed by the name a person sees; for a nameless clickable (a label wrapping a
        // hidden radio, say) by its own text, which is all that identifies it
        ...(interactive && n.expanded === undefined ? hintFor(n.name || ownText(n)) : []),
        // what the last action opened: an element that wasn't in the last step's list of this page
        interactive && n.ref && previous?.size && !previous.has(n.ref) && '[new]',
      ].filter(Boolean)
      if (interactive && !n.name && !n.text && y !== null && y >= 0 && y <= viewport.height) unnamedInView++
      const name = n.name ? ` "${clip(n.name)}"` : ''
      const text = n.text && n.text !== n.name ? `: ${clip(n.text, BODY_CHARS)}` : ''
      lines.push({ text: `${'  '.repeat(depth)}- ${role}${name}${states.length ? ` ${states.join(' ')}` : ''}${text}`, y, interactive })
      // an iframe's children are placed relative to the frame
      const frameDy = role === 'iframe' && n.box ? n.box.y + dy : dy
      walk(kids, depth + 1, frameDy, inFrame || role === 'iframe', y)
    }
  }
  walk(nodes, 0, 0, false, null)

  const h = viewport.height
  const where = (l: Line) => (l.y === null ? 0 : l.y < -NEAR * h ? -2 : l.y < 0 ? -1 : l.y > h * (1 + NEAR) ? 2 : l.y > h ? 1 : 0)
  let kept = lines
  let truncated = false
  const size = (ls: Line[]) => ls.reduce((s, l) => s + l.text.length + 1, 0)
  // over budget: drop far text, then near text, then far elements, then near elements
  const passes: ((l: Line) => boolean)[] = [
    (l) => l.interactive || Math.abs(where(l)) < 2,
    (l) => l.interactive || where(l) === 0,
    (l) => (l.interactive && Math.abs(where(l)) < 2) || where(l) === 0,
    (l) => where(l) === 0,
  ]
  for (const keep of passes) {
    if (size(kept) <= maxChars) break
    kept = kept.filter(keep)
    truncated = true
  }
  let text = kept.map((l) => l.text).join('\n')
  if (text.length > maxChars) text = `${text.slice(0, maxChars)}\n…`
  const dropped = lines.filter((l) => !kept.includes(l))
  return {
    text,
    targets,
    hiddenAbove: dropped.filter((l) => where(l) < 0).length,
    hiddenBelow: dropped.filter((l) => where(l) > 0).length,
    truncated,
    unnamedInView,
  }
}

const norm = (s: string) => s.replace(/\s+/g, ' ').trim().toLowerCase()

// an element's own short text (its text, or its plain-text children), when short enough to be a label
function ownText(n: SnapNode): string {
  const t = (n.text ?? (n.children ?? []).filter((c): c is string => typeof c === 'string').join(' ')).replace(/\s+/g, ' ').trim()
  return t.length <= LABEL_CHARS ? t : ''
}

// Read in the page: what's closed or opens a menu, by the name a person sees
// plain text, not a function: tsx rewrites named functions with a helper that doesn't exist in the page
const HINTS_SCRIPT = `(() => {
  const out = []
  const text = (e) => (e.getAttribute('aria-label') || e.innerText || e.textContent || '').replace(/\\s+/g, ' ').trim()
  for (const e of Array.from(document.querySelectorAll('[aria-expanded="false"]')).slice(0, 300)) out.push([text(e), 'collapsed'])
  for (const e of Array.from(document.querySelectorAll('[aria-haspopup]:not([aria-haspopup="false"])')).slice(0, 300)) out.push([text(e), 'opens a menu'])
  for (const e of Array.from(document.querySelectorAll('details:not([open]) > summary')).slice(0, 100)) out.push([text(e), 'collapsed'])
  // a link hidden until something is hovered: the nearest shown ancestor with a short label is
  // where the menu opens (the classic CSS dropdown, with nothing in the markup to say so)
  const shown = (e) => {
    const st = getComputedStyle(e)
    return st.display !== 'none' && st.visibility !== 'hidden' && e.offsetParent !== null
  }
  // a radio or checkbox hidden behind a styled label (the input is display:none or clipped off
  // screen, the visible label is what a person clicks): mark the label [select] so the agent knows
  // that clicking it chooses that option, not just follows a link
  const hiddenInput = (inp) => {
    if (!inp || (inp.type !== 'radio' && inp.type !== 'checkbox')) return false
    const r = inp.getBoundingClientRect()
    return !shown(inp) || (r.width <= 1 && r.height <= 1)
  }
  let labels = 0
  for (const lab of Array.from(document.querySelectorAll('label'))) {
    if (labels++ > 300) break
    if (!shown(lab)) continue
    const inp = lab.querySelector('input[type=radio], input[type=checkbox]') || (lab.htmlFor ? document.getElementById(lab.htmlFor) : null)
    if (!hiddenInput(inp)) continue
    const t = text(lab)
    if (t && t.length <= 80) out.push([t, 'select'])
  }
  let checked = 0
  for (const a of Array.from(document.querySelectorAll('a[href]'))) {
    if (checked++ > 400) break
    if (shown(a)) continue
    let e = a.parentElement
    while (e && e !== document.body && !shown(e)) e = e.parentElement
    if (!e || e === document.body) continue
    const label = (e.innerText || '').split('\\n')[0].trim()
    if (label && label.length <= 40) out.push([label, 'menu on hover'])
  }
  // something on top of a control on screen (a cookie banner, a pop-up): the element at its middle
  // is neither it nor inside it
  let checkedCovered = 0
  for (const e of Array.from(document.querySelectorAll('a[href], button, input:not([type=hidden]), select, textarea, [role=button], [role=link], [role=tab], [role=checkbox], [onclick]'))) {
    if (checkedCovered++ > 300) break
    const r = e.getBoundingClientRect()
    if (r.width < 2 || r.height < 2 || r.bottom <= 0 || r.right <= 0 || r.top >= innerHeight || r.left >= innerWidth) continue
    const x = Math.min(Math.max(r.left + r.width / 2, 0), innerWidth - 1)
    const y = Math.min(Math.max(r.top + r.height / 2, 0), innerHeight - 1)
    const hit = document.elementFromPoint(x, y)
    if (!hit || hit === e || e.contains(hit) || hit.contains(e)) continue
    const label = (e.getAttribute('aria-label') || e.innerText || e.getAttribute('title') || e.getAttribute('placeholder') || e.value || '').split('\\n')[0].trim()
    if (label && label.length <= 80) out.push([label, 'covered'])
  }
  // a panel that scrolls on its own (not the page) with more in it: its last item says so, and its
  // ref is what scroll takes to move that panel
  let panels = 0
  for (const e of Array.from(document.querySelectorAll('body *'))) {
    if (panels >= 20) break
    if (e.scrollHeight <= e.clientHeight + 4 || e.clientHeight < 40) continue
    const st = getComputedStyle(e)
    if (!/(auto|scroll|overlay)/.test(st.overflowY) || !shown(e)) continue
    if (e.scrollHeight - e.scrollTop - e.clientHeight <= 4) continue
    panels++
    const kids = Array.from(e.querySelectorAll('*')).filter((k) => k.children.length === 0 && (k.textContent || '').trim())
    const top = e.getBoundingClientRect().bottom
    const last = kids.filter((k) => k.getBoundingClientRect().top < top).pop()
    const label = last ? (last.innerText || last.textContent || '').split('\\n')[0].trim() : ''
    if (label && label.length <= 120) out.push([label, 'scrollable panel, more below'])
  }
  return out
})()`

// Read in the page: what's closed or opens a menu, by the name a person sees
async function readHints(page: Page): Promise<Hints> {
  const found = await page.evaluate<[string, string][]>(HINTS_SCRIPT).catch(() => [] as [string, string][])
  const hints: Hints = new Map()
  for (const [name, hint] of found) {
    const k = norm(name)
    if (!k || k.length > 80) continue
    if (!hints.has(k)) hints.set(k, new Set())
    hints.get(k)!.add(hint)
  }
  return hints
}

const clip = (s: string, n = TEXT_CHARS) => (s.length > n ? `${s.slice(0, n)}…` : s)

// previous: the refs of the last step's list of this same page, to mark what's new since
export async function snapshot(page: Page, maxChars = MAX_CHARS, previous?: Set<string>): Promise<PageSnapshot> {
  // an iframe that never answers (garr.it's video embeds) holds the snapshot for its whole timeout and is then left
  // out, so a short first try; a page whose own frame is slow throws instead, and gets the full time
  const aria = (timeout: number) => page.locator('body').ariaSnapshotJSON({ mode: 'ai', boxes: true, timeout }) as Promise<(SnapNode | string)[]>
  const [nodes, hints] = await Promise.all([
    aria(2_500).catch(() => aria(10_000)),
    readHints(page),
  ])
  return renderSnapshot(nodes, page.viewportSize() ?? { width: 1280, height: 800 }, maxChars, hints, previous)
}
