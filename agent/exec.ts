// Running a reply's actions so that page changes in the middle of it don't break the rest, and
// widgets the base actions (src/browser/actions.ts) can't drive still work: code, not the model, deals with these.
// - a ref from an earlier page (the conversation shows old pages) is found again by its role and
//   name: a list that re-rendered gives its rows new refs
// - after an action that can re-render the page, a fresh element list before the next one
// - select on any dropdown: a native <select>, or a custom one (opened, then its option clicked
//   by text, or its text typed and Enter pressed)
// - table: the page's data tables listed, or one read whole as rows (no scrolling to see it)
// - fill "Label" "value": a field found by its label on the page as it is now (refs that changed
//   don't matter), set the way its kind needs (text, a date picker, a dropdown, a radio or checkbox
//   group), and read back, so a whole form is one reply
// - a link that won't take a click is followed by its href
// - navigate to an address that has no page (empty, or "not found"): back to the page it left, so a
//   guessed address costs one step, not several
import { runActions, settle, type PageOps, type StepOutcome } from '../src/browser/actions.ts'
import { snapshot, type Target } from '../src/browser/snapshot.ts'
import { fields, frameBase, match, pick, setField } from './form.ts'
import type { Session } from '../src/browser/session.ts'
import type { AgentAction } from '../src/types.ts'

type Rec = StepOutcome['records'][number]

function sameElement(targets: Map<string, Target>, t: Target): string | null {
  const hits = [...targets.entries()].filter(([, x]) => x.role === t.role && x.name === t.name && (x.text ?? '') === (t.text ?? ''))
  if (!hits.length) return null
  return (hits.find(([, x]) => x.nth === t.nth) ?? hits[0])[0]
}

export const TABLES = `((index, filter) => {
  const tables = [...document.querySelectorAll('table')].filter((t) => t.rows.length > 2 && t.offsetParent !== null && !t.closest('.infobox, .navbox, .vertical-navbox, .sidebar, [role=presentation], [role=navigation]'))
  const cells = (r) => [...r.cells].map((c) => (c.innerText || '').replace(/\\[(\\w+|citation needed)\\]/g, '').replace(/\\s+/g, ' ').trim())
  if (!index) return tables.map((t, i) => {
    const cap = (t.caption?.innerText || t.closest('section, div')?.querySelector('h2, h3')?.innerText || '').trim().slice(0, 80)
    return 'table ' + (i + 1) + (cap ? ' "' + cap + '"' : '') + ': ' + t.rows.length + ' rows; columns: ' + cells(t.rows[0]).join(' | ').slice(0, 200)
  }).join('\\n') || 'There are no data tables on this page.'
  const t = tables[index - 1]
  if (!t) return 'There is no table ' + index + ' on this page (it has ' + tables.length + ').'
  const all = [...t.rows].map(cells)
  const width = Math.max(...all.map((r) => r.length))
  // the header: the first full-width row; in a wide table every cell is given with its column's name
  const hi = Math.max(0, all.findIndex((r) => r.length === width))
  const head = all[hi]
  const wide = width > 5
  const show = (r) => wide && r.length === width && r !== head ? r[0] + ' — ' + r.slice(1).map((c, j) => head[j + 1] + ': ' + c).join(' · ') : r.join(' | ')
  const words = (filter || '').toLowerCase().split(/\\s+/).filter(Boolean)
  const body = all.slice(hi + 1).filter((r) => !words.length || words.some((w) => r.join(' ').toLowerCase().includes(w)))
  let out = (wide ? '' : head.join(' | ') + '\\n')
  let n = 0
  for (const r of body) { const line = show(r); if (out.length + line.length > 7000) { out += '(' + (body.length - n) + ' more rows)'; break } out += line + '\\n'; n++ }
  return 'Table ' + index + (words.length ? ', the ' + body.length + ' rows with ' + words.join(' or ') : ', every row') + ':\\n' + out.trim()
})`

// a page read with a time limit: a page whose script keeps the main thread busy (a bot check's
// proof of work) never answers an evaluate, and the task hung on it for as long as it ran
export const capped = <T,>(p: Promise<T>, ms = 8000): Promise<T> => Promise.race([p, new Promise<T>((_, no) => setTimeout(() => no(new Error('the page did not answer')), ms))])

// a page that came back empty or "not found", after giving a script-built page a moment to fill in
async function dead(s: Session): Promise<boolean> {
  const look = () => capped(s.page.evaluate(() => [document.title, (document.body?.innerText ?? '').trim().length, (document.body?.innerText ?? '').slice(0, 300)] as const)).catch(() => ['', 0, ''] as const)
  // the HTTP status of the page's own document (a "not found" page can be a full page with menus)
  const status = Number(await capped(s.page.evaluate(() => (performance.getEntriesByType('navigation')[0] as PerformanceNavigationTiming & { responseStatus?: number })?.responseStatus ?? 0)).catch(() => 0))
  if (status >= 400) return true
  let [title, size, head] = await look()
  if (size < 200) {
    await s.page.waitForTimeout(2000)
    ;[title, size, head] = await look()
  }
  return size < 200 || /\b404\b|not found|page not found|не найден/i.test(`${title}\n${head}`) || s.page.url().startsWith('chrome-error:')
}

export function executor(snapChars?: number, bounce = false, widgets = false, form = false, effect = false, refuse = true) {
  // every element shown this task, by ref: what an old ref meant, to find it again
  const seen = new Map<string, Target>()
  const refresh = async (s: Session) => {
    // a page caught between documents has no body yet: wait for the new one and read it again
    const snap = await snapshot(s.page, snapChars).catch(async () => {
      await s.page.waitForLoadState('domcontentloaded', { timeout: 10_000 }).catch(() => {})
      await s.page.waitForTimeout(500)
      return snapshot(s.page, snapChars)
    })
    s.targets = snap.targets
    for (const [k, v] of snap.targets) seen.set(k, v)
  }
  return {
    remember(targets: Map<string, Target>) {
      for (const [k, v] of targets) seen.set(k, v)
    },
    async act(s: Session, actions: AgentAction[], ops: PageOps): Promise<StepOutcome> {
      const out: StepOutcome = { records: [], extracted: [] }
      for (const [i, original] of actions.entries()) {
        const a = { ...original } as AgentAction & { ref?: string; index?: number; values?: string[] }
        if (a.ref && !s.targets.has(a.ref)) {
          const was = seen.get(a.ref)
          const now = was ? sameElement(s.targets, was) : null
          if (now) a.ref = now
        }
        if ((a.type as string) === 'table') {
          const note = (await capped(s.page.evaluate(`${TABLES}(${Number(a.index) || 0}, ${JSON.stringify((a as { filter?: string }).filter ?? '')})`)).catch((e) => `Couldn't read the tables: ${String(e).slice(0, 100)}`)) as string
          out.records.push({ action: a, ok: true, note } as Rec)
          continue
        }
        // adversarial (advCheck): check / uncheck a box to a state, not a toggle: a plan repeated
        // every step then leaves it as asked instead of flipping it each time
        if ((a.type as string) === 'check' && a.ref) {
          const on = (a as unknown as { on: boolean }).on
          const note = await setChecked(s, a.ref, on)
          out.records.push({ action: a, ok: !/^Couldn't/.test(note), ...(/^Couldn't/.test(note) ? { error: note } : { note }) } as Rec)
          await settle(s)
          if (i < actions.length - 1) await refresh(s)
          continue
        }
        if ((a.type as string) === 'fill') {
          const f = a as unknown as { label: string; value: string }
          // form: the field found and set by code that reads the form itself, else as before
          let rec: Rec | null = null
          if (form) {
            const fs = await capped(fields(s.page)).catch(() => [])
            if (pick(fs, f.label, f.value)) {
              const r = await setField(s.page, fs, f.label, f.value, (el, v) => choose(s, el, v, a))
              rec = { action: a, ok: r.ok, ...(r.ok ? { note: `${f.label} → ${r.note}` } : { error: r.note }) } as Rec
              // a fill code could not do leaves the page's boxes to the model's clicks
              if (!r.ok) ((s as unknown as { refusedBoxes?: Set<string> }).refusedBoxes ??= new Set()).add(`${s.page.url()}#*`)
            }
          }
          rec ??= await fill(s, f.label, f.value, a, widgets)
          out.records.push(rec)
          await settle(s)
          await refresh(s)
          // form: a field that won't take its value doesn't stop the others (each is told how it went)
          if (!rec.ok && !(form && actions.slice(i + 1).some((x) => (x.type as string) === 'fill'))) return out
          continue
        }
        // form: a click, typing or select inside a widget the form reader drives (selectize, chosen, tagify...)
        // goes through it: a select sets it, a click or typing is refused with the fill that sets it (the
        // widgets set: the model clicked into the boxes and typed into their search, leaving them half set)
        if (form && a.ref && s.targets.has(a.ref) && (a.type === 'click' || a.type === 'type' || a.type === 'select')) {
          const fs = await capped(fields(s.page)).catch(() => [])
          const loc = s.page.locator(`aria-ref=${a.ref}`)
          const local = await loc.evaluate((e) => e.closest('[data-afw]')?.getAttribute('data-afw') ?? (e.querySelectorAll('[data-afw]').length === 1 ? e.querySelector('[data-afw]')!.getAttribute('data-afw') : '') ?? '', undefined, { timeout: 1000 }).catch(() => '')
          // in a frame its number is the frame's (set 26, Wijmo: a click in the demo frame was taken for the page's F1)
          const base = local ? frameBase(s.page, await loc.elementHandle({ timeout: 1000 }).then((h) => h.ownerFrame()).catch(() => null)) : -1
          const id = local && base >= 0 ? String(Number(local) + base) : ''
          const f = id ? fs.find((x) => String(x.id) === id && /^(widget|widgets|tags|combo|combos)$/.test(x.kind)) : undefined
          // a page's boxes are the model's to click once a click there was refused or a fill there failed (set 23,
          // antdv: the driver misread the box, and the model clicked the refused box until its steps ran out; set 28,
          // EUI and Primer: the fills failed and each click on the next box was refused again)
          const refused = ((s as unknown as { refusedBoxes?: Set<string> }).refusedBoxes ??= new Set())
          if (f && a.type !== 'select' && (!refuse || refused.has(`${s.page.url()}#*`))) { /* falls through to the click */ }
          else if (f) {
            if (a.type !== 'select') refused.add(`${s.page.url()}#*`)
            if (a.type === 'select') {
              const v = (a.values ?? []).join(', ')
              const r = await setField(s.page, fs, `F${f.id}`, v, (el, x) => choose(s, el, x, a))
              out.records.push({ action: a, ok: r.ok, ...(r.ok ? { note: `${v} → ${r.note}` } : { error: r.note }) } as Rec)
              await settle(s)
              if (i < actions.length - 1) await refresh(s)
              continue
            }
            const whole = f.kind === 'widget' || f.kind === 'combo' ? 'the one choice it should show' : 'just the changes, as "+add, -remove" (items not named stay)'
            out.records.push({ action: a, ok: false, error: `Not done: that is the box F${f.id} "${f.label}" (now "${f.value}"), which code sets for you: fill "F${f.id}" "${whole}". No clicking or typing in it is needed.` } as Rec)
            return out
          }
        }
        // form: a select on a field the form reader knows (a radio, a native or custom dropdown) is set by it
        if (form && a.type === 'select' && a.ref && s.targets.has(a.ref)) {
          const fs = await capped(fields(s.page)).catch(() => [])
          const mark = await s.page.locator(`aria-ref=${a.ref}`).evaluate((e) => { const inner = e.querySelectorAll('[data-af]'); return e.getAttribute('data-af') ?? (inner.length === 1 ? inner[0].getAttribute('data-af') : '') ?? '' }).catch(() => '')
          const id = mark.split(':')[0]
          if (id && fs.some((f) => String(f.id) === id)) {
            const v = a.values?.[0] ?? ''
            const r = await setField(s.page, fs, `F${id}`, v, (el, x) => choose(s, el, x, a))
            out.records.push({ action: a, ok: r.ok, ...(r.ok ? { note: `${v} → ${r.note}` } : { error: r.note }) } as Rec)
            await settle(s)
            if (i < actions.length - 1) await refresh(s)
            continue
          }
        }
        // form: a click on the words beside a box or radio (which a page often doesn't link to it) sets that box
        if (form && a.type === 'click' && a.ref && /^(text|generic|paragraph|label|StaticText)$/.test(s.targets.get(a.ref)?.role ?? '')) {
          const words = s.targets.get(a.ref)!.name || ((s.targets.get(a.ref) as { text?: string }).text ?? '')
          const fs = await capped(fields(s.page)).catch(() => [])
          const box = fs.find((f) => (f.kind === 'checkbox' && match(f.label.split(': ').pop()!, words) === 3) || (f.kind === 'radio' && f.choices?.some((c) => match(c, words) === 3)))
          if (box) {
            const r = await setField(s.page, fs, `F${box.id}`, box.kind === 'radio' ? words : 'yes', (el, v) => choose(s, el, v, a))
            out.records.push({ action: a, ok: r.ok, ...(r.ok ? { note: `${words} → ${r.note}` } : { error: r.note }) } as Rec)
            await settle(s)
            if (i < actions.length - 1) await refresh(s)
            continue
          }
        }
        if (a.type === 'select' && a.ref && s.targets.has(a.ref)) {
          const el = s.page.locator(`aria-ref=${a.ref}`)
          const native = await el.evaluate((e) => e.tagName === 'SELECT').catch(() => true)
          if (!native) {
            // form: "Texas, Ohio" in a custom multi-select is two choices, each chosen in turn
            const v = a.values?.[0] ?? ''
            const parts = form && /,\s/.test(v) && !(await s.page.getByRole('option', { name: v }).count().catch(() => 0)) ? v.split(/\s*,\s*/) : [v]
            let rec = await choose(s, el, parts[0], a)
            for (const part of parts.slice(1)) if (rec.ok) rec = await choose(s, el, part, a)
            out.records.push(rec)
            if (!rec.ok) return out
            await settle(s)
            if (i < actions.length - 1) await refresh(s)
            continue
          }
        }
        const before = s.page.url()
        // effect: a link that already led to an error page isn't clicked again (set 18: "Facebook de la
        // biblioteca" clicked twelve times, the model taking it for the menu's "La biblioteca")
        const broken = ((s as unknown as { broken?: Map<string, string> }).broken ??= new Map())
        const hrefNow = effect && a.type === 'click' && a.ref && broken.size ? await linkOf(s, a.ref) : ''
        if (hrefNow && broken.has(hrefNow)) {
          out.records.push({ action: a, ok: false, error: `Not clicked: "${broken.get(hrefNow)}" (${hrefNow}) led to an error page before. It is not the link you want: pick another one by its name.` } as Rec)
          return out
        }
        // effect: the page's text before a click, to tell the model when the click changed nothing (every
        // click came back ok, and a model repeated one that did nothing until the step limit)
        const was = effect && a.type === 'click' && a.ref ? await pageSig(s, a.ref) : ''
        const r = await runActions(s, [a], ops)
        // a link that won't take a click (in a closed menu, under an overlay) is followed by its address
        const failed = r.records.at(-1)
        if (bounce && a.type === 'click' && a.ref && failed && !failed.ok && /did not respond|covered|not visible|outside of the viewport/i.test(failed.error ?? '')) {
          const href = await linkOf(s, a.ref)
          if (href && !href.startsWith('javascript:') && href.split('#')[0] !== before.split('#')[0]) {
            await s.page.goto(href, { waitUntil: 'domcontentloaded', timeout: 20_000 }).catch(() => {})
            await settle(s)
            Object.assign(failed, { ok: true, error: undefined, note: `The link didn't take a click, so I opened its address: ${href}` })
            out.records.push(...r.records)
            return out
          }
        }
        const last = r.records.at(-1)
        // a menu toggle ("#") that stays on the page is followed by the same-named link of its menu, though a
        // carousel changed the text meanwhile (bakita.go.tz)
        const toggle = was && last?.ok && s.page.url().split('#')[0] === before.split('#')[0] && /^(#.*)?$/.test(await s.page.locator(`aria-ref=${a.ref}`).evaluate((e) => e.closest('a')?.getAttribute('href') ?? 'x', undefined, { timeout: 1000 }).catch(() => 'x'))
        if (toggle) {
          const href = await linkOf(s, a.ref!)
          if (href && /^https?:/.test(href) && href.split('#')[0] !== before.split('#')[0]) {
            await s.page.goto(href, { waitUntil: 'domcontentloaded', timeout: 20_000 }).catch(() => {})
            await settle(s)
            last!.note = `"${s.targets.get(a.ref!)?.name ?? 'That'}" only opens a menu, so I opened its page: ${href}`
          }
        }
        if (!toggle && was && last?.ok && s.page.url().split('#')[0] === before.split('#')[0] && (await pageSig(s, a.ref!)) === was) {
          // a link that changed nothing is followed by its address; anything else is said to have done nothing
          const href = await linkOf(s, a.ref!)
          if (href && /^https?:/.test(href) && href.split('#')[0] !== before.split('#')[0]) {
            await s.page.goto(href, { waitUntil: 'domcontentloaded', timeout: 20_000 }).catch(() => {})
            await settle(s)
            last.note = `The click changed nothing, so I opened the link's address: ${href}`
          } else last.note = 'The click changed nothing on the page (no new page, no new text). Clicking it again won\'t help: use another link, navigate, or finish with what you have.'
        }
        // effect: a click that lands on the browser's error page goes back (set 13: the same broken link clicked
        // seven times, each time a step to find the way back)
        // A page that fails once can be a dropped connection (nb.rs, set 18): it is opened once more first.
        if (effect && a.type === 'click' && last?.ok && s.page.url().startsWith('chrome-error:')) {
          await s.page.goto(before, { waitUntil: 'domcontentloaded', timeout: 20_000 }).catch(() => {})
          await settle(s)
          const href = a.ref ? await linkOf(s, a.ref) : ''
          const name = (a.ref && s.targets.get(a.ref)?.name?.trim()) || 'That link'
          const again = href && /^https?:/.test(href) ? await s.page.goto(href, { waitUntil: 'domcontentloaded', timeout: 20_000 }).then(() => !s.page.url().startsWith('chrome-error:'), () => false) : false
          if (again) {
            await settle(s)
            last.note = `"${name}" failed to load once; I opened it again: ${href}`
          } else {
            if (s.page.url() !== before) await s.page.goto(before, { waitUntil: 'domcontentloaded', timeout: 20_000 }).catch(() => {}), await settle(s)
            if (href) broken.set(href, name)
            last.note = `"${name}"${href ? ` (${href})` : ''} leads to an error page (it is broken), so I went back to ${before}. Don't click it again: use another link, or navigate to a page you have seen.`
          }
        }
        out.records.push(...r.records)
        out.extracted.push(...r.extracted)
        if (bounce && a.type === 'navigate' && r.records.every((x) => x.ok) && (await dead(s))) {
          const bad = s.page.url()
          await s.page.goto(before, { waitUntil: 'domcontentloaded', timeout: 20_000 }).catch(() => {})
          await settle(s)
          const rec = out.records.at(-1)!
          rec.note = `${bad} has no page (it came back empty or "not found"), so I went back to ${before}. Don't guess addresses: use the links on this page.`
          return out
        }
        if (r.done || r.ask || r.takeover) return { ...out, done: r.done, ask: r.ask, takeover: r.takeover }
        if (r.records.some((x) => !x.ok) || s.page.url() !== before) return out
        if (i < actions.length - 1 && ['click', 'select', 'type', 'press'].includes(a.type)) await refresh(s)
      }
      return out
    },
  }
}

// the address a clicked link leads to. The element may be gone after the click (a closed dialog): without a
// limit this waits Playwright's 30 s for it. A link with no address of its own (a hidden copy of a menu, as on
// pandi.id) takes the address of a link with the same name elsewhere on the page.
async function linkOf(s: Session, ref: string): Promise<string> {
  const own = await s.page.locator(`aria-ref=${ref}`).evaluate((e) => (e.closest('a') as HTMLAnchorElement | null)?.href ?? '', undefined, { timeout: 1000 }).catch(() => '')
  // a menu toggle's "#" leads nowhere: bakita.go.tz's "Kuhusu Sisi" is "#" and opens a menu holding a
  // "Kuhusu Sisi" link to the page itself
  const here = s.page.url().split('#')[0]
  if (own && /^https?:/.test(own) && own.split('#')[0] !== here) return own
  const name = s.targets.get(ref)?.name?.trim()
  if (!name) return own
  return String(await capped(s.page.evaluate(([n, h]) => [...document.querySelectorAll('a[href]')].map((a) => a as HTMLAnchorElement).find((a) => a.innerText.trim().toLowerCase() === n.toLowerCase() && /^https?:/.test(a.href) && a.href.split('#')[0] !== h)?.href ?? '', [name, here] as [string, string]), 2000).catch(() => '')) || own
}

// the page's text as length and a hash: equal before and after an action means it changed nothing
// with the state of the page's controls and the clicked element's classes: a toggle, a box or a slider changes
// those and not the text (set 5: each bootstrap4-toggle click was called a no-op, so the model clicked it back)
// and of its frames' too: a click in an embedded demo changes only its frame (set 26: every click in DevExtreme's,
// Wijmo's and Smart's frames was called a no-op)
async function pageSig(s: Session, ref?: string): Promise<string> {
  const text = (await Promise.all(s.page.frames().slice(0, 8).map((fr) => capped(fr.evaluate(() => {
    const st = [...document.querySelectorAll('input, select, textarea, [aria-checked], [aria-pressed], [aria-expanded], [aria-selected], [aria-valuenow]')].map((e) => {
      const i = e as HTMLInputElement
      return `${i.value ?? ''}${i.checked ? '1' : ''}${e.getAttribute('aria-checked') ?? ''}${e.getAttribute('aria-pressed') ?? ''}${e.getAttribute('aria-expanded') ?? ''}${e.getAttribute('aria-selected') ?? ''}${e.getAttribute('aria-valuenow') ?? ''}`
    }).join('|')
    // and what web components hold in their open shadow roots (set 27, Ignite: its combo changed only in there)
    let sh = ''
    for (const e of [...document.querySelectorAll('*')].filter((x) => x.shadowRoot).slice(0, 300)) {
      const r = e.shadowRoot!
      sh += (r.textContent ?? '').slice(0, 2000) + [...r.querySelectorAll('input, [aria-selected], [aria-checked], [aria-expanded]')].map((x) => `${(x as HTMLInputElement).value ?? ''}${x.getAttribute('aria-selected') ?? ''}${x.getAttribute('aria-checked') ?? ''}${x.getAttribute('aria-expanded') ?? ''}`).join('|')
    }
    const t = (document.body?.innerText ?? '') + st + sh
    let h = 0
    for (let i = 0; i < t.length; i++) h = (h * 31 + t.charCodeAt(i)) | 0
    return `${t.length}:${h}`
  })).then(String).catch(() => '')))).join(',')
  const cls = ref ? await s.page.locator(`aria-ref=${ref}`).evaluate((e) => [e, e.parentElement, e.parentElement?.parentElement].map((x) => x?.getAttribute('class') ?? '').join('/'), undefined, { timeout: 1000 }).catch(() => '') : ''
  return `${text}:${cls}`
}

// a custom dropdown: open it and click the option by its text (in the box's own frame: set 30, qooxdoo's demo),
// scrolling its list for one out of sight, else type the text and press Enter
export async function choose(s: Session, el: ReturnType<Session['page']['locator']>, value: string, a: AgentAction): Promise<Rec> {
  const page = s.page
  const fr = (await el.elementHandle({ timeout: 2000 }).then((h) => h?.ownerFrame()).catch(() => null)) ?? page.mainFrame()
  const shows = async () => String(await el.evaluate((e) => ((e as HTMLElement).innerText ?? '') + ' ' + ((e as HTMLInputElement).value ?? ''), undefined, { timeout: 1000 }).catch(() => '')).replace(/\s+/g, ' ').trim()
  const tries: [string, () => Promise<unknown>][] = [
    ['option', async () => {
      await el.click({ timeout: 3000 })
      await fr.getByRole('option', { name: value }).first().click({ timeout: 2000 })
    }],
    ['text', async () => {
      await el.click({ timeout: 3000 }).catch(() => {})
      const o = fr.getByText(value, { exact: true }).first()
      // a list taller than its popup shows the rest as it scrolls (qooxdoo: Item 21 of 50)
      const box = await el.boundingBox().catch(() => null)
      for (let k = 0; k < 12 && box && !(await o.isVisible().catch(() => false)); k++) { await page.mouse.move(box.x + box.width / 2, box.y + box.height + 50); await page.mouse.wheel(0, 120); await page.waitForTimeout(150) }
      await o.click({ timeout: 2000 })
    }],
    ['typed', async () => {
      await el.click({ timeout: 3000 }).catch(() => {})
      await page.keyboard.type(value, { delay: 20 })
      await page.waitForTimeout(400)
      await page.keyboard.press('Enter')
    }],
  ]
  let last = ''
  for (const [how, run] of tries) {
    try {
      await run()
      // typing is told as done only when the box shows the value after (set 30: qooxdoo took none of it)
      if (how === 'typed') { await page.waitForTimeout(300); const t = await shows(); if (t && !t.toLowerCase().includes(value.toLowerCase())) return { action: a, ok: false, error: `Couldn't choose ${value} in that dropdown: typing it and pressing Enter left it showing "${t.slice(0, 60)}". Open it and click the option.` } as Rec }
      return { action: a, ok: true, note: `Chose ${value} (${how === 'typed' ? 'typed it and pressed Enter' : 'clicked the option'})` } as Rec
    } catch (e) {
      last = String(e).split('\n')[0].slice(0, 120)
      await page.keyboard.press('Escape').catch(() => {})
    }
  }
  return { action: a, ok: false, error: `Couldn't choose ${value} in that dropdown: ${last}` } as Rec
}

// ---- fill: a field by its label

interface Line { role: string; name: string; ref: string; text: string }
const fold = (t: string) => t.toLowerCase().replace(/[‘’ʻʼ`´]/g, "'").replace(/[*:()]/g, ' ').replace(/\s+/g, ' ').trim()
const FIELD = /^(textbox|combobox|searchbox|spinbutton|radio|checkbox|listbox)$/
function lines(text: string): Line[] {
  const out: Line[] = []
  for (const l of text.split('\n')) {
    const m = l.match(/^\s*- (\w+)(?: "((?:[^"\\]|\\.)*)")?(.*)$/)
    if (!m) continue
    const [, role, name = '', tail] = m
    const ref = tail.match(/\[ref=(\w+)\]/)?.[1] ?? ''
    const text = tail.replace(/\[[^\]]*\]/g, '').replace(/^\s*:?\s*/, '').trim()
    out.push({ role, name, ref, text })
  }
  return out
}
// how well a line's words say the label: 3 the same, 2 one holds the other as a whole word, 0
// neither; less the difference in length, so "Select City" says City better than "State and City"
function says(l: Line, label: string): number {
  const a = fold(label)
  let best = 0
  const word = (big: string, small: string) => new RegExp(`(^|[^\\p{L}])${small.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}($|[^\\p{L}])`, 'u').test(big)
  for (const t of [l.name, l.text].map(fold).filter(Boolean)) {
    const n = t === a ? 3 : word(t, a) || (t.length > 3 && word(a, t)) ? 2 - Math.abs(t.length - a.length) / 100 : 0
    best = Math.max(best, n)
  }
  return best
}
const top = <T,>(xs: T[], score: (x: T) => number) => xs.map((x) => [x, score(x)] as const).filter(([, n]) => n > 0).sort((p, q) => q[1] - p[1])[0]?.[0]
// a date however it was written (2001-04-12, 12 April 2001, April 12, 2001, 04/12/2001 as month first) as yyyy-mm-dd
export function isoDate(v: string): string | null {
  const t = v.trim().toLowerCase()
  const pad = (n: number) => String(n).padStart(2, '0')
  const ok = (y: number, m: number, d: number) => (m >= 1 && m <= 12 && d >= 1 && d <= 31 ? `${y}-${pad(m)}-${pad(d)}` : null)
  let m = t.match(/^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})/)
  if (m) return ok(+m[1], +m[2], +m[3])
  m = t.match(/^(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]{3,})\.?,?\s+(\d{4})/)
  if (m && MONTHS.indexOf(m[2].slice(0, 3)) >= 0) return ok(+m[3], MONTHS.indexOf(m[2].slice(0, 3)) + 1, +m[1])
  m = t.match(/^([a-z]{3,})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})/)
  if (m && MONTHS.indexOf(m[1].slice(0, 3)) >= 0) return ok(+m[3], MONTHS.indexOf(m[1].slice(0, 3)) + 1, +m[2])
  m = t.match(/^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})/)
  if (m) return +m[1] > 12 ? ok(+m[3], +m[2], +m[1]) : ok(+m[3], +m[1], +m[2])
  return null
}
const MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
async function fill(s: Session, label: string, value: string, a: AgentAction, widgets = false): Promise<Rec> {
  const page = s.page
  const ls = lines((await snapshot(page)).text)
  const fields = ls.filter((l) => (FIELD.test(l.role) || (widgets && l.role === 'slider')) && l.ref)
  // the field named so, else the first field after the text that names it
  let field = fields.map((l) => [l, says(l, label)] as const).filter(([, n]) => n).sort((x, y) => y[1] - x[1])[0]?.[0]
  let group: Line[] = []
  if (!field || /radio|checkbox/.test(field.role)) {
    // every text that names it, best first (in an open dialog first): the first with a field soon after
    const inDialog = new Set<number>()
    let d = -1
    ls.forEach((l, i) => { if (l.role === 'dialog') d = i; if (d >= 0) inDialog.add(i) })
    const ats = ls.map((_, i) => i).filter((i) => !FIELD.test(ls[i].role) && says(ls[i], label) > 0).sort((p, q) => Number(inDialog.has(q)) - Number(inDialog.has(p)) || says(ls[q], label) - says(ls[p], label))
    for (const at of ats) {
      const after = ls.slice(at + 1, at + 12)
      const f = after.find((l) => FIELD.test(l.role) && l.ref)
      if (!f) continue
      group = after.filter((l) => /radio|checkbox/.test(l.role) && l.ref)
      field = f
      break
    }
  }
  if (!field) return { action: a, ok: false, error: `No field labelled "${label}" on the page.` } as Rec
  const el = page.locator(`aria-ref=${field.ref}`)
  try {
    if (/radio|checkbox/.test(field.role)) {
      // a choice in the group after the label (or the box itself when the label names it)
      const want = value.split(/\s*,\s*/).filter(Boolean)
      const picked: string[] = []
      for (const w of want) {
        const box = group.length ? top(group, (l) => says(l, w)) : /^(yes|true|on|tick|check(ed)?)$/i.test(w) || says(field, w) ? field : undefined
        if (!box) return { action: a, ok: false, error: `"${label}" has no choice "${w}" (it has ${group.map((g) => g.name).join(', ') || field.name}).` } as Rec
        const b = page.locator(`aria-ref=${box.ref}`)
        if (!(await b.isChecked().catch(() => false))) await b.check({ force: true, timeout: 3000 }).catch(() => page.getByText(box.name, { exact: true }).first().click({ timeout: 3000 }))
        picked.push(`${box.name}: ${(await b.isChecked().catch(() => false)) ? 'checked' : 'NOT checked'}`)
      }
      return { action: a, ok: true, note: `${label} → ${picked.join(', ')}` } as Rec
    }
    if (field.role === 'combobox' || field.role === 'listbox') {
      const isSelect = await el.evaluate((e) => e.tagName === 'SELECT').catch(() => false)
      if (isSelect) await el.selectOption({ label: value }).catch(() => el.selectOption(value))
      else {
        const r = await choose(s, el, value, a)
        if (!r.ok) return r
      }
      const shown = await el.evaluate((e) => (e as HTMLSelectElement).selectedOptions?.[0]?.text ?? (e.closest('[class*=control]') as HTMLElement | null)?.innerText ?? e.parentElement?.parentElement?.innerText ?? '').catch(() => '')
      return { action: a, ok: true, note: `${label} → now "${String(shown).replace(/\s+/g, ' ').trim().slice(0, 80)}"` } as Rec
    }
    // widgets: a slider is set to the number (a native range input directly, a custom one by arrow keys),
    // and a native date input gets the date as yyyy-mm-dd, the only form it takes, from however it was written
    if (widgets) {
      const kind = await el.evaluate((e) => (e.tagName === 'INPUT' ? (e as HTMLInputElement).type : e.getAttribute('role') ?? '')).catch(() => '')
      if (kind === 'range' || kind === 'slider') {
        const want = Number(value.match(/-?\d+(\.\d+)?/)?.[0])
        if (!Number.isFinite(want)) return { action: a, ok: false, error: `"${value}" is not a number for the slider "${label}".` } as Rec
        if (kind === 'range')
          await el.evaluate((e, v) => {
            const i = e as HTMLInputElement
            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(i, String(v))
            i.dispatchEvent(new Event('input', { bubbles: true }))
            i.dispatchEvent(new Event('change', { bubbles: true }))
          }, want)
        else {
          await el.focus()
          for (let n = 0; n < 200; n++) {
            const now = Number(await el.getAttribute('aria-valuenow'))
            if (!Number.isFinite(now) || now === want) break
            await page.keyboard.press(now < want ? 'ArrowRight' : 'ArrowLeft')
          }
        }
        const now = kind === 'range' ? await el.inputValue().catch(() => '') : await el.getAttribute('aria-valuenow')
        return { action: a, ok: true, note: `${label} → now ${now}` } as Rec
      }
      if (/^(date|datetime-local|month)$/.test(kind)) {
        const iso = isoDate(value)
        if (!iso) return { action: a, ok: false, error: `Couldn't read "${value}" as a date: write it like 2001-04-12.` } as Rec
        await el.fill(kind === 'month' ? iso.slice(0, 7) : kind === 'datetime-local' ? `${iso}T00:00` : iso, { timeout: 5000 })
        return { action: a, ok: true, note: `${label} → now "${await el.inputValue().catch(() => '')}"` } as Rec
      }
    }
    // a text field; a date picker takes the date typed over its current one in its own format
    const current = await el.inputValue().catch(() => '')
    let v = value
    const dm = current.match(/^\d{1,2} ([A-Za-z]{3}) \d{4}$/)
    if (dm || /date|birth|дата/i.test(label)) {
      const p = value.match(/(\d{1,2})\s+([A-Za-z]+)\s*,?\s*(\d{4})/)
      if (p && dm) v = `${p[1].padStart(2, '0')} ${p[2].slice(0, 3)[0].toUpperCase()}${p[2].slice(1, 3).toLowerCase()} ${p[3]}`
      await el.click({ timeout: 3000 })
      await page.keyboard.press('ControlOrMeta+a')
      await page.keyboard.type(v, { delay: 15 })
      await page.keyboard.press('Enter')
      await page.keyboard.press('Escape').catch(() => {})
    } else await el.fill(v, { timeout: 5000 })
    const now = await el.inputValue().catch(() => '')
    return { action: a, ok: true, note: `${label} → now "${now.slice(0, 80)}"${now.trim() !== v.trim() && !dm ? ' (not what was asked: check it)' : ''}` } as Rec
  } catch (e) {
    return { action: a, ok: false, error: `Couldn't fill "${label}": ${String(e).split('\n')[0].slice(0, 120)}` } as Rec
  }
}

// a box set to a state: its checked state read (a native box, aria-checked, or a react-checkbox-tree
// icon's class), and clicked only when it differs; "half" (a parent with some children ticked) counts
// as not checked for check and as checked for nothing: uncheck leaves a half box alone
export async function boxState(s: Session, ref: string): Promise<string> {
  return s.page.locator(`aria-ref=${ref}`).evaluate(BOX_STATE).catch(() => 'unknown')
}
const BOX_STATE = (e: Element) => {
    const box = (e.matches('input') ? e : e.querySelector('input[type=checkbox], input[type=radio]') ?? e.closest('label')?.querySelector('input') ?? (e.closest('label') && (e.closest('label') as HTMLLabelElement).htmlFor ? document.getElementById((e.closest('label') as HTMLLabelElement).htmlFor) : null)) as HTMLInputElement | null
    const aria = e.getAttribute('aria-checked') ?? e.closest('[aria-checked]')?.getAttribute('aria-checked')
    if (aria === 'mixed') return 'half'
    if (aria === 'true' || aria === 'false') return aria === 'true' ? 'on' : 'off'
    const icon = (e.closest('label') ?? e).querySelector('.rct-icon-half-check, .rct-icon-check, .rct-icon-uncheck')
    if (icon) return icon.classList.contains('rct-icon-half-check') ? 'half' : icon.classList.contains('rct-icon-check') ? 'on' : 'off'
    if (box) return box.indeterminate ? 'half' : box.checked ? 'on' : 'off'
    return 'unknown'
}
export async function setChecked(s: Session, ref: string, on: boolean): Promise<string> {
  const el = s.page.locator(`aria-ref=${ref}`)
  const state = () => el.evaluate(BOX_STATE).catch(() => 'unknown')
  const before = await state()
  if ((on && before === 'on') || (!on && (before === 'off' || before === 'half'))) return `already ${before === 'half' ? 'partly ticked (some of its boxes)' : before === 'on' ? 'ticked' : 'not ticked'}: left as it is`
  try {
    await el.click({ timeout: 3000 }).catch(() => el.click({ timeout: 3000, force: true }))
  } catch (e) {
    return `Couldn't ${on ? 'tick' : 'untick'} it: ${String(e).split('\n')[0].slice(0, 100)}`
  }
  const after = await state()
  return `${on ? 'ticked' : 'unticked'}: now ${after === 'on' ? 'ticked' : after === 'off' ? 'not ticked' : after === 'half' ? 'partly ticked' : 'unknown state'}`
}
