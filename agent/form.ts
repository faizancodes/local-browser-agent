// A page's form fields read by code: every control with the words that label it, its kind, its
// choices and its value, so a field is found by its label even when the page never names it for
// screen readers; and each kind set the way it takes a value
import type { Page, Frame } from 'playwright'
import { isoDate } from './exec.ts'
import { readFileSync } from 'node:fs'
import { BOX_FEATURES, WORDS, TAGS, ROLES } from './boxfeat.ts'

// a learned box model (boxmodel.json: boosted trees over what each element looks like) finds the boxes the rules below
// miss; only its sure ones count. BOXML=0 turns it off
const BOXMODEL = (() => { if (process.env.BOXML === '0') return 'null'; try { return readFileSync(process.env.BOXMODEL || new URL('./boxmodel.json', import.meta.url), 'utf8') } catch { return 'null' } })()
const BOXTH = Number(process.env.BOXTH || 0.9)

export interface Field { id: number; kind: string; label: string; value: string; choices?: string[]; min?: string; max?: string; frame?: number }

// runs in the page: marks each control data-af=N and returns them; a radio group is one field
export const FIELDS = `(() => {
  const vis = (e) => { const r = e.getBoundingClientRect(); const st = getComputedStyle(e); return (r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none') || (e.tagName === 'INPUT' && (e.type === 'radio' || e.type === 'checkbox') && e.labels && [...e.labels].some((l) => l.getBoundingClientRect().width > 0)) }
  const clean = (t) => (t || '').replace(/[\\u200b-\\u200d\\ufeff]/g, '').replace(/\\s+/g, ' ').replace(/[*:]+\\s*$/, '').trim().slice(0, 80)
  const own = (e) => {
    if (e.getAttribute('aria-label')) return e.getAttribute('aria-label')
    const lb = e.getAttribute('aria-labelledby')
    if (lb) { const t = lb.split(/\\s+/).map((i) => document.getElementById(i)?.innerText ?? '').join(' '); if (t.trim()) return t }
    if (e.labels && e.labels.length) { const t = [...e.labels].map((l) => l.innerText).join(' '); if (t.trim()) return t }
    // a custom element is no form control to the browser: its label for= is found by hand (Red Hat's rh-select)
    if (e.tagName.includes('-') && (e.getAttribute('label-text') || e.getAttribute('label'))) return e.getAttribute('label-text') || e.getAttribute('label')
    if (e.id && e.tagName.includes('-')) { const l = e.getRootNode().querySelector?.('label[for="' + CSS.escape(e.id) + '"]'); if (l && l.innerText.trim()) return l.innerText }
    return ''
  }
  // the nearest text before the control: a previous sibling's, else its parent's previous sibling's, three levels up
  const before = (e) => {
    let n = e
    for (let up = 0; up < 7 && n; up++, n = n.parentElement) {
      let p = n.previousElementSibling
      while (p) { const t = /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE)$/.test(p.tagName) ? '' : p.innerText?.trim(); if (t && /[{};]|=>/.test(t)) { p = p.previousElementSibling; continue } if (t && !p.querySelector('input,select,textarea')) return t.split('\\n').pop(); if (t) break; p = p.previousElementSibling }
    }
    return ''
  }
  // the text right beside a box: after it up to the next control, else just before it
  const near = (e) => {
    const t = (n) => n.nodeType === 3 ? n.textContent : n.nodeType === 1 && !n.matches('input,select,textarea') && !n.querySelector('input,select,textarea') ? n.innerText : null
    for (const dir of ['nextSibling', 'previousSibling']) {
      let n = e[dir]
      while (n) { const x = t(n); if (x === null) break; if (x.trim()) return x.trim().split('\\n')[0]; n = n[dir] }
    }
    return ''
  }
  const groupLabel = (e, named = true) => {
    const fs = e.closest('fieldset'); const lg = fs?.querySelector('legend')?.innerText
    if (lg) return lg
    const rg = e.closest('[role=radiogroup],[role=group]'); if (rg && own(rg)) return own(rg)
    return before(e.closest('label') ?? e) || (named ? e.name : '') || ''
  }
  // Deep selector that pierces open Shadow DOM roots (capped to avoid runaway traversal on huge pages)
  const qDeep = (root, sel) => {
    const res = []
    const seen = new Set()
    let visited = 0
    const visit = (r) => {
      if (!r || !r.querySelectorAll || visited > 4000) return
      for (const el of r.querySelectorAll(sel)) if (!seen.has(el)) { seen.add(el); res.push(el) }
      for (const el of r.querySelectorAll('*')) {
        if (++visited > 4000) return
        if (el.shadowRoot) visit(el.shadowRoot)
      }
    }
    visit(root)
    return res
  }
  for (const e of qDeep(document, '[data-af]')) e.removeAttribute('data-af')
  for (const e of qDeep(document, '[data-afw]')) e.removeAttribute('data-afw')
  const out = []; let n = 0; let lastEl = null; let lastName = false
  // what the box model says of each element that could be a box (none when it is off)
  const M = ${BOXMODEL}
  const score = (f) => { let z = M.init; for (const t of M.trees) { let k = 0; while (t.l[k] !== -1) k = f[t.f[k]] <= t.t[k] ? t.l[k] : t.r[k]; z += M.lr * t.v[k] } return 1 / (1 + Math.exp(-z)) }
  const scored = M ? (${BOX_FEATURES})(${JSON.stringify(WORDS)}, ${JSON.stringify(TAGS)}, ${JSON.stringify(ROLES)}).map((x) => ({ e: x.e, p: score(x.f) })) : []
  const groups = new Map()
  // a widget a library draws over a hidden select or input (selectize, tom-select, slim select, virtual select,
  // tagify, chosen, bootstrap-select) is one field, read and set through the library: its own boxes are skipped
  const $ = window.jQuery
  // the nearest heading above an element in the page's order: demo pages name each example by one
  // or text styled as one: a card's or demo's title (Naive UI: .n-card-header__main), a legend, role=heading
  const HEADQ = 'h1,h2,h3,h4,h5,h6,[role=heading],legend,[class*=card-header i],[class*=card-title i],[class*=header__main],[class*=demo-title i],[class*=example-title i],[class*=section-title i]'
  const heady = (x) => vis(x) && !x.querySelector('input,select,textarea,button,[role=combobox]') && (x.innerText || '').trim().length > 0 && (x.innerText || '').trim().length < 80
  const headingOf = (e) => {
    let x = e
    for (let i = 0; i < 400 && x && x !== document.body; i++) {
      if (x.previousElementSibling) {
        x = x.previousElementSibling
        if (/^H[1-6]$/.test(x.tagName)) return x.innerText
        if (x.matches(HEADQ) && heady(x)) return x.innerText
        const hs = [...(x.querySelectorAll?.(HEADQ) ?? [])].filter((h) => /^H[1-6]$/.test(h.tagName) || heady(h))
        if (hs.length) return hs[hs.length - 1].innerText
      } else x = x.parentElement
    }
    return ''
  }
  const libOf = (e) => e.tagName.includes('-') && 'value' in e && !e.matches('div') ? 'wc' : e.tagName === 'INPUT' && e.type === 'hidden' && e.parentElement?.matches('.ui.dropdown') && !e.parentElement.querySelector('select') && $ && $.fn.dropdown ? 'semantic' : e.tagName === 'SELECT' && e.closest('.choices') && e.classList.contains('choices__input') ? 'choices' : e.selectize ? 'selectize' : e.tomselect ? 'tomselect' : e.slim ? 'slim' : e.__tagify && e.tagName === 'INPUT' ? 'tagify' : typeof e.setValue === 'function' && e.virtualSelect ? 'virtual' : $ && $(e).data && $(e).data('chosen') ? 'chosen' : $ && $(e).data && $(e).data('selectpicker') ? 'selectpicker' : ''
  const wraps = []
  // boxes over a hidden select that does not hold their state: set as comboboxes, by opening them
  const overSelect = new Set()
  const wcs = qDeep(document, '*').filter((x) => x.tagName.includes('-') && 'value' in x && x.querySelector(':scope > *') && [...x.children].some((c) => /OPTION|-ITEM$/.test(c.tagName) && c.tagName.includes('-')))
  for (const e of [...qDeep(document, 'select, input, div.vscomp-ele'), ...wcs]) {
    // a hidden native select that a visible box beside it stands for (select2, SumoSelect, bootstrap-multiselect,
    // Semantic UI, a dual listbox...: libraries code knows no API of) is set through the select itself
    const nativeWrap = (e) => {
      if (e.tagName !== 'SELECT' || e.options.length < 2 || (vis(e) && e.getBoundingClientRect().width > 2 && getComputedStyle(e).opacity !== '0') || e.closest('[data-afw]')) return null
      const sib = e.nextElementSibling, par = e.parentElement
      // the surest box within three levels, the outer of two near-equal ones
      let top = null
      for (let up = 0, x = par; up < 3 && x && x !== document.body && [...x.querySelectorAll('select')].filter((s) => s.options.length > 1).length <= 1; up++, x = x.parentElement) top = x
      const best = top && scored.filter((s) => s.p >= 0.5 && top.contains(s.e) && vis(s.e)).sort((a, b) => b.p - a.p > 0.02 ? 1 : a.p - b.p > 0.02 ? -1 : (b.e.contains(a.e) ? 1 : -1))[0]
      // a box that shows nothing of a select nobody chose in stands for its own state, set by opening it (Syncfusion)
      if (best && !e.multiple && ![...e.options].some((o) => o.defaultSelected) && !(best.e.innerText + ' ' + [...best.e.querySelectorAll('input')].map((i) => i.value).join(' ')).includes(e.selectedOptions[0]?.text.trim() || '\u0000')) { overSelect.add(best.e); return null }
      if (best) return best.e
      return sib && vis(sib) && !/^(SELECT|INPUT|TEXTAREA|SCRIPT|LABEL)$/.test(sib.tagName) ? sib : par && vis(par) ? par : null
    }
    // a disabled box takes nothing: not a field (BsMultiSelect's "disabled" twin was planned in place of the real one)
    if (e.disabled || e.closest('fieldset[disabled]')) continue
    const lib = libOf(e) || (nativeWrap(e) ? 'native' : '')
    if (!lib) continue
    let wrap = e, multi = false, choices = [], value = []
    try {
      if (lib === 'selectize' || lib === 'tomselect') {
        const s = lib === 'selectize' ? e.selectize : e.tomselect
        wrap = lib === 'selectize' ? s.$wrapper[0] : s.wrapper
        const lf = s.settings.labelField || 'text'
        multi = s.settings.maxItems !== 1
        choices = Object.values(s.options).map((o) => String(o[lf] ?? o.text ?? ''))
        value = s.items.map((v) => String(s.options[v]?.[lf] ?? v))
      } else if (lib === 'semantic') {
        // a Semantic UI dropdown built of divs: its items are the choices, the hidden input holds their values
        wrap = e.parentElement
        multi = wrap.classList.contains('multiple')
        const items = [...wrap.querySelectorAll('.menu .item')]
        choices = items.map((i) => i.textContent)
        const vs = e.value ? e.value.split(',') : []
        value = items.filter((i) => vs.includes(i.getAttribute('data-value') ?? i.textContent.trim())).map((i) => i.textContent)
      } else if (lib === 'choices') {
        // Choices.js keeps only the chosen options in the select: the others are items of its own list
        wrap = e.parentElement.closest('.choices') || e.parentElement
        while (wrap && !vis(wrap)) wrap = wrap.parentElement
        if (!wrap) continue
        multi = e.multiple
        value = [...e.selectedOptions].map((o) => o.text)
        choices = [...new Set([...value, ...[...e.parentElement.closest('.choices').querySelectorAll('.choices__list--dropdown .choices__item--choice[data-value]')].map((x) => x.textContent)])]
      } else if (lib === 'slim') {
        wrap = e.nextElementSibling || e
        multi = e.multiple
        const flat = (d) => d.flatMap((o) => o.options ? flat(o.options) : [o])
        const data = flat(e.slim.getData())
        choices = data.map((o) => String(o.text))
        value = data.filter((o) => o.selected).map((o) => String(o.text))
      } else if (lib === 'wc') {
        // a web component select: its option children hold value and text, its value property the chosen ones
        multi = !!e.multiple || /multi/.test(e.selectionMode ?? e.getAttribute('selection-mode') ?? '')
        // its options, those inside its option groups too (Red Hat: rh-option-group > rh-option), or its items named by
        // an attribute (Calcite: calcite-combobox-item heading="Agriculture")
        const os = [...e.querySelectorAll('*')].filter((c) => /OPTION|-ITEM$/.test(c.tagName) && !/GROUP/.test(c.tagName))
        const txt = (o) => (o.textContent || '').trim() || o.getAttribute('heading') || o.getAttribute('text-label') || o.getAttribute('label') || ''
        choices = os.map(txt)
        const vs = [].concat(e.value ?? []).flatMap((v) => multi && typeof v === 'string' ? v.split(' ') : [v]).map(String)
        const byVal = os.filter((o) => vs.includes(String(o.value ?? o.getAttribute('value'))))
        value = (byVal.length ? byVal : os.filter((o) => o.selected === true)).map(txt)
      } else if (lib === 'virtual') {
        multi = !!e.multiple
        const flat = (d) => d.flatMap((o) => o.options ? flat(o.options) : [o])
        const opts = flat(e.options || [])
        choices = opts.slice(0, 500).map((o) => String(o.label))
        const vs = [].concat(e.value ?? []).map(String)
        value = opts.filter((o) => vs.includes(String(o.value))).map((o) => String(o.label))
      } else if (lib === 'tagify') {
        const tg = e.__tagify
        wrap = tg.DOM.scope
        multi = true
        choices = (tg.settings.whitelist || []).map((w) => String(typeof w === 'object' ? w.value : w))
        value = tg.value.map((v) => String(v.value))
        if (tg.settings.mode === 'select') multi = false
      } else {
        wrap = lib === 'native' ? nativeWrap(e) : lib === 'chosen' ? (e.nextElementSibling || e) : (e.closest('.bootstrap-select') || e)
        multi = e.multiple
        choices = [...e.options].map((o) => clean(o.text))
        value = [...e.selectedOptions].map((o) => clean(o.text))
      }
    } catch (err) { continue }
    if (!vis(wrap) || wrap.hasAttribute('data-afw')) continue
    // a box's own caption beside its value, inside the box (Framework7's smart select: "Fruit  Apple")
    const inCaption = (w, vs) => { let t = clean(w.innerText); for (const x of [...vs].reverse()) { const i = t.lastIndexOf(clean(x)); if (i >= 0) t = t.slice(0, i) + ' ' + t.slice(i + clean(x).length) } t = clean(t.replace(/(\\s*[,;|]\\s*)+$/, '').replace(/\\s+([,;|]\\s*)+/g, ' ')); return t.length && t.length <= 30 && t.split(' ').length <= 4 && !/[.:;!?]$/.test(t) ? t : '' }
    const id = ++n
    wrap.setAttribute('data-afw', String(id))
    e.setAttribute('data-af', String(id)); e.setAttribute('data-aflib', lib)
    wraps.push([out.length, wrap, e])
    out.push({ id, kind: lib === 'tagify' && multi ? 'tags' : multi ? 'widgets' : 'widget', label: clean([headingOf(wrap).replace(/^\\s*#\\s*|[#¶]\\s*$/g, ''), own(e) || e.getAttribute('placeholder') || (lib === 'native' ? inCaption(wrap, value) || before(e) : '')].filter((x) => x && x.trim()).join(' › ') || before(wrap) || e.name || e.id), value: value.map(clean).join(', '), choices: choices.map(clean).filter(Boolean).slice(0, 500) })
  }
  // widgets sharing a label (a docs page's one heading over a table of options) get what is nearest them too
  for (const [i, wrap, e] of wraps) {
    if (out.filter((f) => f.label === out[i].label).length < 2) continue
    const row = wrap.closest('tr')
    const ctx = clean((row && row.cells[0] && row !== wrap ? row.cells[0].innerText : '') || before(e.tagName === 'SELECT' ? e : wrap))
    if (ctx && !out[i].label.includes(ctx)) out[i].label = clean(out[i].label + ' › ' + ctx)
  }
  // a combobox no library code knows (Element Plus, Quasar, Vuetify, PrimeVue, vue-multiselect, Downshift...):
  // one field per outermost visible combobox, set by opening it and clicking its options as a person would
  const CHIP = '[class*=tag i]:not([class*=tags i]), [class*=chip i]:not([class*=chips i]), [class*=pill i]:not([class*=pills i]):not([class*=pillgroup i]), [class*=token i], [class*=badge i], [class*=selected-item i]'
  // and a select drawn without ARIA (Arco): a read-only input in a box whose class says select, picker or cascader
  const bare = [...document.querySelectorAll('input[readonly], input[class*=select]')].filter((i) => !i.disabled && !i.closest('[role=combobox]')).map((i) => { let x = i.parentElement; for (let up = 0; up < 4 && x; up++, x = x.parentElement) if (/select|cascader|picker/i.test(String(x.className)) && !x.querySelector('select') && vis(x)) return x; return null }).filter(Boolean)
  // and any box that looks like one, whatever draws it (Alpine, MagicSuggest...): a bordered box, input-sized, with a
  // caret at its right edge and little text, not a link, a menu or an accordion of the site
  const bordered = (x) => { const s = getComputedStyle(x); return ['Top', 'Right', 'Bottom', 'Left'].some((d) => parseFloat(s['border' + d + 'Width']) >= 1 && !/rgba\\(.*, 0\\)|transparent/.test(s['border' + d + 'Color'])) || (s.boxShadow && s.boxShadow !== 'none') }
  for (const c of document.querySelectorAll('svg, i, [class*=arrow i], [class*=caret i], [class*=chevron i], [class*=trigger i]')) {
    if (!vis(c) || c.closest('[role=combobox], [data-afw], header, nav, [role=navigation], [class*=navbar], [class*=accordion i], [class*=menu i]:not([class*=select i])')) continue
    const cr = c.getBoundingClientRect()
    for (let up = 0, x = c.parentElement; up < 7 && x && x !== document.body; up++, x = x.parentElement) {
      const xr = x.getBoundingClientRect()
      if (xr.width < 60 || xr.width > 1000 || xr.height < 20 || xr.height > 90) continue
      // a button may be one (Alpine's select is a bordered button with a caret), not a submit or a button inside one
      if (xr.right - cr.right > 48 || x.closest('a[href]') || (x.parentElement && x.parentElement.closest('button')) || x.matches('button[type=submit], input[type=submit]')) break
      const ins = x.querySelectorAll('input:not([type=hidden]):not([type=checkbox]):not([type=radio]), select, textarea')
      if (ins.length > 1 || [...ins].some((i) => /^(date|time|datetime-local|month|week|number|email|password|tel|url|search|file|color|range)$/.test(i.type) || /date|search|calendar|mm\\/|dd\\//i.test((i.placeholder || '') + ' ' + (i.getAttribute('aria-label') || ''))) || x.querySelector('select') || (x.innerText || '').trim().length > 80 || !(bordered(x) || [...x.children].some((k) => /border/i.test(String(k.className)) && bordered(k)))) continue
      if (bare.some((b) => b.contains(x))) break
      for (let k = bare.length - 1; k >= 0; k--) if (x.contains(bare[k])) bare.splice(k, 1)
      bare.push(x)
      break
    }
  }
  for (const i of document.querySelectorAll('input:not([type]), input[type=text], input[type=search]')) {
    if (!vis(i) || i.closest('[role=combobox], [data-afw], header, nav')) continue
    for (let up = 0, x = i.parentElement; up < 3 && x && x !== document.body; up++, x = x.parentElement) {
      if ([...x.querySelectorAll('input:not([type=hidden])')].filter(vis).length > 1) break
      const has = [...x.querySelectorAll('*')].some((c) => !c.contains(i) && vis(c) && (c.innerText || '').trim() && (c.innerText || '').trim().length <= 40 && c.querySelector('button, [class*=close i], [class*=remove i], [aria-label*=emove i]'))
      if (!has) continue
      if (!bare.some((b) => b.contains(x) || x.contains(b))) bare.push(x)
      break
    }
  }
  {
    const taken = [...document.querySelectorAll('[role=combobox], [data-afw], [data-af]'), ...bare]
    for (const e of overSelect) if (e.isConnected && !taken.some((x) => x.contains(e) || e.contains(x))) { bare.push(e); taken.push(e) }
    for (const { e } of scored.filter((x) => x.p >= ${BOXTH} && x.e.isConnected).sort((a, b) => b.p - a.p)) {
      if (e.closest('header, nav, [role=navigation], [class*=navbar], a[href]') || taken.some((x) => x.contains(e) || e.contains(x))) continue
      bare.push(e); taken.push(e)
    }
  }
  // a chip in a combobox's box is that box's value, not a box (EUI's pills, a border and a close mark at the
  // right: the box then held three boxes and was read as its 2 px input, empty)
  for (let k = bare.length - 1; k >= 0; k--) {
    // a row of labelled buttons is a toolbar, not a box (Flowbite's demo bar: Edit on GitHub, Toggle full view...)
    if ([...bare[k].querySelectorAll('button, a[href], [role=button]')].filter((b) => vis(b) && b.getBoundingClientRect().width >= 24 && !/remove|delete|close|clear|[×✕✖]/i.test((b.getAttribute('aria-label') || '') + ' ' + (b.innerText || ''))).length >= (bare[k].querySelector('input:not([type=hidden])') ? 3 : 2)) { bare.splice(k, 1); continue }
    if (bare[k].querySelector('[role=combobox]')) continue
    for (let x = bare[k].parentElement, up = 0; x && up < 4; x = x.parentElement, up++) if (x.getBoundingClientRect().height < 160 && x.querySelector('[role=combobox]')) { bare.splice(k, 1); break }
  }
  // a button that opens a listbox is a select-only box by its ARIA (qooxdoo's SelectBox: role=button aria-haspopup=listbox)
  for (const x of qDeep(document, '[aria-haspopup=listbox]:not([role=combobox]):not(input)')) if (vis(x) && !x.closest('[role=combobox]') && !x.querySelector('[role=combobox]') && !bare.includes(x)) bare.push(x)
  for (const x of bare) x.setAttribute('data-afbox', '')
  const BOX = '[role=combobox], [data-afbox]'
  // a chip's close button is part of it, not a chip of its own (Arco: .arco-tag-close-btn)
  const CLOSE = '[class*=close], [class*=icon], [class*=remove], [role=button], svg'
  const chipy = (c) => c instanceof HTMLElement && !c.matches(CLOSE) && vis(c)
  const chipText = (c) => { const k = c.cloneNode(true); for (const x of k.querySelectorAll('button, [class*=close i], [class*=remove i], [role=button], svg')) x.remove(); return clean((k.textContent || '').replace(/[×✕✖]/g, '')).replace(/ x$/, '').replace(/^(?:remove|delete)\\s+(.+?)\\s*\\1$/i, '$1') }
  for (const e of [...qDeep(document, '[role=combobox]'), ...new Set(bare)]) {
    if (!vis(e) || e.disabled || e.closest('[data-afw]') || e.hasAttribute('data-af') || e.parentElement?.closest('[role=combobox]')) continue
    // a box drawn disabled, or over only disabled controls, takes nothing
    if (e.closest('[aria-disabled=true], .disabled, .is-disabled, fieldset[disabled]') || (e.querySelector('select:disabled, input:disabled') && !e.querySelector('select:not(:disabled), input:not(:disabled):not([type=hidden])'))) continue
    // a site's menus and search are not form boxes
    if (e.closest('header, nav, [role=navigation], [class*=navbar]') || (e.tagName === 'A' && e.hasAttribute('href'))) continue
    let wrap = e, narrow = e
    for (let up = 0, x = e.parentElement; up < 5 && x; up++, x = x.parentElement) {
      if (narrow === wrap && /select|multiselect|autocomplete|combo|field|picker|dropdown/i.test(String(x.className)) && x.querySelectorAll(BOX).length === 1) narrow = x
      // the box is the highest ancestor holding only this combobox and no heading, under 160 px: its chips with it
      // nor a description beside it (Naive UI's demo text)
      if (x.querySelectorAll(BOX).length > 1 || x.getBoundingClientRect().height > 160 || x.querySelector('h1,h2,h3,h4,h5,h6') || [...x.children].some((k) => !k.contains(e) && !k.querySelector('button, input, svg, [class*=close i], [class*=remove i]') && (k.innerText || '').trim().length > 40)) break
      wrap = x
    }
    const chips = [...wrap.querySelectorAll(CHIP)].filter((c) => chipy(c) && ![...c.querySelectorAll(CHIP)].some(chipy)).map(chipText).filter(Boolean)
    // what it shows, less its label, placeholder, hints and icons
    // (only text in sight: a list kept hidden in the box is not what it shows)
    const SKIP = 'label, [class*=__label], [class*=placeholder], [class*=hint], [class*=counter], [class*=icon], i, svg, input, [data-afopt]'
    const tw = document.createTreeWalker(wrap, NodeFilter.SHOW_TEXT)
    let seenTxt = ''
    // the box's caption, named by its aria-labelledby, is not what it shows (Base UI: "Languages")
    const lbls = (e.getAttribute('aria-labelledby') || '').split(/\\s+/).map((i) => i && document.getElementById(i)).filter((x) => x && !x.contains(e))
    for (let nd = tw.nextNode(); nd; nd = tw.nextNode()) { const pe = nd.parentElement; if (pe && pe.getClientRects().length && getComputedStyle(pe).visibility !== 'hidden' && !lbls.some((l) => l.contains(pe)) && !(pe.closest(SKIP) && wrap.contains(pe.closest(SKIP)) && !pe.closest(SKIP).contains(e))) seenTxt += ' ' + nd.textContent }
    const typed = e.tagName === 'INPUT' ? e.value : [...e.querySelectorAll('input:not([type=hidden]):not([aria-hidden=true])')].filter(vis).map((i) => i.value).join(' ')
    const txt = clean(typed || seenTxt.replace(/[×✕✖↓▾▼]/g, ''))
    const ph = e.getAttribute('placeholder') || ''
    // chips no class names give away (Tailwind): short texts in the box, each with its own close control
    if (!chips.length) {
      const cs = [...wrap.querySelectorAll('*')].filter((c) => !c.contains(e) && vis(c) && !c.matches('input, svg, svg *') && c.getBoundingClientRect().height < wrap.getBoundingClientRect().height * 0.9 && (c.innerText || '').trim().length > 0 && (c.innerText || '').trim().length <= 40 && c.querySelector('svg, button, [class*=close i], [class*=remove i], [role=button]') && c.getBoundingClientRect().right < wrap.getBoundingClientRect().right - 24)
      chips.push(...cs.filter((c) => !cs.some((d) => d !== c && c.contains(d))).map(chipText).filter(Boolean))
    }
    // chips no class names give away (Downshift): the box's text split at their close marks
    if (!chips.length && /[×✕✖]/.test(wrap.innerText)) chips.push(...wrap.innerText.split(/[×✕✖]/).slice(0, -1).map((x) => clean(x.split('\\n').pop())).filter(Boolean))
    const value = chips.length ? chips.join(', ') : txt === ph ? '' : txt
    const lb = e.getAttribute('aria-controls') || e.getAttribute('aria-owns')
    // a box that sums up its picks ("JavaScript (+1 more)", "3 selected") holds several (Base UI)
    const multi = chips.length > 1 || /\\(\\+\\d+ more\\)|^\\d+ (items |options )?selected$/i.test(value) || (lb && document.getElementById(lb)?.getAttribute('aria-multiselectable') === 'true') || /multi|(^|[-_\\s])tag(s|box|input|ger)?([-_\\s]|$)/i.test((() => { const c = []; for (let x = e; x; x = x.parentElement) { c.push(String(x.className)); if (x === wrap) break } return c.join(' ') + ' ' + String(narrow.className) })())
    const id = ++n
    wrap.setAttribute('data-afw', String(id))
    e.setAttribute('data-af', String(id))
    wraps.push([out.length, wrap, e])
    // its name, never its value; a short caption just before it is kept beside a name its markup gives (DevExtreme:
    // "Default mode" over a box named "Product"; Smart: the box's text taken for its name)
    const notValue = (x) => x && clean(x) && clean(x) !== clean(value) && !clean(value).startsWith(clean(x))
    const named = [own(e), ph].find(notValue) || ''
    const cap = [before(narrow), before(wrap)].find(notValue) || ''
    // a caption beside a name: only the text of the box's own previous sibling, holding no control
    const sib = [wrap.previousElementSibling, narrow.previousElementSibling].find((x) => x && !x.querySelector('input, select, textarea, button, [role=combobox]') && notValue(x.innerText) && clean(x.innerText).length <= 30 && /^[\\p{L} -]+$/u.test(clean(x.innerText)) && clean(x.innerText).split(' ').length <= 4)
    const side = sib ? clean(sib.innerText) : ''
    const parts = [headingOf(wrap).replace(/[#¶]\s*$/, ''), named && side && side !== clean(named) ? side : '', named || cap]
    out.push({ id, kind: multi ? 'combos' : 'combo', label: clean(parts.filter((x, i) => x && x.trim() && parts.indexOf(x) === i).join(' › ') || e.name || e.id), value, choices: [] })
  }
  const sel = 'input:not([type=hidden]):not([type=submit]):not([type=button]):not([type=reset]):not([type=image]), select, textarea, [role=slider], [role=combobox]:not(input), [role=switch], [role=checkbox]:not(input), [role=radio]:not(input), [contenteditable=true]'
  // an open dialog is the form: the page behind it can't be used until it closes
  const dlg = [...document.querySelectorAll('[role=dialog],[aria-modal=true],dialog[open],.modal.show')].filter((d) => vis(d)).pop()
  for (const e of qDeep(dlg ?? document, sel)) {
    if (!vis(e) || e.disabled || e.closest('[data-afw]') || e.hasAttribute('data-af')) continue
    // a custom box drawn beside a native select it stands for (select2, chosen) is that select: listed once
    if (!['INPUT', 'SELECT', 'TEXTAREA'].includes(e.tagName)) {
      let w = e, twin = null
      for (let up = 0; up < 5 && w && !twin; up++, w = w.parentElement) if (w.previousElementSibling?.tagName === 'SELECT' && w.previousElementSibling.hasAttribute('data-af')) twin = w
      if (twin) continue
    }
    const tag = e.tagName.toLowerCase(), type = (e.type || '').toLowerCase(), role = e.getAttribute('role') || ''
    const kind = tag === 'select' ? (e.multiple ? 'multiselect' : 'select') : tag === 'textarea' ? 'text' : role === 'slider' || type === 'range' ? 'slider' : type === 'radio' || role === 'radio' ? 'radio' : type === 'checkbox' || role === 'checkbox' || role === 'switch' ? 'checkbox' : role === 'combobox' ? 'dropdown' : ['date', 'datetime-local', 'month', 'time', 'week', 'color', 'file', 'number', 'email', 'password', 'tel', 'url', 'search'].includes(type) ? type : tag === 'input' ? 'text' : 'text'
    // a box is named by the text beside it first: a page's label for= can name the whole group instead
    const box = type === 'radio' || type === 'checkbox'
    const name = clean((box && near(e)) || own(e) || (e.closest('label') && !e.labels?.length ? e.closest('label').innerText : ''))
    if (kind === 'radio') {
      // the group: the nearest container with another radio in it (pages leave out or reuse names)
      let key = e.parentElement
      while (key && key.querySelectorAll('input[type=radio],[role=radio]').length < 2) key = key.parentElement
      key = key ?? document
      let g = groups.get(key)
      if (!g) { g = { id: ++n, kind: 'radio', label: clean(groupLabel(e)), value: '', choices: [] }; groups.set(key, g); out.push(g) }
      e.setAttribute('data-af', g.id + ':' + g.choices.length)
      g.choices.push(name || (e.value !== 'on' ? clean(e.value) : ''))
      if (e.checked || e.getAttribute('aria-checked') === 'true') g.value = name || e.value
      continue
    }
    const id = ++n
    e.setAttribute('data-af', String(id))
    // a sentence before it is an example's description, not its name: the example's heading goes first (Tag-it's "Minimal")
    const bf = !name && !e.placeholder ? before(e) : '', hd = bf.length >= 40 ? headingOf(e).trim() : ''
    const f = { id, kind, label: name || clean(e.placeholder || (hd && hd.length < 60 && !bf.includes(hd) ? hd + ' › ' + bf : bf) || e.name || e.id), value: '' }
    // boxes in a row with one label (day, month, year) share it: "Date Of Birth (2)"
    const prev = e.previousElementSibling?.hasAttribute?.('data-af') ? e.previousElementSibling : lastEl && !lastName && (lastEl.parentElement === e.parentElement || lastEl.parentElement?.parentElement === e.parentElement?.parentElement) ? lastEl : null
    if (!name && !e.placeholder && prev?.hasAttribute?.('data-af')) {
      const pf = out.find((x) => String(x.id) === prev.getAttribute('data-af'))
      if (pf) { const base = pf.label.replace(/ \\(\\d+\\)$/, ''); const k = Number(pf.label.match(/ \\((\\d+)\\)$/)?.[1] ?? 1) + 1; f.label = base + ' (' + k + ')' }
    }
    // a box among others is named with its question too ("Hobbies: Reading"), so it isn't taken for another field
    if (kind === 'checkbox' && name) {
      let c = e.parentElement
      while (c && c.querySelectorAll('input[type=checkbox],[role=checkbox]').length < 2 && c !== document.body) c = c.parentElement
      const q = c && c !== document.body ? clean(groupLabel(c.querySelector('input[type=checkbox],[role=checkbox]'), false)) : ''
      if (q && q.length < 40 && !q.toLowerCase().includes(name.toLowerCase())) f.label = q + ': ' + name
    }
    if (kind === 'checkbox') f.value = (e.checked || e.getAttribute('aria-checked') === 'true') ? 'ticked' : 'not ticked'
    else if (kind === 'select' || kind === 'multiselect') { f.choices = [...e.options].map((o) => clean(o.text)).slice(0, 500); f.value = [...e.selectedOptions].map((o) => clean(o.text)).join(', ') }
    else if (kind === 'slider') { f.value = e.value ?? e.getAttribute('aria-valuenow') ?? ''; f.min = e.min || e.getAttribute('aria-valuemin') || ''; f.max = e.max || e.getAttribute('aria-valuemax') || '' }
    else if (e.isContentEditable) f.value = clean(e.innerText)
    else f.value = String(e.value ?? '').slice(0, 80)
    if (!f.label && e.placeholder) f.label = clean(e.placeholder)
    out.push(f)
    lastEl = e; lastName = !!name
  }
  // a custom list (a box that opens a hidden list of options right after it, like a multi-select of chips)
  for (const list of (dlg ?? document).querySelectorAll('ul, [role=listbox]')) {
    const holder = vis(list) ? null : (list.parentElement && !vis(list.parentElement) ? list.parentElement : list)
    const trigger = holder?.previousElementSibling
    const items = [...list.querySelectorAll(':scope > li, [role=option]')]
    // a menu of links is navigation, not a choice
    if (list.querySelector('a[href]:not([href="#"]):not([href^="javascript"])')) continue
    if (!trigger || !vis(trigger) || items.length < 3 || trigger.hasAttribute('data-af') || trigger.querySelector('[data-af], a[href]')) continue
    const choices = items.map((i) => clean(i.textContent)).filter((t) => t && t.length < 40)
    if (choices.length < 3) continue
    const id = ++n
    trigger.setAttribute('data-af', String(id)); list.setAttribute('data-afl', String(id))
    out.push({ id, kind: 'list', label: clean(before(trigger) || trigger.getAttribute('aria-label') || trigger.id), value: clean(trigger.innerText).replace(/\\s*×\\s*/g, ', '), choices })
  }
  return out
})()`

// and those of the page's visible frames (a docs site's demos in iframes: DevExtreme, Wijmo, Preline), numbered
// from 101, 201... with the frame they are in
const FRAMED = new WeakMap<Page, Frame[]>()
const FIELDS_CACHE = new WeakMap<Page, { url: string; query: string; fs: Field[] }>()

export interface FieldsOptions {
  /** Task prompt used to prioritize matching iframes when a page has >16 frames. */
  query?: string
  /** Bypass the per-page cache and re-scan the DOM. */
  force?: boolean
  /** Scan only the top document (used for fast readback after mutating a top-level field). */
  topOnly?: boolean
}

/** Invalidates the cached field list for a page after a mutating action or navigation. */
export function invalidateFields(page: Page): void {
  FIELDS_CACHE.delete(page)
}

const queryTerms = (q: string): string[] =>
  [...new Set((q.toLowerCase().match(/[\p{L}\p{N}]{3,}/gu) ?? []))].filter((w) => !/^(the|and|for|with|from|that|this|into|then|not|all|select|choose|pick|fill|set|page|example|nothing|submit)$/.test(w))

const headingScore = (text: string, terms: string[]): number => {
  if (!text || !terms.length) return 0
  const low = text.toLowerCase()
  let hits = 0
  for (const w of terms) if (low.includes(w)) hits++
  return hits
}

export async function fields(page: Page, opts: FieldsOptions = {}): Promise<Field[]> {
  const isRealPage = typeof (page as Partial<Page>).mainFrame === 'function'
  const query = opts.query ?? ''
  const url = isRealPage ? page.url() : ''
  if (isRealPage && !opts.force && !opts.topOnly) {
    const cached = FIELDS_CACHE.get(page)
    if (cached && cached.url === url && cached.query === query) return cached.fs
  }

  const top = (await page.evaluate(FIELDS).catch(() => [])) as Field[]
  if (!isRealPage || opts.topOnly) return top

  const childFrames = page.frames().slice(1, 60)
  if (!childFrames.length) {
    FIELDS_CACHE.set(page, { url, query, fs: top })
    return top
  }

  // Collect metadata for all candidate iframes in parallel (instead of sequentially)
  const vh = page.viewportSize()?.height ?? 900
  const terms = queryTerms(query)
  const metas = await Promise.all(
    childFrames.map(async (fr, idx) => {
      const el = await fr.frameElement().catch(() => null)
      const box = el && (await el.boundingBox().catch(() => null))
      if (!el || !box || box.width < 100 || box.height < 40) return null
      const head = String(
        await el
          .evaluate((e) => {
            const hs = [...document.querySelectorAll('h1,h2,h3,h4,[role=heading]')].filter(
              (h) => h.compareDocumentPosition(e) & Node.DOCUMENT_POSITION_FOLLOWING,
            )
            return (hs.at(-1)?.textContent ?? '').replace(/[#¶\u200b]/g, '').replace(/\s+/g, ' ').trim().slice(0, 60)
          })
          .catch(() => ''),
      )
      const title = head ? '' : String((await el.getAttribute('title').catch(() => '')) ?? '').trim()
      const label = head || (title.length < 60 ? title : '')
      const dist = box.y < 0 ? -box.y - box.height : Math.max(0, box.y - vh)
      const rel = headingScore(label, terms)
      return { fr, idx, dist, rel, label }
    }),
  )
  const valid = metas.filter((m): m is NonNullable<typeof m> => m !== null)
  // Prioritize iframes whose heading/title matches the task, then nearest to the viewport; keep document order
  const picked = valid
    .sort((a, b) => b.rel - a.rel || a.dist - b.dist)
    .slice(0, 16)
    .sort((a, b) => a.idx - b.idx)

  FRAMED.set(
    page,
    picked.map((m) => m.fr),
  )
  const inner = await Promise.all(
    picked.map((m, k) =>
      (Promise.race([m.fr.evaluate(FIELDS).catch(() => []), new Promise((r) => setTimeout(() => r([]), 6000))]) as Promise<Field[]>).then((fs) =>
        fs
          .filter((f) => f.id < 100)
          .map((f) => ({
            ...f,
            id: f.id + 100 * (k + 1),
            frame: k + 1,
            label: m.label && !f.label.toLowerCase().includes(m.label.toLowerCase()) ? `${m.label} › ${f.label}` : f.label,
          })),
      ),
    ),
  )
  const all = [...top, ...inner.flat()]
  FIELDS_CACHE.set(page, { url, query, fs: all })
  return all
}

/**
 * Selects up to `limit` fields, prioritizing fields whose label, section heading, or choices match `query`,
 * while preserving original page order.
 */
export function rankFields(fs: Field[], query: string, limit = 40): Field[] {
  if (fs.length <= limit) return fs
  const terms = queryTerms(query)
  if (!terms.length) return fs.slice(0, limit)
  const scored = fs.map((f, i) => {
    const hay = `${f.label} ${(f.choices ?? []).slice(0, 20).join(' ')}`.toLowerCase()
    let s = 0
    for (const w of terms) if (hay.includes(w)) s++
    return { f, i, s }
  })
  const picked = new Set(
    scored
      .sort((a, b) => b.s - a.s || a.i - b.i)
      .slice(0, limit)
      .map((x) => x.i),
  )
  return fs.filter((_, i) => picked.has(i))
}

// the number a field in this frame has in fields(): its own number plus 100 for each frame before it (0: the page)
export function frameBase(page: Page, fr: Frame | null | undefined): number {
  if (!fr || fr === page.mainFrame()) return 0
  const k = FRAMED.get(page)?.indexOf(fr) ?? -1
  return k < 0 ? -1 : 100 * (k + 1)
}

// a frame acts as the page for its fields: its own elements, the page's keyboard, and the page's mouse at points
// the frame measured (moved by where the frame is)
function framePage(page: Page, fr: Frame): Page {
  const at = async () => (await fr.frameElement().then((e) => e.boundingBox()).catch(() => null)) ?? { x: 0, y: 0 }
  const mouse = {
    click: async (x: number, y: number, o?: object) => { const b = await at(); return page.mouse.click(x + b.x, y + b.y, o) },
    move: async (x: number, y: number, o?: object) => { const b = await at(); return page.mouse.move(x + b.x, y + b.y, o) },
    dblclick: async (x: number, y: number, o?: object) => { const b = await at(); return page.mouse.dblclick(x + b.x, y + b.y, o) },
    down: (o?: object) => page.mouse.down(o), up: (o?: object) => page.mouse.up(o), wheel: (dx: number, dy: number) => page.mouse.wheel(dx, dy),
  }
  return new Proxy(fr, { get: (t, k) => (k === 'mouse' ? mouse : k === 'keyboard' ? page.keyboard : k === 'waitForTimeout' ? page.waitForTimeout.bind(page) : typeof (t as never)[k] === 'function' ? ((t as never)[k] as Function).bind(t) : (t as never)[k]) }) as unknown as Page
}

// the fields as lines for the model
export function fieldsView(fs: Field[]): string {
  // boxes that share a label are told apart by their place among them (Carbon's three "With layer › Label"
  // boxes read the same, and the task names "the third one")
  const same = new Map<string, number>(), nth = new Map<Field, string>()
  for (const f of fs) same.set(f.label, (same.get(f.label) ?? 0) + 1)
  const seenL = new Map<string, number>()
  for (const f of fs) if ((same.get(f.label) ?? 0) > 1) { const k = (seenL.get(f.label) ?? 0) + 1; seenL.set(f.label, k); nth.set(f, ` (the ${['', '1st', '2nd', '3rd'][k] ?? k + 'th'} of ${same.get(f.label)} boxes with this label, in page order)`) }
  return fs
    .map((f) => {
      const ch = f.choices?.length ? ` choices: ${f.choices.slice(0, 12).map((c) => c || '(no label)').join(' | ')}${f.choices.length > 12 ? ` | … ${f.choices.length - 12} more` : ''}` : ''
      const range = f.kind === 'slider' && (f.min || f.max) ? ` ${f.min}–${f.max}` : ''
      const whole = f.kind === 'widgets' || f.kind === 'tags' || f.kind === 'combos' ? ' (fill it with just the changes, like "+add this, -remove that": items not named stay)' : ''
      return `F${f.id} ${f.kind}${range}${whole} "${f.label}"${nth.get(f) ?? ''} = "${f.value}"${ch}`
    })
    .join('\n')
}

const fold = (t: string) => t.toLowerCase().replace(/[‘’ʻʼ`´]/g, "'").replace(/[*:()]/g, ' ').replace(/\s+/g, ' ').trim()
const wordIn = (big: string, small: string) => !!small && new RegExp(`(^|[^\\p{L}\\p{N}])${small.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}($|[^\\p{L}\\p{N}])`, 'u').test(big)
// how well text says the label: 3 the same, 2 one holds the other as whole words (less the length difference), 0
export function match(text: string, label: string): number {
  const a = fold(label), t = fold(text)
  if (!a || !t) return 0
  if (a === t) return 3
  if (wordIn(t, a) || (t.length > 2 && wordIn(a, t))) return 2 - Math.abs(t.length - a.length) / 100
  return 0
}
const YES = /^(yes|true|on|tick(ed)?|check(ed)?|select(ed)?|1)$/i
const NO = /^(no|false|off|untick(ed)?|uncheck(ed)?|unselect(ed)?|clear(ed)?|0)$/i

// the field a fill names: F7, else the field so labelled, else a box or a radio choice that the label or
// the value names (fill "Hobbies" "Reading": the box beside Reading), so a choice the page never grouped
// under its question is still found
export function pick(fs: Field[], label: string, value: string): { f: Field; value: string } | null {
  const id = label.match(/^\s*F(\d+)\s*$/i)
  if (id) { const f = fs.find((x) => x.id === Number(id[1])); return f ? { f, value } : null }
  const best = <T,>(xs: T[], score: (x: T) => number) => xs.map((x) => [x, score(x)] as const).filter(([, n]) => n > 0).sort((p, q) => q[1] - p[1])[0]?.[0]
  // of the fields the label names: one whose part (heading › label) it is exactly, and one whose choices hold
  // the values asked, first (a docs page with "Selection" and "Multiple Selection", two boxes under one heading)
  const want = value.split(/\s*,\s*/).map((v) => v.replace(/^[+-]/, '').trim()).filter(Boolean)
  const named = best(fs, (f) => {
    const n = match(f.label, label)
    if (!n) return 0
    const part = f.label.split(' › ').some((s) => fold(s) === fold(label)) ? 0.5 : 0
    const held = f.choices?.length && want.length ? want.filter((w) => f.choices!.some((c) => match(c, w) >= 2)).length / want.length : 0
    // a heading's name means its first box: the boxes under it tie, and the first is kept
    if (fold(f.label.split(' › ')[0]) === fold(label)) return 100 + 2 * held
    return n + part + 2 * held
  })
  // a box that the value names, near a label that names the group, beats a box called the group's name
  const boxes = fs.filter((f) => f.kind === 'checkbox')
  const parts = value.split(/\s*,\s*/).filter(Boolean)
  if ((!named || named.kind === 'checkbox') && parts.length && !parts.every((p) => YES.test(p) || NO.test(p)) && parts.every((p) => boxes.some((b) => match(b.label, p) >= 1)))
    return { f: { id: -1, kind: 'boxes', label, value: '' }, value }
  if (named) return { f: named, value }
  const radio = fs.find((f) => f.kind === 'radio' && f.choices?.some((c) => match(c, value) >= 1 || match(c, label) >= 1))
  if (radio) return { f: radio, value: radio.choices!.some((c) => match(c, value) >= 1) ? value : label }
  const box = best(boxes, (b) => match(b.label, label))
  return box ? { f: box, value } : null
}

// in the page: a date picker set through its library (bootstrap-datepicker, jQuery UI, flatpickr, pikaday), else ''
const SET_DATE = (e: Element, iso: string) => {
  const [y, m, d] = iso.split('-').map(Number)
  const dt = new Date(y, m - 1, d)
  const w = window as unknown as { jQuery?: ((x: Element) => { data: (k: string) => unknown; datepicker: (...a: unknown[]) => unknown; hasClass: (c: string) => boolean; trigger: (t: string) => void }) }
  const $ = w.jQuery
  if ($) {
    for (const t of [e, e.closest('.date, .input-group, [data-provide=datepicker]')]) {
      if (t && $(t).data('datepicker')) { $(t).datepicker('setDate', dt); $(e).trigger('change'); return 'datepicker' }
    }
    if ($(e).hasClass('hasDatepicker')) { $(e).datepicker('setDate', dt); $(e).trigger('change'); return 'jquery-ui' }
  }
  const any = e as unknown as { _flatpickr?: { setDate: (d: Date, fire: boolean) => void } }
  if (any._flatpickr) { any._flatpickr.setDate(dt, true); return 'flatpickr' }
  return ''
}

// in the page: a library widget set to exactly these choices (labels: the choice each wanted text matched,
// or null where none did: created when the widget allows it, else "no …")
const SET_WIDGET = `(e, a) => {
  const lib = e.getAttribute('data-aflib')
  const $ = window.jQuery
  const clean = (t) => String(t ?? '').replace(/\\s+/g, ' ').replace(/[*:]+\\s*$/, '').trim().slice(0, 80)
  const same = (x, w) => clean(x).toLowerCase() === clean(w).toLowerCase()
  // each wanted value: the choice it matched, else a choice with its exact text (the list read may be cut short)
  const want = a.texts.map((t, i) => a.labels[i] ?? t)
  const flat = (d) => d.flatMap((o) => o.options ? flat(o.options) : [o])
  if (lib === 'selectize' || lib === 'tomselect') {
    const s = lib === 'selectize' ? e.selectize : e.tomselect
    const lf = s.settings.labelField || 'text'
    const key = (w) => Object.entries(s.options).find(([, o]) => same(o[lf] ?? o.text, w))?.[0]
    const keys = want.map(key)
    const lost = want.filter((w, i) => !keys[i])
    if (lost.length && !s.settings.create) return 'no choice ' + lost.join(', ')
    // only what differs changes: unwanted items out, wanted ones in, new ones created
    if (s.settings.maxItems === 1) { if (keys[0]) s.setValue(keys[0]); else s.createItem(want[0]); return lib }
    for (const v of [...s.items]) if (!keys.includes(v)) s.removeItem(v)
    want.forEach((w, i) => { if (keys[i]) { if (!s.items.includes(keys[i])) s.addItem(keys[i]) } else s.createItem(w) })
    return lib
  }
  if (lib === 'semantic') {
    const items = [...e.parentElement.querySelectorAll('.menu .item')]
    const vals = want.map((w) => { const i = items.find((i) => same(i.textContent, w)); return i ? (i.getAttribute('data-value') ?? i.textContent.trim()) : null })
    const lost = want.filter((w, i) => vals[i] == null)
    if (lost.length) return 'no choice ' + lost.join(', ')
    const multi = e.parentElement.classList.contains('multiple')
    $(e.parentElement).dropdown(multi ? 'set exactly' : 'set selected', multi ? vals : vals[0])
    const got = e.value.split(',')
    return vals.every((v) => got.includes(v)) ? lib : 'no choice ' + want.filter((w, i) => !got.includes(vals[i])).join(', ') + ' (the box did not take it)'
  }
  if (lib === 'choices') {
    // no instance on the element: its own events choose (mousedown on an item) and remove (Backspace, the last item)
    const w = e.parentElement.closest('.choices')
    const now = () => [...e.selectedOptions].map((o) => o.text)
    const item = (x) => [...w.querySelectorAll('.choices__list--dropdown .choices__item--choice[data-value]')].find((i) => same(i.textContent, x))
    const choose = (x) => { const i = item(x); if (!i) return false; for (const t of ['mousedown', 'mouseup', 'click']) i.dispatchEvent(new MouseEvent(t, { bubbles: true })); return true }
    const goal = e.multiple ? want : want.slice(0, 1)
    const has = (xs) => goal.length === xs.length && goal.every((g) => xs.some((x) => same(x, g)))
    if (has(now())) return lib
    if (!e.multiple) { if (!choose(goal[0])) return 'no choice ' + goal[0]; return has(now()) ? lib : 'no choice ' + goal[0] + ' (the box did not take it)' }
    // an item with its own remove button is removed by it; else all go by Backspace and the wanted ones come back
    const chosen = () => [...w.querySelectorAll('.choices__list--multiple .choices__item[data-value]')]
    for (const it of chosen()) {
      const btn = it.querySelector('.choices__button')
      if (btn && !goal.some((g) => same(it.firstChild?.textContent ?? it.textContent, g))) for (const t of ['mousedown', 'mouseup', 'click']) btn.dispatchEvent(new MouseEvent(t, { bubbles: true }))
    }
    const inp = w.querySelector('input.choices__input')
    if (now().some((x) => !goal.some((g) => same(x, g)))) for (let k = now().length; k > 0 && inp; k--) { inp.focus(); inp.dispatchEvent(new KeyboardEvent('keydown', { key: 'Backspace', keyCode: 8, bubbles: true })) }
    const lost = goal.filter((g) => !now().some((x) => same(x, g)) && !choose(g))
    if (lost.length) return 'no choice ' + lost.join(', ')
    if (has(now())) return lib
    const extra = now().filter((x) => !goal.some((g) => same(x, g)))
    return extra.length ? 'could not remove ' + extra.join(', ') : 'no choice ' + goal.filter((g) => !now().some((x) => same(x, g))).join(', ') + ' (the box did not take it)'
  }
  if (lib === 'slim') {
    const data = flat(e.slim.getData())
    const vals = want.map((w) => data.find((o) => same(o.text, w))?.value)
    const lost = want.filter((w, i) => vals[i] == null)
    if (lost.length) return 'no choice ' + lost.join(', ')
    e.slim.setSelected(e.multiple ? vals : vals[0])
    return lib
  }
  if (lib === 'wc') {
    const os = [...e.querySelectorAll('*')].filter((c) => /OPTION|-ITEM$/.test(c.tagName) && !/GROUP/.test(c.tagName))
    const txt = (o) => (o.textContent || '').trim() || o.getAttribute('heading') || o.getAttribute('text-label') || o.getAttribute('label') || ''
    const picks = want.map((w) => os.find((o) => same(txt(o), w)))
    const vals = picks.map((o) => o ? String(o.value ?? o.getAttribute('value')) : null)
    const lost = want.filter((w, i) => vals[i] == null)
    if (lost.length) return 'no choice ' + lost.join(', ')
    const pre = e.tagName.toLowerCase().split('-')[0]
    const multi = e.multiple || /multi/.test(e.selectionMode ?? e.getAttribute('selection-mode') ?? '')
    e.value = multi ? vals : vals[0]
    // its own events too (Shoelace: sl-input, sl-change)
    for (const n of ['input', 'change', pre + '-input', pre + '-change']) e.dispatchEvent(new Event(n, { bubbles: true, composed: true }))
    const now = [].concat(e.value ?? []).map(String)
    if (vals.every((v) => now.includes(v))) return lib
    // else items that each say whether they are chosen are set so (Calcite: its value follows its items' selected)
    if (os.some((o) => typeof o.selected === 'boolean')) {
      for (const o of os) o.selected = picks.includes(o)
      for (const n of ['change', pre + '-change', pre + '-combobox-change']) e.dispatchEvent(new Event(n, { bubbles: true, composed: true }))
      return picks.every((o) => o.selected) ? lib : 'could not set ' + want.join(', ')
    }
    return 'could not set ' + want.join(', ')
  }
  if (lib === 'virtual') {
    const opts = flat(e.options || [])
    const wordHit = (label, w) => { const a = clean(label).toLowerCase(), b = clean(w).toLowerCase(); return b && new RegExp('(^|[^a-z0-9])' + b.replace(/[.*+?^\${}()|[\\]\\\\]/g, '\\\\$&') + '($|[^a-z0-9])').test(a) }
    const vals = want.map((w) => (opts.find((o) => same(o.label, w)) ?? opts.find((o) => same(String(o.value ?? ''), w)) ?? opts.find((o) => wordHit(o.label, w)))?.value)
    const lost = want.filter((w, i) => vals[i] == null)
    if (lost.length) return 'no choice ' + lost.join(', ')
    e.setValue(e.multiple ? vals : vals[0])
    return lib
  }
  if (lib === 'tagify') {
    const tg = e.__tagify
    const now = tg.value.map((v) => String(v.value))
    for (const v of now) if (!want.some((w) => same(w, v))) tg.removeTags(v)
    const add = want.filter((w) => !now.some((v) => same(w, v)))
    if (add.length) tg.addTags(add)
    // the input it stands for gets its value when the widget updates (else only later, debounced)
    try { tg.update() } catch (err) {}
    const got = tg.value.map((v) => String(v.value))
    const lost = want.filter((w) => !got.some((v) => same(w, v)))
    return lost.length ? 'no choice ' + lost.join(', ') + ' (the box only takes its own choices)' : lib
  }
  // a select2 box that takes new tags gets each missing one as a new option
  const tags = lib === 'native' && $ && $(e).data && $(e).data('select2') && (($(e).data('select2').options || {}).options || {}).tags
  if (tags) for (const w of want) if (![...e.options].some((o) => same(o.text, w))) e.appendChild(new Option(w, w, false, false))
  const vals = want.map((w) => [...e.options].find((o) => same(o.text, w))?.value)
  const lost = want.filter((w, i) => vals[i] == null)
  if (lost.length) return 'no choice ' + lost.join(', ')
  if (lib === 'selectpicker') { $(e).selectpicker('val', e.multiple ? vals : vals[0]); return lib }
  if (lib === 'native') {
    for (const o of e.options) o.selected = e.multiple ? vals.includes(o.value) : o.value === vals[0]
    e.dispatchEvent(new Event('input', { bubbles: true })); e.dispatchEvent(new Event('change', { bubbles: true }))
    // the box drawn for it redraws from the select: each library's own refresh, when it is the one on the page
    if ($) for (const f of [() => $(e).trigger('change'), () => e.sumo && e.sumo.reload(), () => $(e).data('multiselect') && $(e).multiselect('refresh'), () => { const k = $(e).data('kendoMultiSelect') || $(e).data('kendoDropDownList') || $(e).data('kendoComboBox'); if (k) { k.value(e.multiple ? vals : vals[0]); k.trigger('change') } }, () => $(e).data('bootstrapDualListbox') && $(e).bootstrapDualListbox('refresh', true), () => { const dd = e.closest('.ui.dropdown'); if (dd && $.fn.dropdown) $(dd).dropdown('set exactly', e.multiple ? vals : vals[0]) }]) try { f() } catch (err) {}
    const got = [...e.selectedOptions].map((o) => o.value)
    return vals.every((v) => got.includes(v)) ? lib : 'no choice ' + want.filter((w, i) => !got.includes(vals[i])).join(', ') + ' (the box did not take it)'
  }
  $(e).val(e.multiple ? vals : vals[0]).trigger('change').trigger('chosen:updated')
  return lib
}`

// a field's text holds the date: its day, month (as a number or a name) and year, in any order
function sameDate(text: string, iso: string): boolean {
  const [y, m, d] = iso.split('-').map(Number)
  const t = text.toLowerCase()
  const mon = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'][m - 1]
  const nums = (t.match(/\d+/g) ?? []).map(Number)
  if (!nums.includes(y)) return false
  if (t.includes(mon)) return nums.includes(d)
  const rest = nums.filter((n) => n !== y)
  const at = isoDate(text)
  return at === iso || (rest[0] === m && rest[1] === d)
}

// a combobox set as a person would: open it, click each wanted option (typing to filter when it isn't
// listed), and take out what isn't wanted (its selected option clicked again, else its chip's close button)
const POPS = '[role=listbox], .el-select-dropdown, .q-menu, .v-overlay__content, [class*=select-dropdown], [class*=select-popup], [class*=picker-dropdown]'
async function setCombo(page: Page, f: Field, v: string): Promise<{ ok: boolean; note: string }> {
  // a box showing a list and given one holds several (Primer's multi-select panel reads as one button): its
  // chosen items are not clicked again, which would untick them
  if (f.kind === 'combo' && f.value.includes(',') && /,|^\s*[+-]/.test(v)) f = { ...f, kind: 'combos' }
  const el = page.locator(`[data-af="${f.id}"]`).first(), wrap = page.locator(`[data-afw="${f.id}"]`).first()
  let now = f.value ? f.value.split(/\s*,\s*/) : []
  let want = v.split(/\s*,\s*/).map((x) => x.trim()).filter(Boolean)
  let drop: string[] = []
  if (want.every((x) => /^[+-]/.test(x))) {
    drop = want.filter((x) => x[0] === '-').map((x) => x.slice(1).trim())
    want = want.filter((x) => x[0] === '+').map((x) => x.slice(1).trim())
  } else if (f.kind === 'combos') drop = now.filter((x) => !want.some((w) => fold(w) === fold(x)))
  const exact = (x: string) => new RegExp(`^\\s*${x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*$`, 'i')
  const listbox = async () => {
    const id = await el.evaluate((e) => e.getAttribute('aria-controls') || e.getAttribute('aria-owns') || e.querySelector('[aria-controls]')?.getAttribute('aria-controls') || '', undefined, { timeout: 1000 }).catch(() => '')
    const own = id ? page.locator(`[id="${id}"]`) : null
    if (own && (await own.isVisible().catch(() => false))) return own
    return page.locator(POPS.split(', ').map((s) => s + ':not([data-afstale]):visible').join(', ')).last()
  }
  // a list already open before this box was touched (a demo's always-open listbox) is not its list
  await page.evaluate(`(() => { for (const x of document.querySelectorAll('[data-afstale]')) x.removeAttribute('data-afstale'); for (const x of document.querySelectorAll(${JSON.stringify(POPS)})) if (x.getClientRects().length) x.setAttribute('data-afstale', '') })()`).catch(() => {})
  // its options: role=option, else the dropdown's option-classed items (Arco: li.arco-select-option)
  const known = async () => { const l = await listbox(); const r = l.getByRole('option'); return (await r.count().catch(() => 0)) ? r : l.locator('[class*=option]:not([class*=options]):not([class*=group]):not([class*=content]):not([class*=list])') }
  const knownShown = async () => { const l = await listbox(); return (await l.isVisible().catch(() => false)) && (await (await known()).count().catch(() => 0)) > 0 }
  // else, for a box no markup explains (Alpine, MagicSuggest): the short texts that became visible when it opened
  const fresh = page.locator('[data-afopt]:visible')
  const optsOf = async () => ((await knownShown()) ? known() : fresh)
  const shown = async () => (await knownShown()) || (await fresh.count().catch(() => 0)) > 0
  const seen = () => page.evaluate(`(() => { for (const x of document.querySelectorAll('[data-afopt]')) x.removeAttribute('data-afopt'); window.__afSeen = new WeakSet([...document.querySelectorAll('body *')].filter((x) => x.getClientRects().length && getComputedStyle(x).visibility !== 'hidden')) })()`).catch(() => {})
  const appeared = () => page.evaluate(`(() => { const seen = window.__afSeen; if (!seen) return 0; const w = document.querySelector('[data-af="${f.id}"]'); let n = 0
    for (const x of document.querySelectorAll('body *')) {
      if (seen.has(x) || !x.getClientRects().length || getComputedStyle(x).visibility === 'hidden' || (w && w.contains(x) && w.tagName !== 'INPUT' && !x.closest('ul,[class*=list i],[class*=menu i],[class*=drop i],[class*=option i]'))) continue
      const tx = (x.innerText || '').trim()
      if (!tx || tx.length > 80 || [...x.children].some((c) => (c.innerText || '').trim())) continue
      if (/^(INPUT|TEXTAREA|SELECT|SCRIPT|STYLE)$/.test(x.tagName)) continue
      // a hint's words ("Press Enter to add <b>svelte</b>") are not an option
      if (/press|enter to|to add|create|no results|not found|no match|no choices/i.test((x.parentElement && x.parentElement.innerText) || '')) continue
      x.setAttribute('data-afopt', ''); n++
    }
    return n })()`).catch(() => 0)
  const open = async () => {
    if (await shown()) return
    await seen()
    // clicked where nothing else is: its own input, else a point with no chip or remove button under it (a click
    // at a box's middle can land on a chip's remove button and drop it: Choices.js)
    await el.scrollIntoViewIfNeeded({ timeout: 1500 }).catch(() => {})
    const at = await el.evaluate((e) => {
      if (e.tagName === 'INPUT') return null
      const inp = [...e.querySelectorAll('input:not([type=hidden])')].find((i) => (i as HTMLElement).getClientRects().length && (i as HTMLElement).getBoundingClientRect().width > 4)
      const r = (inp ?? e).getBoundingClientRect()
      for (const [x, y] of [[r.left + r.width / 2, r.top + r.height / 2], [r.right - 12, r.top + r.height / 2], [r.left + 6, r.top + r.height / 2], [r.right - 12, r.bottom - 6], [r.left + 6, r.bottom - 6]]) {
        const h = document.elementFromPoint(x, y)
        if (h && e.contains(h) && !h.closest('button, [role=button], [class*=close i], [class*=remove i], [class*=tag i], [class*=chip i], [class*=pill i], [class*=item i]')) return { x, y }
      }
      return null
    }, undefined, { timeout: 1000 }).catch(() => null)
    if (at) await page.mouse.click(at.x, at.y).catch(() => {})
    else await el.click({ timeout: 3000 }).catch(() => wrap.click({ timeout: 3000 }).catch(() => {}))
    await page.waitForTimeout(400)
    // a combobox input opens on a key, not a click (Downshift)
    if (!(await shown())) { await el.focus({ timeout: 1000 }).catch(() => {}); await page.keyboard.press('ArrowDown').catch(() => {}); await page.waitForTimeout(300) }
    if (!(await knownShown())) await appeared()
  }
  // an option is its exact text, else starts with it (Downshift: "1984George Orwell"), else holds it as a word
  const option = async (x: string) => {
    const opts = await optsOf(), q = x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    for (const re of [exact(x), new RegExp(`^\\s*${q}`, 'i'), new RegExp(`(^|\\W)${q}(\\W|$)`, 'i')]) {
      // a hint that holds the text ("Press Enter to add svelte") is not an option
      const o = opts.filter({ hasText: re }).filter({ hasNotText: re === exact(x) ? /^\x00$/ : /press|enter to|to add|create|no results|not found|no match/i }).first()
      if (await o.count()) return o
    }
    return opts.filter({ hasText: exact(x) }).first()
  }
  // a box showing one item, or a count ("JavaScript (+1 more)"), and given a list: one whose open list holds several
  // (Base UI) is set as one; what it holds is read from the options marked chosen
  const summed = /\(\+\d+ more\)|^\d+ (items |options )?selected$/i.test(f.value)
  if ((f.kind === 'combo' && /,|^\s*[+-]/.test(v)) || summed) {
    await open()
    if (summed || (await (await listbox()).getAttribute('aria-multiselectable', { timeout: 500 }).catch(() => null)) === 'true') {
      f = { ...f, kind: 'combos' }
      const sel = await (await optsOf()).evaluateAll((os) => os.filter((o) => o.getAttribute('aria-selected') === 'true').map((o) => (o as HTMLElement).innerText.trim())).catch(() => [] as string[])
      if (sel.length) now = sel
      if (!v.split(/\s*,\s*/).every((x) => /^\s*[+-]/.test(x))) drop = now.filter((x) => !want.some((w) => fold(w) === fold(x)))
    }
  }
  // the box's own text input, not a read-only one drawn as its arrow or icon (Dojo: "▼" and "Χ" in readonly inputs)
  const input = async () => (await el.evaluate((e) => e.tagName === 'INPUT' && !(e as HTMLInputElement).readOnly, undefined, { timeout: 1000 }).catch(() => false)) ? el : (await wrap.locator('input:visible:not([readonly]):not([aria-hidden=true])').count()) ? wrap.locator('input:visible:not([readonly]):not([aria-hidden=true])').first() : wrap.locator('input:visible').first()
  const missed: string[] = []
  for (const x of drop) {
    await open()
    const o = await option(x)
    if ((await o.count()) && (await o.getAttribute('aria-selected', { timeout: 500 }).catch(() => null)) === 'true') { if (process.env.DEBUG_COMBO) console.log('  drop-by-option', x, await o.evaluate((e) => e.outerHTML.slice(0, 160))); await o.click({ timeout: 2000 }).catch(() => {}); await page.waitForTimeout(200); continue }
    // its chip's close button
    // its chip: in the box itself first, else in its wrapper outside the open list
    const inBox = (await el.evaluate((e) => e.tagName !== 'INPUT', undefined, { timeout: 1000 }).catch(() => false)) ? el.locator('*') : null
    const q = x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    // its text is the item, maybe with its close mark or a screen reader's "Remove x" (ng-multiselect: "Navsari x";
    // Instructure: "Remove Colorado Colorado")
    const chipIn = (scope: ReturnType<Page['locator']>) => scope.filter({ hasText: new RegExp(`^\\s*((remove|delete)\\s+)?${q}(\\s+${q})?\\s*([×✕✖x]|remove( item)?|delete|close)?\\s*$`, 'i') }).last()
    let chip = inBox ? chipIn(inBox) : chipIn(wrap.locator('*:not([data-afopt])'))
    if (inBox && !(await chip.count())) chip = chipIn(wrap.locator('*:not([data-afopt])'))
    const CL = 'button, [class*=close], [class*=remove], [class*=delete], [aria-label*=emove], [aria-label*=lear], [aria-label=Close]'
    // its own close mark first, so a neighbour's is not clicked
    let close = chip.locator(CL).or(chip.getByText(/^[×✕✖xX]$/)).first()
    // else the one close mark of the nearest ancestor holding just one, so a neighbour's or the box's own buttons are not clicked;
    // a mark inside another is the same one (Tag-it: a.tagit-close around span.ui-icon-close and a "×")
    for (let up = 1; up <= 3 && !(await close.count()); up++) {
      const a = chip.locator(`xpath=ancestor::*[${up}]`), c = a.locator(`:is(${CL}):not(:is(${CL}) *)`).or(a.getByText(/^[×✕✖xX]$/).locator(`xpath=self::*[not(ancestor::*[contains(@class,"close") or contains(@class,"remove") or contains(@class,"delete") or self::button])]`))
      if ((await c.count()) === 1) close = c
      else if (await c.count()) break
    }
    // else the chip is its own remove button (Instructure: a button "Remove Colorado" around the tag)
    if (!(await close.count())) {
      close = chip.locator('xpath=ancestor-or-self::*[self::button or @role="button"][1]').filter({ hasText: new RegExp(`^\\s*((remove|delete)\\s+)?${q}`, 'i') })
      // with its list closed first: the open list takes the click
      if ((await close.count()) && (await shown())) { await page.keyboard.press('Escape').catch(() => {}); await page.waitForTimeout(200) }
    }
    if (process.env.DEBUG_COMBO) console.log('  drop', x, await chip.count(), await chip.evaluate((e) => e.outerHTML.slice(0, 120)).catch(() => '-'), await close.count(), await close.evaluate((e) => e.outerHTML.slice(0, 120)).catch(() => '-'))
    if (await close.count()) await close.click({ timeout: 2000 }).catch(() => missed.push('-' + x))
    // no chip to close: a list that holds several takes a chosen option back by clicking it (Keen marks its picks
    // by class, not aria-selected); the box's text after says whether it went
    else if (f.kind === 'combos' && (await o.count())) { if (!(await shown())) await open(); await o.click({ timeout: 2000 }).catch(() => missed.push('-' + x)) }
    else missed.push('-' + x)
    await page.waitForTimeout(200)
  }
  for (const x of want) {
    if (f.kind === 'combos' && now.some((y) => fold(y) === fold(x)) && !drop.length) continue
    await open()
    let o = await option(x)
    // aria-selected can mean only highlighted (Downshift): taken as chosen when the box shows it too
    if ((await o.getAttribute('aria-selected', { timeout: 500 }).catch(() => null)) === 'true' && (f.kind === 'combo' ? fold(f.value) === fold(x) : now.some((y) => fold(y) === fold(x)) || (await (await listbox()).getAttribute('aria-multiselectable', { timeout: 500 }).catch(() => null)) === 'true')) continue
    if (!(await o.count())) {
      const i = await input()
      // typed into an empty input, not filled: clearing one deletes a chip in some boxes (Choices.js); over text, typed
      // key by key too, as a box searching on keystrokes needs (Dojo: a filled "Texas" found nothing)
      if (await i.count()) { if ((await i.inputValue({ timeout: 1000 }).catch(() => '')) === '') await i.pressSequentially(x, { delay: 30, timeout: 5000 }).catch(() => {}); else { await i.fill('', { timeout: 2000 }).catch(() => {}); await i.pressSequentially(x, { delay: 30, timeout: 5000 }).catch(() => i.fill(x).catch(() => {})) } await page.waitForTimeout(700); if (!(await knownShown())) await appeared(); o = await option(x)
        // options fetched as you type come late
        for (let k = 0; k < 4 && !(await o.count()); k++) { await page.waitForTimeout(500); if (!(await knownShown())) await appeared(); o = await option(x) } }
      if (!(await o.count())) {
        // a box that takes new entries makes one of the typed text
        if (await i.count()) { await i.press('Enter').catch(() => {}); await page.waitForTimeout(300) } else missed.push(x)
        continue
      }
    }
    if (process.env.DEBUG_COMBO) console.log('  want', x, await o.count(), await o.evaluate((e) => e.outerHTML.slice(0, 160)).catch(() => '-'))
    await o.click({ timeout: 2000 }).catch(() => missed.push(x))
    await page.waitForTimeout(250)
    // a click on a list still moving into place lands on its neighbour (set 30, Base UI: Express for Overnight): once more, settled
    if (f.kind === 'combo' && !missed.includes(x)) {
      const shows = String(await el.evaluate((e) => ((e as HTMLElement).innerText ?? '') + ' ' + ((e as HTMLInputElement).value ?? ''), undefined, { timeout: 1000 }).catch(() => ''))
      if (shows.trim() && !fold(shows).includes(fold(x))) { await open(); await page.waitForTimeout(400); const o2 = await option(x); if (await o2.count()) { await o2.click({ timeout: 2000 }).catch(() => {}); await page.waitForTimeout(250) } }
    }
  }
  // a one-choice box whose list never showed the value, with nothing to type in, is stepped through with the arrow keys
  // as a native select is (set 30, qooxdoo: its list won't open on a click in its frame; ArrowDown moves to the next item)
  if (f.kind === 'combo' && want.length === 1 && !drop.length && !(await (await input()).count())) {
    const txt = async () => String(await el.evaluate((e) => (e as HTMLElement).innerText, undefined, { timeout: 1000 }).catch(() => '')).replace(/\s+/g, ' ').trim()
    if (!wordIn(fold(await txt()), fold(want[0]))) {
      if (await shown()) { await page.keyboard.press('Escape').catch(() => {}); await page.waitForTimeout(150) }
      await el.focus({ timeout: 1000 }).catch(() => {})
      const stepTo = async (to: string) => {
        for (const key of ['ArrowDown', 'ArrowUp']) {
          let last = await txt()
          for (let k = 0; k < 80 && !wordIn(fold(last), fold(to)); k++) {
            await page.keyboard.press(key).catch(() => {}); await page.waitForTimeout(60)
            const t = await txt(); if (t === last) break; last = t
          }
          if (wordIn(fold(last), fold(to))) return true
        }
        return false
      }
      const was = f.value || (await txt())
      if (await stepTo(want[0])) { const m = missed.indexOf(want[0]); if (m >= 0) missed.splice(m, 1) }
      // not among them: back to what it showed
      else if (was) await stepTo(was)
      if (await shown()) await page.keyboard.press('Enter').catch(() => {})
    }
  }
  // each wanted value is set if its option says it is selected (a box can show "3 options selected")
  const picked = new Set<string>()
  if (f.kind === 'combos' || want.length > 1) {
    await open()
    for (const x of want) if ((await (await option(x)).getAttribute('aria-selected', { timeout: 500 }).catch(() => null)) === 'true') picked.add(x)
  }
  // closed with Escape before leaving it (Downshift picks the highlighted option on blur); a popup that stays (Arco)
  // closes on a press outside it. Kendo, which clears its picks on Escape, is set through its own API, not here
  if (await shown()) { await page.keyboard.press('Escape').catch(() => {}); await page.waitForTimeout(200) }
  await page.evaluate(`document.activeElement && document.activeElement.blur && document.activeElement.blur()`).catch(() => {})
  await page.waitForTimeout(200)
  if (await shown()) { await page.evaluate(`for (const t of ['pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click']) document.body.dispatchEvent(new MouseEvent(t, { bubbles: true, clientX: 1, clientY: 1 }))`).catch(() => {}); await page.waitForTimeout(250) }
  await page.waitForTimeout(300)
  // what it shows: its text, and what its inputs hold (a search box keeps the choice as its value)
  const got = String(await wrap.evaluate((w, many) => ((w as HTMLElement).innerText + ' ' + (many ? '' : [...w.querySelectorAll('input:not([type=hidden]):not([aria-hidden=true])')].map((i) => (i as HTMLInputElement).value).join(' '))).replace(/\s+/g, ' ').trim(), f.kind === 'combos', { timeout: 1000 }).catch(() => '')).slice(0, 160)
  const lost = want.filter((x) => !picked.has(x) && !fold(got).includes(fold(x)))
  // a removal is judged by what the box shows after, not by whether a close mark was found (Tagin: gone by Backspace)
  for (let k = missed.length - 1; k >= 0; k--) if (missed[k][0] === '-' && got && !wordIn(fold(got), fold(missed[k].slice(1)))) missed.splice(k, 1)
  if (missed.length || lost.length) return { ok: false, note: `${[...new Set([...missed, ...lost])].join(', ')} not set; it shows "${got}". Open it and pick by clicking if it has other choices.` }
  return { ok: true, note: `now F${f.id} "${f.label}" shows "${got}"` }
}

// a text box that suggests as you type (w2ui enum, Horsey, Tribute): each item typed and its suggestion clicked, as a
// person picks one ("+a, +b, -c" adds a and b). False when no suggestion shows for the first, to be filled as text
async function suggest(page: Page, el: ReturnType<Page['locator']>, v: string): Promise<boolean> {
  const items = (/,|^\s*[+-]/.test(v) ? v.split(/\s*,\s*/) : [v]).map((x) => x.trim()).filter((x) => x && !x.startsWith('-')).map((x) => x.replace(/^\+\s*/, ''))
  if (!items.length || items.some((x) => x.length > 60)) return false
  let first = true
  for (const x of items) {
    await page.evaluate(`(() => { for (const y of document.querySelectorAll('[data-afsug]')) y.removeAttribute('data-afsug'); window.__afSug = new WeakSet([...document.querySelectorAll('body *')].filter((y) => y.getClientRects().length)) })()`).catch(() => {})
    await el.click({ timeout: 3000 }).catch(() => el.focus().catch(() => {}))
    // a click can hand the typing to the widget's own search input (w2ui: the field's input stays behind it)
    const moved = await page.evaluate(`(() => { const a = document.activeElement; return !!a && a.matches('input:not([type=hidden]), textarea, [contenteditable=true]') && !a.hasAttribute('data-af') })()`).catch(() => false)
    const box = moved ? page.locator('*:focus').first() : el
    if (first && !/^\s*\+/.test(v)) await box.fill('', { timeout: 2000 }).catch(() => {})
    await box.pressSequentially(x, { delay: 40, timeout: 8000 }).catch(() => {})
    let hit = false
    for (let k = 0; k < 5 && !hit; k++) {
      await page.waitForTimeout(400)
      // a suggestion: newly shown, short, outside the box, whose text is the item or starts with it
      hit = await el.evaluate(new Function('box', 'want', `
        const f = (s) => s.toLowerCase().replace(/\\s+/g, ' ').trim()
        const seen = window.__afSug
        const c = [...document.querySelectorAll('body *')].filter((y) => !box.contains(y) && y.getClientRects().length && !(seen && seen.has(y)) && y.innerText && f(y.innerText).length <= 80 && (' ' + f(y.innerText).replace(/[^\\p{L}\\p{N}]+/gu, ' ') + ' ').includes(' ' + f(want).replace(/[^\\p{L}\\p{N}]+/gu, ' ').trim() + ' '))
        const inner = (xs) => xs.filter((y) => !xs.some((z) => z !== y && y.contains(z)))
        const best = inner(c.filter((y) => f(y.innerText) === f(want)))[0] || inner(c.filter((y) => f(y.innerText).startsWith(f(want))))[0] || inner(c)[0]
        if (!best) return false
        // the item itself, not only a text wrapper inside it
        const item = best.closest('li, [role=option], [class*=item i], [class*=suggest i], [class*=option i], [class*=result i]') || best
        item.setAttribute('data-afsug', '')
        return true`) as (box: Element, want: string) => boolean, x).catch(() => false)
    }
    if (!hit) { if (first) return false; continue }
    await page.locator('[data-afsug]').first().click({ timeout: 2000 }).catch(() => page.locator('[data-afsug]').first().evaluate((y) => (y as HTMLElement).click()).catch(() => {}))
    await page.waitForTimeout(300)
    first = false
  }
  return true
}

// sets one field and says what it holds now
export async function setField(page: Page, fs: Field[], label: string, value: string, choose: (el: ReturnType<Page['locator']>, v: string) => Promise<{ ok: boolean; error?: string }>): Promise<{ ok: boolean; note: string }> {
  const p = pick(fs, label, value)
  if (!p) return { ok: false, note: `No field "${label}" in the form (it has ${fs.map((f) => `F${f.id} "${f.label}"`).slice(0, 30).join(', ')}).` }
  const { f } = p
  // changes written out in words or run together are the usual "+X, -Y" (Instructure: "+add Florida, -remove
  // Colorado"; ng-multiselect: "-Navsari +Chennai", taken for one item and reported set)
  let v = p.value.replace(/([+-])\s*(add|remove|delete|drop)\s+/gi, '$1')
  if (/^\s*[+-]/.test(v)) v = v.replace(/\s+(?=[+-]\s*[\p{L}\p{N}])/gu, ', ').replace(/,\s*,/g, ',')
  // a field in a frame is set there, as its frame's own field, and told back by its number here
  if (f.frame) {
    const fr = FRAMED.get(page)?.[f.frame - 1]
    if (!fr || fr.isDetached()) return { ok: false, note: `F${f.id} "${f.label}" is in a frame that is gone: read the page again.` }
    const base = 100 * f.frame
    const local = fs.filter((x) => x.frame === f.frame).map((x) => ({ ...x, id: x.id - base, frame: undefined }))
    const r = await setField(framePage(page, fr), local, `F${f.id - base}`, value, choose)
    return { ok: r.ok, note: r.note.replace(/\bF(\d+)\b/g, (_, d) => `F${Number(d) + base}`) }
  }
  const el = page.locator(`[data-af="${f.id}"]`).first()
  const tick = async (loc: ReturnType<Page['locator']>, on: boolean) => {
    const now = await loc.evaluate((e) => (e as HTMLInputElement).checked ?? e.getAttribute('aria-checked') === 'true').catch(() => null)
    if (now === on) return
    // a box drawn over a hidden input is clicked through its label in the page (a click at the hidden
    // input's place can land on the box beside it); a visible one is clicked like a person would
    const hidden = await loc.evaluate((e) => { const r = e.getBoundingClientRect(); return r.width < 4 || r.height < 4 || getComputedStyle(e).opacity === '0' || getComputedStyle(e).visibility === 'hidden' }).catch(() => false)
    if (hidden) await loc.evaluate((e) => ((e as HTMLInputElement).labels?.[0] ?? (e as HTMLElement)).click())
    else await loc.click({ timeout: 3000 }).catch(() => loc.evaluate((e) => ((e as HTMLInputElement).labels?.[0] ?? (e as HTMLElement)).click()))
  }
  try {
    switch (f.kind) {
      case 'boxes': {
        for (const part of v.split(/\s*,\s*/).filter(Boolean)) {
          const b = fs.filter((x) => x.kind === 'checkbox').map((x) => [x, match(x.label, part)] as const).sort((a, b) => b[1] - a[1])[0][0]
          await tick(page.locator(`[data-af="${b.id}"]`).first(), true)
        }
        break
      }
      case 'checkbox':
        await tick(el, !NO.test(v.trim()))
        break
      case 'radio': {
        const i = f.choices!.map((c, i) => [i, match(c, v)] as const).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1])[0]?.[0]
        if (i === undefined) return { ok: false, note: `F${f.id} "${f.label}" has no choice "${v}" (its choices: ${f.choices!.join(' | ')}).` }
        await tick(page.locator(`[data-af="${f.id}:${i}"]`).first(), true)
        break
      }
      case 'select':
      case 'multiselect': {
        const want = f.kind === 'multiselect' ? v.split(/\s*,\s*/) : [v]
        const labels = want.map((w) => f.choices!.map((c) => [c, match(c, w)] as const).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1])[0]?.[0])
        if (labels.some((l) => l === undefined)) return { ok: false, note: `F${f.id} "${f.label}" has no option "${v}" (its options: ${f.choices!.slice(0, 30).join(' | ')}).` }
        await el.selectOption(labels.map((label) => ({ label: label! })), { timeout: 5000 })
        // a select drawn over by a jQuery widget (select2, chosen) hears jQuery's change, not the DOM's
        await el.evaluate((e) => (window as unknown as { jQuery?: (e: Element) => { trigger: (t: string) => void } }).jQuery?.(e).trigger('change')).catch(() => {})
        break
      }
      case 'list': {
        // opened, then each choice clicked in the list (as its own text), then closed
        for (const part of v.split(/\s*,\s*/).filter(Boolean)) {
          const c = f.choices!.map((x) => [x, match(x, part)] as const).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1])[0]?.[0]
          if (!c) return { ok: false, note: `F${f.id} "${f.label}" has no choice "${part}" (its choices: ${f.choices!.slice(0, 30).join(' | ')}).` }
          await el.click({ timeout: 3000 }).catch(() => el.evaluate((e) => (e as HTMLElement).click()))
          await page.waitForTimeout(300)
          const opt = page.locator(`[data-afl="${f.id}"]`).getByText(c, { exact: true }).first()
          await opt.click({ timeout: 3000 }).catch(() => opt.evaluate((e) => (e as HTMLElement).click()))
        }
        await page.keyboard.press('Escape').catch(() => {})
        break
      }
      case 'widget':
      case 'widgets':
      case 'tags': {
        // each value is matched to a choice by its words; one the widget lacks is created when it allows that
        let want = (f.kind === 'widget' ? [v] : v.split(/\s*,\s*/)).map((x) => x.trim()).filter(Boolean)
        // a list given as changes ("+fast, -neat" or "+add fast, -remove neat") is applied to what the box holds now
        if (f.kind !== 'widget' && want.length && want.every((x) => /^[+-]/.test(x))) {
          const stripOp = (x: string) => x.slice(1).trim().replace(/^(?:add|remove|delete|drop|deselect|unselect)\s+/i, '').trim()
          const drop = want.filter((x) => x[0] === '-').map((x) => stripOp(x).toLowerCase())
          want = [...(f.value ? f.value.split(/\s*,\s*/) : []).filter((x) => !drop.includes(x.toLowerCase())), ...want.filter((x) => x[0] === '+').map(stripOp)]
        }
        // a near match only from a full list: one read short (Virtual Select's 100,000) may lack the exact one
        const pickd = want.map((w) => f.choices!.find((c) => fold(c) === fold(w)) ?? (f.choices!.length >= 500 ? null : f.choices!.map((c) => [c, match(c, w)] as const).filter(([, n]) => n > 0).sort((a, b) => b[1] - a[1])[0]?.[0] ?? null))
        const set = async () => String(await page.evaluate(`(${SET_WIDGET})(document.querySelector('[data-af="${f.id}"]'), ${JSON.stringify({ labels: pickd, texts: want })})`).catch((e) => `error ${String(e).split('\n')[0].slice(0, 100)}`))
        let r = await set()
        // a tag box whose suggestions load as you type: type each missing tag and press Enter, then check again
        if (r.startsWith('no choice') && (await el.getAttribute('data-aflib')) === 'tagify') {
          const missing = JSON.parse(String(await page.evaluate(`(() => { const t = document.querySelector('[data-af="${f.id}"]').__tagify; const has = t.value.map((x) => String(x.value).toLowerCase()); return JSON.stringify(${JSON.stringify(want)}.filter((w) => !has.includes(w.toLowerCase()))) })()`).catch(() => '[]'))) as string[]
          for (const m of missing) {
            await page.evaluate(`document.querySelector('[data-af="${f.id}"]').__tagify.DOM.input.focus()`).catch(() => {})
            await page.keyboard.type(m, { delay: 40 }); await page.waitForTimeout(800); await page.keyboard.press('Enter'); await page.waitForTimeout(300)
          }
          r = await set()
        }
        if (r.startsWith('error') || r.startsWith('no ') || r.startsWith('could not')) return { ok: false, note: `Couldn't set F${f.id} "${f.label}": ${r}. Its choices: ${f.choices!.slice(0, 30).join(' | ')}` }
        break
      }
      case 'combo':
      case 'combos': {
        const r = await setCombo(page, f, v)
        if (!r.ok) return { ok: false, note: `Couldn't set F${f.id} "${f.label}": ${r.note}` }
        break
      }
      case 'dropdown': {
        const r = await choose(el, v)
        if (!r.ok) return { ok: false, note: r.error ?? `Couldn't choose ${v}` }
        break
      }
      case 'slider': {
        const want = Number(v.match(/-?\d+(\.\d+)?/)?.[0])
        if (!Number.isFinite(want)) return { ok: false, note: `"${v}" is not a number for the slider F${f.id} "${f.label}".` }
        const native = await el.evaluate((e) => e.tagName === 'INPUT')
        if (native)
          await el.evaluate((e, w) => {
            const i = e as HTMLInputElement
            Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(i, String(w))
            i.dispatchEvent(new Event('input', { bubbles: true }))
            i.dispatchEvent(new Event('change', { bubbles: true }))
          }, want)
        else {
          await el.focus()
          for (let n = 0; n < 300; n++) {
            const now = Number(await el.getAttribute('aria-valuenow'))
            if (!Number.isFinite(now) || now === want) break
            await page.keyboard.press(now < want ? 'ArrowRight' : 'ArrowLeft')
          }
        }
        break
      }
      case 'date':
      case 'datetime-local':
      case 'month': {
        const iso = isoDate(v)
        if (!iso) return { ok: false, note: `Couldn't read "${v}" as a date: write it like 2001-04-12.` }
        await el.fill(f.kind === 'month' ? iso.slice(0, 7) : f.kind === 'datetime-local' ? `${iso}T00:00` : iso, { timeout: 5000 })
        break
      }
      case 'file':
        return { ok: false, note: `F${f.id} is a file upload: there is no file to give it.` }
      default: {
        // a text field that is a date picker (its value or label is a date) takes the date typed in the
        // format it already shows; anything else is filled as it is
        const cur = f.value
        let t = v
        const iso = isoDate(v)
        if (iso && /^\d{1,2} [A-Za-z]{3} \d{4}$/.test(cur)) {
          const [y, m, d] = iso.split('-')
          t = `${d} ${['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][+m - 1]} ${y}`
        } else if (iso && (/^\d{2}\/\d{2}\/\d{4}$/.test(cur) || /mm\/dd\/yyyy/i.test(f.label))) {
          const [y, m, d] = iso.split('-'); t = `${m}/${d}/${y}`
        }
        // a date picker that won't take typing (read-only) is set through its own widget, as its page does
        const ro = iso ? await el.evaluate((e) => (e as HTMLInputElement).readOnly).catch(() => false) : false
        if (iso && ro) {
          await el.evaluate(SET_DATE, iso).catch(() => '')
          if (!sameDate(await el.inputValue().catch(() => ''), iso)) return { ok: false, note: `F${f.id} "${f.label}" is a read-only date picker that its own widget didn't set: open it and click the date.` }
        } else if (t !== v || (iso && /date|birth|дата/i.test(f.label))) {
          // typed as asked (or in the format it shows); when it then holds another date, mm/dd/yyyy,
          // dd/mm/yyyy and yyyy-mm-dd are tried in turn
          const [y, m, d] = (iso ?? '--').split('-')
          const tries = iso ? [...new Set([t, `${m}/${d}/${y}`, `${d}/${m}/${y}`, iso])] : [t]
          for (const x of tries) {
            await el.click({ timeout: 3000 }).catch(() => el.focus())
            await page.keyboard.press('ControlOrMeta+a')
            await page.keyboard.type(x, { delay: 15 })
            // Enter would submit the form the field is in: Escape closes the picker, Tab leaves the field
            await page.keyboard.press('Escape').catch(() => {})
            await page.keyboard.press('Tab').catch(() => {})
            if (!iso || sameDate(await el.inputValue().catch(() => ''), iso)) break
          }
        } else if (await el.evaluate((e) => { for (let x = e.parentElement, k = 0; x && k < 3; x = x.parentElement, k++) if (/(^|[\s_-])tag/i.test(String(x.className)) && x.getBoundingClientRect().height < 120) return true; return false }).catch(() => false)) {
          // the input of an empty tag box (Tag-it): each item becomes a tag on Enter
          for (const x of v.split(/\s*,\s*/).map((x) => x.trim()).filter((x) => x && !x.startsWith('-')).map((x) => x.replace(/^\+\s*/, ''))) {
            await el.fill(x, { timeout: 5000 }); await el.press('Enter'); await page.waitForTimeout(250)
          }
        } else if (!(await suggest(page, el, v))) await el.fill(t, { timeout: 5000 })
      }
    }
  } catch (e) {
    return { ok: false, note: `Couldn't set F${f.id} "${f.label}": ${String(e).split('\n')[0].slice(0, 120)}` }
  }
  // what it holds now, read again from only the mutated frame (avoids re-scanning all 16 iframes)
  invalidateFields(page)
  const now = await fields(page, { topOnly: true, force: true })
  const show = (x?: Field) => (x ? `F${x.id} "${x.label}" = "${x.value}"` : '?')
  const back = now.find((x) => x.id === f.id && x.label === f.label) ?? now.find((x) => x.label === f.label && x.kind.replace(/s$/, '') === f.kind.replace(/s$/, '')) ?? now.find((x) => x.label.endsWith(f.label) && x.kind !== 'text') ?? now.find((x) => x.id === f.id)
  // a choice is set only when the box shows it after (set 26, jSuites: "now = Banana" told as done for Grape)
  const listy = /,|^\s*[+-]/.test(v)
  // a box showing a count ("3 options selected", "+2 more") is not read item by item
  const summary = /\d+\s*(options?|items?)?\s*selected|\+\s*\d+\s*more|^\s*\d+\s*$/i.test(back?.value ?? '')
  if (back && !listy && !summary && /^(widget|combo|select)$/.test(f.kind) && !fold(back.value).includes(fold(v))) return { ok: false, note: `F${f.id} "${f.label}" still shows "${back.value}", not "${v}". Open it and pick ${v} by clicking.` }
  if (back && !summary && (listy || /^(widgets|combos|tags|multiselect)$/.test(f.kind))) {
    const have = back.value.split(/\s*,\s*/).map(fold)
    const adds = v.split(/\s*,\s*/).filter((x) => x && !x.startsWith('-')).map((x) => fold(x.replace(/^\+/, '')))
    const gone = v.split(/\s*,\s*/).filter((x) => x.startsWith('-')).map((x) => fold(x.slice(1)))
    const bad = [...adds.filter((x) => !have.some((h) => h.includes(x))).map((x) => `${x} is missing`), ...gone.filter((x) => have.includes(x)).map((x) => `${x} is still there`)]
    if (bad.length && back.value.trim()) return { ok: false, note: `F${f.id} "${f.label}" shows "${back.value}": ${bad.join(', ')}.` }
  }
  const after = f.kind === 'boxes' ? now.filter((x) => x.kind === 'checkbox' && v.split(/\s*,\s*/).some((part) => match(x.label, part) >= 1)).map(show).join(', ') : show(now.find((x) => x.id === f.id && x.label === f.label) ?? now.find((x) => x.label === f.label && x.kind.replace(/s$/, '') === f.kind.replace(/s$/, '')) ?? now.find((x) => x.label.endsWith(f.label) && x.kind !== 'text') ?? now.find((x) => x.id === f.id))
  return { ok: true, note: `now ${after}` }
}
