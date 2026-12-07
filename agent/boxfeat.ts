// Features of the elements on a page that could be a select-like box (a dropdown, combobox, multiselect or tag
// box): what a person sees of each (size, border, a caret at its right, chips, a placeholder) and what its markup
// says (role, aria, tag, class words). The box model (boxmodel.json, boosted trees trained offline on these features) scores them.
// A page script (a string: tsx would wrap named inner functions in a helper the page does not have).
export const WORDS = ['select', 'dropdown', 'combo', 'picker', 'multi', 'autocomplete', 'input', 'field', 'control', 'tag', 'chip', 'token', 'pill', 'btn', 'button', 'menu', 'nav', 'card', 'item', 'option', 'list', 'label', 'wrap', 'container', 'trigger', 'value', 'placeholder', 'toggle', 'search', 'form', 'choice', 'selection']
export const TAGS = ['DIV', 'SPAN', 'INPUT', 'BUTTON', 'SELECT', 'UL', 'LI', 'A', 'LABEL', 'TEXTAREA']
export const ROLES = ['combobox', 'listbox', 'button', 'textbox', 'option', 'menu', 'tab', 'link']

export const BOX_FEATURES = `((words, tags, roles) => {
  const vis = (e) => { const r = e.getBoundingClientRect(); const s = getComputedStyle(e); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && s.opacity !== '0' }
  const bordered = (x) => { const s = getComputedStyle(x); return ['Top', 'Right', 'Bottom', 'Left'].filter((d) => parseFloat(s['border' + d + 'Width']) >= 1 && !/rgba\\(.*, 0\\)|transparent/.test(s['border' + d + 'Color'])).length }
  const bg = (x) => getComputedStyle(x).backgroundColor
  const cands = []
  for (const e of document.querySelectorAll('body *')) {
    if (/^(SCRIPT|STYLE|SVG|PATH|G|USE|I|B|EM|STRONG|BR|HR|IMG|OPTION|TEMPLATE|NOSCRIPT|IFRAME)$/i.test(e.tagName) || e.closest('svg')) continue
    const r = e.getBoundingClientRect()
    if (r.width < 30 || r.width > 1100 || r.height < 14 || r.height > 140) continue
    if (!vis(e)) continue
    cands.push(e)
    if (cands.length >= 5000) break
  }
  const rows = []
  for (const e of cands) {
    const r = e.getBoundingClientRect(), s = getComputedStyle(e)
    const cls = (String(e.className && e.className.baseVal !== undefined ? e.className.baseVal : e.className) + ' ' + (e.id || '')).toLowerCase()
    const p = e.parentElement, pcls = p ? String(p.className && p.className.baseVal !== undefined ? p.className.baseVal : p.className).toLowerCase() : ''
    const role = (e.getAttribute('role') || '').toLowerCase()
    const ins = [...e.querySelectorAll('input, textarea')]
    const visIns = ins.filter((i) => i.type !== 'hidden' && vis(i))
    // a caret: a small icon at its right edge
    let caret = 0
    for (const c of e.querySelectorAll('svg, i, [class*=arrow i], [class*=caret i], [class*=chevron i], [class*=icon i]')) {
      if (!vis(c)) continue
      const cr = c.getBoundingClientRect()
      if (cr.width <= 28 && cr.height <= 28 && r.right - cr.right <= 48 && cr.left > r.left + r.width / 2) { caret = 1; break }
    }
    const arrowText = /[▾▼⌄˅↓]\\s*$/.test(e.innerText || '') ? 1 : 0
    // chips: short texts inside it with their own close control
    let chips = 0
    for (const c of e.querySelectorAll('*')) {
      const t = (c.innerText || '').trim()
      if (t && t.length <= 40 && c !== e && c.querySelector('button, svg, [class*=close i], [class*=remove i], [role=button]') && !c.querySelector('*:not(svg):not(svg *):not(button):not(span):not(i)') ) chips++
      if (chips > 9) break
    }
    const txt = (e.innerText || '').trim()
    let depth = 0; for (let x = e; x && x !== document.body; x = x.parentElement) depth++
    const prev = e.previousElementSibling, plbl = (prev && (prev.tagName === 'LABEL' || /:\\s*$/.test(prev.innerText || ''))) || (p && p.previousElementSibling && p.previousElementSibling.tagName === 'LABEL') ? 1 : 0
    const sameAsParent = p ? (() => { const q = p.getBoundingClientRect(); return Math.abs(q.width - r.width) < 3 && Math.abs(q.height - r.height) < 3 ? 1 : 0 })() : 0
    const f = [
      r.width, r.height, Math.log((r.width + 1) / (r.height + 1)), r.left / Math.max(1, innerWidth),
      bordered(e), s.boxShadow && s.boxShadow !== 'none' ? 1 : 0, parseFloat(s.borderTopLeftRadius) > 0 ? 1 : 0, p && bg(e) !== bg(p) && !/rgba\\(.*, 0\\)|transparent/.test(bg(e)) ? 1 : 0,
      s.cursor === 'pointer' ? 1 : 0, e.hasAttribute('tabindex') ? 1 : 0, e.hasAttribute('aria-haspopup') ? 1 : 0, e.hasAttribute('aria-expanded') ? 1 : 0, e.hasAttribute('aria-controls') || e.hasAttribute('aria-owns') ? 1 : 0,
      e.querySelector('[role=combobox], [aria-haspopup]') ? 1 : 0, e.closest('[role=combobox]') && e.getAttribute('role') !== 'combobox' ? 1 : 0,
      ins.length, visIns.length, visIns.filter((i) => i.readOnly).length, ins.filter((i) => i.type === 'hidden' || !vis(i)).length, e.querySelector('select') ? 1 : 0,
      e.tagName === 'INPUT' && e.readOnly ? 1 : 0, e.getAttribute('placeholder') || e.querySelector('[placeholder]') ? 1 : 0, /placeholder/.test(e.innerHTML.slice(0, 3000)) ? 1 : 0,
      caret, arrowText, chips, Math.min(txt.length, 400), txt.split(/\\s+/).filter(Boolean).length, e.children.length, Math.log(1 + e.getElementsByTagName('*').length), depth,
      e.closest('header, nav, footer, [role=navigation]') ? 1 : 0, e.closest('a[href]') ? 1 : 0, e.tagName.includes('-') ? 1 : 0, plbl, sameAsParent,
      ...tags.map((t) => e.tagName === t ? 1 : 0), ...roles.map((x) => role === x ? 1 : 0),
      ...words.map((w) => cls.includes(w) ? 1 : 0), ...words.slice(0, 8).map((w) => pcls.includes(w) ? 1 : 0),
    ]
    rows.push({ e, f, r: [r.left, r.top, r.width, r.height] })
  }
  return rows
})`

export const BOX_FEATURE_NAMES = [
  'w', 'h', 'logaspect', 'xrel', 'borders', 'shadow', 'radius', 'bgdiff', 'pointer', 'tabindex', 'haspopup', 'expanded', 'controls', 'hasComboInside', 'insideCombo',
  'nInputs', 'nVisInputs', 'nReadonly', 'nHiddenInputs', 'hasSelect', 'isReadonlyInput', 'placeholderAttr', 'placeholderClass', 'caret', 'arrowText', 'chips', 'txtLen', 'nWords', 'nChildren', 'logDesc', 'depth',
  'inNav', 'inLink', 'customEl', 'labelBefore', 'sameAsParent', ...TAGS.map((t) => 'tag_' + t), ...ROLES.map((x) => 'role_' + x), ...WORDS.map((w) => 'cls_' + w), ...WORDS.slice(0, 8).map((w) => 'pcls_' + w),
]
