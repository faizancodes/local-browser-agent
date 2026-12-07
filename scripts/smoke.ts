// A smoke test that needs no model: npx tsx scripts/smoke.ts
//
// Serves a small site on 127.0.0.1 (a form with a native select, a custom dropdown over a hidden input, a field in an
// iframe, and a history page to crawl) and runs the parts of the agent that don't call a model on it: the browser
// session and its site guard, the page snapshot and its compressed view, the form layer (fields across frames, set by
// code), the reply parser and the HTTP site search.
import { createServer } from 'node:http'
import type { AddressInfo } from 'node:net'
import assert from 'node:assert/strict'

// the browser may open this machine's own pages only in this test
process.env.AGENT_ALLOW_LOCALHOST = '1'
process.env.AGENT_NETWORK = '0'

const PAGES: Record<string, string> = {
  '/': `<!doctype html><html lang="en"><head><title>Order form</title><style>form > * { display: block; margin: 24px 0 }</style></head><body>
<h1>Order form</h1>
<a href="/history">Our history</a>
<form>
  <label for="name">Full name</label> <input id="name" name="name">
  <label for="size">Size</label>
  <select id="size" name="size"><option value="">Choose</option><option>Small</option><option>Medium</option><option>Large</option></select>
  <div class="field">
    <label id="color-label">Color</label>
    <div class="select-box" role="combobox" aria-labelledby="color-label" aria-expanded="false" tabindex="0" id="color">Pick a color</div>
    <input type="hidden" name="color" id="color-value">
    <ul role="listbox" id="color-list" hidden>
      <li role="option">Red</li><li role="option">Green</li><li role="option">Blue</li>
    </ul>
  </div>
</form>
<h2>Delivery</h2>
<iframe src="/frame" title="Delivery" width="500" height="120"></iframe>
<h2>Shadow widget</h2>
<div id="shadow-host"></div>
<script>
  const box = document.getElementById('color'), list = document.getElementById('color-list')
  box.addEventListener('click', () => { list.hidden = !list.hidden; box.setAttribute('aria-expanded', String(!list.hidden)) })
  for (const o of list.querySelectorAll('li')) o.addEventListener('click', () => {
    box.textContent = o.textContent; document.getElementById('color-value').value = o.textContent; list.hidden = true
  })
  const sr = document.getElementById('shadow-host').attachShadow({ mode: 'open' })
  sr.innerHTML = '<label for="promo">Promo code</label><input id="promo" name="promo" value="">'
</script></body></html>`,
  '/frame': `<!doctype html><html><body><label for="city">City</label> <input id="city" name="city"></body></html>`,
  '/history': `<!doctype html><html lang="en"><head><title>History</title></head><body><h1>History</h1>
<p>The shop was founded in 1987 by two brothers in a small garage, and moved to its current building in 1994.</p>
<table><tr><th>Year</th><th>Event</th></tr><tr><td>1987</td><td>Founded</td></tr><tr><td>1994</td><td>New building</td></tr></table>
</body></html>`,
}

const server = createServer((req, res) => {
  const page = PAGES[(req.url ?? '/').split('?')[0]]
  res.writeHead(page ? 200 : 404, { 'content-type': 'text/html; charset=utf-8' })
  res.end(page ?? 'not found')
})
await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`

// imported after the environment above is set: the config is read once, at import
const { Session } = await import('../src/browser/session.ts')
const { snapshot } = await import('../src/browser/snapshot.ts')
const { compress } = await import('../agent/compress.ts')
const { fields, fieldsView, invalidateFields, rankFields, setField } = await import('../agent/form.ts')
const { choose } = await import('../agent/exec.ts')
const { parseCompact, looping, mendRefs } = await import('../agent/parser.ts')
const { namesView, focusView, resolveName, bestRows } = await import('../agent/view.ts')
const { siteSearch } = await import('../agent/crawl.ts')
const { resolveTasks, ALL_TASKS } = await import('../tasks/index.ts')

const ok = (what: string) => console.log(`ok  ${what}`)
const s = await Session.open({ allowedSites: ['127.0.0.1'] })
try {
  await s.page.goto(base, { waitUntil: 'load' })
  await s.page.waitForTimeout(500)

  // the snapshot: every element the model can act on gets a ref, and the compressed view keeps the labels
  const snap = await snapshot(s.page)
  assert.ok(snap.text.includes('Full name') && snap.targets.size > 0, 'the snapshot names the fields')
  const view = compress(snap.text)
  assert.ok(view.length > 0 && view.length <= snap.text.length && view.includes('Size'), 'the compressed view keeps the fields')
  ok(`snapshot: ${snap.text.length} chars, ${snap.targets.size} refs; compressed to ${view.length}`)

  // the form layer: the page's fields, Shadow DOM fields, and the iframe's (numbered from 101)
  const fs = await fields(s.page)
  const fsCached = await fields(s.page)
  assert.strictEqual(fs, fsCached, 'fields() returns cached result on unchanged DOM')
  invalidateFields(s.page)
  console.log(fieldsView(fs).replace(/^/gm, '    '))
  assert.ok(fs.some((f) => f.label.includes('Full name')), 'the text field is found')
  assert.ok(fs.some((f) => f.choices?.includes('Medium')), 'the native select is found with its choices')
  assert.ok(fs.some((f) => /promo/i.test(f.label)), 'the field inside an open Shadow DOM root is found')
  assert.ok(fs.some((f) => f.id > 100 && /city/i.test(f.label)), 'the field in the iframe is found and numbered from 101')
  const ranked = rankFields(fs, 'Enter the promo code', 2)
  assert.ok(ranked.length === 2 && ranked.some((f) => /promo/i.test(f.label)), 'rankFields prioritizes task-relevant fields')
  ok(`form layer: ${fs.length} fields (incl. Shadow DOM + ${fs.filter((f) => f.id > 100).length} iframe), caching & ranking ok`)

  const set = (el: Parameters<typeof choose>[1], v: string) => choose(s, el, v, { type: 'select', ref: '', values: [v] })
  for (const [label, value] of [['Full name', 'Ada Lovelace'], ['Size', 'Medium'], ['City', 'Lisbon'], ['Promo code', 'SAVE20']]) {
    const r = await setField(s.page, await fields(s.page), label, value, set)
    assert.ok(r.ok, `${label}: ${r.note}`)
  }
  assert.equal(await s.page.inputValue('#name'), 'Ada Lovelace')
  assert.equal(await s.page.inputValue('#size'), 'Medium')
  assert.equal(await s.page.frameLocator('iframe').locator('#city').inputValue(), 'Lisbon')
  assert.equal(await s.page.locator('#shadow-host').locator('#promo').inputValue(), 'SAVE20')
  ok('form layer: text, native select, iframe, and Shadow DOM fields set by code')

  // the custom dropdown over a hidden input
  const color = await setField(s.page, await fields(s.page), 'Color', 'Green', set)
  const picked = await s.page.inputValue('#color-value')
  assert.ok(color.ok && picked === 'Green', `custom dropdown: ${color.note}; hidden input "${picked}"`)
  ok('form layer: custom dropdown over a hidden input set by clicking its option')

  // the site guard: a page off the allowed sites is refused
  await s.page.goto('https://example.com/', { timeout: 5000 }).catch(() => {})
  assert.ok(s.takeNotes().some((n) => n.includes('not on the allowed sites')), 'a page off the allowed sites is blocked')
  ok('site guard: a page off the allowed sites is blocked')
} finally {
  await s.close()
}

// the line-reply parser, view helpers, and task registry
const d = parseCompact('goal: fill the form\nclick e12\ntype e7 "Ada Lovelace"\nfill F1 "Large"\ndone "Filled"', '')
assert.ok(d.actions.length >= 3, `the reply parses into actions: ${JSON.stringify(d.actions)}`)
assert.equal(looping(['Step 1: a → click e1', 'Step 2: a → click e1', 'Step 3: a → click e1']), true)
assert.equal(mendRefs(parseCompact('click f4e12', ''), new Map([['e12', {}]])).actions[0].type, 'click')
ok(`reply parser: ${d.actions.map((a) => a.type).join(', ')}`)

const nv = namesView('- link "History" [ref=e1]\n- link "About" [ref=e2]')
assert.ok(nv.includes('links: History · About'), `namesView groups links: ${nv}`)
assert.equal(resolveName(new Map([['e1', { role: 'link', name: 'Our History', nth: 0, frame: false }]]), 'Our History'), 'e1')
assert.equal(bestRows(['Norway | 100', 'Sweden | 200', 'Norway | 300'], 'Norway', 2).length, 2)
assert.ok(focusView('a\nb\nc', 'a', 100).includes('a'))
assert.ok(resolveTasks('all').length === ALL_TASKS.length && ALL_TASKS.length > 0)
ok(`view & task registry: ${ALL_TASKS.length} benchmark tasks registered`)

// the site search over HTTP: the history page's passage is found from the start page
const ps = await siteSearch(base, ['127.0.0.1'], 'When was the shop founded?', { budget: 4000 })
assert.ok(ps.some((p) => p.text.includes('1987')), `the crawl finds the founding year: ${JSON.stringify(ps)}`)
ok(`site search: ${ps.length} passages, best "${ps[0]?.text.slice(0, 70)}"`)

server.close()
console.log('smoke test passed')
process.exit(0)
