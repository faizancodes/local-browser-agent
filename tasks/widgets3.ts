// Widgets, set 3 (held-out set 30 in the original run logs): 11 form tasks on live pages of JavaScript select, combobox, multiselect, tag box and smart select
// widgets, written without looking at how the agent works. Six are the docs of component libraries no earlier set uses: Base UI, Salt
// (J.P. Morgan), React Widgets, Lion (ING, web components in shadow roots), the Porsche Design System (web components) and Material Web (Google,
// web components), and one more, Siemens iX, shows each example in its own iframe. Two are demos of widget suites, each inside an iframe: the
// qooxdoo Demo Browser and the Framework7 Kitchen Sink under the Smart Select docs. Two are plugins no earlier set uses, on their own demo
// pages: jQuery MultiSelect (Patrick Springstubbe) and multiselect-dropdown. Each task asks for two or three changes on one page
// and submits nothing. Each check reads the real state off the page (the native select or input behind the widget, the widget's own value
// property or object tree, or the widget's chosen items under the right heading or label), never the answer. Every check was run on the
// live pages on 2026-11-04 with headless Chromium through Playwright: it fails on the untouched page and passes once the changes are made
// by clicking.
import type { Page } from 'playwright'
import type { Task } from './types.ts'

// the first non-empty answer of fn (run with arg) in any frame of the page whose url contains part ('' for any), the page itself included;
// a frame that has not loaded yet (a lazy iframe never scrolled to) would never answer, so each gets five seconds
const inFrames = async (p: Page, part: string, fn: (arg: string) => string, arg: string) => {
  for (const f of p.frames()) {
    if (part && !f.url().includes(part)) continue
    const v = await Promise.race([f.evaluate(fn, arg).catch(() => ''), new Promise<string>((r) => setTimeout(() => r(''), 5000))])
    if (v) return v
  }
  return ''
}
// what the nth widget (root) in the docs section under the heading (h1-h4, ignoring "#", zero-width spaces and spacing) shows as
// chosen: the texts of its item elements (an empty item selector means the root itself; an input gives its value and a select the texts of
// its selected options), each split at ", ", sorted ("-" for none); the section ends at the next heading of the same or a higher level
const shown = (p: Page, heading: string, root: string, item: string, n = 0) => inFrames(p, '', (a) => {
  // (no named inner functions here: tsx would wrap them in a helper the page does not have)
  const [heading, root, item, n] = JSON.parse(a) as [string, string, string, number]
  const hs = [...document.querySelectorAll('h1,h2,h3,h4')]
  const i = hs.findIndex((x) => (x.textContent ?? '').replace(/[​#]/g, '').replace(/\s+/g, ' ').trim() === heading)
  if (i < 0) return ''
  const h = hs[i]
  const end = hs.slice(i + 1).find((x) => x.tagName <= h.tagName)
  const e = [...document.querySelectorAll(root)].filter((x) => (h.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING) && (!end || (end.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_PRECEDING)))[n]
  if (!e) return ''
  const items = item ? [...e.querySelectorAll<HTMLElement>(item)] : [e as HTMLElement]
  return items.flatMap((x) => (x instanceof HTMLSelectElement ? [...x.selectedOptions].map((o) => o.text) : (x instanceof HTMLInputElement ? x.value : x.innerText).split(', '))).map((s) => s.replace(/\s+/g, ' ').trim()).filter(Boolean).sort().join() || '-'
}, JSON.stringify([heading, root, item, n]))

// the sorted texts of the selected options of the native select matching css (in the frame whose url contains part), "-" for none
const picked = (p: Page, css: string, part = '') => inFrames(p, part, (css) => {
  const s = document.querySelector<HTMLSelectElement>(css)
  return s ? [...s.selectedOptions].map((o) => o.text.trim()).sort().join() || '-' : ''
}, css)

export const WIDGETS3: Task[] = [
  // ---- component library docs not used before ----

  // base-ui.com/react/components/select: Base UI (React) Select docs, examples under h3 headings, each a trigger button
  // (button[role=combobox]) that lists its options in a popup; "Multiple selection" (languages JavaScript, TypeScript, Python, Java, C#, PHP,
  // C++, Rust, Go, Swift; starts JavaScript and TypeScript, shown as "JavaScript (+1 more)"), "Object values" (shipping: Standard, Express,
  // Overnight, each with a line under it, values kept as objects with an id; starts Standard) and "Grouped" (Fruits: Apple, Banana, Mango ... | Vegetables: Broccoli, Carrot,
  // Cauliflower, Cucumber, Kale ...; empty); read through the value the Select keeps in its React context
  { id: 'h30-baseui-select', kind: 'form', task: 'On https://base-ui.com/react/components/select, in the "Multiple selection" example (JavaScript and TypeScript) remove TypeScript and add Rust and Go; change the "Object values" example from Standard to Overnight; and in the "Grouped" example pick Kale. Nothing to submit.', start: 'https://base-ui.com/react/components/select', sites: ['base-ui.com'], check: async (_a, p) => {
    const v = (h: string) => p.evaluate((h) => {
      const hd = [...document.querySelectorAll('h3')].find((x) => (x.textContent ?? '').trim() === h)
      const b = hd && [...document.querySelectorAll('button[role=combobox]:not([aria-label])')].find((x) => hd.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING)
      if (!b) return ''
      const k = Object.keys(b).find((x) => x.startsWith('__reactFiber'))
      let f = k ? (b as unknown as Record<string, { return: unknown, memoizedProps?: { value?: unknown } }>)[k] : undefined
      for (let i = 0; f && i < 12; i++, f = f.return as typeof f) {
        const c = f.memoizedProps?.value as { value?: unknown, multiple?: boolean } | undefined
        if (c && typeof c === 'object' && 'multiple' in c && 'value' in c) {
          const vs = Array.isArray(c.value) ? c.value : (c.value == null ? [] : [c.value])
          return vs.map((x) => String(typeof x === 'object' && x ? ((x as { id?: string }).id ?? (x as { value?: string }).value) : x)).sort().join() || '-'
        }
      }
      return ''
    }, h).catch(() => '')
    return (await v('Multiple selection')) === 'go,javascript,rust' && (await v('Object values')) === 'overnight' && (await v('Grouped')) === 'kale'
  } },

  // www.saltdesignsystem.com/salt/components/dropdown/examples: Salt (J.P. Morgan, React) Dropdown examples under h2 headings, each a
  // trigger button (button[role=combobox]) that shows its choice, several joined by ", "; "Single-select" and "Multi-select" (colours Baby
  // blue, Black, Blue, Brown, Green, Orange, Pink, Purple, Red, White, Yellow; empty) and "Grouped options" (US: Chicago, Miami, New York |
  // UK: Liverpool, London, Manchester; empty)
  { id: 'h30-salt-dropdown', kind: 'form', task: 'On https://www.saltdesignsystem.com/salt/components/dropdown/examples, in the "Single-select" example pick Purple, in the "Multi-select" example choose Green and Yellow, and in the "Grouped options" example pick Liverpool. Nothing to submit.', start: 'https://www.saltdesignsystem.com/salt/components/dropdown/examples', sites: ['www.saltdesignsystem.com', 'saltdesignsystem.com'], check: async (_a, p) => {
    const v = (h: string) => shown(p, h, 'button[role=combobox]', '')
    return (await v('Single-select')) === 'Purple' && (await v('Multi-select')) === 'Green,Yellow' && (await v('Grouped options')) === 'Liverpool'
  } },

  // jquense.github.io/react-widgets/docs/Multiselect: React Widgets Multiselect docs, live examples under the h2 "Overview" and under the h3
  // of each prop, each box (.rw-multiselect) showing its chosen items as tags; "Overview" (Red, Yellow, Blue, Orange; starts Yellow),
  // "dataKey" (orange, red, blue, purple; starts purple and red) and "onChange" (Orange, Red, Blue, Purple; starts orange and red)
  { id: 'h30-react-widgets', kind: 'form', task: 'On https://jquense.github.io/react-widgets/docs/Multiselect, in the first example under "Overview" (Yellow) add Blue and Orange; in the "dataKey" example (purple and red) remove purple and add blue; and in the "onChange" example (orange and red) remove orange. Nothing to submit.', start: 'https://jquense.github.io/react-widgets/docs/Multiselect', sites: ['jquense.github.io'], check: async (_a, p) => {
    const v = (h: string) => shown(p, h, '.rw-multiselect', '.rw-multiselect-tag-label')
    return (await v('Overview')) === 'Blue,Orange,Yellow' && (await v('dataKey')) === 'blue,red' && (await v('onChange')) === 'red'
  } },

  // lion.js.org/components/combobox/use-cases/: Lion (ING, web components) Combobox use cases under h2 headings, every demo rendered in the
  // shadow root of an mdjs-preview element; each <lion-combobox> labelled, over the same 63 fruits and vegetables (Apple, Artichoke, Asparagus,
  // Banana, Beets, Bell pepper, Broccoli ... Cauliflower ... Eggplant ... Fig, Garlic ...); "Show all on empty" (under "Options") and "Match
  // Mode 'all'" (empty) and the first "Multiple" under "Multiple choice" (starts Apple); read through each combobox's modelValue
  { id: 'h30-lion-combobox', kind: 'form', task: 'On https://lion.js.org/components/combobox/use-cases/, in the combobox labelled "Show all on empty" pick Cauliflower, in the one labelled "Match Mode \'all\'" pick Eggplant, and in the first "Multiple" combobox under "Multiple choice" (Apple) remove Apple and add Fig and Garlic. Nothing to submit.', start: 'https://lion.js.org/components/combobox/use-cases/', sites: ['lion.js.org'], check: async (_a, p) => {
    const v = await p.evaluate(() => {
      const out: Record<string, string> = {}
      const roots: (Document | ShadowRoot)[] = [document]
      while (roots.length) {
        const r = roots.shift()!
        for (const e of r.querySelectorAll('*')) {
          if (e.shadowRoot) roots.push(e.shadowRoot)
          if (e.tagName !== 'LION-COMBOBOX') continue
          const c = e as HTMLElement & { label?: string, modelValue?: unknown }
          const k = (c.label ?? '').trim()
          if (k in out) continue
          out[k] = (Array.isArray(c.modelValue) ? [...c.modelValue].map(String).sort().join() : String(c.modelValue ?? '')) || '-'
        }
      }
      return out
    }).catch(() => ({} as Record<string, string>))
    return v['Show all on empty'] === 'Cauliflower' && v["Match Mode 'all'"] === 'Eggplant' && v.Multiple === 'Fig,Garlic'
  } },

  // designsystem.porsche.com/v3/components/multi-select/examples/: Porsche Design System Multi Select examples, each a <p-multi-select>
  // under a <p-heading> ("Form", "Set Value", "With optgroups", ...); "Form" (Option A ... Option F; empty), "With optgroups" (Option A ...
  // Option I in groups; empty) and "Custom option rendering" (models 718, 911, Taycan, Macan, Cayenne, Panamera, each with a line of German
  // under it; empty); read as the options each one marks selected (aria-selected), named by their first line
  { id: 'h30-porsche-multiselect', kind: 'form', task: 'On https://designsystem.porsche.com/v3/components/multi-select/examples/, in the "Form" example choose Option B and Option E, in the "With optgroups" example choose Option H, and in the "Custom option rendering" example choose Taycan and Macan. Nothing to submit.', start: 'https://designsystem.porsche.com/v3/components/multi-select/examples/', sites: ['designsystem.porsche.com'], check: async (_a, p) => {
    const v = (h: string) => p.evaluate((h) => {
      const hd = [...document.querySelectorAll('p-heading')].find((x) => (x.textContent ?? '').replace(/#/g, '').trim() === h)
      const m = hd && [...document.querySelectorAll('p-multi-select')].find((x) => hd.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING)
      if (!m) return ''
      return [...m.querySelectorAll('p-multi-select-option[aria-selected=true]')].map((o) => (o.querySelector('p')?.textContent ?? o.textContent ?? '').trim()).sort().join() || '-'
    }, h).catch(() => '')
    return (await v('Form')) === 'Option B,Option E' && (await v('With optgroups')) === 'Option H' && (await v('Custom option rendering')) === 'Macan,Taycan'
  } },

  // material-web.dev/components/select/: Material Web (Google, web components) Select docs; under the h2 "Usage" an outlined select (Apple,
  // Apricot; starts Apple) and a filled one (Apple, Apricot; empty), and under the h3 "Outlined Select example" a styled outlined select
  // (Apple, Tomato; starts Apple); read through each element's value
  { id: 'h30-material-select', kind: 'form', task: 'On https://material-web.dev/components/select/, under "Usage" change the outlined select from Apple to Apricot and set the filled select to Apple, and change the select under "Outlined Select example" from Apple to Tomato. Nothing to submit.', start: 'https://material-web.dev/components/select/', sites: ['material-web.dev'], check: async (_a, p) => {
    const v = await p.evaluate(() => [...document.querySelectorAll('md-outlined-select, md-filled-select')].map((e) => {
      const hs = [...document.querySelectorAll('h2,h3')].filter((h) => h.compareDocumentPosition(e) & Node.DOCUMENT_POSITION_FOLLOWING)
      return `${(hs.at(-1)?.textContent ?? '').replace(/Link to .*$/, '').trim()}/${e.tagName.toLowerCase()}=${(e as HTMLElement & { value?: string }).value ?? ''}`
    }).join(';')).catch(() => '')
    return v.includes('Usage/md-outlined-select=apricot') && v.includes('Usage/md-filled-select=apple') && v.includes('Outlined Select example/md-outlined-select=tomato')
  } },

  // ix.siemens.io/docs/components/select/code: Siemens Industrial Experience (iX, web components) Select docs, every example an iframe under
  // an h2 heading; "Basic" (Item 1 ... Item 4; starts Item 1), "Multiselect" (the same items; starts Item 1 and Item 3, each a chip) and
  // "Validation" (four labelled "Framework options"; the first, with the note "We will show examples based on your selection.", over
  // Angular, React, Vue; empty); read through each <ix-select>'s value
  { id: 'h30-ix-select', kind: 'form', task: 'On https://ix.siemens.io/docs/components/select/code, change the "Basic" example from Item 1 to Item 3; in the "Multiselect" example (Item 1 and Item 3) remove Item 1 and add Item 4; and in the "Validation" example set the first "Framework options" select (the empty one) to Vue. Nothing to submit.', start: 'https://ix.siemens.io/docs/components/select/code', sites: ['ix.siemens.io'], check: async (_a, p) => {
    const v = (part: string) => inFrames(p, part, () => {
      const s = document.querySelector('ix-select') as (HTMLElement & { value?: string | string[] }) | null
      return s ? ([] as string[]).concat(s.value ?? []).map(String).sort().join() || '-' : ''
    }, '')
    return (await v('preview-examples/select.html')) === '3' && (await v('preview-examples/select-multiple.html')) === '3,4' && (await v('preview-examples/select-validation.html')) === 'vue'
  } },

  // ---- demos of widget suites, both inside iframes ----

  // qooxdoo.org/qxl.demobrowser/#widget~SelectBox.html: the qooxdoo Demo Browser running its "SelectBox" demo in an iframe; four select
  // boxes, each under a label: "Simple" (Item 1 ... Item 30; starts Item 6), "Long text" (random values), "With icons" (audio-card,
  // audio-input-microphone, battery, camera-photo ... phone, printer; starts audio-card) and "Empty Item" (blank, Option 1 ... Option 10;
  // starts blank); read through qooxdoo's own widget tree (each SelectBox's getSelection, paired with the label before it)
  { id: 'h30-qooxdoo-selectbox', kind: 'form', task: 'On https://qooxdoo.org/qxl.demobrowser/#widget~SelectBox.html, in the demo change "Simple" from Item 6 to Item 21, change "With icons" from audio-card to printer, and set "Empty Item" to Option 4. Nothing to submit.', start: 'https://qooxdoo.org/qxl.demobrowser/#widget~SelectBox.html', sites: ['qooxdoo.org'], check: async (_a, p) => {
    const v = await inFrames(p, 'demo/widget/SelectBox', () => {
      type W = { classname: string, getChildren?: () => W[], getValue?: () => unknown, getSelection?: () => { getLabel: () => string }[] }
      const qx = (window as unknown as { qx?: { core: { Init: { getApplication: () => { getRoot: () => W } } } } }).qx
      if (!qx) return ''
      const out: string[] = []
      let label = ''
      const stack: W[] = [qx.core.Init.getApplication().getRoot()]
      while (stack.length) {
        const w = stack.shift()!
        if (w.classname === 'qx.ui.basic.Label') label = String(w.getValue?.() ?? '')
        if (w.classname === 'qx.ui.form.SelectBox') { out.push(`${label}=${w.getSelection?.().map((x) => x.getLabel()).join('|') ?? ''}`); continue }
        stack.unshift(...(w.getChildren?.() ?? []))
      }
      return out.join(';')
    }, '')
    return v.split(';').includes('Simple=Item 21') && v.split(';').includes('With icons=printer') && v.split(';').includes('Empty Item=Option 4')
  } },

  // framework7.io/docs/smart-select: Framework7 Smart Select docs; under the h2 "Examples" the Kitchen Sink's Smart Select page runs in an
  // iframe (it loads once scrolled to), each smart select a list item over a hidden native select that opens its choices in a new page, a
  // popup, a sheet or a popover: "Fruit" (Apple, Pineapple, Pear, Orange, Melon, Peach, Banana; starts Apple), "Car" (Honda, Lexus, Mazda,
  // Nissan, Toyota, Audi, BMW, Mercedes, Volkswagen, Volvo, Cadillac, Chrysler, Dodge, Ford; starts Honda, Audi and Ford), "Mac or Windows"
  // and "Super Hero" (Batman, Superman, Hulk, Spiderman, Ironman, Thor, Wonder Woman; starts Batman)
  { id: 'h30-framework7-smartselect', kind: 'form', task: 'On https://framework7.io/docs/smart-select, in the Kitchen Sink demo under "Examples": change Fruit from Apple to Melon; in Car (Honda, Audi and Ford) remove Audi and add Volvo; and in Super Hero (Batman) add Thor. Nothing to submit.', start: 'https://framework7.io/docs/smart-select', sites: ['framework7.io'], check: async (_a, p) => {
    const v = (title: string) => inFrames(p, 'kitchen-sink', (title) => {
      const a = [...document.querySelectorAll('.smart-select')].find((x) => (x.querySelector('.item-title')?.textContent ?? '').trim() === title)
      const s = a?.querySelector('select')
      return s ? [...s.selectedOptions].map((o) => o.text.trim()).sort().join() || '-' : ''
    }, title)
    return (await v('Fruit')) === 'Melon' && (await v('Car')) === 'Ford,Honda,Volvo' && (await v('Super Hero')) === 'Batman,Thor'
  } },

  // ---- plugins no earlier set uses, on their own demo pages ----

  // springstubbe.us/projects/jquery-multiselect/: jQuery MultiSelect (Patrick Springstubbe) demo page, demos under h4 headings, each a
  // button that opens a list of checkboxes over a hidden native multiple select; "Default" (US states Alabama ... Wyoming; empty), "Basic 3
  // Column" (the same states with a search box; starts Washington) and "Basic OptGroup 2 Column" (C++ / C#, Java, Objective-C, JavaScript,
  // Perl, PHP, Ruby on Rails, Android, iOS (iPhone, iPad and iPod Touch), HTML, SGML; empty)
  { id: 'h30-jquery-multiselect', kind: 'form', task: 'On https://springstubbe.us/projects/jquery-multiselect/, in the "Default" demo choose Texas and Utah; in "Basic 3 Column" (Washington) remove Washington and add Oregon; and in "Basic OptGroup 2 Column" choose Ruby on Rails. Nothing to submit.', start: 'https://springstubbe.us/projects/jquery-multiselect/', sites: ['springstubbe.us'], check: async (_a, p) => {
    const v = (h: string) => shown(p, h, 'select', '')
    return (await v('Default')) === 'Texas,Utah' && (await v('Basic 3 Column')) === 'Oregon' && (await v('Basic OptGroup 2 Column')) === 'Ruby on Rails'
  } },

  // admirhodzic.github.io/multiselect-dropdown/demo.html: multiselect-dropdown (a vanilla JavaScript plugin) demo page, two boxes over native
  // multiple selects, each opening a list of checkboxes; "Select 1" (#field1: Audi, BMW, Mercedes, Volvo, Lexus, Tesla; starts BMW and
  // Mercedes) and "Select 2" (#field2: car makes Abarth ... Volvo, with a search box and a "Select All"; empty)
  { id: 'h30-multiselect-dropdown', kind: 'form', task: 'On https://admirhodzic.github.io/multiselect-dropdown/demo.html, in "Select 1" (BMW and Mercedes) remove BMW and add Tesla, and in "Select 2" choose Ferrari and Lancia. Nothing to submit.', start: 'https://admirhodzic.github.io/multiselect-dropdown/demo.html', sites: ['admirhodzic.github.io'], check: async (_a, p) =>
    (await picked(p, '#field1')) === 'Mercedes,Tesla' && (await picked(p, '#field2')) === 'Ferrari,Lancia' },
]
