// Widgets, set 2 (held-out set 26 in the original run logs): 12 form tasks on live pages of JavaScript select, combobox, multiselect, tag and autocomplete widgets,
// written without looking at how the agent works. Six are the select docs of component libraries no earlier set uses: Bits UI, Melt UI, Taiga
// UI, Oruga (its examples sit in shadow roots), Preline's Advanced Select (its previews sit in iframes) and Ember Power Select. Three are product
// demos of commercial widget suites, each inside an iframe: DevExtreme (TagBox), Smart HTML Elements (DropDownList) and Wijmo (ComboBox). Three
// are plugins no earlier set uses, on their own demo pages: Taggle.js, jSuites Dropdown and Tagin. Each task asks for two to four changes on one
// page and submits nothing. Each check reads the real state off the page (the hidden select or input behind the widget, the widget's own value
// API, or the widget's chosen items under the right heading or label), never the answer. Every check was run on the live pages on 2026-11-03
// with headless Chromium through Playwright: it fails on the untouched page and passes once the changes are made by clicking.
import type { Page } from 'playwright'
import type { Task } from './types.ts'

// what the nth widget (root) in the docs section under the heading (h1-h4, ignoring "#", zero-width spaces and spacing)
// shows as chosen: the texts of its item elements (an input gives its value, a select its selected values; an empty item
// selector means the root itself), each split at ", ", sorted; the section ends at the next heading of the same or a higher level
const shown = (p: Page, heading: string, root: string, item: string, n = 0) => p.evaluate(([heading, root, item, n]) => {
  // (no named inner functions here: tsx would wrap them in a helper the page does not have)
  const hs = [...document.querySelectorAll('h1,h2,h3,h4')]
  const i = hs.findIndex((x) => (x.textContent ?? '').replace(/[​#]/g, '').replace(/\s+/g, ' ').trim() === heading)
  if (i < 0) return ''
  const h = hs[i]
  const end = hs.slice(i + 1).find((x) => x.tagName <= h.tagName)
  const e = [...document.querySelectorAll(root as string)].filter((x) => (h.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING) && (!end || (end.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_PRECEDING)))[n as number]
  if (!e) return ''
  const items = item ? [...e.querySelectorAll<HTMLElement>(item as string)] : [e as HTMLElement]
  return items.flatMap((x) => (x instanceof HTMLSelectElement ? [...x.selectedOptions].map((o) => o.value).join(', ') : x instanceof HTMLInputElement ? x.value : x.innerText).replace(/[✕×]/g, '').split(', ')).map((s) => s.trim()).filter(Boolean).sort().join()
}, [heading, root, item, n] as const).catch(() => '')
// the first non-empty answer of fn (run with arg) in any frame of the page, the page itself included, for demos that sit in iframes
const inFrames = async (p: Page, fn: (arg: string) => string, arg: string) => {
  for (const f of p.frames()) {
    const v = await f.evaluate(fn, arg).catch(() => '')
    if (v) return v
  }
  return ''
}
// the values of the options chosen in the native select (sel) in any frame, sorted
const picked = (p: Page, sel: string) => inFrames(p, (sel) => {
  const s = document.querySelector(sel) as HTMLSelectElement | null
  return s ? [...s.selectedOptions].map((o) => o.value).filter(Boolean).sort().join() : ''
}, sel)

export const WIDGETS2: Task[] = [
  // ---- component library docs not used before ----

  // bits-ui.com/docs/components/select: Bits UI (Svelte) Select demos under h2 headings, every one a theme picker (button[role=combobox]) over the
  // same 20 themes Light Monochrome, Dark Green, Svelte Orange, Punk Pink, Ocean Blue, Sunset Red, Forest Green, Lavender Purple, Mustard Yellow,
  // Slate Gray, Neon Green, Coral Reef, Midnight Blue, Crimson Red, Mint Green, Pastel Pink, Golden Yellow, Deep Purple, Turquoise Blue, Burnt
  // Orange; "Multiple Selection" picks several (the trigger lists them joined by ", "), "Customizing Select.Value" several (each a chip in the
// trigger's [data-select-value] box, with a Remove button), "Custom Anchor" one; all empty
  { id: 'h26-bits-select', kind: 'form', task: 'On https://bits-ui.com/docs/components/select, in the "Multiple Selection" example choose Ocean Blue and Coral Reef, in the "Custom Anchor" example pick Punk Pink, and in the "Customizing Select.Value" example choose Mint Green and Deep Purple. Nothing to submit.', start: 'https://bits-ui.com/docs/components/select', sites: ['bits-ui.com'], check: async (_a, p) =>
    (await shown(p, 'Multiple Selection', 'button[role=combobox]', '')) === 'Coral Reef,Ocean Blue' && (await shown(p, 'Custom Anchor', 'button[role=combobox]', '')) === 'Punk Pink'
      && (await shown(p, 'Customizing Select.Value', 'button[role=combobox]', '[data-select-value] span')) === 'Deep Purple,Mint Green' },

  // melt-ui.com/docs/builders/select: Melt UI (Svelte) Select builder, three "Select a flavor" pickers (button[role=combobox][aria-label=Food]) over
  // Sweet Caramel, Chocolate, Strawberry, Cookies & Cream and Savory Basil, Bacon, Rosemary: the first demo under the h1 "Select", one under
  // "Multi-select" (several, listed joined by ", ") and one under "Change options with keyboard"; all empty
  { id: 'h26-melt-select', kind: 'form', task: 'On https://melt-ui.com/docs/builders/select, set the first flavor picker at the top of the page to Bacon, in the "Multi-select" example choose Chocolate and Rosemary, and in the "Change options with keyboard" example pick Basil. Nothing to submit.', start: 'https://melt-ui.com/docs/builders/select', sites: ['melt-ui.com'], check: async (_a, p) => {
    const sel = 'button[role=combobox][aria-label=Food]'
    return (await shown(p, 'Select', sel, '', 0)) === 'Bacon' && (await shown(p, 'Multi-select', sel, '')) === 'Chocolate,Rosemary' && (await shown(p, 'Change options with keyboard', sel, '')) === 'Basil'
  } },

  // taiga-ui.dev/components/select: Taiga UI (Angular) Select demos under h3 headings, each an input[tuiselect] whose value is the choice;
  // "Textfield customization" (I am placeholder: Dmitriy Demenskiy, Alex Inkin, Vladimir Potekhin, Nikita Barsukov, Maxim Ivanov, German Panov;
  // empty), "Items handlers" (Tommy Vercetti, Carl Johnson, Niko Bellic, Trevor Philips, Michael De Santa, Franklin Clinton; starts Tommy Vercetti)
  // and "Choose form control output" (John Cleese, Eric Idle, Michael Palin, Terry Gilliam, Terry Jones, Graham Chapman; starts Terry Jones)
  { id: 'h26-taiga-select', kind: 'form', task: 'On https://taiga-ui.dev/components/select, in the "Textfield customization" example pick Nikita Barsukov, change the "Items handlers" example from Tommy Vercetti to Niko Bellic, and change the "Choose form control output" example from Terry Jones to Graham Chapman. Nothing to submit.', start: 'https://taiga-ui.dev/components/select', sites: ['taiga-ui.dev'], check: async (_a, p) =>
    (await shown(p, 'Textfield customization', 'input[tuiselect]', '')) === 'Nikita Barsukov' && (await shown(p, 'Items handlers', 'input[tuiselect]', '')) === 'Niko Bellic'
      && (await shown(p, 'Choose form control output', 'input[tuiselect]', '')) === 'Graham Chapman' },

  // oruga-ui.com/components/Taginput: Oruga (Vue) Taginput examples, each rendered in the shadow root of an <example-showcase> element, fields with
  // labels; "Add some items" (Base: starts Pistoia, Valdinievole; free entries), "Enter some items" (the first one, in the Autocomplete example:
  // names Jesse Simmons, John Jacobs, Tina Gilbert, Clarence Flores, Anne Lee, Sara Armstrong, Anthony Webb ... Ronald Wood ...; empty) and
  // "Limited to 10 characters and 5 tags" (starts Red, Green, Blue, White); tags are .o-tag with an .o-tag__label and a Remove button (free entries
// are left out: in headless Chromium on 2026-11-03 neither Enter nor a comma turned typed text into a tag there)
  { id: 'h26-oruga-taginput', kind: 'form', task: 'On https://oruga-ui.com/components/Taginput, in the Base example "Add some items" (Pistoia and Valdinievole) remove Pistoia; in the Autocomplete example "Enter some items" choose Anne Lee and Ronald Wood; and in "Limited to 10 characters and 5 tags" (Red, Green, Blue, White) remove Green and White. Nothing to submit.', start: 'https://oruga-ui.com/components/Taginput', sites: ['oruga-ui.com'], check: async (_a, p) => {
    const tags = (label: string) => p.evaluate((label) => {
      const ls = [...document.querySelectorAll('example-showcase')].flatMap((h) => [...(h.shadowRoot?.querySelectorAll('label') ?? [])])
      const l = ls.find((x) => (x.textContent ?? '').replace(/\s+/g, ' ').trim() === label)
      let box = l?.parentElement
      while (box && !box.querySelector('.o-taginput')) box = box.parentElement
      const t = box?.querySelector('.o-taginput')
      return t ? [...t.querySelectorAll('.o-tag__label')].map((x) => (x.textContent ?? '').trim()).sort().join() : ''
    }, label).catch(() => '')
    return (await tags('Add some items')) === 'Valdinievole' && (await tags('Enter some items')) === 'Anne Lee,Ronald Wood' && (await tags('Limited to 10 characters and 5 tags')) === 'Blue,Red'
  } },

  // preline.co/docs/advanced-select.html (now /docs/components/advanced-select.html): Preline (Tailwind) Advanced Select examples under h2 headings,
  // each preview in a srcdoc iframe over a hidden native select; "Grouped options" (#hs-optgroup: Germany, Spain, France, Italy; United States,
  // Canada, Mexico, Brazil; China, Japan, India, Korea; Nigeria, Zambia, Kenya, Tanzania; lowercase values; starts Spain), "Searchable dropdown"
  // (#hs-search-inside-dropdown: countries with ISO codes as values; empty) and "Tag-style selection" (#hs-tags: 1 Christina, 2 David, 3 Alex,
  // 4 Samia; starts Christina); the previews show their dropdowns already open on load
  { id: 'h26-preline-select', kind: 'form', task: 'On https://preline.co/docs/advanced-select.html, change the "Grouped options" example from Spain to Japan, in the "Searchable dropdown" example pick Portugal, and in the "Tag-style selection" example (Christina is chosen) remove Christina and add David and Samia. Nothing to submit.', start: 'https://preline.co/docs/advanced-select.html', sites: ['preline.co'], check: async (_a, p) =>
    (await picked(p, '#hs-optgroup')) === 'japan' && (await picked(p, '#hs-search-inside-dropdown')) === 'PT' && (await picked(p, '#hs-tags')) === '2,4' },

  // ember-power-select.com/docs/the-search: Ember Power Select search docs, demos under h2 headings; "Customize the search field" (United States,
  // Spain, Portugal, Russia, Latvia, Brazil, United Kingdom; empty), "Pass a custom matcher" (María Murray, Søren Williams, João Jin, Miguel Camba,
  // Marta Stinson, Lisa Simpson; empty) and "Search box placeholder" (María, Søren Larsen, João, Saša Jurić, Íñigo; empty); the choice shows as
  // .ember-power-select-selected-item in the trigger
  { id: 'h26-ember-power-select', kind: 'form', task: 'On https://ember-power-select.com/docs/the-search, in the "Customize the search field" example pick Latvia, in the "Pass a custom matcher" example pick Marta Stinson, and in the "Search box placeholder" example pick Saša Jurić. Nothing to submit.', start: 'https://ember-power-select.com/docs/the-search', sites: ['ember-power-select.com'], check: async (_a, p) => {
    const box = (h: string) => shown(p, h, '.ember-power-select-trigger', '.ember-power-select-selected-item')
    return (await box('Customize the search field')) === 'Latvia' && (await box('Pass a custom matcher')) === 'Marta Stinson' && (await box('Search box placeholder')) === 'Saša Jurić'
  } },

  // ---- product demos of commercial widget suites, each inside an iframe ----

  // js.devexpress.com/jQuery/Demos/WidgetsGallery/Demo/TagBox/Overview/: DevExtreme TagBox overview demo (in an iframe), fields labelled Default mode
  // (#productsSimple), Search mode (#productsSearch), ... Custom template (#productsCustom); the first two over HD Video Player, SuperHD Video Player,
  // SuperPlasma 50, SuperLED 50, SuperLED 42, SuperLCD 55, SuperLCD 42, SuperPlasma 65, SuperLCD 70, Projector Plus, Projector PlusHT, ExcelRemote IR,
  // ExcelRemote Bluetooth, ExcelRemote IP (empty); Custom template holds products by ID (1 HD Video Player, 2 SuperHD Video Player ...; starts 1, 2);
  // read through the widget's value; a OneTrust cookie banner covers the page on first load
  { id: 'h26-devextreme-tagbox', kind: 'form', task: 'On https://js.devexpress.com/jQuery/Demos/WidgetsGallery/Demo/TagBox/Overview/, in "Default mode" choose SuperLED 42 and Projector Plus, in "Search mode" choose ExcelRemote IP, and in "Custom template" (HD Video Player and SuperHD Video Player) remove HD Video Player. Nothing to submit.', start: 'https://js.devexpress.com/jQuery/Demos/WidgetsGallery/Demo/TagBox/Overview/', sites: ['js.devexpress.com'], check: async (_a, p) => {
    const tagbox = (sel: string) => inFrames(p, (sel) => {
      const $ = (window as unknown as { jQuery?: (s: string) => { length: number, dxTagBox: (c: string) => { option: (n: string) => unknown } } }).jQuery
      const e = $?.(sel)
      const v = e && e.length ? e.dxTagBox('instance').option('value') : undefined
      return Array.isArray(v) ? v.map(String).sort().join() || '-' : ''
    }, sel)
    return (await tagbox('#productsSimple')) === 'Projector Plus,SuperLED 42' && (await tagbox('#productsSearch')) === 'ExcelRemote IP' && (await tagbox('#productsCustom')) === '2'
  } },

  // www.htmlelements.com/demos/dropdownlist/overview/: Smart HTML Elements DropDownList overview (in an iframe), lists labelled by the text before
  // them; under "Open Directions" "Bottom" (Africa, America, Asia, Europe; starts America); under "Selection Modes" "checkBox" (Item 1, Item 2,
  // Item 3; starts Item 1 and Item 2) and "radioButton" (Item 1, Item 2, Item 3; starts Item 2); read through each list's selectedValues and items
  { id: 'h26-smart-dropdownlist', kind: 'form', task: 'On https://www.htmlelements.com/demos/dropdownlist/overview/, under "Open Directions" change the "Bottom" list from America to Europe; under "Selection Modes", in the "checkBox" list (Item 1 and Item 2 are checked) uncheck Item 1 and check Item 3, and change the "radioButton" list from Item 2 to Item 1. Nothing to submit.', start: 'https://www.htmlelements.com/demos/dropdownlist/overview/', sites: ['www.htmlelements.com'], check: async (_a, p) => {
    // the labels of the items chosen in the first drop-down list after the element whose own text is exactly the label, sorted
    const list = (label: string) => inFrames(p, (label) => {
      const t = [...document.querySelectorAll('td, div, p, span')].find((x) => x.children.length === 0 && (x.textContent ?? '').trim() === label)
      const e = t ? [...document.querySelectorAll('smart-drop-down-list')].find((x) => t.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING) : undefined
      const v = (e as unknown as { value?: { label?: unknown }[] } | undefined)?.value
      return Array.isArray(v) ? v.map((x) => String(x.label)).sort().join() || '-' : ''
    }, label)
    return (await list('Bottom')) === 'Europe' && (await list('checkBox')) === 'Item 2,Item 3' && (await list('radioButton')) === 'Item 1'
  } },

  // developer.mescius.com/wijmo/demos/Input/ComboBox/Overview/purejs: Wijmo ComboBox overview demo (in an iframe), two combos "Strings"
  // (#theComboString) and "Objects" (#theComboObject), both over China, Germany, Greece, Italy, Japan, Portugal, Russia, Spain, UK, US and both
  // starting China; read through the control's text
  { id: 'h26-wijmo-combobox', kind: 'form', task: 'On https://developer.mescius.com/wijmo/demos/Input/ComboBox/Overview/purejs, change the "Strings" combo box from China to Portugal and the "Objects" combo box from China to Japan. Nothing to submit.', start: 'https://developer.mescius.com/wijmo/demos/Input/ComboBox/Overview/purejs', sites: ['developer.mescius.com'], check: async (_a, p) => {
    const combo = (sel: string) => inFrames(p, (sel) => {
      const w = window as unknown as { wijmo?: { Control: { getControl: (e: Element | null) => { text?: string } | null } } }
      const e = document.querySelector(sel)
      return e && w.wijmo ? String(w.wijmo.Control.getControl(e)?.text ?? '') : ''
    }, sel)
    return (await combo('#theComboString')) === 'Portugal' && (await combo('#theComboObject')) === 'Japan'
  } },

  // ---- plugins no earlier set uses, on their own demo pages ----

  // sean.is/poppin/tags: Taggle.js examples, each box (#exampleN) keeping one hidden taggles[] input per tag; "Example 2 - Prefilled tags"
  // (#example2: these, are, prefilled, tags), "Example 4 - Autocomplete" (#example4: jQuery UI suggestions from a long list of skills and hobbies
  // such as badminton, chess, ...; empty) and "Example 6 - add / remove" (#example6: one, two, three, five)
  { id: 'h26-taggle-tags', kind: 'form', task: 'On https://sean.is/poppin/tags, in "Example 2 - Prefilled tags" remove "prefilled" and add "custom"; in "Example 4 - Autocomplete" add badminton and chess from the suggestions; and in "Example 6 - add / remove" (one, two, three, five) remove two and add four. Nothing to submit.', start: 'https://sean.is/poppin/tags', sites: ['sean.is'], check: async (_a, p) => {
    const tags = (sel: string) => p.evaluate((sel) => [...document.querySelectorAll<HTMLInputElement>(`${sel} input[type=hidden]`)].map((x) => x.value.trim().toLowerCase()).filter(Boolean).sort().join(), sel).catch(() => '')
    return (await tags('#example2')) === 'are,custom,tags,these' && (await tags('#example4')) === 'badminton,chess' && (await tags('#example6')) === 'five,four,one,three'
  } },

  // jsuites.net/docs/dropdown: jSuites Dropdown docs, demos (.jdropdown) under h3 headings, read through the dropdown's getText; "Basic Dropdown" (Apple,
  // Banana, Orange, Grape; starts Banana), "Grouping Items" (Breads Wholemeal, Wholegrain; Breakfast Cereals High fibre (wholegrain) oats, Porridge;
  // Grain Rice, Barley, Pasta, Noodles ...; empty) and "Multi-Select Dropdown" (JavaScript, Python, Java, C++, Ruby, Go; empty)
  { id: 'h26-jsuites-dropdown', kind: 'form', task: 'On https://jsuites.net/docs/dropdown, change the "Basic Dropdown" example from Banana to Grape, in the "Grouping Items" example pick Barley, and in the "Multi-Select Dropdown" example choose Python and Go. Nothing to submit.', start: 'https://jsuites.net/docs/dropdown', sites: ['jsuites.net'], check: async (_a, p) => {
    const text = (heading: string) => p.evaluate((heading) => {
      const hs = [...document.querySelectorAll('h1,h2,h3,h4')]
      const i = hs.findIndex((x) => (x.textContent ?? '').replace(/\s+/g, ' ').trim() === heading)
      if (i < 0) return ''
      const h = hs[i]
      const end = hs.slice(i + 1).find((x) => x.tagName <= h.tagName)
      const e = [...document.querySelectorAll('.jdropdown')].find((x) => (h.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING) && (!end || (end.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_PRECEDING)))
      const d = (e as unknown as { dropdown?: { getText: () => unknown } } | undefined)?.dropdown
      return d ? String(d.getText() ?? '').split(/;\s*/).map((s) => s.trim()).filter(Boolean).sort().join() : ''
    }, heading).catch(() => '')
    return (await text('Basic Dropdown')) === 'Grape' && (await text('Grouping Items')) === 'Barley' && (await text('Multi-Select Dropdown')) === 'Go,Python'
  } },

  // tagin.netlify.app: Tagin examples under h5 titles, each over an input[name=tags] that keeps the tags joined by its separator; "2. Using
  // Placeholder" (red, green, blue; comma), "3. Using Custom Separator" (red green blue; space) and "5. Transform Tags" (HTML, CSS; new tags are
  // upper-cased); a tag is removed with its little x
  { id: 'h26-tagin-tags', kind: 'form', task: 'On https://tagin.netlify.app/, in "2. Using Placeholder" (red, green, blue) remove green and add yellow; in "3. Using Custom Separator" (red, green, blue) remove red and add purple; and in "5. Transform Tags" (HTML, CSS) add js. Nothing to submit.', start: 'https://tagin.netlify.app/', sites: ['tagin.netlify.app'], check: async (_a, p) => {
    const tags = (title: string) => p.evaluate((title) => {
      const t = [...document.querySelectorAll('h5')].find((x) => (x.textContent ?? '').replace(/\s+/g, ' ').trim() === title)
      const e = t ? [...document.querySelectorAll<HTMLInputElement>('input[name=tags]')].find((x) => t.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING) : undefined
      return e ? e.value.split(/[, ]+/).map((s) => s.trim()).filter(Boolean).sort().join() : ''
    }, title).catch(() => '')
    return (await tags('2. Using Placeholder')) === 'blue,red,yellow' && (await tags('3. Using Custom Separator')) === 'blue,green,purple' && (await tags('5. Transform Tags')) === 'CSS,HTML,JS'
  } },
]
