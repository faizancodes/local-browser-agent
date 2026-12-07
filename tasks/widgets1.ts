// Widgets, set 1 (held-out set 24 in the original run logs): 12 form tasks on live pages of JavaScript select, combobox, multiselect and tag widgets, written
// without looking at how the agent works. Six are the select docs of component libraries no earlier set uses: Mantine, Naive UI, PrimeNG,
// Shoelace, Ark UI and CoreUI. Three are widgets inside admin templates: Modernize (Select2), Soft UI Dashboard PRO (Choices.js) and TailAdmin
// (Alpine.js). Three are libraries no earlier set uses, on their own demo pages: Virtual Select, MagicSuggest and Multiple Select (wenzhixin).
// Each task asks for two to four changes on one page and submits nothing. Each check reads the real state off the page (the hidden select or
// input behind the widget, the widget's own value or state, or the widget's chosen items under the right heading or example title), never the
// answer. Every check was run on the live pages on 2026-11-03 with headless Chromium through Playwright: it fails on the untouched page and
// passes once the changes are made by clicking.
import type { Page } from 'playwright'
import type { Task } from './types.ts'

const value = (p: Page, sel: string) => p.locator(sel).first().inputValue({ timeout: 3000 }).catch(() => '')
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
// the same for the nth widget inside the smallest box around an example title (an element matching titleSel whose first
// child's text is exactly the title)
const titled = (p: Page, titleSel: string, title: string, root: string, item: string, n = 0) => p.evaluate(([titleSel, title, root, item, n]) => {
  const t = [...document.querySelectorAll(titleSel as string)].find((x) => (x.firstChild?.textContent ?? '').replace(/\s+/g, ' ').trim() === title)
  let box = t?.parentElement
  while (box && !box.querySelector(root as string)) box = box.parentElement
  const e = box ? box.querySelectorAll(root as string)[n as number] : undefined
  if (!e) return ''
  const items = item ? [...e.querySelectorAll<HTMLElement>(item as string)] : [e as HTMLElement]
  return items.flatMap((x) => (x instanceof HTMLSelectElement ? [...x.selectedOptions].map((o) => o.value).join(', ') : x instanceof HTMLInputElement ? x.value : x.innerText).replace(/[✕×]/g, '').split(', ')).map((s) => s.trim()).filter(Boolean).sort().join()
}, [titleSel, title, root, item, n] as const).catch(() => '')
// the same for the nth widget (root) after an example title (an element matching titleSel whose first child's text is exactly the title), in
// document order, for pages where several titled examples share one box
const next = (p: Page, titleSel: string, title: string, root: string, item: string, n = 0) => p.evaluate(([titleSel, title, root, item, n]) => {
  const t = [...document.querySelectorAll(titleSel as string)].find((x) => (x.firstChild?.textContent ?? '').replace(/\s+/g, ' ').trim() === title)
  const e = t ? [...document.querySelectorAll(root as string)].filter((x) => t.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING)[n as number] : undefined
  if (!e) return ''
  const items = item ? [...e.querySelectorAll<HTMLElement>(item as string)] : [e as HTMLElement]
  return items.flatMap((x) => (x instanceof HTMLSelectElement ? [...x.selectedOptions].map((o) => o.value).join(', ') : x instanceof HTMLInputElement ? x.value : x.innerText).replace(/[✕×]/g, '').split(', ')).map((s) => s.trim()).filter(Boolean).sort().join()
}, [titleSel, title, root, item, n] as const).catch(() => '')
// what an Alpine.js widget (an x-data element whose own label has the given text) in the section under the heading (as for shown) holds as
// selected, from its Alpine state; an array comes sorted
const alpine = (p: Page, heading: string, label: string) => p.evaluate(([heading, label]) => {
  const hs = [...document.querySelectorAll('h1,h2,h3,h4')]
  const i = hs.findIndex((x) => (x.textContent ?? '').replace(/\s+/g, ' ').trim() === heading)
  if (i < 0) return ''
  const h = hs[i]
  const end = hs.slice(i + 1).find((x) => x.tagName <= h.tagName)
  const e = [...document.querySelectorAll('[x-data]')].filter((x) => (h.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING) && (!end || (end.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_PRECEDING)))
    .find((x) => (x.querySelector(':scope > label')?.textContent ?? '').replace(/\s+/g, ' ').trim() === label)
  const v = (e as unknown as { _x_dataStack?: { selected?: unknown }[] } | undefined)?._x_dataStack?.[0]?.selected
  return Array.isArray(v) ? v.map(String).sort().join() : v == null ? '' : String(v)
}, [heading, label] as const).catch(() => '')
// the value property of an element (a Virtual Select box keeps its value there); an array value comes sorted
const own = (p: Page, sel: string) => p.locator(sel).first().evaluate((e) => {
  const v = (e as unknown as { value?: unknown }).value
  return Array.isArray(v) ? v.map(String).sort().join() : v == null ? '' : String(v)
}, undefined, { timeout: 3000 }).catch(() => '')

// the value property of the nth web component (root) in the docs section under the heading (as for shown); an array value comes sorted
const prop = (p: Page, heading: string, root: string, n = 0) => p.evaluate(([heading, root, n]) => {
  const hs = [...document.querySelectorAll('h1,h2,h3,h4')]
  const i = hs.findIndex((x) => (x.textContent ?? '').replace(/[​#]/g, '').replace(/\s+/g, ' ').trim() === heading)
  if (i < 0) return ''
  const h = hs[i]
  const end = hs.slice(i + 1).find((x) => x.tagName <= h.tagName)
  const e = [...document.querySelectorAll(root as string)].filter((x) => (h.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_FOLLOWING) && (!end || (end.compareDocumentPosition(x) & Node.DOCUMENT_POSITION_PRECEDING)))[n as number]
  const v = (e as unknown as { value?: unknown } | undefined)?.value
  return Array.isArray(v) ? v.map(String).sort().join() : v == null ? '' : String(v)
}, [heading, root, n] as const).catch(() => '')

export const WIDGETS1: Task[] = [
  // ---- component library docs not used before ----

  // mantine.dev/core/multi-select: Mantine MultiSelect demos under h2 headings; "Usage" (Your favorite libraries: React, Angular, Vue, Svelte; empty),
  // "renderPill" (Candidates: Emily Johnson, Ava Rodriguez, Olivia Chen, Ethan Barnes, Mason Taylor; starts Emily Johnson and Ava Rodriguez) and
  // "Reorder pills" (React, Angular, Vue, Svelte, Solid, Ember; starts React, Angular and Vue); the chosen items are .mantine-Pill-label
  { id: 'h24-mantine-multiselect', kind: 'form', task: 'On https://mantine.dev/core/multi-select/, in the "Usage" example choose Vue and Svelte; in the "renderPill" example (Candidates: Emily Johnson and Ava Rodriguez) remove Ava Rodriguez and add Olivia Chen; and in the "Reorder pills" example (React, Angular and Vue) remove Angular and add Solid. Nothing to submit.', start: 'https://mantine.dev/core/multi-select/', sites: ['mantine.dev'], check: async (_a, p) =>
    (await shown(p, 'Usage', '.mantine-MultiSelect-root', '.mantine-Pill-label')) === 'Svelte,Vue' && (await shown(p, 'renderPill', '.mantine-MultiSelect-root', '.mantine-Pill-label')) === 'Emily Johnson,Olivia Chen'
      && (await shown(p, 'Reorder pills', '.mantine-MultiSelect-root', '.mantine-Pill-label')) === 'React,Solid,Vue' },

  // www.naiveui.com/en-US/os-theme/components/select: Naive UI Select demos in cards titled (.n-card-header__main) "Basic" (first select: Beatles
  // songs Drive My Car, Norwegian Wood, You Won't See, Nowhere Man, Michelle, Girl ...; You Won't See and Michelle are disabled; empty),
  // "Multiple select" (first select, same songs, starts You Won't See, which stays) and "Use as tag input box" (multiple, empty; typing a word and Enter makes it a tag); a single choice shows in
  // .n-base-selection-input__content, multiple ones as .n-tag__content
  { id: 'h24-naive-select', kind: 'form', task: 'On https://www.naiveui.com/en-US/os-theme/components/select, set the first select of the "Basic" demo to Norwegian Wood; in the first select of the "Multiple select" demo (You Won\'t See is chosen) also choose Nowhere Man and Girl; and in the "Use as tag input box" demo add the tags jazz and blues. Nothing to submit.', start: 'https://www.naiveui.com/en-US/os-theme/components/select', sites: ['www.naiveui.com'], check: async (_a, p) => {
    const box = (title: string) => titled(p, '.n-card-header__main', title, '.n-base-selection', '.n-base-selection-input__content, .n-tag__content')
    return (await box('Basic')) === 'Norwegian Wood' && (await box('Multiple select')) === "Girl,Nowhere Man,You Won't See" && (await box('Use as tag input box')) === 'blues,jazz'
  } },

  // primeng.org/multiselect: PrimeNG MultiSelect demos under h3 headings ending in " #"; "Basic" (Select Cities: New York, Rome, London, Istanbul,
  // Paris; empty; the label lists the chosen ones), "Chips" (same cities, shown as .p-chip-label chips) and "Group" (Select Cities grouped by
  // country: Germany Berlin, Frankfurt, Hamburg, Munich; USA Chicago, Los Angeles, New York, San Francisco; Japan Kyoto, Osaka, Tokyo, Yokohama;
  // three or more chosen show as "3 items selected")
  { id: 'h24-primeng-multiselect', kind: 'form', task: 'On https://primeng.org/multiselect, in the "Basic" example choose Rome and Paris, in the "Chips" example choose London and Istanbul, and in the "Group" example choose Hamburg and Kyoto. Nothing to submit.', start: 'https://primeng.org/multiselect', sites: ['primeng.org'], check: async (_a, p) => {
    const item = '.p-multiselect-label:not(:has(.p-chip-label)), .p-chip-label'
    return (await shown(p, 'Basic', 'p-multiselect', item)) === 'Paris,Rome' && (await shown(p, 'Chips', 'p-multiselect', item)) === 'Istanbul,London'
      && (await shown(p, 'Group', 'p-multiselect', item)) === 'Hamburg,Kyoto'
  } },

  // shoelace.style/components/select: Shoelace <sl-select> demos under h3 headings, read through the element's value; "Help Text" (Experience:
  // Novice 1, Intermediate 2, Advanced 3; empty), "Multiple" (Select a Few: Option 1-6 with values option-1 ...; starts Options 1, 2 and 3) and
  // "Custom Tags" (Email, Phone, Chat with values email, phone, chat; starts Email and Phone); a "Shoelace is now Web Awesome!" dialog opens on load
  { id: 'h24-shoelace-select', kind: 'form', task: 'On https://shoelace.style/components/select, under "Help Text" set Experience to Advanced; under "Multiple" (Option 1, Option 2 and Option 3 are chosen) remove Option 2 and add Option 5; and under "Custom Tags" (Email and Phone) remove Phone and add Chat. Nothing to submit.', start: 'https://shoelace.style/components/select', sites: ['shoelace.style'], check: async (_a, p) =>
    (await prop(p, 'Help Text', 'sl-select')) === '3' && (await prop(p, 'Multiple', 'sl-select')) === 'option-1,option-3,option-5' && (await prop(p, 'Custom Tags', 'sl-select')) === 'chat,email' },

  // ark-ui.com/docs/components/select: Ark UI Select demos (Framework) under h3 headings, each with a hidden native select of the values;
  // "Multiple" (React, Solid, Vue, Svelte with lowercase values, Svelte disabled; empty), "Grouping" (React, Solid, Vue, Panda, Tailwind; empty) and "Form Usage"
  // (values React, Solid, Vue, Svelte; starts React)
  { id: 'h24-ark-select', kind: 'form', task: 'On https://ark-ui.com/docs/components/select, in the "Multiple" example choose Solid and Vue, in the "Grouping" example choose Tailwind, and in the "Form Usage" example change the framework from React to Vue. Nothing to submit.', start: 'https://ark-ui.com/docs/components/select', sites: ['ark-ui.com'], check: async (_a, p) =>
    (await shown(p, 'Multiple', 'select', '')) === 'solid,vue' && (await shown(p, 'Grouping', 'select', '')) === 'tailwind' && (await shown(p, 'Form Usage', 'select', '')) === 'Vue' },

  // coreui.io/bootstrap/docs/forms/multi-select/: CoreUI Multi Select docs, each widget over a hidden native select (values 0 Angular, 1 Bootstrap,
  // 2 React.js, 3 Vue.js, 4 Django, 5 Laravel, 6 Node.js); "Option elements" (h3, starts Angular and Laravel), "Array data" (h3, starts Bootstrap,
  // React.js and Node.js) and "Single Select" (h2, one choice, starts Angular); chosen ones show as tags with a remove button
  { id: 'h24-coreui-multiselect', kind: 'form', task: 'On https://coreui.io/bootstrap/docs/forms/multi-select/, in the "Option elements" example (Angular and Laravel are chosen) remove Laravel and add Vue.js; in the "Array data" example (Bootstrap, React.js and Node.js) remove React.js and add Django; and change the "Single Select" example from Angular to Laravel. Nothing to submit.', start: 'https://coreui.io/bootstrap/docs/forms/multi-select/', sites: ['coreui.io'], check: async (_a, p) =>
    (await shown(p, 'Option elements', 'select', '')) === '0,3' && (await shown(p, 'Array data', 'select', '')) === '1,4,6' && (await shown(p, 'Single Select', 'select', '')) === '5' },

  // ---- widgets inside admin templates ----

  // bootstrapdemos.adminmart.com/modernize/dist/main/form-select2.html: Modernize's Select2 page, many examples titled by h4/h5 inside shared cards,
  // all over native selects of US states by code (AK Alaska, HI Hawaii, CA California, NV Nevada, OR Oregon, WA Washington, AZ Arizona, CO Colorado,
  // ... NM New Mexico, SD South Dakota ...); the first select after "Basic Select2" starts at its "Select" placeholder, the first after "Basic
  // Multiple Select" starts New Mexico and South Dakota, and the first after "Support Tag" (colours orange, white, purple, red, blue, green; new
  // words become tags) starts blue and green
  { id: 'h24-modernize-select2', kind: 'form', task: 'On https://bootstrapdemos.adminmart.com/modernize/dist/main/form-select2.html, set the "Basic Select2" select to Nevada; in "Basic Multiple Select" (New Mexico and South Dakota are chosen) remove South Dakota and add Oregon and Colorado; and in "Support Tag" (blue and green) remove green and add a new tag yellow. Nothing to submit.', start: 'https://bootstrapdemos.adminmart.com/modernize/dist/main/form-select2.html', sites: ['bootstrapdemos.adminmart.com'], check: async (_a, p) =>
    (await next(p, 'h4', 'Basic Select2', 'select', '')) === 'NV' && (await next(p, 'h5', 'Basic Multiple Select', 'select', '')) === 'CO,NM,OR' && (await next(p, 'h4', 'Support Tag', 'select', '')) === 'blue,yellow' },

  // demos.creative-tim.com/soft-ui-dashboard-pro/pages/account/settings.html: Soft UI Dashboard PRO's account settings, Basic Info card with Choices.js
  // selects (I'm #choices-gender: Male, Female; Birth Date #choices-month with values 1-12, starts February, then day and year; Language
  // #choices-language: English, French, Spanish, starts English) and Skills (#choices-skills, a Choices.js text input of tags, starts vuejs, angular,
  // react; typing a word and Enter adds it); the selects only hold the chosen option, the skills input holds the tags joined by commas
  { id: 'h24-softui-choices', kind: 'form', task: 'On https://demos.creative-tim.com/soft-ui-dashboard-pro/pages/account/settings.html, in Basic Info change the birth month from February to July and the Language to Spanish, and in Skills (vuejs, angular and react) remove angular and add svelte. Nothing to submit.', start: 'https://demos.creative-tim.com/soft-ui-dashboard-pro/pages/account/settings.html', sites: ['demos.creative-tim.com'], check: async (_a, p) =>
    (await value(p, '#choices-month')) === '7' && (await value(p, '#choices-language')) === 'Spanish' && (await value(p, '#choices-skills')).split(',').map((s) => s.trim()).sort().join() === 'react,svelte,vuejs' },

  // demo.tailadmin.com/form-elements: TailAdmin's form elements page, card "Select Inputs" with Alpine.js widgets read through their Alpine state:
  // Select Input (Option 1-5; empty), Multiple Select Options (Blue, Green, Red, Yellow, Purple, Orange; starts Blue and Green, each chip has a
  // remove button) and Searchable Select (Combobox) (Next.js, React, Vue.js, Svelte, Angular, Nuxt.js, Remix, Astro, Gatsby; empty); another
  // "Select Input" sits in the "Default Inputs" card above
  { id: 'h24-tailadmin-alpine', kind: 'form', task: 'On https://demo.tailadmin.com/form-elements, in the "Select Inputs" card set Select Input to Option 3; in Multiple Select Options (Blue and Green are chosen) remove Blue and add Red and Purple; and set the Searchable Select (Combobox) to Svelte. Nothing to submit.', start: 'https://demo.tailadmin.com/form-elements', sites: ['demo.tailadmin.com'], check: async (_a, p) =>
    (await alpine(p, 'Select Inputs', 'Select Input')) === 'Option 3' && (await alpine(p, 'Select Inputs', 'Multiple Select Options')) === 'Green,Purple,Red' && (await alpine(p, 'Select Inputs', 'Searchable Select (Combobox)')) === 'Svelte' },

  // ---- plugin libraries no earlier set uses, on their own demo pages ----

  // sa-si-dev.github.io/virtual-select/#/examples: Virtual Select examples under h2 headings, each box (.vscomp-ele) keeping its value on the
  // element; "With search box" (#single-search-select: Option 1 ... Option 100000 with values 1 ...; empty, a virtual list, so far options need the
  // search), "Preselect multiple values" (#preselect-multiple-select, same options with checkboxes; starts Option 3 and Option 4) and "Using alias
  // for searching" (#alias-select: Colors, Fruits, Months ... with values colors, fruits, months ...; empty); further down, "Keep dropbox always
  // open" shows a second, always open list of Option 1, Option 2 ...
  { id: 'h24-virtual-select', kind: 'form', task: 'On https://sa-si-dev.github.io/virtual-select/#/examples, in the "With search box" example choose Option 4321; in "Preselect multiple values" (Option 3 and Option 4 are chosen) remove Option 3 and add Option 6; and in "Using alias for searching" choose Months. Nothing to submit.', start: 'https://sa-si-dev.github.io/virtual-select/#/examples', sites: ['sa-si-dev.github.io'], check: async (_a, p) =>
    (await own(p, '#single-search-select')) === '4321' && (await own(p, '#preselect-multiple-select')) === '4,6' && (await own(p, '#alias-select')) === 'months' },

  // nicolasbize.com/magicsuggest/examples.html: MagicSuggest showcase, boxes under h3 headings, read through the plugin's own getValue; "Tag box"
  // (#ms-tagbox, free entries: typing a word and Enter makes it a tag; empty), "Scrabble box" (#ms-scrabble: Banana, Apple, Orange, Lemon plus free
  // entries; empty) and "Complex Templating" (#ms-complex-templating, Random People with ids: 0 Nguyen Mathis, 1 Cecilia Merritt, 2 Maryann Todd,
  // 3 Kirkland Jacobson, 4 Jacobson Francis, 5 Misty Carey ...; empty)
  { id: 'h24-magicsuggest', kind: 'form', task: 'On https://nicolasbize.com/magicsuggest/examples.html, in the "Tag box" add the tags travel and food, in the "Scrabble box" choose Apple and Lemon, and in the "Complex Templating" box (Random People) choose Misty Carey. Nothing to submit.', start: 'https://nicolasbize.com/magicsuggest/examples.html', sites: ['nicolasbize.com'], check: async (_a, p) => {
    const ms = (id: string) => p.evaluate((id) => {
      const w = (window as unknown as { jQuery?: (s: string) => { magicSuggest?: () => { getValue: () => unknown[] } } }).jQuery?.(id)
      return w?.magicSuggest ? [...w.magicSuggest().getValue()].map(String).sort().join() : ''
    }, id).catch(() => '')
    return (await ms('#ms-tagbox')) === 'food,travel' && (await ms('#ms-scrabble')) === 'Apple,Lemon' && (await ms('#ms-complex-templating')) === '5'
  } },

  // multiple-select.wenzhixin.net.cn/templates/template.html?v=889&url=selected-disabled.html: the Multiple Select (wenzhixin) "selected disabled"
  // example on its own page, two checkbox dropdowns over hidden native selects, labelled "Basic Select" (months, values 1-12; starts January and
  // March; February and March are disabled) and "Group Select" (Option 1-9 with values 1-9 in Group 1 (disabled), Group 2 and Group 3, Option 7
  // disabled; starts Option 1 and Option 5)
  { id: 'h24-multiple-select', kind: 'form', task: 'On https://multiple-select.wenzhixin.net.cn/templates/template.html?v=889&url=selected-disabled.html, in Basic Select (January and March are chosen) remove January and add May and October; and in Group Select (Option 1 and Option 5) remove Option 5 and add Option 8 and Option 9. Nothing to submit.', start: 'https://multiple-select.wenzhixin.net.cn/templates/template.html?v=889&url=selected-disabled.html', sites: ['multiple-select.wenzhixin.net.cn'], check: async (_a, p) =>
    (await next(p, 'label', 'Basic Select', 'select', '')) === '10,3,5' && (await next(p, 'label', 'Group Select', 'select', '')) === '1,8,9' },
]
