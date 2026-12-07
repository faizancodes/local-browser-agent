// Widgets, set 4 (held-out set 31 in the original run logs): 10 form tasks on live pages of JavaScript select, combobox, multiselect, picker and tag box widgets,
// written without looking at how the agent works. Two are the docs of component libraries no earlier set uses, in the light DOM:
// Gravity UI (Yandex, React) and the Atlassian Design System's Select (@atlaskit/select). Four are harder docs pages:
// Flowbite-Svelte's MultiSelect (every example in its own iframe), the Red Hat Design System's <rh-select> (web components, every demo in a
// lazily loaded iframe), Adobe's Spectrum Web Components <sp-picker> (inside the shadow roots of code-example elements) and Esri's Calcite
// <calcite-combobox> (web components in a srcdoc iframe). One is a Dojo Toolkit test page of dijit FilteringSelect boxes. Three are plugins no
// earlier set uses, on their own demo pages: Select Picker (Adam Uhlir, jQuery), vanillaSelectBox and tail.select. Each
// task asks for two or three changes on one page (in Calcite's single sample, three picks) and submits nothing. Each check reads the real
// state off the page (the native select or hidden input behind the widget, the widget's own value property or registry, or the widget's
// chosen items under the right heading), never the answer. Every check was run on the live pages on 2026-11-04 with headless Chromium through Playwright: it fails on the untouched page
// and passes once the changes are made by clicking and typing.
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
// what the nth widget (root) in the docs section under the heading (h1-h4, ignoring "#", "§", zero-width spaces and spacing) shows as
// chosen: the texts of its item elements (an empty item selector means the root itself; an input gives its value and a select the texts of
// its selected options), each split at ", ", sorted ("-" for none); the section ends at the next heading of the same or a higher level
const shown = (p: Page, heading: string, root: string, item: string, n = 0) => inFrames(p, '', (a) => {
  // (no named inner functions here: tsx would wrap them in a helper the page does not have)
  const [heading, root, item, n] = JSON.parse(a) as [string, string, string, number]
  const hs = [...document.querySelectorAll('h1,h2,h3,h4')]
  const i = hs.findIndex((x) => (x.textContent ?? '').replace(/[​#§]/g, '').replace(/\s+/g, ' ').trim() === heading)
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

export const WIDGETS4: Task[] = [
  // ---- component library docs not used before ----

  // gravity-ui.com/components/uikit/select: Gravity UI (Yandex, React) Select docs, live examples under h2/h3 headings that start with "§",
  // each a trigger button (button[role=combobox]) showing its choice, several joined by ", ", or its placeholder; "Grouped list" (two
  // selects over Group 1: Value 1, Value 2 | Group 2: Value 3, Value 4; empty), "Selecting multiple options" and "Counter" (Value 1 ...
  // Value 4, multiple; empty, the second with a count beside it)
  { id: 'h31-gravity-select', kind: 'form', task: 'On https://gravity-ui.com/components/uikit/select, set the first select under "Grouped list" to Value 3, in the select under "Selecting multiple options" choose Value 1 and Value 4, and in the select under "Counter" choose Value 2 and Value 3. Nothing to submit.', start: 'https://gravity-ui.com/components/uikit/select', sites: ['gravity-ui.com'], check: async (_a, p) => {
    const v = (h: string) => shown(p, h, 'button[role=combobox]', '')
    return (await v('Grouped list')) === 'Value 3' && (await v('Selecting multiple options')) === 'Value 1,Value 4' && (await v('Counter')) === 'Value 2,Value 3'
  } },

  // atlassian.design/components/select/examples: Atlassian Design System Select (@atlaskit/select, React) examples under h2 headings, each
  // labelled; "Single select" ("What city do you live in?": Adelaide, Brisbane, Canberra, Darwin, Hobart, Melbourne, Perth, Sydney; empty),
  // "Multi select" ("What cities have you lived in?", the same cities, chosen ones as tags; empty) and "Grouped options" (in groups by state:
  // Sydney, Newcastle, Brisbane, Gold coast, Canberra, Williamsdale, Darwin, Perth; empty); read as the shown value or tags inside each
  // select's container
  { id: 'h31-atlaskit-select', kind: 'form', task: 'On https://atlassian.design/components/select/examples, in the "Single select" example set "What city do you live in?" to Hobart, in the "Multi select" example choose Darwin and Perth, and in the "Grouped options" example pick Newcastle. Nothing to submit.', start: 'https://atlassian.design/components/select/examples', sites: ['atlassian.design'], check: async (_a, p) => {
    const v = (h: string) => shown(p, h, '[data-testid="react-select-select--container"]', '[id$="-single-value"], [data-tag-text]')
    return (await v('Single select')) === 'Hobart' && (await v('Multi select')) === 'Darwin,Perth' && (await v('Grouped options')) === 'Newcastle'
  } },

  // ---- harder docs: an example per iframe, web components in shadow roots ----

  // flowbite-svelte.com/docs/forms/select: Flowbite-Svelte Select docs; under the h2 "MultiSelect" each example (h3) runs in its own
  // about:blank iframe, a box (div[role=listbox]) over a hidden native multiple select, its chosen items as badges each with a close button;
  // "Basic example" (United States, Canada, France, Japan, England; empty), "Pre-select values" (the same; starts United States and France)
  // and "MultiSelect Disabled Option" (the same, Japan and England disabled; empty)
  { id: 'h31-flowbite-svelte-multiselect', kind: 'form', task: 'On https://flowbite-svelte.com/docs/forms/select, under "MultiSelect": in the "Basic example" choose Canada and Japan; in "Pre-select values" (United States and France) remove France and add England; and in "MultiSelect Disabled Option" choose France. Nothing to submit.', start: 'https://flowbite-svelte.com/docs/forms/select', sites: ['flowbite-svelte.com'], check: async (_a, p) => {
    // each example runs in its own iframe; the frame names its heading through its frameElement in the page
    const v = (h: string) => inFrames(p, '', (h) => {
      const fe = window.frameElement
      if (!fe) return ''
      const hs = [...fe.ownerDocument.querySelectorAll('h2,h3')].filter((x) => x.compareDocumentPosition(fe) & Node.DOCUMENT_POSITION_FOLLOWING)
      if ((hs.at(-1)?.textContent ?? '').replace(/#/g, '').trim() !== h) return ''
      const s = document.querySelector<HTMLSelectElement>('select[multiple]')
      return s ? [...s.selectedOptions].map((o) => o.text.trim()).sort().join() || '-' : ''
    }, h)
    return (await v('Basic example')) === 'Canada,Japan' && (await v('Pre-select values')) === 'England,United States' && (await v('MultiSelect Disabled Option')) === 'France'
  } },

  // ux.redhat.com/elements/select/demos/: Red Hat Design System <rh-select> (web components) demos under h2 headings, each in its own
  // lazily loaded iframe; "Select" (Products: Device Edge, JBoss Web Server, OpenShift, Red Hat Lightspeed (disabled), Quay; empty), "Option
  // Group" (With option group: 3scale API Management ... Ansible Lightspeed ... in groups, some disabled; empty) and "States" (five selects
  // labelled Success, Warning, Danger, Label and Slotted help text; Danger over Developer Hub, Device Edge, Directory Server; empty)
  { id: 'h31-redhat-select', kind: 'form', task: 'On https://ux.redhat.com/elements/select/demos/, in the "Select" demo set Products to Quay, in the "Option Group" demo pick Ansible Lightspeed, and in the "States" demo set the "Danger" select to Directory Server. Nothing to submit.', start: 'https://ux.redhat.com/elements/select/demos/', sites: ['ux.redhat.com'], check: async (_a, p) => {
    // each demo runs in its own iframe (lazily loaded, at /elements/select/demo/<name>/); read the value of the nth <rh-select> in it
    const v = async (demo: string, n = 0) => {
      const f = p.frames().find((x) => x.url().split(/[?#]/)[0].endsWith(`/elements/select/demo/${demo}`))
      return f ? await Promise.race([f.evaluate((n) => {
        const s = document.querySelectorAll('rh-select')[n] as (HTMLElement & { value?: string }) | undefined
        return s ? String(s.value ?? '') || '-' : ''
      }, n).catch(() => ''), new Promise<string>((r) => setTimeout(() => r(''), 5000))]) : ''
    }
    return (await v('', 0)) === 'Quay' && (await v('option-group/')) === 'Ansible Lightspeed' && (await v('states/', 2)) === 'Directory Server'
  } },

  // opensource.adobe.com/spectrum-web-components/components/picker/: Adobe Spectrum Web Components <sp-picker> docs; at the top a live
  // picker (#picker-1, "Choose your neighborhood": Carol Gardens, Cobble Hill, Ft. Greene, Park Slope, Prospect Park, Red Hook; empty), and
  // examples inside the shadow roots of code-example elements under h4 headings: "Menu" (Apple, Banana, Pear, Artichoke, Carrot, Potato;
  // empty) and "Value" (#picker-value: Deselect, Select inverse, Feather..., Select and mask..., Save selection, Make work path; starts Select
  // inverse); read through each picker's value
  { id: 'h31-spectrum-picker', kind: 'form', task: 'On https://opensource.adobe.com/spectrum-web-components/components/picker/, in the first picker on the page set "Choose your neighborhood" to Park Slope; in the example under "Menu" pick Carrot; and in the first example under "Value" (Select inverse) change it to Save selection. Nothing to submit.', start: 'https://opensource.adobe.com/spectrum-web-components/components/picker/', sites: ['opensource.adobe.com'], check: async (_a, p) => {
    // every <sp-picker> on the page, through shadow roots, as "<heading above its outermost host>|<id>=<value>"
    const all = await p.evaluate(() => {
      const out: string[] = []
      const roots: (Document | ShadowRoot)[] = [document]
      while (roots.length) {
        const r = roots.shift()!
        for (const e of r.querySelectorAll('*')) {
          if (e.shadowRoot) roots.push(e.shadowRoot)
          if (e.tagName !== 'SP-PICKER') continue
          let host: Element = e
          while ((host.getRootNode() as ShadowRoot).host) host = (host.getRootNode() as ShadowRoot).host
          const hs = [...document.querySelectorAll('h2,h3,h4')].filter((h) => h.compareDocumentPosition(host) & Node.DOCUMENT_POSITION_FOLLOWING)
          out.push(`${(hs.at(-1)?.textContent ?? '').trim()}|${e.id}=${String((e as HTMLElement & { value?: string }).value ?? '')}`)
        }
      }
      return out
    }).catch(() => [] as string[])
    return all.includes('|picker-1=option-4') && all.find((x) => x.startsWith('Menu|')) === 'Menu|=Carrot' && all.includes('Value|picker-value=item-5')
  } },

  // developers.arcgis.com/calcite-design-system/components/combobox/: Esri Calcite Design System Combobox docs; under the h3 "Sample" a
  // multiple-selection <calcite-combobox> labelled Industry in a srcdoc iframe (items Natural Resources, Agriculture, Forestry, Mining,
  // Business, Education, Utilities ...; empty); read through the combobox's selectedItems
  { id: 'h31-calcite-combobox', kind: 'form', task: 'On https://developers.arcgis.com/calcite-design-system/components/combobox/, in the sample under "Sample" choose Agriculture, Mining and Education as the Industry. Nothing to submit.', start: 'https://developers.arcgis.com/calcite-design-system/components/combobox/', sites: ['developers.arcgis.com'], check: async (_a, p) => {
    // the sample runs in a srcdoc iframe; read the <calcite-combobox>'s own selected items
    const v = await inFrames(p, 'about:srcdoc', () => {
      const c = document.querySelector('calcite-combobox') as (HTMLElement & { selectedItems?: { value?: string }[] }) | null
      return c ? (c.selectedItems ?? []).map((x) => String(x.value ?? '')).sort().join() || '-' : ''
    }, '')
    return v === 'agriculture,education,mining'
  } },

  // ---- a toolkit's own test page ----

  // download.dojotoolkit.org/.../dijit/tests/form/_autoComplete.html?testWidget=dijit.form.FilteringSelect: the Dojo Toolkit 1.10 test page
  // of dijit FilteringSelect boxes (type-ahead over US states), each after its label; "US State test 1" (#setvaluetest, starts California),
  // "US State test 2" (#datatest, starts California) and "US State test 4" (#combobox4, empty)
  { id: 'h31-dojo-filteringselect', kind: 'form', task: 'On https://download.dojotoolkit.org/release-1.10.10/dojo-release-1.10.10/dijit/tests/form/_autoComplete.html?testWidget=dijit.form.FilteringSelect, change "US State test 1" from California to Texas, change "US State test 2" from California to Vermont, and set "US State test 4" to Oregon. Nothing to submit.', start: 'https://download.dojotoolkit.org/release-1.10.10/dojo-release-1.10.10/dijit/tests/form/_autoComplete.html?testWidget=dijit.form.FilteringSelect', sites: ['download.dojotoolkit.org', 'dojotoolkit.org'], check: async (_a, p) => {
    // each FilteringSelect's own value, from Dijit's registry, keyed by the id its <label for> points at
    const v = await p.evaluate(() => {
      const dj = (window as unknown as { dijit?: { byId: (id: string) => { get: (k: string) => unknown } | undefined } }).dijit
      return dj ? ['setvaluetest', 'datatest', 'combobox4'].map((id) => String(dj.byId(id)?.get('value') ?? '')).join(';') : ''
    }).catch(() => '')
    return v === 'TX;VT;OR'
  } },

  // ---- plugins no earlier set uses, on their own demo pages ----

  // picker.uhlir.dev: Select Picker (Adam Uhlir, a jQuery plugin) demo page, examples under h2 headings, each a box over a hidden native
  // select whose chosen items show as chips with a cross and whose trigger lists the rest; "Basic Picker" (#ex-basic: Nice, Very nice,
  // Awesome, Godlike; shows "Select value"), "Multi-selection Picker" (#ex-multiselect: Kind, Easy-going, Extroverts, Introverts, Ambitious,
  // Loud; empty) and "Data loading" (#ex-data-multiple: Shanghai, Karachi, Beijing, Tianjin ... Moscow, Dhaka, Cairo; starts Karachi and Tianjin)
  { id: 'h31-select-picker', kind: 'form', task: 'On https://picker.uhlir.dev/, in the "Basic Picker" example pick Godlike; in the "Multi-selection Picker" choose Ambitious and Loud; and in the "Data loading" example (Tianjin and Karachi) remove Karachi and add Moscow. Nothing to submit.', start: 'https://picker.uhlir.dev/', sites: ['picker.uhlir.dev'], check: async (_a, p) =>
    (await picked(p, '#ex-basic')) === 'Godlike' && (await picked(p, '#ex-multiselect')) === 'Ambitious,Loud' && (await picked(p, '#ex-data-multiple')) === 'Moscow,Tianjin' },

  // philippemarcmeyer.github.io/vanillaSelectBox/: vanillaSelectBox (a vanilla JavaScript plugin) demo page, boxes over hidden native
  // selects, each after a label; "Choose dinosaurs" (#dino-select, in collapsed groups: Theropods (... Troodon ...), Sauropods, ..., with
  // Stegosaurus in the third; empty), "Choose several brands" (#brandsMulti: car makes; starts Aston Martin, Audi, Bentley, BMW, Cadillac and
  // Land Rover) and "Stay open" (#brandsMultiStay, its list always open; starts Aston Martin, Audi, Bentley, BMW, Cadillac and Ford)
  { id: 'h31-vanillaselectbox', kind: 'form', task: 'On https://philippemarcmeyer.github.io/vanillaSelectBox/, under "Choose dinosaurs" choose Stegosaurus and Troodon; under "Choose several brands" (Aston Martin, Audi, Bentley, BMW, Cadillac and Land Rover) remove BMW and add Ferrari; and under "Stay open" (Aston Martin, Audi, Bentley, BMW, Cadillac and Ford) remove Ford. Nothing to submit.', start: 'https://philippemarcmeyer.github.io/vanillaSelectBox/', sites: ['philippemarcmeyer.github.io'], check: async (_a, p) =>
    (await picked(p, '#dino-select')) === 'Stegosaurus,Troodon' && (await picked(p, '#brandsMulti')) === 'Aston Martin,Audi,Bentley,Cadillac,Ferrari,Land Rover' && (await picked(p, '#brandsMultiStay')) === 'Aston Martin,Audi,BMW,Bentley,Cadillac' },

  // getbutterfly.com/tail-select/: tail.select (a vanilla JavaScript plugin) page, each "Before" heading over a plain select and each "After"
  // heading over the same select made into a tail.select box (with a search field and checkboxes); the boxes under "After (Single Select,
  // without <optgroup>)", "After (Multiple Select, with <optgroup>)" and "Tags" (48 consoles: Atari 2600 ... Nintendo 64, Nintendo GameCube
  // ... SEGA Saturn ... Sony PlayStation 2 ...; empty)
  { id: 'h31-tail-select', kind: 'form', task: 'On https://getbutterfly.com/tail-select/, in the box under "After (Single Select, without <optgroup>)" pick SEGA Saturn; in the box under "After (Multiple Select, with <optgroup>)" choose Nintendo 64 and Sony PlayStation 2; and in the box under "Tags" choose Nintendo GameCube. Nothing to submit.', start: 'https://getbutterfly.com/tail-select/', sites: ['getbutterfly.com'], check: async (_a, p) => {
    const v = (h: string) => shown(p, h, 'select', '')
    return (await v('After (Single Select, without <optgroup>)')) === 'SEGA Saturn' && (await v('After (Multiple Select, with <optgroup>)')) === 'Nintendo 64,Sony PlayStation 2' && (await v('Tags')) === 'Nintendo GameCube'
  } },
]
