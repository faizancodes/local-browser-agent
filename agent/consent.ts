// Cookie banners closed by code before the model sees the page. The model spent 71 steps in past runs on consent
// buttons, and looped on two sites (sidn.nl, garr.it) whose banners redraw after each click. A visible button whose
// whole label refuses (or else accepts) cookies, inside a block of under 4,000 characters that speaks of cookies or
// consent, is clicked once per page; refusing first, as a person minding their privacy would.
import type { Page } from 'playwright'

const REFUSE = /^(reject( all)?( optional| non-essential| additional)?( cookies)?|(only )?accept (only )?(strictly )?(necessary|essential|required)( cookies)?( only)?|decline( all)?|deny( all)?|refuse( all)?|(use |allow )?(only )?(strictly )?(necessary|essential|required)( cookies)?( only)?|weigeren|alles weigeren|ablehnen|alle ablehnen|nur notwendige( cookies)?|rifiuta( tutti)?|solo necessari|rechazar( todo| todas)?|refuser( tout)?|tout refuser|continuer sans accepter|odmítnout( vše)?|odrzuć( wszystkie)?|hylkää( kaikki)?|vain välttämättömät|elutasít(om|ás)?|reddet|tümünü reddet|avvisa( alla)?|neka( alla)?|keeldu|keeldun|zavrni( vse)?|respinge( tot| toate)?|odbij|отклонить|거부)$/i
const ACCEPT = /^(accept( all)?( optional| additional)?( cookies)?|allow( all)?( cookies)?|agree|i agree|ok|okay|got it|i understand|accepteren|alles accepteren|akzeptieren|alle akzeptieren|accetta( tutti)?( i cookie)?|aceptar( todo| todas)?|accepter( tout)?|tout accepter|souhlasím|přijmout( vše)?|zgadzam się|akceptuj(ę)?|hyväksy( kaikki)?|elfogad(om)?|kabul et|tümünü kabul et|godkänn( alla)?|acceptera( alla)?|nõustun|sprejmi( vse)?|accept toate|accepta|prihvati|принять|동의)$/i
const ABOUT = /cookie|consent|gdpr|privacy|kolačić|çerez|süti|evästee|sütik|souhlas|zgod|soglasje|nõusolek|samtycke|consimț|consentimiento|consenso|toestemming|einwillig|datenschutz|privacidad|confidentialité|쿠키/i

const SCRIPT = `(() => {
  const R = new RegExp(${JSON.stringify(REFUSE.source)}, 'i'), A = new RegExp(${JSON.stringify(ACCEPT.source)}, 'i'), C = new RegExp(${JSON.stringify(ABOUT.source)}, 'i')
  const shown = (e) => { const r = e.getBoundingClientRect(), st = getComputedStyle(e); return r.width > 4 && r.height > 4 && st.visibility !== 'hidden' && st.display !== 'none' && Number(st.opacity) > 0.05 }
  const inBanner = (e) => { for (let p = e.parentElement || e.getRootNode().host, i = 0; p && i < 10; p = p.parentElement || p.getRootNode().host, i++) { const t = p.innerText || ''; if (t.length > 4000) return false; if (C.test(t)) return true } return false }
  const label = (e) => (e.innerText || e.value || e.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim()
  // open shadow roots too (sidn.nl's banner is inside one)
  const all = [], walk = (root) => { for (const e of root.querySelectorAll('*')) { if (e.matches('button,a,[role=button],input[type=button],input[type=submit]')) all.push(e); if (e.shadowRoot) walk(e.shadowRoot) } }
  walk(document)
  for (const want of [R, A]) {
    const hit = all.find((e) => want.test(label(e)) && shown(e) && inBanner(e))
    if (hit) { hit.click(); return label(hit) }
  }
  return null
})()`

const done = new WeakMap<Page, Set<string>>()

/** Clicks a cookie banner's refuse (else accept) button on this page, once per address. Returns the label clicked. */
export async function closeConsent(page: Page): Promise<string | null> {
  const seen = done.get(page) ?? done.set(page, new Set()).get(page)!
  const url = page.url().split('#')[0]
  if (seen.has(url)) return null
  seen.add(url)
  // a string, not a function: the TypeScript loader wraps named inner functions in a helper the page doesn't have
  const label = (await page.evaluate(SCRIPT).catch(() => null)) as string | null
  if (label) await page.waitForTimeout(400)
  return label
}
