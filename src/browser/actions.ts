import type { ActionRecord, AgentAction } from '../types.ts'
import type { Session } from './session.ts'
import { hostAllowed } from '../sites.ts'
import { snapshot, type Target } from './snapshot.ts'
import { describe, isMutation, isPrivatePath, preview, redactedPreview, redactUrl, type NetEntry } from './network.ts'
import type { Locator, Page } from 'playwright'

/** Browser primitives used by automation sessions. */
export interface BrowserSession {
  page: Page
  tabs: unknown[]
  targets: Map<string, Target>
  wantsLook: boolean
  /** Select a tab and report whether the tab exists. */
  switchTo(index: number): boolean
  collects?: number
  net?: Session['net']
  /** Why this address can't be opened because the run found its host unreachable, if it did. */
  unreachable?(url: URL): string | null
}

// Carries out one step's actions in order. A navigation or a new tab ends the step early: the refs
// the model chose belong to the page it saw, so the rest would land on the wrong page (as
// browser-use does). Each action records the element it touched (role, name, position among
// same-named ones).

const ACTION_TIMEOUT = 5_000
const NAV_TIMEOUT = 30_000

export interface StepOutcome {
  records: ActionRecord[]
  done?: { success: boolean; summary: string; partial?: boolean }
  ask?: string
  takeover?: string
  extracted: unknown[]
}

// what reading a page needs the model for: an answer to an instruction, or rows for the dataset
export interface PageOps {
  extract: (instruction: string) => Promise<unknown>
  collect: () => Promise<string> // says what it collected
  fileFor?: (name: string) => Promise<string | null> // a run's file on disk, for upload
}

/**
 * Normalize an element reference such as "e12" or "f1e6". A stray trailing
 * word from the model does not change the reference to the page element.
 */
export const cleanRef = (ref: string | undefined) => ref?.trim().match(/^[a-z]*\d*e\d+/i)?.[0] ?? null

// the element an action works on, if any (a scroll with an empty ref scrolls the page)
const refOf = (a: AgentAction) => ('ref' in a && typeof a.ref === 'string' ? cleanRef(a.ref) : null)

/** Apply browser actions in order, stopping when navigation invalidates page references. */
export async function runActions(s: BrowserSession, actions: AgentAction[], ops: PageOps): Promise<StepOutcome> {
  const out: StepOutcome = { records: [], extracted: [] }
  for (const action of actions) {
    const page = s.page
    const urlBefore = page.url()
    const tabsBefore = s.tabs.length
    const ref = refOf(action)
    const target = ref ? s.targets.get(ref) : undefined
    // a ref the model garbled ("f4e57祷}],") is recorded as the ref it ran on
    const shown = ref && 'ref' in action && action.ref !== ref ? ({ ...action, ref } as AgentAction) : action
    const rec: ActionRecord = { action: shown, ...(target ? { target: { role: target.role, name: target.name, nth: target.nth, ...(target.text ? { text: target.text } : {}) } } : {}), ok: true }
    out.records.push(rec)
    let el: Locator | null = null
    try {
      if (ref && !target) throw new Error(`Element ${ref} is not on the page any more; use a ref from the latest page.`)
      el = ref ? page.locator(`aria-ref=${ref}`) : null
      const shownName = rec.target?.name || target?.name || target?.text || ''
      const what = target ? `${target.role}${shownName ? ` "${shownName.slice(0, 60)}"` : ''}` : ''
      switch (action.type) {
        case 'navigate': {
          const url = /^[a-z]+:\/\//i.test(action.url) ? action.url : `https://${action.url}`
          // a host this run already found it can't reach: said plainly, rather than another try
          // (agents went back to a blocked site again and again)
          const dead = s.unreachable?.(new URL(url))
          if (dead) throw new Error(dead)
          // a link to a file downloads it instead of opening a page (Playwright calls that an error)
          const downloading = await page.goto(url, { waitUntil: 'domcontentloaded', timeout: NAV_TIMEOUT }).then(
            () => false,
            (error: unknown) => {
              if (/Download is starting/i.test(String(error))) return true
              throw error
            }
          )
          rec.note = downloading ? `Started downloading ${shortUrl(url)}` : `Opened ${shortUrl(page.url())}`
          break
        }
        case 'click':
          await el!.click({ timeout: ACTION_TIMEOUT, clickCount: action.double ? 2 : 1 })
          rec.note = `${action.double ? 'Double-clicked' : 'Clicked'} ${what}`
          break
        case 'click_at': {
          // a point on the screenshot: the screenshot is the viewport at one pixel per CSS pixel
          const vp = page.viewportSize() ?? { width: 1280, height: 800 }
          const x = Math.min(Math.max(Math.round(action.x), 0), vp.width - 1)
          const y = Math.min(Math.max(Math.round(action.y), 0), vp.height - 1)
          await page.mouse.click(x, y, { clickCount: action.double ? 2 : 1 })
          rec.note = `${action.double ? 'Double-clicked' : 'Clicked'} at ${x}, ${y}`
          s.wantsLook = true // what a click on a picture did is seen in the next screenshot
          break
        }
        case 'drag': {
          const toRef = cleanRef(action.to_ref)
          const to = toRef ? s.targets.get(toRef) : undefined
          if (!toRef || !to) throw new Error(`Element ${action.to_ref} is not on the page any more; use a ref from the latest page.`)
          const drop = page.locator(`aria-ref=${toRef}`)
          rec.toTarget = { role: to.role, name: to.name, nth: to.nth }
          await el!.dragTo(drop, { timeout: ACTION_TIMEOUT })
          rec.note = `Dragged ${what} onto ${to.role}${to.name ? ` "${to.name.slice(0, 60)}"` : ''}`
          break
        }
        case 'type':
          await el!.fill(action.text, { timeout: ACTION_TIMEOUT })
          if (action.submit) await el!.press('Enter', { timeout: ACTION_TIMEOUT })
          rec.note = `Typed into ${what}${action.submit ? ' and pressed Enter' : ''}`
          break
        case 'select':
          await el!.selectOption(action.values, { timeout: ACTION_TIMEOUT })
          rec.note = `Chose ${action.values.join(', ')} in ${what}`
          break
        case 'press':
          await page.keyboard.press(action.key)
          rec.note = `Pressed ${action.key}`
          break
        case 'scroll': {
          const sign = action.direction === 'down' ? 1 : -1
          if (el) {
            // the panel holding the element (a list in a sidebar, a modal, a chat): scrolled by most
            // of its own height, which loads more in lists that fill in as you scroll
            const panel = await el.evaluate((node, sign) => {
              for (let e: Element | null = node; e; e = e.parentElement) {
                const st = getComputedStyle(e)
                if (/(auto|scroll|overlay)/.test(st.overflowY) && e.scrollHeight > e.clientHeight + 1) {
                  e.scrollBy(0, sign * Math.round(e.clientHeight * 0.8))
                  return true
                }
              }
              return false
            }, sign)
            if (!panel) throw new Error(`${what || ref} is not inside a scrollable panel; scroll the page instead (an empty ref).`)
            rec.note = `Scrolled ${action.direction} in the panel with ${what}`
          } else {
            const h = page.viewportSize()?.height ?? 800
            await page.mouse.move(640, 400)
            await page.mouse.wheel(0, sign * Math.round(h * 0.8))
            rec.note = `Scrolled ${action.direction}`
          }
          break
        }
        case 'collect':
          if (s.collects !== undefined) s.collects++
          rec.note = await ops.collect()
          // everything is in: the step's next action (a Next page, usually) was planned without knowing
          if (/^The whole list is (already )?collected/.test(rec.note)) return out
          break
        case 'inspect_request': {
          const e = s.net?.get(action.id)
          if (!e) throw new Error(`There is no request #${action.id} in the network list.`)
          rec.note = `#${e.id} ${action.part}: ${preview(e, action.part)}`
          break
        }
        case 'request': {
          if (!('requestsByHost' in s)) throw new Error('Request action unavailable in this browser')
          const r = await callApi(s as Session, action)
          rec.note = r.note
          break
        }
        case 'upload': {
          // only the run's own files: the ones the user attached, and the ones it downloaded
          const path = await ops.fileFor?.(action.file)
          if (!path) throw new Error(`There is no file called "${action.file}" for this run: use one of the names in <files>.`)
          // a file input takes it directly; a button that opens the picker is clicked and the picker answered
          const direct = await el!.setInputFiles(path, { timeout: ACTION_TIMEOUT }).then(() => true).catch(() => false)
          if (!direct) {
            const [chooser] = await Promise.all([page.waitForEvent('filechooser', { timeout: ACTION_TIMEOUT }), el!.click({ timeout: ACTION_TIMEOUT })])
            await chooser.setFiles(path)
          }
          rec.note = `Uploaded ${action.file} into ${what}`
          break
        }
        case 'find': {
          // the whole page, not the trimmed view: every line with all the words, with its ref
          const full = await snapshot(page, FIND_CHARS)
          for (const [k, v] of full.targets) s.targets.set(k, v)
          const words = action.text.toLowerCase().split(/\s+/).filter(Boolean)
          const hits = full.text.split('\n').filter((l) => words.length && words.every((w) => l.toLowerCase().includes(w)))
          rec.note = hits.length
            ? `Found ${hits.length} line${hits.length === 1 ? '' : 's'} with "${action.text}" on the whole page${hits.length > FIND_MAX ? ` (the first ${FIND_MAX})` : ''}; their refs work in your next step:\n${hits
                .slice(0, FIND_MAX)
                .map((l) => l.trim().slice(0, 200))
                .join('\n')}`
            : `Nothing on the page has "${action.text}".`
          break
        }
        case 'look':
          s.wantsLook = true
          rec.note = 'Took a closer look'
          break
        case 'hover':
          await el!.hover({ timeout: ACTION_TIMEOUT })
          rec.note = `Pointed at ${what}`
          break
        case 'back':
          await page.goBack({ waitUntil: 'domcontentloaded', timeout: NAV_TIMEOUT })
          rec.note = 'Went back'
          break
        case 'switch_tab':
          if (!s.switchTo(action.index - 1)) throw new Error(`There is no tab ${action.index}.`)
          rec.note = `Switched to tab ${action.index}`
          break
        case 'wait':
          await page.waitForTimeout(Math.min(Math.max(action.seconds, 0), 10) * 1000)
          rec.note = `Waited ${Math.min(action.seconds, 10)} s`
          break
        case 'extract': {
          const data = await ops.extract(action.instruction)
          out.extracted.push(data)
          // what it read goes to the results; a preview comes back to the agent, to reason with
          const preview = (typeof data === 'string' ? data : JSON.stringify(data)).replace(/\s+/g, ' ')
          rec.note = `Read the page (${action.instruction.slice(0, 60)}): ${preview.length > 350 ? `${preview.slice(0, 350)}…` : preview}`
          break
        }
        case 'ask_user':
          out.ask = action.question
          rec.note = 'Asked you a question'
          return out
        case 'request_takeover':
          out.takeover = action.reason
          rec.note = 'Asked you to take over'
          return out
        case 'done':
          out.done = { success: action.success, summary: action.summary }
          if (action.data?.trim()) out.extracted.push(parseData(action.data))
          rec.note = action.success ? 'Finished' : 'Gave up'
          return out
      }
    } catch (error) {
      rec.ok = false
      rec.error = cleanError(error)
      // a click (or type/select/hover) that timed out may be covered by a pop-up: name what sits on
      // top so the agent dismisses it rather than retrying the same covered click
      if (el && (action.type === 'click' || action.type === 'type' || action.type === 'select' || action.type === 'hover') && /did not respond in time|Timeout .*exceeded/.test(rec.error)) {
        const cover = await coveringElement(el).catch(() => null)
        if (cover) rec.error = `${rec.error.replace(/[.]$/, '')}, covered by ${cover}: deal with that first (a pop-up, cookie banner or sticky header is in the way), then try again.`
      }
      return out // the next step sees what went wrong and the new page
    }
    await settle(s)
    // a step stops when the page changes under it
    if (s.page.url() !== urlBefore || s.tabs.length !== tabsBefore) return out
  }
  return out
}

// Lets a page finish what the action started before the next action or snapshot: the document has
// loaded, and nothing on the page has changed for QUIET_MS (capped at MAX_SETTLE_MS for pages that
// never stop changing). A fixed pause instead would cost the same on a still page as a busy one.
const QUIET_MS = 120
const MAX_SETTLE_MS = 1_500

// ---- the site's API, called from inside the page: the user's session, the site's own security
// tokens and the browser's own connection, through the same allowed-sites guard as everything else

const FIND_CHARS = 2_000_000 // the whole page
const FIND_MAX = 12 // lines find returns

const REQUEST_GAP_MS = 300 // the agent's calls are spaced out, like a person clicking through pages
const REQUESTS_PER_HOST = 60 // calls to one site's API in one run (the agent's and collect's)
const BACKOFF_MS = 60_000 // after a site says 429 or 403

const SIZE_KEY = /^(limit|size|per_?page|page_?size|hits_?per_?page|first|count|rows|take|num)$/i

// a page size no bigger than the one the page asked for itself (100 when it didn't say)
export function clampPageSize(url: URL, pageOwn: Record<string, number>) {
  for (const [k, v] of [...url.searchParams]) {
    if (!SIZE_KEY.test(k) || !Number.isFinite(Number(v))) continue
    const cap = pageOwn[k] ?? 100
    if (Number(v) > cap) url.searchParams.set(k, String(cap))
  }
}

// Calls the site's API from inside the page; the answer is recorded in the network log like the
// page's own calls. Used by the request action, and by collect to fetch the rest of a list.
export async function callApi(s: Session, a: { method: string; url: string; body: string }): Promise<{ entry?: NetEntry; note: string; status?: number }> {
  if (!s.net) throw new Error('Requests are not available in this run.')
  // reading only: a change (a submit, an order, a deletion) goes through the page's own buttons and
  // forms, where it's approved, confirmed on screen and kept as proof
  if (isMutation(a)) throw new Error("request only reads (GET, GraphQL queries, and the POST searches the page itself makes, with the same fields). Do what changes something through the page's own buttons and forms.")
  let url: URL
  try {
    url = new URL(a.url, s.page.url())
  } catch {
    throw new Error(`"${a.url}" is not an address.`)
  }
  if (!/^https?:$/.test(url.protocol)) throw new Error('Only web addresses can be requested.')
  if (!hostAllowed(url.hostname.toLowerCase(), s.info.allowedSites)) throw new Error(`${url.hostname} is not on the allowed sites (${s.info.allowedSites.join(', ')}).`)
  // sign-in, token and session addresses: their answers are credentials, never the agent's to read
  if (isPrivatePath(url.pathname)) throw new Error('Sign-in, token and session addresses are off limits.')
  // how much one run asks of one site: a cap per run, and a pause after it asked to slow down
  const host = url.hostname.toLowerCase()
  if ((s.backoffUntil.get(host) ?? 0) > Date.now()) throw new Error(`${host} asked to slow down: its API isn't called again for a minute.`)
  const used = s.requestsByHost.get(host) ?? 0
  if (used >= REQUESTS_PER_HOST) throw new Error(`This run has made ${used} calls to ${host}'s API, its limit: carry on with the page itself.`)
  s.requestsByHost.set(host, used + 1)
  // a page size no bigger than the page's own call asked for (100 when it didn't say)
  clampPageSize(url, s.net.pageSizeFor(url))
  // the secrets the agent only saw as [redacted], from the page's own call to this API
  const shown = redactUrl(url)
  const real = s.net.unredact(url, a.body)
  url = real.url
  // a secret still hidden: the page hasn't made its own call to this API in this session (a
  // fresh session, say), so there's nothing to fill it from
  if (/%5Bredacted%5D|\[redacted\]/i.test(url.href) || real.body.includes('[redacted]'))
    throw new Error("This call needs a value only the page's own call to it carries: open the page that makes this call first, then request it again.")
  const wait = s.lastRequestAt + REQUEST_GAP_MS - Date.now()
  if (wait > 0) await new Promise((r) => setTimeout(r, wait))
  // made the way the page makes its own calls to this API (an Authorization header its code set)
  const headers: Record<string, string> = { ...s.net.headersFor(url, a.method) }
  if (a.body && !Object.keys(headers).some((k) => k.toLowerCase() === 'content-type')) headers['content-type'] = 'application/json'
  const init = { method: a.method, headers, body: a.method === 'GET' || !real.body ? undefined : real.body }
  const before = s.net.entries.at(-1)?.id ?? 0 // the answer is recorded after this
  let res = await pageFetch(s, url.href, init)
  if (res.status === 429) {
    await new Promise((r) => setTimeout(r, Math.min(Math.max(res.retryAfter, 1), 10) * 1000))
    res = await pageFetch(s, url.href, init)
  }
  s.lastRequestAt = Date.now()
  if (res.status === 429 || res.status === 403) {
    s.backoffUntil.set(host, Date.now() + BACKOFF_MS)
    s.note(`${host} refused or asked to slow down (${res.status}): its API isn't called again for a minute.`)
  }
  // the page's listener records the answer; point the agent at it
  const target = shown
  let e = undefined as ReturnType<NonNullable<Session['net']>['get']>
  for (let i = 0; i < 10 && !e; i++) {
    e = s.net.entries.find((x) => x.id > before && x.url === target && !x.byAgent && x.method === a.method)
    if (!e) await new Promise((r) => setTimeout(r, 50))
  }
  if (e) {
    e.byAgent = true
    return { entry: e, note: describe(e), status: e.status }
  }
  // not recorded (not JSON, a redirect, an error page): its status and what it is, never its raw
  // text, which could be anything the site returns (a token, a page with personal details)
  let what: string
  if (res.redirected) what = 'a redirect, not followed'
  else if (res.json) what = `JSON: ${redactedPreview(res.json, 300)}`
  else what = `${res.type || 'a response'} of ${res.length} characters, not shown: open it as a page to read it`
  return { status: res.status, note: `${a.method} ${redactUrl(url).replace(/^https?:\/\/[^/]+/, '')} → ${res.status} (${what})` }
}

// plain text again (see SETTLE_SCRIPT); the page's CSRF token goes with anything that changes data
async function pageFetch(s: Session, url: string, init: { method: string; headers: Record<string, string>; body?: string }) {
  const script = `(async () => {
    const init = ${JSON.stringify(init)}
    const target = new URL(${JSON.stringify(url)}, location.href)
    // the page's own CSRF token goes only to the page's own origin
    if (init.method !== 'GET' && target.origin === location.origin) {
      const meta = document.querySelector('meta[name="csrf-token"], meta[name="csrf_token"], meta[name="_csrf"], meta[name="xsrf-token"]')
      if (meta && meta.content) init.headers['X-CSRF-Token'] = meta.content
      const m = document.cookie.match(/(?:^|; )XSRF-TOKEN=([^;]+)/)
      if (m) init.headers['X-XSRF-TOKEN'] = decodeURIComponent(m[1])
    }
    // a redirect isn't followed: it could lead off the allowed sites, taking the body with it
    const r = await fetch(target.href, { ...init, credentials: 'include', redirect: 'manual' })
    if (r.type === 'opaqueredirect') return { status: 0, retryAfter: 0, redirected: true, type: 'redirect', length: 0, json: null }
    const text = await r.text()
    let json = null
    try { json = JSON.parse(text) } catch {}
    return { status: r.status, retryAfter: Number(r.headers.get('retry-after')) || 0, redirected: false, type: (r.headers.get('content-type') || '').split(';')[0], length: text.length, json }
  })()`
  return (await s.page.evaluate(script)) as { status: number; retryAfter: number; redirected: boolean; type: string; length: number; json: unknown }
}

// plain text, not a function: tsx rewrites named functions with a helper (__name) that doesn't exist
// in the page, and the script would fail without waiting at all
const SETTLE_SCRIPT = `new Promise((resolve) => {
  let timer
  const done = () => { observer.disconnect(); resolve() }
  const observer = new MutationObserver(() => { clearTimeout(timer); timer = setTimeout(done, ${QUIET_MS}) })
  observer.observe(document, { subtree: true, childList: true, attributes: true, characterData: true })
  timer = setTimeout(done, ${QUIET_MS})
  setTimeout(done, ${MAX_SETTLE_MS})
})`

/** Wait briefly for a browser page to reach a usable settled state. */
export async function settle(s: BrowserSession) {
  const page = s.page
  await page.waitForLoadState('domcontentloaded', { timeout: 5_000 }).catch(() => {})
  await Promise.race([
    page
      .evaluate(SETTLE_SCRIPT)
      // a navigation in the middle ends the page's script: wait for the new one to load instead
      .catch(() => page.waitForLoadState('domcontentloaded', { timeout: 5_000 }).catch(() => {})),
    // a page whose own scripts are off (a CSP sandbox, like PyPI's /simple/ index) never fires the
    // script's timers, so the wait has its own limit
    new Promise((resolve) => setTimeout(resolve, MAX_SETTLE_MS + 500)),
  ])
}

// When a click times out, something may be sitting on top of the target (a cookie banner, a modal,
// a sticky header): the element at the target's own click point is neither it nor inside it. Name
// that covering thing so the agent deals with it instead of retrying the same covered click. The
// snapshot already marks many such elements [covered]; this is the backstop for the ones it missed.
async function coveringElement(el: Locator): Promise<string | null> {
  return el
    .evaluate((node) => {
      const r = (node as Element).getBoundingClientRect()
      if (r.width < 1 || r.height < 1) return null
      const x = Math.min(Math.max(r.left + r.width / 2, 0), innerWidth - 1)
      const y = Math.min(Math.max(r.top + r.height / 2, 0), innerHeight - 1)
      const hit = document.elementFromPoint(x, y)
      if (!hit || hit === node || node.contains(hit) || hit.contains(node)) return null
      // the nearest named thing on top, as a person would point at it
      for (let e: Element | null = hit, i = 0; e && i < 4; e = e.parentElement, i++) {
        const label = (e.getAttribute('aria-label') || (e as HTMLElement).innerText || e.getAttribute('title') || '').split('\n')[0].trim()
        if (label) return `"${label.slice(0, 60)}"`
      }
      const role = hit.getAttribute('role')
      const tag = hit.tagName.toLowerCase()
      return role ? `a ${role}` : `a <${tag}> element`
    }, undefined, { timeout: 1_000 })
    .catch(() => null)
}

const shortUrl = (u: string) => u.replace(/^https?:\/\//, '').slice(0, 80)

/** Convert a browser action failure into a safe user-facing message. */
export function cleanError(error: unknown): string {
  const msg = error instanceof Error ? error.message : String(error)
  if (/ERR_BLOCKED_BY_CLIENT|net::ERR_ABORTED/.test(msg)) return 'That address is blocked (not on the allowed sites, a private address, or a site this run found unreachable: the events say which).'
  if (/Timeout .*exceeded/.test(msg)) return 'The element did not respond in time (it may be hidden, covered by something else, or disabled).'
  return msg.split('\n')[0].replace(/\u001b\[[0-9;]*m/g, '').slice(0, 300)
}

function parseData(text: string): unknown {
  try {
    return JSON.parse(text)
  } catch {
    return text
  }
}
