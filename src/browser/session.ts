import { chromium, type Browser, type BrowserContext, type Page } from 'playwright'
import { hostAllowed, isSignInPage } from '../sites.ts'
import { config } from '../config.ts'
import type { Target } from './snapshot.ts'
import { NetLog } from './network.ts'

// One run's browser: its own Chromium process and a fresh profile, thrown away at the end. Every
// request goes through a guard that keeps the agent on the run's allowed sites.

export const VIEWPORT = { width: 1280, height: 800 }

const PRIVATE_HOST = /^(localhost|.*\.localhost|.*\.internal|.*\.local|127\.\d+\.\d+\.\d+|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(1[6-9]|2\d|3[01])\.\d+\.\d+|169\.254\.\d+\.\d+|0\.0\.0\.0|\[?::1\]?|\[?f[cd][0-9a-f:]*\]?|\[?fe80:[0-9a-f:]*\]?)$/i

// Ads, analytics and trackers: they slow pages down and do nothing for a task
const TRACKERS = /(^|\.)(google-analytics\.com|googletagmanager\.com|doubleclick\.net|googlesyndication\.com|googleadservices\.com|adservice\.google\.com|facebook\.net|connect\.facebook\.net|hotjar\.com|clarity\.ms|mc\.yandex\.ru|mc\.yandex\.com|top-fwz1\.mail\.ru|counter\.yadro\.ru|criteo\.(com|net)|taboola\.com|outbrain\.com|scorecardresearch\.com|quantserve\.com|amazon-adsystem\.com|adnxs\.com|segment\.(io|com)|mixpanel\.com|fullstory\.com|intercomcdn\.com|tiktok\.com\/i18n\/pixel|analytics\.tiktok\.com|bat\.bing\.com|ads\.linkedin\.com|snap\.licdn\.com)$/i

function launch(): Promise<Browser> {
  return chromium.launch({
    channel: 'chromium', // the real new-headless Chrome, not the headless shell
    ...(config.proxy ? { proxy: { server: config.proxy } } : {}),
    // through the proxy too: Chromium otherwise sends localhost straight past it
    args: ['--disable-blink-features=AutomationControlled', '--no-first-run', '--no-default-browser-check', ...(config.proxy ? ['--proxy-bypass-list=<-loopback>'] : [])],
  })
}

// One Chromium kept started and unused, so a run doesn't wait about a second for one to launch.
// Each run still gets its own browser process, never one another run has used.
let spare: Promise<Browser> | null = null

function warmUp() {
  if (!spare) spare = launch().catch(() => null as unknown as Browser)
}

async function takeBrowser(): Promise<Browser> {
  // claimed before waiting for it: two runs opening at once must never both get it
  const mine = spare
  spare = null
  warmUp()
  const ready = mine ? await mine : null
  return ready?.isConnected() ? ready : launch()
}

export interface SessionInfo {
  allowedSites: string[]
}

export class Session {
  targets = new Map<string, Target>() // the refs of the last snapshot
  net: NetLog | null = null // the site's API calls, when the agent may use them
  lastRequestAt = 0 // the agent's own requests are spaced out
  requestsByHost = new Map<string, number>() // calls to each site's API this run (capped)
  backoffUntil = new Map<string, number>() // a site that said 429 or 403 isn't called until then
  // hosts this run found it can't reach (a block page, a refused connection, a bad certificate):
  // the agent isn't let back to them, and is told why, rather than spending steps on them again
  unreachableHosts = new Map<string, string>()
  private connectFailures = new Map<string, number>()
  collects = 0 // collect actions this run
  collected: unknown[] = [] // items gathered by collect during this run
  refusedBoxes = new Set<string>() // widget boxes whose click was refused or fill failed
  brokenLinks = new Map<string, string>() // href -> link name for links that led to error pages
  notes: string[] = [] // what happened since the last step (blocked pages, dialogs, new tabs)
  wantsLook = false // the model asked for a screenshot
  private activeIndex = 0

  private constructor(
    readonly info: SessionInfo,
    private browser: Browser,
    readonly context: BrowserContext
  ) {}

  static async open(info: SessionInfo): Promise<Session> {
    const browser = await takeBrowser()
    const context = await browser.newContext({
      // the browser's own user agent says HeadlessChrome, which some sites answer with 403
      userAgent: `Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/${browser.version().split('.')[0]}.0.0.0 Safari/537.36`,
      viewport: VIEWPORT,
      acceptDownloads: true,
      locale: 'en-US',
      reducedMotion: 'reduce', // pages skip their animations
      serviceWorkers: 'block', // so every request goes through the guard below
    })
    const s = new Session(info, browser, context)
    if (config.network) {
      s.net = new NetLog(
        (host) => hostAllowed(host, info.allowedSites),
        () => s.page?.url() ?? ''
      )
      s.net.attach(context)
    }
    await context.route('**/*', async (route) => {
      try {
        const req = route.request()
        const isTop = req.isNavigationRequest() && isMainFrame(req)
        const url = safeUrl(req.url())
        // videos and trackers only slow the page down
        if (!isTop && (req.resourceType() === 'media' || (url && TRACKERS.test(url.hostname)))) return await route.abort('blockedbyclient')
        const why = url ? s.refusal(url, isTop) : 'not a web address'
        if (why) {
          if (isTop) s.note(`Blocked ${req.url().slice(0, 120)}: ${why}.`)
          return await route.abort('blockedbyclient')
        }
        return await route.continue()
      } catch {
        // a request whose page has gone, or a route already handled; never let one take the run down
        await route.abort('blockedbyclient').catch(() => {})
      }
    })
    const first = await context.newPage()
    s.watch(first)
    context.on('page', (page) => {
      if (page === first || s.watched.has(page)) return // newPage() also fires 'page'
      s.watch(page)
      s.activeIndex = context.pages().indexOf(page)
      s.note(`A new tab opened (tab ${s.activeIndex + 1}).`)
    })
    return s
  }

  // A host (and port: localhost:443 failing says nothing of localhost:4555) this run can't reach. Some failures say it at once (a block page, a certificate for
  // another name, a name that doesn't resolve, the proxy unable to connect); a connection dropped
  // or refused once can be a blip, so that takes two.
  markUnreachable(host: string, why: string, sure = true) {
    host = host.toLowerCase()
    if (this.unreachableHosts.has(host)) return
    const n = (this.connectFailures.get(host) ?? 0) + 1
    this.connectFailures.set(host, n)
    if (!sure && n < 2) return
    this.unreachableHosts.set(host, why)
    this.note(`${host} can't be reached from this browser (${why}). That won't change during this run: don't open it again. Use the other allowed sites. If what the task needs was only there, say so when you finish.`)
  }

  // why the agent may not open this address because the run found its host unreachable, or null
  unreachable(url: URL): string | null {
    const why = this.unreachableHosts.get(url.host.toLowerCase())
    return why ? `${url.host} can't be reached from this browser (${why}); it was found earlier in this run and won't change. Use another allowed site.` : null
  }

  // why a request may not go ahead, or null when it may
  private refusal(url: URL, isTop: boolean): string | null {
    if (!/^https?:$/.test(url.protocol)) return isTop ? 'only web pages can be opened' : url.protocol === 'data:' || url.protocol === 'blob:' ? null : 'not a web address'
    const host = url.hostname.toLowerCase()
    if (PRIVATE_HOST.test(host) && !config.allowLocalhost) return 'private network addresses are off limits'
    if (isTop && !hostAllowed(host, this.info.allowedSites) && !isSignInPage(url)) return `it is not on the allowed sites (${this.info.allowedSites.join(', ')})`
    if (isTop && this.unreachableHosts.has(url.host.toLowerCase())) return `this run found it can't be reached (${this.unreachableHosts.get(url.host.toLowerCase())})`
    return null
  }

  private watched = new WeakSet<Page>()

  private watch(page: Page) {
    if (this.watched.has(page)) return
    this.watched.add(page)
    // a page that failed to load: the network said why (our own blocks and aborted loads aside)
    page.on('requestfailed', (req) => {
      if (!req.isNavigationRequest() || req.frame() !== page.mainFrame()) return
      const url = safeUrl(req.url())
      const failure = classifyLoadError(req.failure()?.errorText ?? '')
      if (url && failure) this.markUnreachable(url.host, failure.why, failure.sure)
    })
    page.on('dialog', (d) => {
      this.note(`The page showed a ${d.type()} dialog: "${d.message().slice(0, 200)}"; it was accepted.`)
      void d.accept().catch(() => {})
    })
    page.on('close', () => {
      const pages = this.context.pages()
      this.activeIndex = Math.max(0, Math.min(this.activeIndex, pages.length - 1))
    })
  }

  note(text: string) {
    this.notes.push(text)
    if (this.notes.length > 10) this.notes.shift()
  }

  takeNotes(): string[] {
    const n = this.notes
    this.notes = []
    return n
  }

  get page(): Page {
    const pages = this.context.pages()
    return pages[Math.min(this.activeIndex, pages.length - 1)]
  }

  get tabs(): Page[] {
    return this.context.pages()
  }

  switchTo(index: number): boolean {
    const pages = this.context.pages()
    if (index < 0 || index >= pages.length) return false
    this.activeIndex = index
    void pages[index].bringToFront().catch(() => {})
    return true
  }

  async close() {
    await this.browser.close().catch(() => {})
  }
}

// Is this navigation for a page's main frame? A new tab or popup's first navigation comes before its
// frame exists (Playwright throws for frame()): that is a main frame too.
function isMainFrame(req: import('playwright').Request): boolean {
  try {
    return req.frame().parentFrame() === null
  } catch {
    return true
  }
}

// What a failed page load says about its host: unreachable for good (sure), maybe a blip (not
// sure), or nothing (our own block, a load the page itself aborted, a timeout on a slow site)
function classifyLoadError(error: string): { why: string; sure: boolean } | null {
  const code = /ERR_[A-Z_]+/.exec(error)?.[0]
  if (!code) return null
  if (code.startsWith('ERR_CERT_') || code === 'ERR_SSL_PROTOCOL_ERROR' || code === 'ERR_BAD_SSL_CLIENT_AUTH_CERT') return { why: `its security certificate is not valid: ${code}`, sure: true }
  if (code === 'ERR_NAME_NOT_RESOLVED') return { why: 'the address does not exist', sure: true }
  if (code === 'ERR_TUNNEL_CONNECTION_FAILED') return { why: 'the connection to it could not be made', sure: true }
  if (['ERR_CONNECTION_CLOSED', 'ERR_CONNECTION_RESET', 'ERR_CONNECTION_REFUSED', 'ERR_EMPTY_RESPONSE', 'ERR_ADDRESS_UNREACHABLE', 'ERR_CONNECTION_FAILED'].includes(code))
    return { why: `it refused or dropped the connection: ${code}`, sure: false }
  return null
}

function safeUrl(u: string): URL | null {
  try {
    return new URL(u)
  } catch {
    return null
  }
}
