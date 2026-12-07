// Trying again: whether a failed model call is worth another go, how long to wait, and when to stop.
//
// What's tried again: rate limits (429, waiting what the service asks), the service's own failures
// (5xx, 408, 425), a dropped or refused connection and a request that timed out. Never a refusal that
// would come back the same (400, 401, 403, 404, 422).

export interface RetryPolicy {
  attempts: number // tries in all, the first included
  baseMs: number // the first wait; each next one doubles, up to maxMs, with jitter
  maxMs: number
  budgetMs?: number // no new try once this long has passed since the first
}

export const POLICY = {
  // a model round (Responses API, streamed): long calls, so few tries, longer waits
  model: { attempts: 4, baseMs: 1000, maxMs: 8000, budgetMs: 150_000 },
} satisfies Record<string, RetryPolicy>

// An HTTP answer that wasn't ok, kept with what decides a retry
export class HttpError extends Error {
  constructor(
    public service: string,
    public status: number,
    public detail: string,
    public retryAfterMs?: number
  ) {
    super(`${service} ${status}: ${detail.slice(0, 300)}`)
  }
}

const TRANSIENT_STATUS = new Set([408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 524, 529])
const NETWORK = /fetch failed|ECONNRESET|ECONNREFUSED|ECONNABORTED|connection refused|\bUNAVAILABLE\b|ETIMEDOUT|EPIPE|EAI_AGAIN|ENOTFOUND|ENETUNREACH|EHOSTUNREACH|socket hang up|other side closed|UND_ERR_|terminated|network|timed? ?out/i

function statusOf(error: unknown): number | undefined {
  const e = error as { status?: unknown; code?: unknown; response?: { status?: unknown }; statusCode?: unknown }
  if (error instanceof HttpError) return error.status
  for (const v of [e?.response?.status, e?.statusCode, e?.status, typeof e?.code === 'number' ? e.code : undefined]) if (typeof v === 'number' && v >= 100 && v < 600) return v
  return undefined
}

const text = (error: unknown) => {
  const e = error as { message?: unknown; code?: unknown; cause?: { message?: unknown; code?: unknown } }
  return [e?.message, e?.code, e?.cause?.message, e?.cause?.code, error instanceof Error ? '' : String(error)].filter(Boolean).join(' ')
}

// Worth another try: a rate limit, the service's own failure, a timeout or a dropped connection
export function isTransient(error: unknown): boolean {
  if (!error) return false
  const status = statusOf(error)
  if (status !== undefined) return TRANSIENT_STATUS.has(status)
  if ((error as { name?: string }).name === 'TimeoutError') return true
  if ((error as { name?: string }).name === 'AbortError') return false // the caller stopped it
  return NETWORK.test(text(error))
}

function parseRetryAfter(header: string | null): number | undefined {
  if (!header) return undefined
  const s = Number(header)
  if (Number.isFinite(s)) return Math.max(0, s * 1000)
  const at = Date.parse(header)
  return Number.isFinite(at) ? Math.max(0, at - Date.now()) : undefined
}

// full jitter: anywhere from half the step to the whole of it
function backoff(policy: RetryPolicy, attempt: number, asked?: number): number {
  const step = Math.min(policy.maxMs, policy.baseMs * 2 ** attempt)
  const wait = step / 2 + Math.random() * (step / 2)
  return asked !== undefined ? Math.min(Math.max(asked, wait), Math.max(policy.maxMs, 30_000)) : wait
}

// Runs call until it succeeds, a failure isn't worth another try, the tries run out or the budget is
// spent. The last failure is what's thrown.
async function retry<T>(what: string, call: () => Promise<T>, policy: RetryPolicy): Promise<T> {
  const started = Date.now()
  for (let attempt = 0; ; attempt++) {
    try {
      return await call()
    } catch (error) {
      const asked = error instanceof HttpError ? error.retryAfterMs : undefined
      const wait = backoff(policy, attempt, asked)
      const over = policy.budgetMs !== undefined && Date.now() - started + wait > policy.budgetMs
      if (!isTransient(error) || attempt + 1 >= policy.attempts || over) throw error
      console.warn(`${what}: ${(error instanceof Error ? error.message : String(error)).slice(0, 160)}; trying again in ${(wait / 1000).toFixed(1)}s (${attempt + 2}/${policy.attempts})`)
      await new Promise((r) => setTimeout(r, wait))
    }
  }
}

export interface FetchRetryOptions {
  policy: RetryPolicy
  timeoutMs?: number // per try
  service?: string // for the error ("OpenAI")
}

// fetch with retries: a response that isn't ok becomes an HttpError (its body read for the detail,
// Retry-After honored); an ok one is returned for the caller to read. init.body must be something
// that can be sent again (a string), never a stream.
export async function fetchRetry(what: string, url: string, init: RequestInit, opts: FetchRetryOptions): Promise<Response> {
  const service = opts.service ?? what
  return retry(
    what,
    async () => {
      const res = await fetch(url, { ...init, signal: AbortSignal.timeout(opts.timeoutMs ?? 30_000) })
      if (res.ok) return res
      const detail = await res.text().catch(() => '')
      throw new HttpError(service, res.status, detail, parseRetryAfter(res.headers.get('retry-after')))
    },
    opts.policy
  )
}
