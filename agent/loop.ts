// One task, run start to finish: the browser (Session), snapshot and action runner, with the
// decision-making done by a Brain. Times each part of every step.
import { appendFileSync } from 'node:fs'
import { Session } from '../src/browser/session.ts'
import { snapshot } from '../src/browser/snapshot.ts'
import { runActions, settle, type PageOps } from '../src/browser/actions.ts'
import type { ActionRecord, AgentAction } from '../src/types.ts'
import type { Task } from '../tasks/types.ts'

export interface Obs {
  task: string
  start: string
  sites: string[]
  step: number
  maxSteps: number
  url: string
  title: string
  page: string // the element list
  hiddenAbove: number
  hiddenBelow: number
  shot: Buffer | null // a screenshot, when the page is new to the agent or something failed
  history: string[]
  memory: string
  lastResults: string
  network: string[]
  session: Session
}

export interface Usage {
  calls: number
  tokensIn: number
  tokensOut: number
  cached: number
  ms: number
  costUsd: number
}

export interface Decision {
  goal: string
  actions: AgentAction[]
  memory: string
  raw?: string
}

export interface Brain {
  name: string
  snapChars?: number // the element list's budget, when not the default one
  decide(o: Obs, u: Usage): Promise<Decision>
  // the answer to an instruction from the page's text
  extract(instruction: string, text: string, url: string, u: Usage): Promise<unknown>
  // a deterministic or model collect of the page's list, if this brain has one
  collect?(s: Session, u: Usage): Promise<string>
  // called when a task starts, before the browser opens: a brain may start work that needs only the task
  begin?(t: Task, u: Usage): void
  // called after the page settles and before its snapshot: a brain may tidy the page by code (a cookie banner)
  prepare?(s: Session): Promise<void>
  // called before each step: a brain may act without the model (a known page's shortcut)
  before?(o: Obs, u: Usage): Promise<Decision | null>
  // runs a step's actions, when the brain has its own way (else src/browser/actions.ts runActions)
  act?(s: Session, actions: AgentAction[], ops: PageOps): Promise<Awaited<ReturnType<typeof runActions>>>
  // say so when a step's actions all ran but left the page exactly as it was (same address, same element list)
  noEffect?: boolean
}

export interface TaskResult {
  task: string
  brain: string
  pass: boolean
  done: boolean
  steps: number
  secs: number
  answer: string
  usage: Usage
  times: Record<string, number> // total seconds per part (settle, snapshot, think, act)
  error?: string
}

const SHOT_QUALITY = 70
const shortAction = (r: ActionRecord) => {
  const a = r.action as Record<string, unknown>
  const what = a.type === 'done' ? `done(${a.success})` : `${a.type}${a.ref ? ` ${a.ref}` : ''}${r.target ? ` "${r.target.name}"` : ''}${a.text ? ` "${String(a.text).slice(0, 40)}"` : ''}${a.url ? ` ${a.url}` : ''}${a.values ? ` ${JSON.stringify(a.values)}` : ''}${a.instruction ? ` "${String(a.instruction).slice(0, 60)}"` : ''}`
  return r.ok ? what : `${what} FAILED: ${r.error ?? ''}`
}

export async function runTask(t: Task, brain: Brain, log: string, opts: { maxSteps?: number; snapChars?: number } = {}): Promise<TaskResult> {
  // which task a teacher run's logged calls belong to (brains.ts teach)
  process.env.TRAIN_TASK = t.id
  const maxSteps = t.maxSteps ?? opts.maxSteps ?? 20
  const usage: Usage = { calls: 0, tokensIn: 0, tokensOut: 0, cached: 0, ms: 0, costUsd: 0 }
  const times: Record<string, number> = {}
  const lap = (k: string, t0: number) => (times[k] = (times[k] ?? 0) + (Date.now() - t0) / 1000)
  const started = Date.now()
  brain.begin?.(t, usage)
  const s = await Session.open({ allowedSites: t.sites })
  const history: string[] = []
  const extracted: unknown[] = []
  let memory = ''
  let lastResults = ''
  let seenUrl = ''
  let failedLast = false
  let prevView = '', prevUrl = '', prevActed = false // noEffect: the page the last step acted on
  let answer = ''
  let done = false
  let error: string | undefined
  let n = 0
  try {
    let t0 = Date.now()
    await s.page.goto(t.start, { waitUntil: 'domcontentloaded', timeout: 30_000 })
    lap('navigate', t0)
    const ops: PageOps = {
      extract: async (instruction) => {
        const text = (await s.page.locator('body').innerText({ timeout: 10_000 }).catch(() => '')).slice(0, 60_000)
        return brain.extract(instruction, text, s.page.url(), usage)
      },
      collect: async () => (brain.collect ? brain.collect(s, usage) : 'collect is not available here: use extract with an instruction to read the list.'),
    }
    for (n = 1; n <= maxSteps; n++) {
      const was = { ...times } // this step's seconds per part, for its log line
      t0 = Date.now()
      await settle(s)
      // a frame loaded only once scrolled to is loaded now, so the snapshot holds it (set 30: Framework7's demo frame
      // at the foot of its docs page; the model went looking for it elsewhere), in shadow roots too (set 31: Red Hat's demos)
      if (await s.page.evaluate(`(() => { let k = 0; const st = [document]; while (st.length) { const r = st.pop(); for (const e of r.querySelectorAll('*')) { if (e.tagName === 'IFRAME' && e.loading === 'lazy') { e.loading = 'eager'; k++ } if (e.shadowRoot) st.push(e.shadowRoot) } } return k })()`).catch(() => 0)) await s.page.waitForTimeout(1500)
      if (brain.prepare) await brain.prepare(s)
      lap('settle', t0)
      t0 = Date.now()
      // a page caught between documents has no body yet: wait for the new one and read it again
      const snap = await snapshot(s.page, opts.snapChars ?? brain.snapChars).catch(async () => {
        await s.page.waitForLoadState('domcontentloaded', { timeout: 10_000 }).catch(() => {})
        await s.page.waitForTimeout(500)
        return snapshot(s.page, opts.snapChars ?? brain.snapChars)
      })
      s.targets = snap.targets
      const url = s.page.url()
      // noEffect: the element list without refs and marks, which change even when the page doesn't
      const view = snap.text.replace(/\[(ref=)?[a-z0-9]+\]|\b(f\d+)?e\d+\b|\[new\]/g, '')
      if (brain.noEffect && prevActed && url === prevUrl && view === prevView) {
        lastResults += '\nNothing on the page changed after these actions: they had no effect.'
        history[history.length - 1] += ' (no effect)'
      }
      const look = s.wantsLook || url !== seenUrl || failedLast || snap.targets.size < 3 || snap.unnamedInView > 0
      s.wantsLook = false
      if (look) seenUrl = url
      const shot = look ? await s.page.screenshot({ type: 'jpeg', quality: SHOT_QUALITY, timeout: 5_000 }).catch(() => null) : null
      lap('snapshot', t0)
      // the page text without icon-font glyphs (private-use characters), which the model reads as noise
      const o: Obs = { task: t.task, start: t.start, sites: t.sites, step: n, maxSteps, url, title: await s.page.title().catch(() => ''), page: snap.text.replace(/[\ue000-\uf8ff]/g, ''), hiddenAbove: snap.hiddenAbove, hiddenBelow: snap.hiddenBelow, shot, history, memory, lastResults, network: s.net ? s.net.sinceLastShown() : [], session: s }
      t0 = Date.now()
      const callsBefore = usage.calls
      let d = brain.before ? await brain.before(o, usage) : null
      if (!d) d = await brain.decide(o, usage)
      lap('think', t0)
      t0 = Date.now()
      if (process.env.DEBUG_STACK) console.error(n, JSON.stringify(d.actions))
      const out = brain.act ? await brain.act(s, d.actions, ops) : await runActions(s, d.actions, ops)
      lap('act', t0)
      extracted.push(...out.extracted)
      memory = d.memory
      failedLast = out.records.some((r) => !r.ok)
      prevView = view
      prevUrl = url
      prevActed = out.records.length > 0 && !failedLast && d.actions.some((a) => ['click', 'click_at', 'type', 'select', 'fill', 'press', 'check', 'uncheck', 'hover'].includes(a.type as string))
      lastResults = out.records.map((r) => `${shortAction(r)}${r.note ? ` → ${r.note}` : ''}`).join('\n')
      history.push(`Step ${n}: ${d.goal} → ${out.records.map(shortAction).join('; ')}`)
      appendFileSync(log, JSON.stringify({ task: t.id, brain: brain.name, n, url, snapChars: snap.text.length, shot: Boolean(shot), goal: d.goal, actions: d.actions, records: out.records.map((r) => ({ ok: r.ok, error: r.error, target: r.target, ...((r as { note?: string }).note ? { note: (r as { note?: string }).note!.slice(0, 200) } : {}) })), calls: usage.calls - callsBefore, secs: Object.fromEntries(Object.entries(times).map(([k, v]) => [k, +(v - (was[k] ?? 0)).toFixed(2)])), raw: d.raw?.slice(0, 2000) }) + '\n')
      if (out.done) {
        done = true
        const dd = out.done as { success: boolean; summary: string }
        const data = (d.actions.find((a) => a.type === 'done') as { data?: string } | undefined)?.data ?? ''
        const collected = (s as unknown as { collected?: unknown[] }).collected ?? []
        answer = [dd.summary, data, extracted.length ? JSON.stringify(extracted) : '', collected.length ? JSON.stringify(collected) : ''].filter(Boolean).join('\n')
        break
      }
      if (out.ask || out.takeover) {
        answer = `(stopped: ${out.ask ?? out.takeover})`
        break
      }
    }
  } catch (e) {
    error = String(e).slice(0, 300)
    if (process.env.DEBUG_STACK) console.error((e as Error).stack)
  }
  const collected = (s as unknown as { collected?: unknown[] }).collected ?? []
  if (!answer) answer = [extracted.length ? JSON.stringify(extracted) : '', collected.length ? JSON.stringify(collected) : ''].filter(Boolean).join('\n')
  let pass = false
  try {
    pass = await t.check(answer, s.page)
  } catch {}
  await s.close().catch(() => {})
  return { task: t.id, brain: brain.name, pass, done, steps: Math.min(n, maxSteps), secs: Math.round((Date.now() - started) / 100) / 10, answer: answer.slice(0, 20000), usage, times: Object.fromEntries(Object.entries(times).map(([k, v]) => [k, Math.round(v * 10) / 10])), error }
}
