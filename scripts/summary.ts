// A table of each brain's results: npx tsx scripts/summary.ts [results dir...] (default: AGENT_RESULTS_DIR, else results/).
// Text checks are applied again to the stored answers (so a check fixed later scores every run the same way); checks
// that need the live page (forms) keep the pass recorded at the time. The latest result of each task counts.
import { existsSync, readFileSync } from 'node:fs'
import { config } from '../src/config.ts'
import type { TaskResult } from '../agent/loop.ts'
import { LOOKUPS1 } from '../tasks/lookups1.ts'
import { LOOKUPS2 } from '../tasks/lookups2.ts'
import { WIDGETS1 } from '../tasks/widgets1.ts'
import { WIDGETS2 } from '../tasks/widgets2.ts'
import { WIDGETS3 } from '../tasks/widgets3.ts'
import { WIDGETS4 } from '../tasks/widgets4.ts'
import { FORMS } from '../tasks/forms.ts'

const TASKS = [...LOOKUPS1, ...LOOKUPS2, ...WIDGETS1, ...WIDGETS2, ...WIDGETS3, ...WIDGETS4, ...FORMS]
const dirs = process.argv.slice(2).length ? process.argv.slice(2) : [config.resultsDir]

const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b)
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : NaN
}

// brain -> task -> its latest result
const byBrain = new Map<string, Map<string, TaskResult>>()
for (const d of dirs) {
  const file = `${d}/results.jsonl`
  if (!existsSync(file)) continue
  for (const line of readFileSync(file, 'utf8').split('\n')) {
    if (!line.trim()) continue
    const r = JSON.parse(line) as TaskResult
    if (!byBrain.has(r.brain)) byBrain.set(r.brain, new Map())
    byBrain.get(r.brain)!.set(r.task, r)
  }
}

const rows: string[][] = [['brain', 'pass', 'median s', 'median steps', 'calls', 'tok in/call', 'failed tasks']]
const perTask: Record<string, Record<string, string>> = {}
for (const [brain, results] of byBrain) {
  const rs = [...results.values()]
  let pass = 0
  const failed: string[] = []
  for (const r of rs) {
    const t = TASKS.find((x) => x.id === r.task)
    // a check that reads the page can't run on a stored answer (it throws): the run's own pass stands
    const ok = t && t.kind === 'lookup' ? await Promise.resolve().then(() => t.check(r.answer, null as never)).then(Boolean, () => r.pass) : r.pass
    if (ok) pass++
    else failed.push(r.task)
    ;(perTask[r.task] ??= {})[brain] = `${ok ? 'PASS' : 'fail'} ${r.steps}/${r.secs}s`
  }
  const calls = rs.reduce((a, r) => a + r.usage.calls, 0)
  rows.push([brain, `${pass}/${rs.length}`, String(median(rs.map((r) => r.secs))), String(median(rs.map((r) => r.steps))), String(calls), String(Math.round(rs.reduce((a, r) => a + r.usage.tokensIn, 0) / Math.max(1, calls))), failed.join(' ')])
}
const w = rows[0].map((_, i) => Math.max(...rows.map((r) => r[i].length)))
for (const r of rows) console.log(r.map((c, i) => c.padEnd(w[i])).join('  '))
console.log()
const brains = [...byBrain.keys()]
console.log(['task'.padEnd(28), ...brains.map((a) => a.padEnd(18))].join(' '))
for (const t of TASKS) if (perTask[t.id]) console.log([t.id.padEnd(28), ...brains.map((a) => (perTask[t.id][a] ?? '-').padEnd(18))].join(' '))
