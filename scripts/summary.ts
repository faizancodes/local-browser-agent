// Benchmark summary table: npx tsx scripts/summary.ts [results dir...] [--markdown | --json]
//
// Text checks are re-applied to stored answers so updated checks score every run consistently;
// checks that need a live page (forms) keep the pass recorded during the run.
import { existsSync, readFileSync } from 'node:fs'
import { parseArgs } from 'node:util'
import type { TaskResult } from '../agent/loop.ts'
import { config } from '../src/config.ts'
import { ALL_TASKS } from '../tasks/index.ts'

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    markdown: { type: 'boolean', default: false },
    json: { type: 'boolean', default: false },
  },
})

const dirs = positionals.length ? positionals : [config.resultsDir]

const median = (xs: number[]): number => {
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

if (!byBrain.size) {
  console.log(`No results.jsonl found in: ${dirs.join(', ')}`)
  console.log('Run a benchmark first, e.g.: npm run bench -- local widgets3')
  process.exit(0)
}

interface BrainSummary {
  brain: string
  passed: number
  total: number
  medianSecs: number
  medianSteps: number
  calls: number
  tokensInPerCall: number
  failedTasks: string[]
}

const summaries: BrainSummary[] = []
const perTask: Record<string, Record<string, string>> = {}

for (const [brain, results] of byBrain) {
  const rs = [...results.values()]
  let passed = 0
  const failedTasks: string[] = []
  for (const r of rs) {
    const t = ALL_TASKS.find((x) => x.id === r.task)
    const ok =
      t && t.kind === 'lookup'
        ? await Promise.resolve()
            .then(() => t.check(r.answer, null as never))
            .then(Boolean, () => r.pass)
        : r.pass
    if (ok) passed++
    else failedTasks.push(r.task)
    ;(perTask[r.task] ??= {})[brain] = `${ok ? 'PASS' : 'fail'} ${r.steps}/${r.secs}s`
  }
  const calls = rs.reduce((a, r) => a + r.usage.calls, 0)
  summaries.push({
    brain,
    passed,
    total: rs.length,
    medianSecs: Number(median(rs.map((r) => r.secs)).toFixed(1)),
    medianSteps: median(rs.map((r) => r.steps)),
    calls,
    tokensInPerCall: Math.round(rs.reduce((a, r) => a + r.usage.tokensIn, 0) / Math.max(1, calls)),
    failedTasks,
  })
}

if (values.json) {
  console.log(JSON.stringify({ summaries, perTask }, null, 2))
  process.exit(0)
}

if (values.markdown) {
  console.log('| Brain | Pass | Median s | Median steps | Calls | Tok in/call |')
  console.log('|---|---:|---:|---:|---:|---:|')
  for (const s of summaries) {
    console.log(`| ${s.brain} | ${s.passed}/${s.total} | ${s.medianSecs} | ${s.medianSteps} | ${s.calls} | ${s.tokensInPerCall} |`)
  }
  process.exit(0)
}

const rows: string[][] = [
  ['brain', 'pass', 'median s', 'median steps', 'calls', 'tok in/call', 'failed tasks'],
  ...summaries.map((s) => [
    s.brain,
    `${s.passed}/${s.total}`,
    String(s.medianSecs),
    String(s.medianSteps),
    String(s.calls),
    String(s.tokensInPerCall),
    s.failedTasks.join(' '),
  ]),
]
const widths = rows[0].map((_, i) => Math.max(...rows.map((r) => r[i].length)))
for (const r of rows) console.log(r.map((c, i) => c.padEnd(widths[i])).join('  '))

console.log()
const brains = [...byBrain.keys()]
console.log(['task'.padEnd(28), ...brains.map((a) => a.padEnd(18))].join(' '))
for (const t of ALL_TASKS) {
  if (perTask[t.id]) {
    console.log([t.id.padEnd(28), ...brains.map((a) => (perTask[t.id][a] ?? '-').padEnd(18))].join(' '))
  }
}
