// Runs the benchmark: npx tsx --env-file=.env run.ts <brain> [suite | task ids,...] [--out dir]
//
// <brain> is a name from agent/configs.ts (`best`, `cloud`, or any ablation). The suite is one of the names in
// SUITES below (lookups1 by default); a comma-separated list of task ids runs just those.
// Each task's result is a JSON line in <out>/results.jsonl, each step in <out>/steps.jsonl (out: AGENT_RESULTS_DIR, else results/).
import { appendFileSync, mkdirSync } from 'node:fs'
import { runTask, type Brain } from './agent/loop.ts'
import { BRAINS } from './agent/configs.ts'
import { config } from './src/config.ts'
import type { Task } from './tasks/types.ts'
import { LOOKUPS1 } from './tasks/lookups1.ts'
import { LOOKUPS2 } from './tasks/lookups2.ts'
import { WIDGETS1 } from './tasks/widgets1.ts'
import { WIDGETS2 } from './tasks/widgets2.ts'
import { WIDGETS3 } from './tasks/widgets3.ts'
import { WIDGETS4 } from './tasks/widgets4.ts'
import { FORMS } from './tasks/forms.ts'

const SUITES: Record<string, Task[]> = {
  lookups1: LOOKUPS1,
  lookups2: LOOKUPS2,
  widgets1: WIDGETS1,
  widgets2: WIDGETS2,
  widgets3: WIDGETS3,
  widgets4: WIDGETS4,
  forms: FORMS,
}
const EVERY = Object.values(SUITES).flat()

const args = process.argv.slice(2)
const outIdx = args.indexOf('--out')
const out = outIdx >= 0 ? args[outIdx + 1] : config.resultsDir
const pos = args.filter((a, i) => !a.startsWith('--') && (outIdx < 0 || i !== outIdx + 1))
const brainName = pos[0]
const which = pos[1] ?? 'lookups1'
const ids = which === 'all' ? EVERY.map((t) => t.id) : SUITES[which] ? SUITES[which].map((t) => t.id) : which.split(',')
const make = BRAINS[brainName]
if (!make) throw new Error(`unknown brain ${brainName}; one of ${Object.keys(BRAINS).join(', ')}`)
const brain: Brain = make()
mkdirSync(out, { recursive: true })

for (const id of ids) {
  const t = EVERY.find((x) => x.id === id)
  if (!t) throw new Error(`unknown task ${id}; suites: ${Object.keys(SUITES).join(', ')}, all`)
  const r = await runTask(t, brain, `${out}/steps.jsonl`)
  appendFileSync(`${out}/results.jsonl`, JSON.stringify({ at: new Date().toISOString(), ...r }) + '\n')
  console.log(`${r.pass ? 'PASS' : 'fail'} ${t.id} ${brain.name} steps=${r.steps} ${r.secs}s calls=${r.usage.calls} in=${r.usage.tokensIn} out=${r.usage.tokensOut} times=${JSON.stringify(r.times)}${r.error ? ` error=${r.error}` : ''}`)
  // the local model server is down (out of memory, crashed): stop, rather than fail every task left
  if (/local model (404|5\d\d)|fetch failed|ECONNREFUSED/.test(r.error ?? '')) process.exit(2)
}
process.exit(0)
