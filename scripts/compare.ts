// Head-to-head benchmark comparison across multiple brains (local, claude-cli, codex-cli, cloud).
//
// Example:
//   npm run compare -- --brains local,claude-cli,codex-cli --suite h30-multiselect-dropdown,h18-lilypond-authors
import { appendFileSync, mkdirSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { runCliTask, type CliKind } from '../agent/cli-runner.ts'
import { createBrain } from '../agent/configs.ts'
import { runTask, type TaskResult } from '../agent/loop.ts'
import { config } from '../src/config.ts'
import { resolveTasks } from '../tasks/index.ts'

const { values } = parseArgs({
  allowPositionals: true,
  options: {
    brains: { type: 'string', short: 'b', default: 'local,claude-cli,codex-cli' },
    suite: { type: 'string', short: 's', default: 'h30-multiselect-dropdown,h18-lilypond-authors' },
    'local-model': { type: 'string' },
    'local-url': { type: 'string' },
    'claude-model': { type: 'string' },
    'codex-model': { type: 'string' },
    out: { type: 'string', short: 'o', default: `${config.resultsDir}/compare` },
    'max-steps': { type: 'string' },
    timeout: { type: 'string', default: '180' },
  },
})

const brainNames = values.brains!.split(',').map((s) => s.trim()).filter(Boolean)
const tasks = resolveTasks(values.suite!)
const outDir = values.out!
const maxSteps = values['max-steps'] ? Number(values['max-steps']) : undefined
const timeoutMs = Number(values.timeout) * 1000
mkdirSync(outDir, { recursive: true })

const median = (xs: number[]): number => {
  const s = [...xs].sort((a, b) => a - b)
  return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : 0
}

const allResults = new Map<string, TaskResult[]>()

console.log(`Comparing [${brainNames.join(', ')}] on ${tasks.length} task(s) -> ${outDir}\n`)

for (const name of brainNames) {
  const rs: TaskResult[] = []
  allResults.set(name, rs)
  const isCli = name === 'claude-cli' || name === 'codex-cli'
  const brain = isCli
    ? null
    : createBrain(name, {
        model: name === 'local' || name === 'best' ? values['local-model'] : undefined,
        server: name === 'local' || name === 'best' ? values['local-url'] : undefined,
      })

  for (const task of tasks) {
    let r: TaskResult
    if (isCli) {
      const model = name === 'claude-cli' ? values['claude-model'] : values['codex-model']
      r = await runCliTask(task, name as CliKind, { model, timeoutMs, logPath: `${outDir}/steps.jsonl` })
    } else {
      r = await runTask(task, brain!, `${outDir}/steps.jsonl`, { maxSteps })
    }
    rs.push(r)
    appendFileSync(`${outDir}/results.jsonl`, JSON.stringify({ at: new Date().toISOString(), ...r }) + '\n')
    console.log(
      `${r.pass ? 'PASS' : 'fail'} ${task.id.padEnd(28)} ${r.brain.padEnd(20)} steps=${String(r.steps).padStart(2)} ${String(r.secs).padStart(5)}s in=${r.usage.tokensIn} out=${r.usage.tokensOut}${r.error ? ` error=${r.error.slice(0, 80)}` : ''}`,
    )
  }
  console.log()
}

console.log('=== Head-to-Head Summary ===')
console.log('| Brain | Pass | Median s | Median steps | Total in | Total out |')
console.log('|---|---:|---:|---:|---:|---:|')
for (const [name, rs] of allResults) {
  const passed = rs.filter((r) => r.pass).length
  const totalIn = rs.reduce((a, r) => a + r.usage.tokensIn, 0)
  const totalOut = rs.reduce((a, r) => a + r.usage.tokensOut, 0)
  console.log(
    `| ${rs[0]?.brain ?? name} | ${passed}/${rs.length} | ${median(rs.map((r) => r.secs)).toFixed(1)} | ${median(rs.map((r) => r.steps))} | ${totalIn} | ${totalOut} |`,
  )
}

console.log('\n=== Per-Task Breakdown ===')
const header = ['task'.padEnd(28), ...brainNames.map((b) => b.padEnd(20))].join(' ')
console.log(header)
for (let i = 0; i < tasks.length; i++) {
  const cells = brainNames.map((b) => {
    const r = allResults.get(b)![i]
    return `${r.pass ? 'PASS' : 'fail'} ${r.steps}st/${r.secs}s`.padEnd(20)
  })
  console.log([tasks[i].id.padEnd(28), ...cells].join(' '))
}
process.exit(0)
