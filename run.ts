// Benchmark and task runner CLI.
//
// Examples:
//   npm run bench -- local widgets3
//   npm run bench -- --brain local --suite lookups1 --model mlx-community/Qwen3.6-35B-A3B-4bit
//   npm run bench -- cloud h30-multiselect-dropdown,h24-shoelace-select
//   npm run bench -- --url https://example.com --task "Summarize what this site is for"
//   npm run bench -- --list
import { appendFileSync, mkdirSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { BRAINS, createBrain } from './agent/configs.ts'
import { runTask, type TaskResult } from './agent/loop.ts'
import { config } from './src/config.ts'
import { ALL_TASKS, resolveTasks, SUITE_LIST } from './tasks/index.ts'
import type { Task } from './tasks/types.ts'

const HELP = `Usage:
  npm run bench -- [brain] [suite | task-ids,...] [options]
  npm run bench -- --url <url> --task "<prompt>" [options]

Options:
  -b, --brain <name>      Agent brain: ${Object.keys(BRAINS).join(', ')} (default: local)
  -s, --suite <spec>      Suite name, "all", or comma-separated task IDs (default: lookups1)
  -m, --model <id>        Override the model ID for the chosen brain
      --base-url <url>    Override LOCAL_BASE_URL for local runs
  -o, --out <dir>         Output directory for results.jsonl & steps.jsonl (default: ${config.resultsDir})
      --max-steps <n>     Override max steps per task (default: task setting or 20)
      --url <url>         Run a single ad-hoc task starting at this URL
      --task <prompt>     Prompt for ad-hoc task mode (requires --url)
      --sites <a,b>       Allowed hostnames for ad-hoc mode (default: hostname of --url)
  -l, --list              List available brains and benchmark suites
  -h, --help              Show this help message
`

function printList(): void {
  console.log('Brains:')
  console.log(`  local   Local OpenAI-compatible model (default: ${config.localModel})`)
  console.log(`  cloud   OpenAI Responses API baseline (default: ${config.cloudModel})`)
  console.log('\nBenchmark suites:')
  for (const s of SUITE_LIST) {
    console.log(`  ${s.name.padEnd(12)} ${String(s.tasks.length).padStart(2)} tasks  ${s.description}`)
  }
  console.log(`  ${'all'.padEnd(12)} ${String(ALL_TASKS.length).padStart(2)} tasks  Every suite combined`)
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b)
  if (!s.length) return 0
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2
}

function printSummary(results: TaskResult[]): void {
  if (!results.length) return
  const passed = results.filter((r) => r.pass).length
  const totalCalls = results.reduce((a, r) => a + r.usage.calls, 0)
  const totalIn = results.reduce((a, r) => a + r.usage.tokensIn, 0)
  const totalOut = results.reduce((a, r) => a + r.usage.tokensOut, 0)
  const totalCost = results.reduce((a, r) => a + r.usage.costUsd, 0)
  console.log('\n--- Summary ---')
  console.log(
    `Passed: ${passed}/${results.length} | Median steps: ${median(results.map((r) => r.steps))} | Median time: ${median(results.map((r) => r.secs)).toFixed(1)}s | Calls: ${totalCalls} | Tokens: ${totalIn} in / ${totalOut} out${totalCost > 0 ? ` | Cost: $${totalCost.toFixed(4)}` : ''}`,
  )
}

async function main(): Promise<void> {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      brain: { type: 'string', short: 'b' },
      suite: { type: 'string', short: 's' },
      model: { type: 'string', short: 'm' },
      'base-url': { type: 'string' },
      out: { type: 'string', short: 'o' },
      'max-steps': { type: 'string' },
      url: { type: 'string' },
      task: { type: 'string' },
      sites: { type: 'string' },
      list: { type: 'boolean', short: 'l', default: false },
      help: { type: 'boolean', short: 'h', default: false },
    },
  })

  if (values.help) {
    console.log(HELP)
    return
  }
  if (values.list) {
    printList()
    return
  }

  const brainName = values.brain ?? positionals[0] ?? 'local'
  const brain = createBrain(brainName, {
    model: values.model,
    server: values['base-url'],
  })
  const maxSteps = values['max-steps'] ? Number(values['max-steps']) : undefined
  if (maxSteps !== undefined && (!Number.isFinite(maxSteps) || maxSteps < 1)) {
    throw new Error(`Invalid --max-steps value: ${values['max-steps']}`)
  }

  // Ad-hoc single-task mode
  if (values.url || values.task) {
    if (!values.url || !values.task) {
      throw new Error('Ad-hoc mode requires both --url and --task.')
    }
    const host = new URL(values.url).hostname.replace(/^www\./, '')
    const sites = values.sites ? values.sites.split(',').map((s) => s.trim()).filter(Boolean) : [host]
    const adhocTask: Task = {
      id: 'adhoc',
      kind: 'lookup',
      task: values.task,
      start: values.url,
      sites,
      maxSteps,
      check: () => true,
    }
    const r = await runTask(adhocTask, brain, undefined, { maxSteps })
    console.log(`\nStatus: ${r.done ? 'DONE' : 'INCOMPLETE'} (${r.steps} steps, ${r.secs}s, ${r.usage.calls} calls)`)
    if (r.error) console.error(`Error: ${r.error}`)
    if (r.answer) console.log(`\nAnswer:\n${r.answer}`)
    process.exit(r.error ? 1 : 0)
  }

  // Benchmark mode
  const spec = values.suite ?? positionals[1] ?? 'lookups1'
  const tasks = resolveTasks(spec)
  const outDir = values.out ?? config.resultsDir
  mkdirSync(outDir, { recursive: true })

  const results: TaskResult[] = []
  for (const task of tasks) {
    const r = await runTask(task, brain, `${outDir}/steps.jsonl`, { maxSteps })
    results.push(r)
    appendFileSync(`${outDir}/results.jsonl`, JSON.stringify({ at: new Date().toISOString(), ...r }) + '\n')
    console.log(
      `${r.pass ? 'PASS' : 'fail'} ${task.id} ${brain.name} steps=${r.steps} ${r.secs}s calls=${r.usage.calls} in=${r.usage.tokensIn} out=${r.usage.tokensOut} times=${JSON.stringify(r.times)}${r.error ? ` error=${r.error}` : ''}`,
    )
    // Stop early if the local model server is down rather than failing every remaining task
    if (/local model (404|5\d\d)|fetch failed|ECONNREFUSED/.test(r.error ?? '')) {
      console.error('\nStopped: local model server appears unreachable. Run `npm run doctor` to check setup.')
      process.exit(2)
    }
  }

  if (results.length > 1) printSummary(results)
  process.exit(0)
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err))
  process.exit(1)
})
