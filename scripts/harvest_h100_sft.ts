// Parallel 3-shard Claude Opus 5.5 teacher harvester for leak-free H100 SFT distillation.
// Harvests verified PASS trajectories across:
//   - All 82 disjoint `train` tasks (strictly disjoint from dev12 & test16)
//   - All 59 disjoint golden WebVoyager tasks across ArXiv, GitHub, ESPN, BBC News, Apple, HuggingFace
//     (strictly disjoint from the 10 frozen `webvoyager` test tasks)
//
// Usage:
//   npx tsx scripts/harvest_h100_sft.ts --shard 0 --shards 3 --port 8089 --out data/sft-h100/shard0
import { appendFileSync, mkdirSync, readFileSync } from 'node:fs'
import { parseArgs } from 'node:util'
import { localChatBrain } from '../agent/local-brain.ts'
import { runTask } from '../agent/loop.ts'
import { TRAIN_TASKS } from '../tasks/index.ts'
import type { Task } from '../tasks/types.ts'

const FROZEN_WV_IDS = new Set([
  'ArXiv--10', 'ArXiv--11', 'ArXiv--17',
  'GitHub--3', 'GitHub--7', 'GitHub--8',
  'Cambridge Dictionary--0', 'Cambridge Dictionary--17', 'Cambridge Dictionary--21',
  'ESPN--15',
])

const WV_SITES: Record<string, string[]> = {
  ArXiv: ['arxiv.org', 'info.arxiv.org'],
  GitHub: ['github.com', 'skills.github.com', 'docs.github.com'],
  ESPN: ['espn.com'],
  'BBC News': ['bbc.com', 'bbc.co.uk'],
  Apple: ['apple.com', 'support.apple.com'],
  Huggingface: ['huggingface.co'],
}

function makeGoldenChecker(ans: string): (a: string) => boolean {
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9.]+/g, ' ').trim()
  const tokens = norm(ans)
    .split(/\s+/)
    .filter((w) => w.length >= 3 && !/^(the|and|for|with|that|this|from|are|was|have|has|not|you|your|can|all|one|two|may|any)$/.test(w))
  const unique = [...new Set(tokens)].slice(0, 6)
  return (got: string) => {
    const g = norm(got)
    if (!g || g.length < 2) return false
    if (unique.length === 0) return g.length >= 4
    const hits = unique.filter((t) => g.includes(t)).length
    return hits >= Math.max(1, Math.ceil(unique.length * 0.45))
  }
}

function loadDisjointWebVoyagerTrain(): Task[] {
  const raw = readFileSync('benchmarks/webvoyager.jsonl', 'utf8')
    .trim()
    .split('\n')
    .map((l) => JSON.parse(l) as { web_name: string; id: string; ques: string; web: string })
  const refs = JSON.parse(readFileSync('benchmarks/webvoyager_ref.json', 'utf8')) as Record<
    string,
    { answers?: { id: number; type: string; ans: string }[] }
  >
  const byId = new Map(raw.map((r) => [r.id, r]))
  const out: Task[] = []
  for (const [site, allowedSites] of Object.entries(WV_SITES)) {
    const answers = refs[site]?.answers ?? []
    for (const a of answers) {
      const fullId = `${site}--${a.id}`
      if (a.type !== 'golden' || FROZEN_WV_IDS.has(fullId)) continue
      const item = byId.get(fullId)
      if (!item) continue
      out.push({
        id: `wvtrain-${site.toLowerCase().replace(/\s+/g, '')}-${a.id}`,
        kind: 'lookup',
        task: item.ques,
        start: item.web,
        sites: allowedSites,
        check: makeGoldenChecker(String(a.ans ?? '')),
      })
    }
  }
  return out
}

async function main(): Promise<void> {
  const { values } = parseArgs({
    options: {
      shard: { type: 'string', default: '0' },
      shards: { type: 'string', default: '3' },
      port: { type: 'string', default: '8089' },
      out: { type: 'string', default: 'data/sft-h100/shard0' },
      'max-steps': { type: 'string', default: '6' },
    },
  })

  const shard = Number(values.shard)
  const shards = Number(values.shards)
  const server = `http://127.0.0.1:${values.port}/v1`
  const outDir = values.out
  const maxSteps = Number(values['max-steps'])
  mkdirSync(outDir, { recursive: true })

  const allTrain = [...TRAIN_TASKS, ...loadDisjointWebVoyagerTrain()]
  const myTasks = allTrain.filter((_, i) => i % shards === shard)
  console.log(`[shard ${shard}/${shards}] Total disjoint train=${allTrain.length} | assigned=${myTasks.length} -> ${outDir}`)

  const brain = localChatBrain({ model: 'claude-teacher', server })
  let passed = 0
  for (let i = 0; i < myTasks.length; i++) {
    const task = myTasks[i]
    const r = await runTask(task, brain, `${outDir}/steps.jsonl`, { maxSteps })
    if (r.pass) passed++
    appendFileSync(`${outDir}/results.jsonl`, JSON.stringify({ at: new Date().toISOString(), ...r }) + '\n')
    console.log(
      `[shard ${shard} ${i + 1}/${myTasks.length}] ${r.pass ? 'PASS' : 'fail'} ${task.id} steps=${r.steps} ${r.secs}s calls=${r.usage.calls}${r.error ? ` err=${r.error.slice(0, 80)}` : ''}`,
    )
  }
  console.log(`[shard ${shard}] DONE: ${passed}/${myTasks.length} PASS`)
  process.exit(0)
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
