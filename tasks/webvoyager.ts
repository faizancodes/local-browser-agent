// Official WebVoyager golden tasks (MinorJerry/WebVoyager, data/WebVoyager_data.jsonl + reference_answer.json).
// Selected strictly for timeless, objective ground-truth answers on public CAPTCHA-free sites.
import { existsSync, readFileSync } from 'node:fs'
import { has } from './helpers.ts'
import type { Task } from './types.ts'

export const WEBVOYAGER: Task[] = [
  {
    id: 'wv-arxiv-10',
    kind: 'lookup',
    task: 'Visit ArXiv Help on how to withdraw an article if the submission is not yet announced.',
    start: 'https://arxiv.org/',
    sites: ['arxiv.org', 'info.arxiv.org'],
    check: (a) => has(a, /\bdelete\b/i, /\b(unsubmit|delay)\b/i),
  },
  {
    id: 'wv-arxiv-11',
    kind: 'lookup',
    task: 'For Non-English submissions, do I need to provide a multi-language abstract, if need, answer the separator between the multiple abstracts.',
    start: 'https://arxiv.org/',
    sites: ['arxiv.org', 'info.arxiv.org'],
    check: (a) => has(a, /-{5}|five\s+hyphens|five\s+dashes/i),
  },
  {
    id: 'wv-arxiv-17',
    kind: 'lookup',
    task: "Find the paper 'GPT-4 Technical Report', when was v3 submitted?",
    start: 'https://arxiv.org/',
    sites: ['arxiv.org'],
    check: (a) => has(a, /27\s+mar(ch)?\s+2023|mar(ch)?\s+27,?\s+2023|2023-03-27/i),
  },
  {
    id: 'wv-github-3',
    kind: 'lookup',
    task: 'Find out how much more package storage the Enterprise version has over Team in GitHub Pricing.',
    start: 'https://github.com/',
    sites: ['github.com'],
    check: (a) => has(a, /\b48\s*GB\b/i),
  },
  {
    id: 'wv-github-7',
    kind: 'lookup',
    task: 'Find the official GitHub repository for ALBERT and show me what files the repo changed in the most recent commit.',
    start: 'https://github.com/',
    sites: ['github.com'],
    check: (a) => has(a, /classifier_utils\.py/i, /squad_utils\.py/i),
  },
  {
    id: 'wv-github-8',
    kind: 'lookup',
    task: 'Look up the latest stable release version of Vuex and find out when it was published.',
    start: 'https://github.com/',
    sites: ['github.com'],
    check: (a) => has(a, /4\.0\.2/, /jun(e)?\s+17,?\s+2021|17\s+jun(e)?\s+2021|2021-06-17/i),
  },
  {
    id: 'wv-cambridge-0',
    kind: 'lookup',
    task: 'Look up the pronunciation and definition of the word "sustainability" on the Cambridge Dictionary.',
    start: 'https://dictionary.cambridge.org/',
    sites: ['dictionary.cambridge.org'],
    check: (a) => has(a, /səˌ?steɪ|steɪ\.nə/i, /continue\s+over\s+a\s+period\s+of\s+time|little\s+or\s+no\s+damage\s+to\s+the\s+environment/i),
  },
  {
    id: 'wv-cambridge-17',
    kind: 'lookup',
    task: 'How many meanings of "unblemished" are given in Cambridge Dictionary? Please browse the page and give the number directly.',
    start: 'https://dictionary.cambridge.org/',
    sites: ['dictionary.cambridge.org'],
    check: (a) => has(a, /\b2\b|\btwo\b/i),
  },
  {
    id: 'wv-cambridge-21',
    kind: 'lookup',
    task: 'Search for the word "ephemeral" on Cambridge Dictionary and find its translation into Spanish.',
    start: 'https://dictionary.cambridge.org/',
    sites: ['dictionary.cambridge.org'],
    check: (a) => has(a, /ef[ií]mero/i),
  },
  {
    id: 'wv-espn-15',
    kind: 'lookup',
    task: 'Check the scores of the NBA games played on December 25, 2023.',
    start: 'https://www.espn.com/',
    sites: ['espn.com'],
    check: (a) => has(a, /122/, /129/, /114/, /120/, /126/, /115/, /113/, /119/, /128/),
  },
]

// Strictly disjoint WebVoyager training tasks (never evaluated in `webvoyager` test suite)
export const WEBVOYAGER_TRAIN: Task[] = [
  {
    id: 'wv-train-arxiv-6',
    kind: 'lookup',
    task: 'How many figures and tables are in the paper "On the Sentence Embeddings from Pre-trained Language Models"?',
    start: 'https://arxiv.org/',
    sites: ['arxiv.org'],
    check: (a) => has(a, /\b2\b/, /\b8\b/),
  },
  {
    id: 'wv-train-arxiv-14',
    kind: 'lookup',
    task: "On ArXiv, how many articles have 'SimCSE' in the article and are originally announced in October 2023?",
    start: 'https://arxiv.org/',
    sites: ['arxiv.org'],
    check: (a) => has(a, /\b3\b|\bthree\b/i),
  },
  {
    id: 'wv-train-github-16',
    kind: 'lookup',
    task: "Find the GitHub Skill section and how many courses are under the 'First day on GitHub' heading.",
    start: 'https://github.com/',
    sites: ['github.com', 'skills.github.com'],
    check: (a) => has(a, /\b3\b|\bthree\b/i),
  },
  {
    id: 'wv-train-espn-11',
    kind: 'lookup',
    task: "How many NBA teams are there and list all the teams with 'New' in their name.",
    start: 'https://www.espn.com/',
    sites: ['espn.com'],
    check: (a) => has(a, /\b30\b/, /knicks/i, /pelicans/i),
  },
]

const WV50_QUOTAS: [string, string[], number][] = [
  ['ArXiv', ['arxiv.org', 'info.arxiv.org'], 14],
  ['GitHub', ['github.com', 'skills.github.com', 'docs.github.com'], 12],
  ['ESPN', ['espn.com'], 8],
  ['Huggingface', ['huggingface.co'], 9],
  ['Apple', ['apple.com', 'support.apple.com'], 5],
  ['BBC News', ['bbc.com', 'bbc.co.uk'], 2],
]

function makeGoldenMatcher(ans: string): (a: string) => boolean {
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9.]+/g, ' ').trim()
  const stop = /^(the|and|for|with|that|this|from|are|was|have|has|not|you|your|can|all|one|two|may|any|its|into|over|under|more|less)$/
  const tokens = norm(ans)
    .split(/\s+/)
    .filter((w) => w.length >= 2 && !stop.test(w))
  const unique = [...new Set(tokens)].slice(0, 6)
  return (got: string) => {
    const g = norm(got)
    if (!g || g.length < 2) return false
    if (unique.length === 0) return g.length >= 4
    const hits = unique.filter((t) => g.includes(t)).length
    return hits >= Math.max(1, Math.ceil(unique.length * 0.45))
  }
}

export function loadWebVoyager50(): Task[] {
  if (!existsSync('benchmarks/webvoyager.jsonl') || !existsSync('benchmarks/webvoyager_ref.json')) {
    return WEBVOYAGER
  }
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
  for (const [site, allowedSites, limit] of WV50_QUOTAS) {
    let added = 0
    for (const a of refs[site]?.answers ?? []) {
      if (added >= limit) break
      if (a.type !== 'golden') continue
      const item = byId.get(`${site}--${a.id}`)
      if (!item) continue
      const slug = site.toLowerCase().replace(/\s+/g, '')
      out.push({
        id: `wv50-${slug}-${a.id}`,
        kind: 'lookup',
        task: item.ques,
        start: item.web,
        sites: allowedSites,
        check: makeGoldenMatcher(String(a.ans ?? '')),
      })
      added++
    }
  }
  return out
}

export const WEBVOYAGER_50: Task[] = loadWebVoyager50()
export const WEBVOYAGER_25_TEST: Task[] = WEBVOYAGER_50.filter((_, i) => i % 2 === 1)
