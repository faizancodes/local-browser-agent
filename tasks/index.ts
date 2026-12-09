// Central benchmark suite registry. Add new suites here to expose them to `npm run bench` and `npm run summary`.
import { FORMS } from './forms.ts'
import { LOOKUPS1 } from './lookups1.ts'
import { LOOKUPS2 } from './lookups2.ts'
import type { Task } from './types.ts'
import { WIDGETS1 } from './widgets1.ts'
import { WIDGETS2 } from './widgets2.ts'
import { WIDGETS3 } from './widgets3.ts'
import { WIDGETS4 } from './widgets4.ts'
import { WEBVOYAGER, WEBVOYAGER_25_TEST, WEBVOYAGER_50, WEBVOYAGER_TRAIN } from './webvoyager.ts'

export interface SuiteInfo {
  name: string
  description: string
  tasks: Task[]
}

export const SUITE_LIST: SuiteInfo[] = [
  { name: 'lookups1', description: '20 multi-fact information lookups (14 non-English sites)', tasks: LOOKUPS1 },
  { name: 'lookups2', description: '20 multi-fact information lookups (13 non-English sites)', tasks: LOOKUPS2 },
  { name: 'widgets1', description: '12 JS select, combobox, multiselect & tag widgets', tasks: WIDGETS1 },
  { name: 'widgets2', description: '12 JS widget docs & iframe demos (shadow DOM, iframes)', tasks: WIDGETS2 },
  { name: 'widgets3', description: '11 web-component & framework widget docs', tasks: WIDGETS3 },
  { name: 'widgets4', description: '10 complex web-component, shadow-DOM & iframe widgets', tasks: WIDGETS4 },
  { name: 'forms', description: '25 multi-field public web forms & calculators', tasks: FORMS },
]

export const ALL_TASKS: Task[] = SUITE_LIST.flatMap((s) => s.tasks)

const TASKS_BY_ID = new Map<string, Task>([...ALL_TASKS, ...WEBVOYAGER, ...WEBVOYAGER_TRAIN, ...WEBVOYAGER_50].map((t) => [t.id, t]))

// 12-task Dev split (6 widgets + 6 lookups) for fast steering & LoRA hill-climbing without touching the rest
const DEV_TASK_IDS = [
  'h30-multiselect-dropdown',
  'h24-shoelace-select',
  'h24-virtual-select',
  'h24-mantine-multiselect',
  'h26-bits-select',
  'h30-salt-dropdown',
  'h18-lilypond-authors',
  'h19-weechat-history',
  'h18-aberdeen-history',
  'h18-metie-history',
  'h19-krita-history',
  'h19-roe-history',
]

export const DEV_TASKS: Task[] = DEV_TASK_IDS.map((id) => TASKS_BY_ID.get(id)).filter((t): t is Task => Boolean(t))

// Locked 16-task Held-Out Test split (strictly disjoint from dev; never tune or harvest from these)
// 4 general forms + 8 unseen modern widget frameworks + 4 unseen lookups
const TEST_TASK_IDS = [
  't2-bonigarcia-web-form',
  't2-httpbin-pizza',
  't2-qavbox-signup',
  't2-blazedemo-purchase',
  'h24-primeng-multiselect',
  'h24-softui-choices',
  'h26-preline-select',
  'h26-devextreme-tagbox',
  'h30-porsche-multiselect',
  'h30-material-select',
  'h31-spectrum-picker',
  'h31-calcite-combobox',
  'h18-naoj-history',
  'h18-bnc-cronologia',
  'h19-ncl-history',
  'h19-orst-history',
]

export const TEST_TASKS: Task[] = TEST_TASK_IDS.map((id) => TASKS_BY_ID.get(id)).filter((t): t is Task => Boolean(t))

// Disjoint Train split (all remaining tasks not in dev or test — safe for harvesting/SFT without leakage)
const HELD_IDS = new Set([...DEV_TASK_IDS, ...TEST_TASK_IDS])
export const TRAIN_TASKS: Task[] = ALL_TASKS.filter((t) => !HELD_IDS.has(t.id))

export const SUITES: Record<string, Task[]> = {
  ...Object.fromEntries(SUITE_LIST.map((s) => [s.name, s.tasks])),
  train: TRAIN_TASKS,
  dev: DEV_TASKS,
  test: TEST_TASKS,
  webvoyager: WEBVOYAGER,
  webvoyager50: WEBVOYAGER_50,
  'wv25-test': WEBVOYAGER_25_TEST,
  'wv-train': WEBVOYAGER_TRAIN,
}

export function getTask(id: string): Task | undefined {
  return TASKS_BY_ID.get(id)
}

/**
 * Resolves a suite name (`lookups1`, `all`, etc.) or comma-separated list of task IDs / suite names
 * into an ordered, deduplicated list of tasks.
 */
export function resolveTasks(spec: string): Task[] {
  if (spec === 'all') return ALL_TASKS
  if (SUITES[spec]) return SUITES[spec]

  const out: Task[] = []
  const seen = new Set<string>()
  for (const raw of spec.split(',')) {
    const token = raw.trim()
    if (!token) continue
    if (token === 'all') {
      for (const t of ALL_TASKS) if (!seen.has(t.id)) seen.add(t.id), out.push(t)
      continue
    }
    if (SUITES[token]) {
      for (const t of SUITES[token]) if (!seen.has(t.id)) seen.add(t.id), out.push(t)
      continue
    }
    const task = TASKS_BY_ID.get(token)
    if (!task) {
      throw new Error(`Unknown task or suite "${token}". Available suites: ${Object.keys(SUITES).join(', ')}, all`)
    }
    if (!seen.has(task.id)) {
      seen.add(task.id)
      out.push(task)
    }
  }
  return out
}
