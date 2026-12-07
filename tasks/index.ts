// Central benchmark suite registry. Add new suites here to expose them to `npm run bench` and `npm run summary`.
import { FORMS } from './forms.ts'
import { LOOKUPS1 } from './lookups1.ts'
import { LOOKUPS2 } from './lookups2.ts'
import type { Task } from './types.ts'
import { WIDGETS1 } from './widgets1.ts'
import { WIDGETS2 } from './widgets2.ts'
import { WIDGETS3 } from './widgets3.ts'
import { WIDGETS4 } from './widgets4.ts'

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

const TASKS_BY_ID = new Map<string, Task>(ALL_TASKS.map((t) => [t.id, t]))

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

export const SUITES: Record<string, Task[]> = {
  ...Object.fromEntries(SUITE_LIST.map((s) => [s.name, s.tasks])),
  dev: DEV_TASKS,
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
