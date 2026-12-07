import type { Page } from 'playwright'

// One benchmark task: what to do, where to start, the sites the browser may open, and a check that reads the
// answer (lookups) or the page's real state after the run (forms), never the model's own claim.
export interface Task {
  id: string
  kind: 'lookup' | 'form' | 'list' | 'search'
  task: string
  start: string
  sites: string[]
  maxSteps?: number
  check: (answer: string, page: Page) => Promise<boolean> | boolean
}
