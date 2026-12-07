// The actions the agent can take and the record of each one as it ran.

// What the agent can do in one action; `ref` is an element from the page snapshot ("e12")
export type AgentAction =
  | { type: 'navigate'; url: string }
  | { type: 'click'; ref: string; double?: boolean }
  | { type: 'click_at'; x: number; y: number; double?: boolean } // a point on the latest screenshot (canvas, maps, charts)
  | { type: 'drag'; ref: string; to_ref: string }
  | { type: 'type'; ref: string; text: string; submit: boolean }
  | { type: 'select'; ref: string; values: string[] }
  | { type: 'press'; key: string }
  | { type: 'scroll'; direction: 'up' | 'down'; ref?: string } // with a ref: the panel that holds it
  | { type: 'hover'; ref: string }
  | { type: 'back' }
  | { type: 'switch_tab'; index: number }
  | { type: 'wait'; seconds: number }
  | { type: 'extract'; instruction: string }
  | { type: 'look' } // a screenshot with the next step
  | { type: 'find'; text: string } // lines of the whole page (not only what's shown) that have these words
  | { type: 'upload'; ref: string; file: string } // one of the run's files into a file input
  | { type: 'collect'; all?: boolean; filter?: string } // every matching item on this page into the run's results
  | { type: 'fill'; label: string; value: string } // set a form field by label or F-number
  | { type: 'table'; index: number; filter?: string } // list or read a page's data tables
  | { type: 'inspect_request'; id: number; part: 'response' | 'request' } // one of the site's API calls, read
  | { type: 'request'; method: 'GET' | 'POST' | 'PUT' | 'PATCH' | 'DELETE'; url: string; body: string } // an API call made from inside the page
  | { type: 'ask_user'; question: string }
  | { type: 'request_takeover'; reason: string }
  | { type: 'done'; success: boolean; summary: string; data?: string }

// The element an action touched, by its role, name and position. An element with no accessible name
// (a custom dropdown's list item) is told apart by its visible text instead.
export interface ElementTarget {
  role: string
  name: string
  nth: number // among elements with this role and name (or text), in page order
  text?: string // its own short text, when it has no name
}

// An action as it ran: the element it touched and the outcome
export interface ActionRecord {
  action: AgentAction
  target?: ElementTarget
  toTarget?: ElementTarget // a drag's drop target
  ok: boolean
  error?: string
  note?: string // what it did ("Opened example.com")
}
