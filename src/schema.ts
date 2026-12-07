import { config } from './config.ts'
import type { AgentAction } from './types.ts'

// The agent's reply each step, as a strict JSON schema (OpenAI structured output). The fields
// follow browser-use: how the last step went, what to remember, the next goal, then 1 to 4 actions.

const obj = (type: string, props: Record<string, unknown> = {}) => ({
  type: 'object',
  additionalProperties: false,
  required: ['type', ...Object.keys(props)],
  properties: { type: { type: 'string', enum: [type] }, ...props },
})
const str = (description?: string) => ({ type: 'string', ...(description ? { description } : {}) })

const ACTION = {
  anyOf: [
    obj('navigate', { url: str('A full address on an allowed site') }),
    obj('click', { ref: str('An element ref from the latest page, like e12'), double: { type: 'boolean', description: 'Double-click' } }),
    obj('click_at', {
      x: { type: 'number', description: 'Pixels from the left of the latest screenshot' },
      y: { type: 'number', description: 'Pixels from the top of the latest screenshot' },
      double: { type: 'boolean', description: 'Double-click' },
    }),
    obj('drag', { ref: str('The element to drag'), to_ref: str('The element to drop it on') }),
    obj('type', { ref: str(), text: str(), submit: { type: 'boolean', description: 'Press Enter after typing' } }),
    obj('select', { ref: str(), values: { type: 'array', items: str() } }),
    obj('press', { key: str('A key like Enter, Escape, Tab, ArrowDown') }),
    obj('scroll', { direction: { type: 'string', enum: ['up', 'down'] }, ref: str('Empty to scroll the page; a ref inside a scrollable panel to scroll that panel') }),
    obj('hover', { ref: str() }),
    obj('back'),
    obj('switch_tab', { index: { type: 'integer', description: 'Tab number, from 1' } }),
    obj('wait', { seconds: { type: 'number' } }),
    obj('extract', { instruction: str('What to read from this page into the results') }),
    obj('look'),
    obj('upload', { ref: str('The file input, or the button that opens the file picker'), file: str('The name of one of the files in <files>') }),
    obj('find', { text: str('Words to look for anywhere on the page, including what the element list leaves out on a long page') }),
    obj('collect'),
    // the site's API, when the agent may use it
    ...(config.network
      ? [
          obj('inspect_request', { id: { type: 'integer', description: 'The number of a request in <network>' }, part: { type: 'string', enum: ['response', 'request'] } }),
          obj('request', {
            method: { type: 'string', enum: ['GET', 'POST'], description: 'POST only for a GraphQL query' },
            url: str('A full address, or a path on the current site, like one in <network>'),
            body: str('For a GraphQL query, the JSON body ({"query": …, "variables": …}); empty otherwise. Reads only: changes go through the page'),
          }),
        ]
      : []),
    obj('ask_user', { question: str() }),
    obj('request_takeover', { reason: str() }),
    obj('done', { success: { type: 'boolean' }, summary: str('The takeaway for the user in 1 to 3 sentences: the answer or outcome with the facts the task asked for, how many, anything notable. Not a copy of a list of items or links (those go in data or the table)'), data: str('Information the task asked to collect, as JSON text (an array of objects for a list); empty when there is none') }),
  ],
}

// The order matters for speed: the reply streams in field by field, and the actions start running as
// soon as they're written, while the memory (last) is still being generated.
export const STEP_SCHEMA = {
  type: 'json_schema' as const,
  name: 'browser_step',
  strict: true as const,
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['next_goal', 'needs_approval', 'actions', 'memory'],
    properties: {
      next_goal: str('The immediate goal of these actions, in one short sentence'),
      needs_approval: { type: 'boolean', description: 'These actions submit, send, pay, buy, delete, publish or confirm something' },
      actions: { type: 'array', items: ACTION, minItems: 1, maxItems: 6 },
      memory: str('What to remember for later steps, in at most two short sentences: progress, facts found, what is left'),
    },
  },
}

export interface StepReply {
  memory: string
  next_goal: string
  needs_approval: boolean
  actions: AgentAction[]
}

export const EXTRACT_SCHEMA = {
  type: 'json_schema' as const,
  name: 'extract',
  strict: true as const,
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['found', 'json'],
    properties: {
      found: { type: 'boolean' },
      json: str('What was asked for, as JSON text (an object, or an array of objects for a list)'),
    },
  },
}
