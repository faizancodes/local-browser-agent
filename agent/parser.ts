// Action-line reply parser, ref mending, and loop detection for the local agent.
import type { AgentAction } from '../src/types.ts'
import type { Decision } from './loop.ts'

const unquote = (s: string): string => s.trim().replace(/^["“'](.*)["”']$/s, '$1')

const ACTION_VERBS =
  'click_at|click|fill|type|select|hover|scroll|press|navigate|back|wait|find|collect|extract|done|fail|remember|look|switch_tab|ask_user|request_takeover|table'

const SEMICOLON_SPLIT = new RegExp(`;\\s*(?=(?:${ACTION_VERBS})\\b)`, 'i')

// Splits run-on actions on one line separated only by spaces (e.g. `click e8 click e22`).
function splitRunOn(line: string): string[] {
  const out: string[] = []
  let from = 0
  for (const m of line.matchAll(/\s+(?=(?:click|fill|type|select|hover)\s+\[?(?:[a-z]*\d*e\d+|F\d+)\b|fill\s+["“])/gi)) {
    const head = line.slice(from, m.index)
    if (((head.match(/"/g) ?? []).length % 2) === 0 && /^\s*\w+\s+\S/.test(head)) {
      out.push(head)
      from = m.index! + m[0].length
    }
  }
  out.push(line.slice(from))
  return out
}

function splitSegments(text: string): string[] {
  return text
    .split('\n')
    .flatMap((l) => l.split(SEMICOLON_SPLIT))
    .flatMap(splitRunOn)
}

/** Parses compact line-based model output into structured actions. Unparseable lines are skipped. */
export function parseCompact(text: string, memory: string): Decision {
  let goal = ''
  // Normalize common model reply prefixes (`reply "..."` -> `done "..."`, `reply: click e3` -> `click e3`)
  let normalized = text
    .replace(/^(\s*)reply\s+(["“])/im, '$1done $2')
    .replace(/^\s*reply:?\s*/i, '')
    .replace(/^(\s*goal:?)\s*\n+\s*(?!(?:click|type|select|done|fail)\b)([^\n]+)/im, '$1 $2')

  const actions: AgentAction[] = []
  // `done` and `fail` capture all remaining text (supports multi-line answers)
  const finish = normalized.match(/^\s*(?:[-*]\s*)?(done|fail)\b:?\s*([\s\S]*)$/im)
  const body = finish ? normalized.slice(0, finish.index) : normalized

  for (const raw of splitSegments(body)) {
    const line = raw
      .trim()
      .replace(/^[-*\d.)\s]+(?=[a-z])/i, '')
      .replace(/^`+|`+$/g, '')
    if (!line) continue

    const m = line.match(/^(\w+):?\s*(.*)$/s)
    if (!m) continue
    const verb = m[1].toLowerCase()
    const rest = m[2].trim()
    const ref = rest.match(/^\[?(?:ref=)?([a-z]*\d*e\d+)\]?/i)?.[1] ?? ''
    const quoted = rest.match(/"((?:[^"\\]|\\.)*)"|“([^”]*)”/)
    const q = quoted ? (quoted[1] ?? quoted[2]).replace(/\\"/g, '"') : ''

    // Treat `click/select/type F7 "value"` as a form fill
    const fieldId = /^(click|select|type)$/.test(verb) ? rest.match(/^\[?(F\d+)\]?\s+["“]/i) : null

    if (verb === 'goal') {
      goal = rest
    } else if (fieldId && q) {
      actions.push({ type: 'fill', label: fieldId[1].toUpperCase(), value: q })
    } else if (verb === 'click' && ref) {
      actions.push({ type: 'click', ref, ...(/\bdouble\b/i.test(rest) ? { double: true } : {}) })
    } else if (verb === 'type' && ref) {
      actions.push({ type: 'type', ref, text: q, submit: /\benter\s*$/i.test(rest) })
    } else if (verb === 'select' && ref) {
      actions.push({ type: 'select', ref, values: [q] })
    } else if (verb === 'select' && !ref) {
      const qs = [...rest.matchAll(/"((?:[^"\\]|\\.)*)"|“([^”]*)”/g)].map((x) => (x[1] ?? x[2]).replace(/\\"/g, '"'))
      if (qs.length >= 2) actions.push({ type: 'fill', label: qs[0], value: qs[1] })
    } else if (verb === 'hover' && ref) {
      actions.push({ type: 'hover', ref })
    } else if (verb === 'scroll') {
      actions.push({ type: 'scroll', direction: /up/i.test(rest) ? 'up' : 'down', ref: ref || '' })
    } else if (verb === 'press') {
      actions.push({ type: 'press', key: rest.split(/\s/)[0] || 'Enter' })
    } else if (verb === 'navigate') {
      actions.push({ type: 'navigate', url: unquote(rest) })
    } else if (verb === 'back') {
      actions.push({ type: 'back' })
    } else if (verb === 'wait') {
      actions.push({ type: 'wait', seconds: Math.min(Number(rest) || 2, 10) })
    } else if (verb === 'find') {
      actions.push({ type: 'find', text: q || unquote(rest) })
    } else if (verb === 'collect') {
      actions.push({
        type: 'collect',
        ...(/\ball\b/i.test(rest.replace(/"[^"]*"/g, '')) ? { all: true } : {}),
        ...(q ? { filter: q } : {}),
      })
    } else if (verb === 'extract') {
      actions.push({ type: 'extract', instruction: q || unquote(rest) })
    } else if (verb === 'done') {
      actions.push({ type: 'done', success: true, summary: q || unquote(rest) })
    } else if (verb === 'fail') {
      actions.push({ type: 'done', success: false, summary: q || unquote(rest) })
    } else if (verb === 'remember') {
      memory = q || unquote(rest)
    } else if (verb === 'look') {
      actions.push({ type: 'look' })
    } else if (verb === 'fill') {
      const qs = [...rest.matchAll(/"((?:[^"\\]|\\.)*)"|“([^”]*)”/g)].map((x) => (x[1] ?? x[2]).replace(/\\"/g, '"'))
      const id = rest.match(/^\s*(F\d+)\s+["“]/i)
      if (qs.length >= 2) actions.push({ type: 'fill', label: qs[0], value: qs[1] })
      else if (id && qs.length === 1) actions.push({ type: 'fill', label: id[1].toUpperCase(), value: qs[0] })
    } else if (verb === 'table') {
      actions.push({ type: 'table', index: parseInt(rest, 10) || 0, filter: q })
    } else if (verb === 'switch_tab') {
      actions.push({ type: 'switch_tab', index: Number(rest) || 1 })
    } else if (verb === 'click_at') {
      const [x, y] = rest.match(/-?\d+(\.\d+)?/g)?.map(Number) ?? []
      if (x !== undefined && y !== undefined) {
        actions.push({ type: 'click_at', x, y, ...(/double/i.test(rest) ? { double: true } : {}) })
      }
    } else if (verb === 'ask_user') {
      actions.push({ type: 'ask_user', question: q || unquote(rest) })
    } else if (verb === 'request_takeover') {
      actions.push({ type: 'request_takeover', reason: q || unquote(rest) })
    }
  }

  if (finish) {
    actions.push({ type: 'done', success: finish[1].toLowerCase() === 'done', summary: unquote(finish[2].trim()) })
  }
  if (!actions.length) {
    actions.push({ type: 'wait', seconds: 1 })
  }
  // Cap to 6 actions per step (prevent runaway decodes from queuing dozens of sequential clicks)
  const capped = actions.length > 6 ? [...actions.slice(0, 5), actions[actions.length - 1]] : actions
  return { goal: goal || '(no goal given)', actions: capped, memory, raw: text }
}

/** Mends a garbled ref (e.g. `f4e97` -> `e97`) when only its trailing ref exists on the page. */
export function mendRefs(decision: Decision, targets: Map<string, unknown>): Decision {
  for (const action of decision.actions as { ref?: string }[]) {
    if (!action.ref || targets.has(action.ref)) continue
    const tail = action.ref.match(/e\d+$/)?.[0]
    if (tail && targets.has(tail)) action.ref = tail
  }
  return decision
}

/** True when the last 3 steps repeated identically or the last 4 alternated between 2 steps. */
export function looping(history: string[]): boolean {
  const last = history.slice(-4).map((h) => h.replace(/^Step \d+: /, '').split(' → ')[1] ?? h)
  const [a, b, c, d] = last.length === 4 ? last : ['', ...last]
  return (last.length >= 3 && b === c && c === d) || (last.length === 4 && a === c && b === d && a !== b)
}
