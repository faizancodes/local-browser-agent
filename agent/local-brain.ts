// Local browser agent brain: one growing conversation per task with compressed page views,
// a code-driven form layer, background HTTP site search, a dedicated lookup page reader,
// and guards for small-model failure modes.
import { config } from '../src/config.ts'
import { INSTRUCTIONS } from '../src/prompt.ts'
import { closeConsent } from './consent.ts'
import { siteSearch, type Passage } from './crawl.ts'
import { boxState, capped, executor, TABLES } from './exec.ts'
import { fields, fieldsView } from './form.ts'
import { chat, type ChatMessage } from './llm.ts'
import type { Brain, Obs, Usage } from './loop.ts'
import { looping, mendRefs, parseCompact } from './parser.ts'
import { hasTooFewYears, HEDGE_PATTERN, isQuestion, PLAN_PATTERN, readPageForAnswer, type ReaderState } from './reader.ts'
import { collect, relevant } from './tools.ts'
import {
  bestLines,
  bestRows,
  closedLabel,
  focusView,
  HIDDEN_TEXT,
  namesView,
  ocrFind,
  resolveName,
  withRowContext,
  words,
} from './view.ts'

export interface LocalBrainOptions {
  name?: string
  model?: string
  server?: string
  focusBudget?: number
  maxTokens?: number
  snapChars?: number
}

const MAX_CONVERSATION_CHARS = 40_000
const DEFAULT_FOCUS_BUDGET = 6_000
const DEFAULT_MAX_TOKENS = 600

// Stop sequences matched as exact token prefixes the model emits when hallucinating the next turn.
const STOP_WORDS = [
  '<page',
  '<pass',
  '<last_step',
  '<check',
  '<section',
  '</page',
  '<tables',
  '<table_',
  '<warning',
  '<extract',
]

// Read every row of a data table (up to 400k chars) before ranking so later rows compete fairly.
const TABLES_ALL = TABLES.replace('> 7000', '> 400000')

const REPLY_FORMAT = `Reply with 1 to 6 action lines and nothing else: no goal line, no explanation. Write each action on its own line:
click "Poetry"          (a link by its name, as the page lists it; click "Add to basket" near "Soumission" when several share a name)
click e12               (an element with a ref: a button, a field, a box)
type e5 "text"          (type e5 "text" enter to press Enter after typing)
select e7 "option"
press Escape
scroll down             (scroll up; scroll e9 down to scroll a panel)
hover e3
navigate https://...
back
switch_tab 2
wait 2
click_at 640 300        (a point on the latest screenshot)
look
find "words"
extract "what to read"
collect                 (every item of the page's main list; collect all for every page of it)
ask_user "question"
request_takeover "why"
done "the summary: the answer with the facts the task asked for"     (done with no actions before it in the same reply unless they don't change what you report)
fail "why it can't be done"`

const CONVERSATION_NOTE =
  '\n\n<conversation>This is one conversation: the first message is the task and the first page, each later message is what your last actions did and the page now, and your own earlier replies are your history. In a page, links are listed by name on "links:" lines (separated by ·) without refs: click a link by its name. When the page is the same as in the last message, only the lines that changed are shown; the rest is as it was.</conversation>'

const LABEL_RULE =
  '\n\n<labels>When the task names a field, section or label (often in quotes), the answer is what that exact label shows: find it on the page and, if it is collapsed or behind a tab, open it before answering. A heading or summary elsewhere on the page that looks similar is not the answer.</labels>'

const EXEC_NOTE =
  '\n\n<more_actions>fill "Label" "value"  sets the field with that label, whatever its kind (text, a date, a dropdown, a radio or checkbox group; for several boxes give "A, B"): fill a form this way, one fill line per field, all in one reply, then submit; never open a date picker or a dropdown by clicking: fill "Date of Birth" "15 March 1995" sets it\ntable               lists the page\'s data tables; table 2 reads every row of the second one; table 2 "Norway" only its rows that have that word (read a table this way, not by scrolling)\ncollect "Mark Twain"  collects only the items on the page that mention that\nselect e7 "option"  works on any dropdown, a native one or a custom one: give the option\'s text\n</more_actions>'

const SYSTEM_PROMPT =
  INSTRUCTIONS.replace(/Reply with your next goal[^<]*/, 'Reply as <reply_format> says.\n').replace(
    '</rules>',
    `</rules>\n\n<reply_format>\n${REPLY_FORMAT}\n</reply_format>`,
  ) +
  CONVERSATION_NOTE +
  LABEL_RULE +
  EXEC_NOTE

const ACTION_LINE_PATTERN = /^\s*(click|fill|type|select|press|navigate|back|scroll|collect|table|find|look)\b/im

interface PreCrawl {
  task: string
  early: Promise<Passage[]>
  giveSeed: (links: { href: string; text: string }[]) => void
}

interface TaskState {
  messages: ChatMessage[]
  lastUrl: string
  lastLines: Set<string>
  moved: boolean
  collectAll: boolean
  collectFilter: string
  pendingNotes: string[]
  seenLines: Set<string>
  checked: boolean
  acted: boolean
  refusals: number
  hedges: number
  plans: number
  shorts: number
  boxOwed: boolean
  boxBacks: number
  formShown: string
  translated: string
  laterCrawl: Promise<Passage[]> | null
  shownPassages: Set<string>
  openedLabels: Set<string>
  listedTables: Set<string>
  passagedUrls: Set<string>
  parasShown: Map<string, Set<string>>
  anchoredUrls: Set<string>
  lastSig: string
  reader: ReaderState
}

function createTaskState(): TaskState {
  return {
    messages: [],
    lastUrl: '',
    lastLines: new Set(),
    moved: false,
    collectAll: false,
    collectFilter: '',
    pendingNotes: [],
    seenLines: new Set(),
    checked: false,
    acted: false,
    refusals: 0,
    hedges: 0,
    plans: 0,
    shorts: 0,
    boxOwed: false,
    boxBacks: 0,
    formShown: '',
    translated: '',
    laterCrawl: null,
    shownPassages: new Set(),
    openedLabels: new Set(),
    listedTables: new Set(),
    passagedUrls: new Set(),
    parasShown: new Map(),
    anchoredUrls: new Set(),
    lastSig: '',
    reader: { readPages: new Set(), wholeRead: false },
  }
}

export function localChatBrain(opts: LocalBrainOptions = {}): Brain {
  const model = opts.model ?? config.localModel
  const server = opts.server
  const focusBudget = opts.focusBudget ?? DEFAULT_FOCUS_BUDGET
  const maxTokens = opts.maxTokens ?? DEFAULT_MAX_TOKENS
  const exec = executor({ snapChars: opts.snapChars })

  let state = createTaskState()
  let preCrawl: PreCrawl | null = null

  const replyOpts = { model, server, maxTokens, stop: STOP_WORDS }

  const makeTranslator = (task: string, usage: Usage) => (lang: string) =>
    chat(
      { model, server, maxTokens: 120 },
      [
        {
          role: 'user',
          content: `Translate the key words of this question into ${new Intl.DisplayNames(['en'], { type: 'language' }).of(lang) ?? lang}, as a page in that language would write them (names in its script too). Reply with only the translated words, separated by spaces.\n\n${task}`,
        },
      ],
      usage,
    ).then((w) => (state.translated = w))

  async function enrichWithCheckboxStates(o: Obs, view: string): Promise<string> {
    if (!/checkbox "/.test(view)) return view
    const out: string[] = []
    for (const line of view.split('\n')) {
      const ref = /checkbox "/.test(line)
        ? (line.match(/\b(f?\d*e\d+)\b\s*$/)?.[1] ?? line.match(/\[ref=(\w+)\]/)?.[1])
        : undefined
      const st = ref ? await boxState(o.session, ref) : ''
      out.push(st && st !== 'unknown' ? `${line} (${st === 'on' ? 'ticked' : st === 'half' ? 'partly ticked' : 'not ticked'})` : line)
    }
    return out.join('\n')
  }

  async function appendDataTables(o: Obs, page: string): Promise<string> {
    if (state.listedTables.has(o.url)) return page
    if (o.step !== 1) state.listedTables.add(o.url)

    const list = String(await capped(o.session.page.evaluate(`${TABLES}(0, '')`)).catch(() => ''))
    const kept = list
      .split('\n')
      .filter((l) => /^table \d/.test(l) && !/: [0-4] rows;|columns: (show |hide )?vte\b/.test(l))
      .slice(0, 8)
    if (!kept.length) return page

    let result =
      page +
      `\n<tables>This page has data tables; table N reads one whole, table N "word" only its rows with that word:\n${kept.join('\n')}</tables>`

    const want = new Set(words(o.task).filter((w) => w.length > 3))
    let best = { score: 1, n: 0, text: '' }
    for (const line of kept) {
      const n = Number(line.match(/^table (\d+)/)![1])
      const text = String(await capped(o.session.page.evaluate(`${TABLES_ALL}(${n}, '')`)).catch(() => ''))
      const score = new Set(words(text).filter((w) => want.has(w))).size
      if (score > best.score) best = { score, n, text }
    }
    if (best.n) {
      const [head, ...rows] = best.text.split('\n')
      const body = best.text.length <= 4500 ? rows : bestRows(rows, o.task, 15)
      result += `\n<table_rows>${head.replace(/:$/, '')}${body.length < rows.length ? `, the ${body.length} rows that best match the task (table ${best.n} "word" finds others)` : ''}:\n${body.join('\n')}</table_rows>`
    }
    return result
  }

  async function appendPassagesAndHidden(o: Obs, view: string, page: string): Promise<string> {
    let result = page
    if (!state.passagedUrls.has(o.url) && o.step !== 1) {
      state.passagedUrls.add(o.url)
      const text = String(await capped(o.session.page.evaluate(() => document.body.innerText)).catch(() => ''))
      if (text.length > 1.5 * view.length && text.length > 4000) {
        const all = text
          .split(/\n+/)
          .map((p) => p.trim())
          .filter(Boolean)
        const paras = all.map((p, i) => (p.length < 60 ? all.slice(i, i + 4).join(' · ') : p)).filter((p) => p.length > 8)
        const shown = view.toLowerCase()
        const hits = bestLines(
          paras.filter((p) => !shown.includes(p.slice(0, 60).toLowerCase())),
          `${o.task} ${state.translated}`,
          3,
        )
        if (hits.length) {
          result += `\n<passages>The page's full text is long (${Math.round(text.length / 1000)}k characters); these paragraphs not shown above best match the task:\n${hits.map((h) => h.slice(0, 450)).join('\n')}</passages>`
        }
        state.parasShown.set(o.url, new Set(hits))
      }
      const hidden = (await capped(o.session.page.evaluate(HIDDEN_TEXT)).catch(() => [])) as string[]
      const hiddenHits = bestLines(
        hidden.filter((p) => !text.includes(p.slice(0, 80))),
        `${o.task} ${state.translated}`,
        3,
      )
      if (hiddenHits.length) {
        result += `\n<hidden_text>The page also holds text it doesn't show (closed tabs or sections); its paragraphs that best match the task:\n${hiddenHits.map((h) => h.slice(0, 450)).join('\n')}</hidden_text>`
      }
    } else if (isQuestion(o.task) && /"type":"(scroll|find)"/.test(state.lastSig)) {
      const text = String(await capped(o.session.page.evaluate(() => document.body.innerText)).catch(() => ''))
      const all = text
        .split(/\n+/)
        .map((p) => p.trim())
        .filter(Boolean)
      const paras = all.map((p, i) => (p.length < 60 ? all.slice(i, i + 4).join(' · ') : p)).filter((p) => p.length > 8)
      const had = state.parasShown.get(o.url) ?? new Set<string>()
      const shown = view.toLowerCase()
      const hits = bestLines(
        paras.filter((p) => !had.has(p) && !shown.includes(p.slice(0, 60).toLowerCase())),
        `${o.task} ${state.translated}`,
        5,
      )
      for (const h of hits) had.add(h)
      state.parasShown.set(o.url, had)
      if (hits.length) {
        result += `\n<passages>More of this page's text that best matches the task, not shown before:\n${hits.map((h) => h.slice(0, 450)).join('\n')}</passages>`
      }
    }
    return result
  }

  async function appendAnchorSection(o: Obs, page: string): Promise<string> {
    const frag = o.url.split('#')[1]
    if (!frag || state.anchoredUrls.has(o.url)) return page
    state.anchoredUrls.add(o.url)
    const sec = String(
      await capped(
        o.session.page.evaluate((id) => {
          const el = document.getElementById(decodeURIComponent(id)) ?? document.getElementsByName(decodeURIComponent(id))[0]
          if (!el) return ''
          const box = el.closest('dl, section, li, tr') ?? el.parentElement
          return ((box as HTMLElement | null)?.innerText ?? '').trim().slice(0, 2000)
        }, frag),
      ).catch(() => ''),
    )
    return sec ? `${page}\n<section id="${frag}">The part of the page the address points to:\n${sec}</section>` : page
  }

  async function appendFormFields(o: Obs, page: string): Promise<string> {
    const fs = (await capped(fields(o.session.page)).catch(() => [])).filter((f) => f.kind !== 'file')
    const view = fs.length >= 2 ? fieldsView(fs.slice(0, 40)) : ''
    let result = page
    if (view && view !== state.formShown) {
      result += `\n<form>The page's form fields (set each with fill "its label" "value", or fill "F3" "value"; a radio or select takes one of its choices, a checkbox yes or no, a slider a number, a date any date):\n${view}</form>`
    }
    state.formShown = view
    return result
  }

  async function collectCrawlPassages(o: Obs, usage: Usage): Promise<string> {
    if (o.step === 1 && isQuestion(o.task)) {
      const seed = (await capped(
        o.session.page.evaluate(() =>
          [...document.links].slice(0, 400).map((a) => ({ href: a.href, text: (a.textContent ?? '').trim().slice(0, 80) })),
        ),
      ).catch(() => [])) as { href: string; text: string }[]

      let passages: Passage[]
      if (preCrawl && preCrawl.task === o.task) {
        preCrawl.giveSeed(seed)
        passages = await preCrawl.early
        preCrawl = null
      } else {
        let resolveEarly!: (v: Passage[]) => void
        const early = new Promise<Passage[]>((r) => (resolveEarly = r))
        state.laterCrawl = siteSearch(o.start, o.sites, o.task, {
          k: 8,
          seed,
          translate: makeTranslator(o.task, usage),
          budget: 20_000,
          max: 80,
          early: { at: 6000, then: resolveEarly },
        }).catch(() => [])
        passages = await Promise.race([early, state.laterCrawl])
      }

      for (const p of passages) {
        state.shownPassages.add(p.text)
        for (const l of p.text.split(' · ')) if (l.trim().length > 2) state.seenLines.add(l.trim())
      }
      if (passages.length) {
        return `<site_search>Code searched the site's pages for the task; the passages that best match it, each with its page's address (they may not hold the answer; navigate to an address to read the page around a passage):\n${passages.map((p) => `[${p.url}] ${p.text.slice(0, 400)}`).join('\n')}</site_search>`
      }
    }
    return ''
  }

  async function checkBackgroundCrawl(o: Obs, page: string): Promise<string> {
    if (!state.laterCrawl || o.step <= 1) return page
    const done = await Promise.race([state.laterCrawl, new Promise<null>((r) => setTimeout(() => r(null), 0))])
    if (!done) return page
    state.laterCrawl = null
    const fresh = done.filter((q) => !state.shownPassages.has(q.text)).slice(0, 5)
    for (const q of fresh) {
      for (const l of q.text.split(' · ')) if (l.trim().length > 2) state.seenLines.add(l.trim())
    }
    if (!fresh.length) return page
    return `${page}\n<site_search>The site search read more pages; its best passages not shown before, each with its page's address:\n${fresh.map((q) => `[${q.url}] ${q.text.slice(0, 400)}`).join('\n')}</site_search>`
  }

  async function guardDoneReply(o: Obs, text: string, usage: Usage): Promise<{ text: string; refused: string }> {
    let refused = ''
    if (!/^\s*done\s/im.test(text)) return { text, refused }

    // A done after actions in the same reply waits until those actions have run.
    if (ACTION_LINE_PATTERN.test(text)) {
      return {
        text: text.replace(/^\s*done\s[\s\S]*$/im, ''),
        refused: 'Your done waits until you have seen what these actions did.',
      }
    }

    const answer = text.match(/^\s*done\s+(.*)$/im)![1]
    const claimsChange =
      !state.acted &&
      /\b(fill|set|select|tick|add|edit|submit|enter|type|choose|expand|delete|remove|click)\b/i.test(o.task) &&
      /\b(set|filled|selected|ticked|checked|clicked|submitted|added|edited|changed|entered|typed)\b/i.test(answer)
    const closed = closedLabel(o.task, o.page)
    const refuseNoAction = claimsChange && state.refusals < 2

    let checkMsg = ''
    let checkingAnswer = ''

    if (refuseNoAction) {
      state.refusals++
      checkMsg =
        '<check>Nothing has been done on the page yet: no click, type or select has run in this task. Do what the task asks first, then finish.</check>'
    } else if (closed && !state.openedLabels.has(closed.ref)) {
      state.openedLabels.add(closed.ref)
      checkMsg = `<check>"${closed.name}", the label the task names, is closed on the page, so what it says isn't shown. Open it first: click ${closed.ref}.</check>`
    } else if (isQuestion(o.task) && HEDGE_PATTERN.test(answer) && state.hedges < 1 && o.step < o.maxSteps - 2) {
      state.hedges++
      checkMsg =
        '<check>Your answer says a fact the task asks for is missing. Look for it before you finish: further down this page, a section or tab to open, or another page of this site. Finish once you have every fact, or once you have looked and the site does not give it.</check>'
    } else if (state.boxOwed && state.boxBacks < 2 && o.step < o.maxSteps - 1) {
      state.boxBacks++
      checkMsg =
        '<check>Not every box is set: a click in a box was refused or a fill could not set it, and no fill has set it since (see the last results). Set each box the task names with fill "F…" "value" (the F numbers are in the page\'s form fields), then finish.</check>'
    } else if (isQuestion(o.task) && PLAN_PATTERN.test(answer) && state.plans < 2 && o.step < o.maxSteps - 1) {
      state.plans++
      checkMsg = '<check>That is a plan, not an answer. Do it now, and finish only with the facts the task asks for.</check>'
    } else if (isQuestion(o.task) && hasTooFewYears(o.task, answer) && state.shorts < 1 && o.step < o.maxSteps - 2) {
      state.shorts++
      checkMsg =
        '<check>The task asks for more years or dates than your answer gives. Find the missing ones (further down this page, or on another page of this site) and finish with every fact.</check>'
    } else if (!state.checked && isQuestion(o.task) && !o.session.collected.length) {
      state.checked = true
    } else if (!state.checked) {
      state.checked = true
      checkingAnswer = answer
      const rows = [...new Set(o.session.collected.map((r) => JSON.stringify(r).slice(0, 400)))]
      const items = rows.length
        ? `\nThe collected items that best match the task (${rows.length} collected in all):\n${bestLines(rows, o.task, 20).filter((l) => rows.includes(l)).join('\n')}`
        : ''
      checkMsg = `<check>Before you finish: these are the lines of the pages you saw this task that best match your answer. Check every fact in your answer against them, word for word: the right person, row, column, date (born or died); for a list, that it has every item the task asks for and no others. Reply just ok if they support it, a corrected done line if they don't, or actions to find what is missing.\n${bestLines([...state.seenLines], `${answer} ${o.task}`, 14).join('\n')}${items}</check>`
    }

    let updated = text
    if (checkMsg) {
      state.messages.push({ role: 'user', content: checkMsg })
      updated = await chat(replyOpts, state.messages, usage)
      state.messages.push({ role: 'assistant', content: updated })
      if (checkingAnswer && /^\W*ok\W*$/i.test(updated)) {
        updated = `done ${checkingAnswer}`
        state.messages[state.messages.length - 1].content = updated
      }
    }
    if (refuseNoAction && /^\s*done\s/im.test(updated) && !ACTION_LINE_PATTERN.test(updated)) {
      updated = updated.replace(/^\s*done\s.*$/gim, '')
      refused = 'Your done was not accepted: nothing has been done on the page yet.'
    }
    return { text: updated, refused }
  }

  return {
    name: opts.name ?? `local-${model.split('/').pop()}`,
    snapChars: opts.snapChars,

    begin(task, usage) {
      state = createTaskState()
      preCrawl = null
      if (!isQuestion(task.task)) return

      let giveSeed!: (links: { href: string; text: string }[]) => void
      const seedLater = new Promise<{ href: string; text: string }[]>((r) => (giveSeed = r))
      let resolveEarly!: (v: Passage[]) => void
      const early = new Promise<Passage[]>((r) => (resolveEarly = r))

      state.laterCrawl = siteSearch(task.start, task.sites, task.task, {
        k: 8,
        translate: makeTranslator(task.task, usage),
        seedLater,
        budget: 20_000,
        max: 80,
        early: { at: 4000, then: resolveEarly },
      }).catch(() => [])
      preCrawl = { task: task.task, early: Promise.race([early, state.laterCrawl]), giveSeed }
    },

    async decide(o: Obs, usage: Usage) {
      exec.remember(o.session.targets)
      if (o.step === 1 && state.messages.length > 0) {
        // Guard against decide() called without begin()
        state = createTaskState()
      }

      const full = await enrichWithCheckboxStates(o, namesView(o.page))
      if (o.lastResults) {
        state.boxOwed =
          /Not done: that is the box F\d+|Couldn't set F\d+/.test(o.lastResults) ||
          (state.boxOwed && !/→ now F\d+/.test(o.lastResults))
      }
      for (const l of `${full}\n${o.lastResults ?? ''}`.split('\n')) {
        if (l.trim().length > 2) state.seenLines.add(l.trim())
      }

      const lastAssistant = state.messages.at(-1)?.role === 'assistant' ? state.messages.at(-1)!.content : ''
      const view = focusView(full, `${o.task} ${lastAssistant}`, focusBudget)
      const lines = view.split('\n')
      const header = `<page url="${o.url}" title="${o.title}"${o.shot ? '' : ' screenshot="none"'}>`
      let page = `${header}\n${o.hiddenAbove ? `(${o.hiddenAbove} more lines above; scroll up to see them)\n` : ''}${view}${o.hiddenBelow ? `\n(${o.hiddenBelow} more lines below; scroll down to see them)` : ''}\n</page>`

      if (o.step > 1 && o.url === state.lastUrl) {
        const changed = withRowContext(lines, state.lastLines)
        if (changed.length < lines.length * 0.5) {
          page = `${header} (the same page: ${changed.length ? 'only the lines that changed' : 'nothing changed'}; ${lines.length - changed.length} lines are as before)\n${changed.join('\n')}\n</page>`
        }
      }

      page = await appendDataTables(o, page)
      page = await appendPassagesAndHidden(o, view, page)
      page = await appendAnchorSection(o, page)
      page = await appendFormFields(o, page)

      state.moved = o.url !== state.lastUrl || lines.filter((l) => !state.lastLines.has(l)).length > 3
      state.lastUrl = o.url
      state.lastLines = new Set(lines)

      const foundPassages = await collectCrawlPassages(o, usage)
      page = await checkBackgroundCrawl(o, page)

      // Dedicated reader shortcut for lookup tasks on newly visited pages
      if (o.step > 1 && state.moved && isQuestion(o.task)) {
        const pageText = String(await capped(o.session.page.evaluate(() => document.body.innerText)).catch(() => ''))
        const read = await readPageForAnswer({
          model,
          server,
          task: o.task,
          url: o.url,
          startUrl: o.start,
          pageText,
          translatedTerms: state.translated,
          state: state.reader,
          usage,
        })
        if (read) {
          const d = parseCompact(`done "${read.answer.replace(/"/g, "'")}"`, o.memory)
          d.goal = `reader: done "${read.answer.slice(0, 100)}"`
          d.raw = read.raw
          return d
        }
      }

      const totalChars = state.messages.reduce((acc, m) => acc + m.content.length, 0)
      if (o.step === 1 || totalChars > MAX_CONVERSATION_CHARS) {
        state.messages = [
          { role: 'system', content: SYSTEM_PROMPT },
          {
            role: 'user',
            content: [
              `<task>${o.task}</task>`,
              `<context>Today is ${new Date().toISOString().slice(0, 10)}. Allowed sites: ${o.sites.join(', ')}. The user does not need to approve steps.</context>`,
              o.history.length ? `<history>\n${o.history.join('\n')}\n</history>` : '',
              o.lastResults ? `<last_step_results>\n${o.lastResults}\n</last_step_results>` : '',
              `<step>${o.step} of at most ${o.maxSteps}</step>`,
              o.step === 1 ? foundPassages : '',
              o.step === 1
                ? `<start_url>${o.url}</start_url>\nThe page isn't shown yet. If you know the address that has what the task needs, navigate there now; otherwise reply look and you get the page.`
                : `${header}\n${view}\n</page>`,
            ]
              .filter(Boolean)
              .join('\n\n'),
          },
        ]
      } else {
        const warn = looping(o.history)
          ? '<warning>Your last three steps did the same thing and got you no further. Do something different now: another element, select an option, scroll, navigate, or finish with what you have.</warning>'
          : ''
        state.messages.push({
          role: 'user',
          content: [
            `<last_step_results>\n${[...state.pendingNotes, o.lastResults].filter(Boolean).join('\n') || '(nothing)'}\n</last_step_results>`,
            warn,
            `<step>${o.step} of at most ${o.maxSteps}</step>`,
            page,
          ]
            .filter(Boolean)
            .join('\n\n'),
        })
      }

      let text = (await chat(replyOpts, state.messages, usage)).replace(/^(\s*)reply\s+(["“])/im, '$1done $2')
      state.messages.push({ role: 'assistant', content: text })

      // Blind start: a navigate to the same page (or anything other than a navigate) becomes a look in the same step
      const toSelf =
        o.step === 1 &&
        /^\s*navigate\s+(\S+)\s*$/i.test(text) &&
        text.trim().split(/\s+/)[1].replace(/\/$/, '').split('#')[0] === o.url.replace(/\/$/, '').split('#')[0]
      if (o.step === 1 && (toSelf || !/^\s*navigate\s+\S+\s*$/i.test(text))) {
        if (!/^\s*look\s*$/i.test(text)) state.messages[state.messages.length - 1].content = 'look'
        state.messages.push({ role: 'user', content: page })
        text = await chat(replyOpts, state.messages, usage)
        state.messages.push({ role: 'assistant', content: text })
      }

      const guarded = await guardDoneReply(o, text, usage)
      text = guarded.text

      const notes: string[] = (state.pendingNotes = [])
      if (guarded.refused) notes.push(guarded.refused)

      // Drop navigations off allowed sites
      text = text.replace(/^\s*navigate\s+(\S+)\s*$/gim, (m, url) => {
        let host = ''
        try {
          host = new URL(url).hostname.replace(/^www\./, '')
        } catch {
          return m
        }
        if (o.sites.some((site) => host === site.replace(/^www\./, '') || host.endsWith(`.${site.replace(/^www\./, '')}`))) {
          return m
        }
        notes.push(
          `Left out navigate ${url}: this run only allows ${o.sites.join(', ')}. Find the page through the links on ${o.sites.join(', ')}, starting from ${o.start}.`,
        )
        return ''
      })

      // Drop same-page navigates that follow other actions
      if (ACTION_LINE_PATTERN.test(text.replace(/^\s*navigate\b.*$/gim, ''))) {
        text = text.replace(/^\s*navigate\s+(\S+)\s*$/gim, (m, url) =>
          url.replace(/\/$/, '') === o.url.replace(/\/$/, '')
            ? (notes.push('Left out navigate to this same page: it would reload it and undo your other actions.'), '')
            : m,
        )
      }

      // Route `type "..."` without a ref to the searchbox or sole text field
      text = text.replace(/^(\s*)type\s+(".*)$/gim, (_m, ind, rest) => {
        const inputs = [...o.session.targets.entries()].filter(([, t]) => /searchbox|combobox|textbox/.test(t.role))
        const pick =
          inputs.find(([, t]) => t.role === 'searchbox') ??
          inputs.find(([, t]) => /search/i.test(t.name)) ??
          (inputs.length === 1 ? inputs[0] : null)
        if (pick) return `${ind}type ${pick[0]} ${rest}`
        notes.push(`type needs the ref of the field to type into; this page has ${inputs.length} fields.`)
        return ''
      })

      // Resolve quoted `click "name"` to element ref, falling back to Vision OCR
      const ocrHits: { name: string; line: string; x: number; y: number }[] = []
      let mapped = text.replace(
        /^(\s*)click\s+"((?:[^"\\]|\\.)*)"(?:\s+near\s+"((?:[^"\\]|\\.)*)")?(.*)$/gim,
        (_m, ind, name, near, rest) => {
          const ref = resolveName(o.session.targets, name, near ?? '')
          if (ref) return `${ind}click ${ref}${rest}`
          const pt = o.shot ? ocrFind(o.shot, name) : null
          if (pt) {
            const line = `${ind}click_at ${pt[0]} ${pt[1]}${rest}`
            ocrHits.push({ name, line, x: pt[0], y: pt[1] })
            return line
          }
          notes.push(`No element named "${name}" on the page.`)
          return ''
        },
      )

      // Verify OCR hits actually land on a clickable link/button containing the requested words
      for (const hit of ocrHits) {
        const ok = await capped(
          o.session.page.evaluate(
            ([x, y, name]) => {
              const c = document.elementFromPoint(x, y)?.closest('a,button,[role=button],[role=link],[role=tab],[role=menuitem],summary')
              if (!c) return false
              const own = `${(c as HTMLElement).innerText ?? ''} ${c.getAttribute('aria-label') ?? ''} ${c.getAttribute('title') ?? ''}`
                .toLowerCase()
                .replace(/\s+/g, ' ')
              const ws = name
                .toLowerCase()
                .split(/\s+/)
                .filter((w) => w.length > 2)
              return ws.length > 0 && ws.filter((w) => own.includes(w)).length >= Math.ceil(ws.length / 2)
            },
            [hit.x, hit.y, hit.name] as [number, number, string],
          ),
        ).catch(() => false)
        if (!ok) {
          mapped = mapped.replace(hit.line, '')
          notes.push(`No link or button named "${hit.name}" on the page (the words are there, but not as something to click).`)
        }
      }

      const decision = mendRefs(parseCompact(mapped, o.memory), o.session.targets)
      if (decision.actions.some((a) => ['click', 'click_at', 'type', 'select', 'press', 'fill'].includes(a.type))) {
        state.acted = true
      }
      decision.goal = text.split('\n').find((l) => l.trim())?.trim().slice(0, 120) ?? ''

      const sig = JSON.stringify(decision.actions)
      const scrollingNewLines = state.moved && decision.actions.every((a) => a.type === 'scroll')
      if (looping(o.history) && sig === state.lastSig && !scrollingNewLines) {
        decision.actions = [
          {
            type: 'done',
            success: false,
            summary: `Stopped: the same actions four steps running (${decision.goal.slice(0, 80)}) got no further.`,
          },
        ]
      }
      state.lastSig = sig

      state.collectAll =
        decision.actions.some((a) => a.type === 'collect' && a.all) ||
        /\b(every|all)\b[^.]{0,25}\bpages?\b/i.test(o.task)
      state.collectFilter = (decision.actions.find((a) => a.type === 'collect') as { filter?: string } | undefined)?.filter ?? ''

      return decision
    },

    prepare: async (s) => {
      await closeConsent(s.page)
    },

    act: (s, actions, ops) => exec.act(s, actions, ops),

    collect: async (s) => {
      const r = await collect(s, state.collectAll)
      if (state.collectFilter) {
        r.rows = r.rows.filter((x) => JSON.stringify(x).toLowerCase().includes(state.collectFilter.toLowerCase()))
      }
      s.collected.push(...r.rows)
      if (!r.rows.length) return 'Found no list of items on this page.'
      return `Collected ${r.rows.length} items from ${r.how}, now in the results. First: ${JSON.stringify(r.rows.slice(0, 3)).slice(0, 600)}${r.rows.length > 3 ? ` … last: ${JSON.stringify(r.rows.at(-1)).slice(0, 200)}` : ''}`
    },

    async extract(instruction, text, url, usage) {
      const body = relevant(text, instruction, 8000)
      const reply = await chat(
        { model, server, maxTokens: 4000 },
        [
          {
            role: 'system',
            content:
              'Read the page text and return what the instruction asks for as JSON: an object, or an array of objects for a list, with short English keys. Copy values exactly as the page shows them. If the page does not have it, return null. Reply with only the JSON.',
          },
          { role: 'user', content: `INSTRUCTION: ${instruction}\nPAGE: ${url}\n\n${body}` },
        ],
        usage,
      )
      const cleaned = reply.replace(/^```(json)?|```$/gm, '').trim()
      try {
        return JSON.parse(cleaned)
      } catch {
        return cleaned
      }
    },
  }
}
