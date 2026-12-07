// The architectures under test, by name
import { cloudBrain, localBrain } from './brains.ts'
import type { Brain } from './loop.ts'
import { compress, prune } from './compress.ts'
import { chatBrain } from './chat.ts'

const dense = (o: { page: string }) => compress(o.page)
// no link addresses, and a long page cut to the links that match the task and the latest goal
const lean = (o: { page: string; task: string; history: string[] }) => prune(compress(o.page, { urls: false }), `${o.task} ${o.history.at(-1) ?? ''}`, 4000)

const M = {
  q4: 'mlx-community/Qwen3.5-4B-MLX-4bit',
  q9: 'mlx-community/Qwen3.5-9B-MLX-4bit',
  q35: 'mlx-community/Qwen3.6-35B-A3B-4bit',
  g26: 'mlx-community/gemma-4-26b-a4b-it-4bit',
}
const local = (key: keyof typeof M) => process.env.LOCAL_MODEL ?? M[key]

// The best local configuration found (q35-adv25): Qwen3.6-35B-A3B with every adversarial fix that held up.
// Kept under its experiment name too, so results stay comparable with earlier logs.
const best = () => chatBrain({ name: 'q35-adv25', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true, advReaderWhole: true, advConsent: true, advReaderLong: true, advPlan: true, advYears: true })

export const BRAINS: Record<string, () => Brain> = {
  best,
  cloud: () => cloudBrain(),
  'q4-full': () => localBrain({ name: 'q4-full', model: local('q4'), prompt: 'full' }),
  'q4-compact': () => localBrain({ name: 'q4-compact', model: local('q4'), prompt: 'compact' }),
  'q9-full': () => localBrain({ name: 'q9-full', model: local('q9'), prompt: 'full' }),
  'q9-compact': () => localBrain({ name: 'q9-compact', model: local('q9'), prompt: 'compact' }),
  'q35-full': () => localBrain({ name: 'q35-full', model: local('q35'), prompt: 'full' }),
  'q35-compact': () => localBrain({ name: 'q35-compact', model: local('q35'), prompt: 'compact' }),
  'q35-dense': () => localBrain({ name: 'q35-dense', model: local('q35'), prompt: 'compact', filter: dense }),
  'q4-dense': () => localBrain({ name: 'q4-dense', model: local('q4'), prompt: 'compact', filter: dense }),
  'q35-hybrid': () => localBrain({ name: 'q35-hybrid', model: local('q35'), prompt: 'compact', filter: dense, tools: true }),
  'q35-hybrid-vision': () => localBrain({ name: 'q35-hybrid-vision', model: local('q35'), prompt: 'compact', filter: dense, tools: true, vision: true }),
  'q35-hybrid-think': () => localBrain({ name: 'q35-hybrid-think', model: local('q35'), prompt: 'compact', filter: dense, tools: true, thinkWhenStuck: true }),
  'q35-fast': () => localBrain({ name: 'q35-fast', model: local('q35'), prompt: 'compact', filter: dense, tools: true, pageFirst: true, finishEarly: true, snapChars: 12_000 }),
  'q35-full-dense': () => localBrain({ name: 'q35-full-dense', model: local('q35'), prompt: 'full', filter: dense }),
  'q35-full-hybrid': () => localBrain({ name: 'q35-full-hybrid', model: local('q35'), prompt: 'full', filter: dense, tools: true }),
  'q35-rules-hybrid': () => localBrain({ name: 'q35-rules-hybrid', model: local('q35'), prompt: 'rules', filter: dense, tools: true }),
  'q35-lean': () => localBrain({ name: 'q35-lean', model: local('q35'), prompt: 'rules', filter: lean, tools: true }),
  'q35-chat': () => chatBrain({ name: 'q35-chat', model: local('q35'), prompt: 'rules', tools: true }),
  'q35-chat-ix': () => chatBrain({ name: 'q35-chat-ix', model: local('q35'), prompt: 'rules', tools: true, inlineExtract: true }),
  'q35-chat-blind': () => chatBrain({ name: 'q35-chat-blind', model: local('q35'), prompt: 'rules', tools: true, blindStart: true }),
  'q35-chat-focus': () => chatBrain({ name: 'q35-chat-focus', model: local('q35'), prompt: 'rules', tools: true, focus: 6000 }),
  'q35-chat2': () => chatBrain({ name: 'q35-chat2', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true }),
  'q35-chat3': () => chatBrain({ name: 'q35-chat3', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true }),
  'q35-chat4': () => chatBrain({ name: 'q35-chat4', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true }),
  // + dead addresses bounce back, every-page tasks collect all pages, #anchor sections, stop sequences
  'q35-chat5': () => chatBrain({ name: 'q35-chat5', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true }),
  // + an answer the pages already show word for word is accepted without the model's check
  'q35-chat6': () => chatBrain({ name: 'q35-chat6', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, trust: true }),
  // adversarial review (ADVERSARIAL.md): chat5 + stop words that match the model's tokens, every table row
  // ranked, a blind navigate to the page it is on taken as look, and idempotent check/uncheck
  'q35-adv': () => chatBrain({ name: 'q35-adv', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advCheck: true }),
  // the same with the speed fix alone (stop words), to tell its effect from the others'
  'q35-adv-stops': () => chatBrain({ name: 'q35-adv-stops', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true }),
  // q35-adv without the blind start (the first message has the page)
  'q35-adv-seen': () => chatBrain({ name: 'q35-adv-seen', model: local('q35'), prompt: 'rules', tools: true, blindStart: false, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advCheck: true }),
  // q35-adv-stops + each checkbox's ticked state in the view, idempotent check/uncheck, and a loop that repeats
  // a fourth time ends the task
  'q35-adv-box': () => chatBrain({ name: 'q35-adv-box', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advCheck: true, advBoxState: true, advLoopStop: true }),
  // the candidate: q35-adv without check/uncheck (its prompt note cost the practice form its date twice), with
  // each checkbox's state in the view and the loop stop
  'q35-adv2': () => chatBrain({ name: 'q35-adv2', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true }),
  // q35-adv2 + a changed table cell shown with its whole row
  'q35-adv3': () => chatBrain({ name: 'q35-adv3', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true }),
  // q35-adv3 + off-screen passages on any page longer than the view; scrolling that shows new lines isn't a loop
  'q35-adv4': () => chatBrain({ name: 'q35-adv4', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true }),
  // q35-adv4 + tables as text rows, and the answer check only when items were collected
  'q35-adv5': () => chatBrain({ name: 'q35-adv5', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advFoldTables: true, advCheckGate: true }),
  // q35-adv5 without the check gate (it let a wrong list through), with a table sent once
  'q35-adv6': () => chatBrain({ name: 'q35-adv6', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advFoldTables: true, advDedupRows: true }),
  // q35-adv6 + sliders and date inputs set by fill, and click_on: a small vision model (Qwen3.5-4B) points at what the decider names
  'q35-adv7': () => chatBrain({ name: 'q35-adv7', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advFoldTables: true, advDedupRows: true, advWidgets: true, advEyes: true }),
  // q35-adv4 + forms read and set by code: every field with its label, kind, choices and value in the view, and
  // fill (and select, and a click on a box's words) sets each kind its own way (not adv6: its folded tables lose
  // a row's edit button)
  'q35-adv8': () => chatBrain({ name: 'q35-adv8', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true }),
  // q35-adv8 with the pickers code can drive (form.ts after the fourth set): options past 60, custom option lists,
  // select2 twins, date pickers through their own widget, a row of boxes sharing a label; the code is shared, so
  // adv8 runs from here on are adv9 too
  'q35-adv9': () => chatBrain({ name: 'q35-adv9', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true }),
  // q35-adv9 with site search: a question starts with the site's best-matching passages, crawled over HTTP (crawl.ts)
  'q35-adv10': () => chatBrain({ name: 'q35-adv10', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true }),
  // q35-adv10 with the search words also in the site's language, written by the model (one short call)
  'q35-adv11': () => chatBrain({ name: 'q35-adv11', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true }),
  // q35-adv11 with hidden text (closed tabs, accordions) searched and the long-page passages found with the translated words too
  'q35-adv12': () => chatBrain({ name: 'q35-adv12', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true }),
  // q35-adv12 with the crawl going on in the background to 20 s / 80 pages, its new passages shown at a later step
  'q35-adv13': () => chatBrain({ name: 'q35-adv13', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true }),
  // q35-adv13, faster: the crawl starts with the task (while the browser opens), step 1 waits for its first 4 s,
  // and the answer check is answered "ok" instead of the answer written again
  'q35-adv14': () => chatBrain({ name: 'q35-adv14', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true }),
  // q35-adv14 with less to read each step: a 3,500-character view, hidden text and table rows capped, waits of a second
  'q35-adv15': () => chatBrain({ name: 'q35-adv15', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 3500, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advLean: true }),
  // adv16 = adv14 + no answer check on lookups (+ the shared fixes: icon glyphs, reply as done, two-step loops, site search by heading)
  'q35-adv16': () => chatBrain({ name: 'q35-adv16', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true }),
  // adv17 = adv16 + a click that changed nothing said so (a link's address opened instead), an OCR click only on a link or button
  // with those words, and a scroll on a lookup bringing the page's next best paragraphs
  'q35-adv17': () => chatBrain({ name: 'q35-adv17', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true }),
  // adv18 = adv17 + a reader call on each new page of a lookup that finishes when the page's best paragraphs state every fact
  'q35-adv18': () => chatBrain({ name: 'q35-adv18', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true }),
  // adv19 = adv18 with the reader answering in sentences with full dates and names
  'q35-adv19': () => chatBrain({ name: 'q35-adv19', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true }),
  // adv20 = adv19 + an answer saying a fact is missing is not a finish (the reader's is a NO, the main call's goes back once)
  'q35-adv20': () => chatBrain({ name: 'q35-adv20', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true }),
  // adv21 = adv20 + the reader reads a page under 16k characters whole (more than 12 passages lost facts)
  'q35-adv21': () => chatBrain({ name: 'q35-adv21', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true, advReaderWhole: true }),
  // adv22 = adv21 + cookie banners closed by code (refuse first) before the model sees the page
  'q35-adv22': () => chatBrain({ name: 'q35-adv22', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true, advReaderWhole: true, advConsent: true }),
  // adv23 = adv22 + long pages read by longer passages, one long page a task read whole when they don't answer, no rereading a page
  'q35-adv23': () => chatBrain({ name: 'q35-adv23', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true, advReaderWhole: true, advConsent: true, advReaderLong: true }),
  // adv24 = adv23 + the reader lists each fact asked for (or MISSING) before answering, and half answers are refused
  'q35-adv24': () => chatBrain({ name: 'q35-adv24', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true, advReaderWhole: true, advConsent: true, advReaderLong: true, advReaderFacts: true }),
  // adv25 = adv23 + a done that's a plan goes back, as does one with fewer years than asked (the reader's is a NO) (exec.ts also retries a page that failed once, won't click a
  // link that led to an error page, and follows a "#" menu toggle's same-named link: these apply to adv23 too)
  'q35-adv25': best,
  // adv26 = adv25 + plan then execute: one call maps a form task to fills, code runs and checks them first
  // adv28 = adv25 + no-effect notes, resampling instead of repeating, and a done that 3 samples agree on
  'q35-adv28': () => chatBrain({ name: 'q35-adv28', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true, advReaderWhole: true, advConsent: true, advReaderLong: true, advPlan: true, advYears: true, advUnstuck: true, advDoneVote: true }),
  // adv29 = adv28 without the form layer (the model clicks and types widgets itself, as the cloud model does)
  'q35-adv29': () => chatBrain({ name: 'q35-adv29', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true, advReaderWhole: true, advConsent: true, advReaderLong: true, advPlan: true, advYears: true, advUnstuck: true, advDoneVote: true }),
  // adv30 = adv28 with clicks into widget boxes no longer refused
  'q35-adv30': () => chatBrain({ name: 'q35-adv30', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true, advReaderWhole: true, advConsent: true, advReaderLong: true, advPlan: true, advYears: true, advUnstuck: true, advDoneVote: true, advNoRefuse: true }),
  'q35-adv26': () => chatBrain({ name: 'q35-adv26', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true, advReaderWhole: true, advConsent: true, advReaderLong: true, advPlan: true, advYears: true, advPlanFill: true }),
  // adv25 + the vision helper: the decider names what to click in words and Qwen3.5-4B finds it on the screenshot
  'q35-adv27': () => chatBrain({ name: 'q35-adv27', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, advFind: true, advForm: true, advCrawl: true, advCrawlX: true, advHidden: true, advCrawlBg: true, advSpeed: true, advNoCheckQ: true, advEffect: true, advScrollRead: true, advReader: true, advReader2: true, advHedge: true, advReaderWhole: true, advConsent: true, advReaderLong: true, advPlan: true, advYears: true, advEyes: true }),
  // q35-adv3 without the evidence check (the model's done is final)
  'q35-adv3-nocheck': () => chatBrain({ name: 'q35-adv3-nocheck', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true, advLoopStop: true, advRowCtx: true, noCheck: true }),
  // q35-adv3 with the page in the first message (no blind start)
  'q35-adv3-seen': () => chatBrain({ name: 'q35-adv3-seen', model: local('q35'), prompt: 'rules', tools: true, blindStart: false, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBoxState: true, advLoopStop: true, advRowCtx: true }),
  // webtables isolation: q35-adv2 without one change each
  'q35-adv2-nobox': () => chatBrain({ name: 'q35-adv2-nobox', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advLoopStop: true }),
  'q35-adv2-noself': () => chatBrain({ name: 'q35-adv2-noself', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBoxState: true, advLoopStop: true }),
  'q35-adv2-noloop': () => chatBrain({ name: 'q35-adv2-noloop', model: local('q35'), prompt: 'rules', tools: true, blindStart: true, focus: 6000, guards: true, exec: true, ground: true, fast: true, advStops: true, advRowsAll: true, advBlindSelf: true, advBoxState: true }),
  'q4-hybrid': () => localBrain({ name: 'q4-hybrid', model: local('q4'), prompt: 'compact', filter: dense, tools: true }),
  'g26-compact': () => localBrain({ name: 'g26-compact', model: local('g26'), prompt: 'compact' }),
}
