// Subscription-based CLI harness for benchmarking Claude Code CLI and OpenAI Codex CLI
// against the exact same live Playwright browser (via `agent-browser --cdp <port>`) and task checks.
//
// Strictly uses subscription auth: OPENAI_API_KEY and ANTHROPIC_API_KEY are stripped from child env.
import { spawn } from 'node:child_process'
import { appendFileSync, existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { settle } from '../src/browser/actions.ts'
import { Session } from '../src/browser/session.ts'
import type { Task } from '../tasks/types.ts'
import { config } from '../src/config.ts'
import { chat, type ChatMessage } from './llm.ts'
import type { TaskResult, Usage } from './loop.ts'

export type CliKind = 'claude-cli' | 'codex-cli' | 'local-ab'

export interface CliRunOptions {
  model?: string
  server?: string
  timeoutMs?: number
  maxSteps?: number
  logPath?: string
}

function getFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const srv = createServer()
    srv.unref()
    srv.on('error', reject)
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address()
      const port = typeof addr === 'object' && addr ? addr.port : 0
      srv.close(() => resolve(port))
    })
  })
}

function buildBrowserPrompt(task: Task, cdpPort: number): string {
  const ab = `agent-browser --cdp ${cdpPort}`
  return `Complete this web browser task using ONLY the \`${ab}\` CLI tool.

Task: ${task.task}
Current page (already open): ${task.start}
Allowed sites: ${task.sites.join(', ')}

How to control the already-open browser via agent-browser:
- Always pass \`--cdp ${cdpPort}\` on every command.
- Inspect the page: \`${ab} snapshot -i\` (or \`${ab} snapshot -i -c\` for compact, \`${ab} get text body\` for full text).
- Interact using refs from the latest snapshot:
  \`${ab} click @e3\`
  \`${ab} fill @e4 "value"\`
  \`${ab} select @e5 "option"\`
  \`${ab} press Enter\`
  \`${ab} scroll down\`
  \`${ab} open <url>\`
  \`${ab} eval "<js>"\` (for shadow DOM, iframes, or inspecting widget state if needed)
- Re-run \`${ab} snapshot -i\` after clicks/navigations because refs refresh on DOM changes.
- Stay ONLY on the allowed sites (${task.sites.join(', ')}).
- NEVER run \`${ab} close\` — leave the browser open with the final page state intact so the benchmark can verify it.
- When finished, reply concisely with the exact requested facts (for information lookups) or a brief confirmation of the changes made (for form/widget tasks). Do not guess or fabricate facts.`
}

interface SpawnOutput {
  code: number | null
  stdout: string
  stderr: string
  timedOut: boolean
}

function runSubprocess(
  cmd: string,
  args: string[],
  opts: { cwd: string; env: NodeJS.ProcessEnv; timeoutMs: number },
): Promise<SpawnOutput> {
  return new Promise((resolve) => {
    const child = spawn(cmd, args, {
      cwd: opts.cwd,
      env: opts.env,
      detached: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let stdout = ''
    let stderr = ''
    let timedOut = false
    let settled = false
    const finish = (code: number | null) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      resolve({ code, stdout, stderr, timedOut })
    }
    const killGroup = (sig: NodeJS.Signals) => {
      if (child.pid) {
        try { process.kill(-child.pid, sig) } catch {}
      }
      try { child.kill(sig) } catch {}
    }
    child.stdout.on('data', (d) => (stdout += d.toString()))
    child.stderr.on('data', (d) => (stderr += d.toString()))
    const timer = setTimeout(() => {
      timedOut = true
      killGroup('SIGTERM')
      setTimeout(() => {
        killGroup('SIGKILL')
        finish(124)
      }, 2000).unref()
    }, opts.timeoutMs)
    child.on('exit', (code) => {
      // Allow a brief flush of buffered stdout/stderr without hanging on orphaned grandchild pipes
      setTimeout(() => finish(code), 150).unref()
    })
    child.on('close', (code) => finish(code))
    child.on('error', (err) => {
      stderr += `\n${err.message}`
      finish(1)
    })
  })
}

function parseClaudeJson(stdout: string): { answer: string; turns: number; usage: Usage; error?: string } {
  const usage: Usage = { calls: 0, tokensIn: 0, tokensOut: 0, cached: 0, ms: 0, costUsd: 0 }
  const trimmed = stdout.trim()
  if (!trimmed) return { answer: '', turns: 0, usage, error: 'empty output from claude CLI' }
  try {
    const parsed = JSON.parse(trimmed) as {
      result?: string
      is_error?: boolean
      num_turns?: number
      duration_ms?: number
      usage?: {
        input_tokens?: number
        output_tokens?: number
        cache_read_input_tokens?: number
        cache_creation_input_tokens?: number
      }
    }
    const turns = parsed.num_turns ?? 1
    usage.calls = turns
    usage.tokensIn = (parsed.usage?.input_tokens ?? 0) + (parsed.usage?.cache_creation_input_tokens ?? 0)
    usage.tokensOut = parsed.usage?.output_tokens ?? 0
    usage.cached = parsed.usage?.cache_read_input_tokens ?? 0
    usage.ms = parsed.duration_ms ?? 0
    usage.costUsd = 0 // subscription auth
    return {
      answer: parsed.result ?? '',
      turns,
      usage,
      error: parsed.is_error ? (parsed.result || 'claude CLI returned is_error=true') : undefined,
    }
  } catch {
    return { answer: trimmed, turns: 1, usage }
  }
}

function parseCodexJsonl(
  stdout: string,
  lastMessageFile: string,
): { answer: string; turns: number; usage: Usage; error?: string } {
  const usage: Usage = { calls: 0, tokensIn: 0, tokensOut: 0, cached: 0, ms: 0, costUsd: 0 }
  let turns = 0
  let lastAgentText = ''
  let error: string | undefined

  for (const line of stdout.split('\n')) {
    const t = line.trim()
    if (!t || !t.startsWith('{')) continue
    try {
      const ev = JSON.parse(t) as {
        type?: string
        message?: string
        error?: { message?: string }
        item?: { type?: string; text?: string }
        usage?: { input_tokens?: number; cached_input_tokens?: number; output_tokens?: number }
      }
      if (ev.type === 'turn.completed') {
        turns++
        if (ev.usage) {
          usage.tokensIn += ev.usage.input_tokens ?? 0
          usage.cached += ev.usage.cached_input_tokens ?? 0
          usage.tokensOut += ev.usage.output_tokens ?? 0
        }
      } else if (ev.type === 'item.completed' && ev.item?.type === 'agent_message' && ev.item.text) {
        lastAgentText = ev.item.text
      } else if (ev.type === 'error' || ev.type === 'turn.failed') {
        error = ev.error?.message ?? ev.message ?? error
      }
    } catch {
      // Ignore non-JSON lines
    }
  }

  usage.calls = Math.max(turns, 1)
  let answer = lastAgentText
  if (existsSync(lastMessageFile)) {
    const fileText = readFileSync(lastMessageFile, 'utf8').trim()
    if (fileText) answer = fileText
  }
  return { answer, turns: Math.max(turns, 1), usage, error }
}

/** Runs a benchmark task using Claude Code CLI or Codex CLI (subscription auth) driving Chromium via agent-browser. */
export async function runCliTask(task: Task, kind: CliKind, opts: CliRunOptions = {}): Promise<TaskResult> {
  const brainName = opts.model ? `${kind}-${opts.model}` : kind
  const timeoutMs = opts.timeoutMs ?? 180_000
  const started = Date.now()
  const cdpPort = await getFreePort()
  const workDir = mkdtempSync(join(tmpdir(), `lba-${kind}-`))
  const lastMsgFile = join(workDir, 'last-message.txt')

  // Strip API keys so both CLIs strictly use subscription authentication (Claude Max / ChatGPT Plus/Pro)
  const abSession = `bench-${cdpPort}-${Date.now()}`
  const env: NodeJS.ProcessEnv = { ...process.env, AGENT_BROWSER_SESSION: abSession }
  delete env.OPENAI_API_KEY
  delete env.ANTHROPIC_API_KEY

  const s = await Session.open({ allowedSites: task.sites, cdpPort })
  let answer = ''
  let steps = 0
  let usage: Usage = { calls: 0, tokensIn: 0, tokensOut: 0, cached: 0, ms: 0, costUsd: 0 }
  let done = false
  let error: string | undefined
  let pass = false
  const navStart = Date.now()
  let navSecs = 0
  let cliSecs = 0

  try {
    await s.page.goto(task.start, { waitUntil: 'domcontentloaded', timeout: 30_000 })
    await settle(s)
    navSecs = Math.round((Date.now() - navStart) / 100) / 10

    const prompt = buildBrowserPrompt(task, cdpPort)
    const cliStart = Date.now()
    let out: SpawnOutput

    if (kind === 'local-ab') {
      const model = opts.model ?? config.localModel
      const server = opts.server ?? config.localBaseUrl
      const maxTurns = opts.maxSteps ?? 12
      const deadline = cliStart + timeoutMs
      const abPrefix = `agent-browser --cdp ${cdpPort}`
      const messages: ChatMessage[] = [
        {
          role: 'system',
          content:
            `You are a browser agent controlling Chrome via the \`${abPrefix}\` CLI.\n` +
            `On each turn, reply with ONLY ONE of:\n` +
            `1. A single \`${abPrefix} ...\` shell command to execute (no markdown fences, no commentary), OR\n` +
            `2. \`ANSWER: <concise final answer>\` once you have verified the requested facts on the page.\n` +
            `Start by inspecting the page with \`${abPrefix} snapshot -i\` or \`${abPrefix} get text body\`.`,
        },
        { role: 'user', content: prompt },
      ]
      let lastCmd = ''
      let repeats = 0
      const traceLines: string[] = []
      for (let turn = 1; turn <= maxTurns; turn++) {
        if (Date.now() >= deadline) {
          error = `local-ab timed out after ${Math.round(timeoutMs / 1000)}s`
          break
        }
        steps = turn
        const steering = config.steering
          ? repeats >= 2
            ? ['action_only', 'stuck_explore']
            : ['action_only']
          : undefined
        const reply = await chat(
          { model, server, maxTokens: 300, temperature: 0, steering },
          messages,
          usage,
        )
        messages.push({ role: 'assistant', content: reply })
        traceLines.push(`T${turn}: ${reply.slice(0, 200)}`)

        // Extract final answer if model replied with ANSWER:
        const ansMatch = reply.match(/(?:^|\n)\s*ANSWER:\s*([\s\S]+)/i)
        if (ansMatch) {
          answer = ansMatch[1].trim()
          done = true
          break
        }

        // Extract single `agent-browser ...` command line
        const cmdLine = reply
          .replace(/```[a-z]*\n?|```/g, '')
          .split('\n')
          .map((l) => l.trim().replace(/^\$\s*/, ''))
          .find((l) => l.startsWith('agent-browser '))
        if (!cmdLine) {
          // If the model answered directly without prefix and without a command, treat as final answer
          if (turn > 1 && reply.length > 5 && !/\bagent-browser\b/.test(reply)) {
            answer = reply.trim()
            done = true
            break
          }
          repeats++
          messages.push({
            role: 'user',
            content: `No \`${abPrefix} ...\` command found. Reply with either a single \`${abPrefix} ...\` command or \`ANSWER: <answer>\`.`,
          })
          continue
        }

        // Enforce correct --cdp port and prevent `close`
        const safeCmd = cmdLine.includes(`--cdp ${cdpPort}`)
          ? cmdLine
          : cmdLine.replace(/^agent-browser\b/, abPrefix)
        if (/\bclose\b/.test(safeCmd)) {
          messages.push({ role: 'user', content: 'Do not run `close`. Reply with `ANSWER: ...` or another command.' })
          continue
        }
        repeats = safeCmd === lastCmd ? repeats + 1 : 0
        lastCmd = safeCmd

        const remainingMs = Math.max(5_000, Math.min(20_000, deadline - Date.now()))
        const cmdOut = await runSubprocess('/bin/sh', ['-c', safeCmd], { cwd: workDir, env, timeoutMs: remainingMs })
        const rawOut = (cmdOut.stdout || cmdOut.stderr || '(no output)').trim()
        const clipped = rawOut.length > 4500 ? `${rawOut.slice(0, 4500)}\n...(truncated ${rawOut.length - 4500} chars)` : rawOut
        messages.push({
          role: 'user',
          content: cmdOut.timedOut
            ? `Command timed out. Try a simpler command or \`${abPrefix} get text body\`.`
            : `Command output (exit ${cmdOut.code ?? 0}):\n${clipped}`,
        })
      }
      cliSecs = Math.round((Date.now() - cliStart) / 100) / 10
      out = { code: error ? 1 : 0, stdout: traceLines.join('\n'), stderr: '', timedOut: Boolean(error?.includes('timed out')) }
    } else if (kind === 'claude-cli') {
      const args = [
        '-p',
        prompt,
        '--output-format',
        'json',
        '--permission-mode',
        'bypassPermissions',
        '--allowedTools',
        'Bash(agent-browser:*)',
        '--no-session-persistence',
        ...(opts.model ? ['--model', opts.model] : []),
      ]
      out = await runSubprocess('claude', args, { cwd: workDir, env, timeoutMs })
      cliSecs = Math.round((Date.now() - cliStart) / 100) / 10
      const parsed = parseClaudeJson(out.stdout)
      answer = parsed.answer
      steps = parsed.turns
      usage = { ...parsed.usage, ms: Date.now() - cliStart }
      error = parsed.error
    } else {
      const args = [
        'exec',
        '--json',
        '--ephemeral',
        '--skip-git-repo-check',
        '--dangerously-bypass-approvals-and-sandbox',
        '-o',
        lastMsgFile,
        ...(opts.model ? ['-m', opts.model] : []),
        prompt,
      ]
      out = await runSubprocess('codex', args, { cwd: workDir, env, timeoutMs })
      cliSecs = Math.round((Date.now() - cliStart) / 100) / 10
      const parsed = parseCodexJsonl(out.stdout, lastMsgFile)
      answer = parsed.answer
      steps = parsed.turns
      usage = { ...parsed.usage, ms: Date.now() - cliStart }
      error = parsed.error
    }

    if (out.timedOut) {
      error = `${kind} timed out after ${Math.round(timeoutMs / 1000)}s`
    } else if (out.code !== 0 && !answer) {
      error = error ?? `${kind} exited with code ${out.code}: ${out.stderr.slice(0, 300)}`
    } else {
      done = true
    }

    if (opts.logPath) {
      appendFileSync(
        opts.logPath,
        JSON.stringify({
          task: task.id,
          brain: brainName,
          cdpPort,
          steps,
          secs: cliSecs,
          answer: answer.slice(0, 2000),
          stderr: out.stderr.slice(0, 1000),
          error,
        }) + '\n',
      )
    }
  } catch (e) {
    error = String(e).slice(0, 300)
  }

  try {
    pass = await Promise.race([
      Promise.resolve(task.check(answer, s.page)),
      new Promise<boolean>((r) => setTimeout(() => r(false), 10_000)),
    ])
  } catch {
    pass = false
  }
  await Promise.race([s.close().catch(() => {}), new Promise<void>((r) => setTimeout(r, 3_000))])
  // Shut down this task's isolated agent-browser daemon so no stale CDP sessions accumulate
  await runSubprocess('agent-browser', ['--session', abSession, 'close'], { cwd: workDir, env, timeoutMs: 2_000 }).catch(() => {})
  rmSync(workDir, { recursive: true, force: true })

  return {
    task: task.id,
    brain: brainName,
    pass,
    done,
    steps,
    secs: Math.round((Date.now() - started) / 100) / 10,
    answer: answer.slice(0, 20_000),
    usage,
    times: { navigate: navSecs, cli: cliSecs },
    error,
  }
}
