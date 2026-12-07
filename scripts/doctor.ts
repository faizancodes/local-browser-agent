// Environment & connectivity health check: npx tsx --env-file-if-exists=.env scripts/doctor.ts
import { execFileSync } from 'node:child_process'
import { existsSync } from 'node:fs'
import { chromium } from 'playwright'
import { config } from '../src/config.ts'

let failures = 0

function pass(label: string, detail = ''): void {
  console.log(`  [ok]   ${label}${detail ? ` — ${detail}` : ''}`)
}

function warn(label: string, detail = ''): void {
  console.log(`  [warn] ${label}${detail ? ` — ${detail}` : ''}`)
}

function fail(label: string, detail = ''): void {
  failures++
  console.log(`  [fail] ${label}${detail ? ` — ${detail}` : ''}`)
}

function cliVersion(cmd: string, args = ['--version']): string | null {
  try {
    return execFileSync(cmd, args, { timeout: 5000, stdio: ['ignore', 'pipe', 'pipe'] }).toString().trim().split('\n')[0]
  } catch {
    return null
  }
}

console.log('local-browser-agent doctor\n')

// 1. Node version
const major = Number(process.versions.node.split('.')[0])
if (major >= 22) pass('Node.js', `v${process.versions.node}`)
else fail('Node.js', `v${process.versions.node} (requires >= 22)`)

// 2. .env file
if (existsSync('.env')) pass('.env', 'present')
else warn('.env', 'missing (run `npm run setup` or `cp .env.example .env`)')

// 3. Playwright Chromium
try {
  const exe = chromium.executablePath()
  if (exe && existsSync(exe)) pass('Playwright Chromium', exe)
  else fail('Playwright Chromium', 'not installed (run `npm run setup`)')
} catch (e) {
  fail('Playwright Chromium', String(e))
}

// 4. Optional OCR helper
if (existsSync(config.ocrBin)) pass('Vision OCR helper', config.ocrBin)
else warn('Vision OCR helper', 'not built (optional; run `npm run build:ocr` on macOS)')

// 5. Local LLM server (configured LOCAL_BASE_URL + Ollama auto-check)
async function checkOpenAiServer(url: string): Promise<string[] | null> {
  try {
    const res = await fetch(`${url}/models`, { signal: AbortSignal.timeout(2500) })
    if (!res.ok) return null
    const body = (await res.json().catch(() => null)) as { data?: { id: string }[] } | null
    return body?.data?.map((m) => m.id).filter(Boolean) ?? []
  } catch {
    return null
  }
}

const configuredModels = await checkOpenAiServer(config.localBaseUrl)
if (configuredModels !== null) {
  pass('Local model server', `${config.localBaseUrl}${configuredModels.length ? ` (${configuredModels.join(', ')})` : ''}`)
} else {
  const ollamaModels = config.localBaseUrl.includes('11434') ? null : await checkOpenAiServer('http://127.0.0.1:11434/v1')
  if (ollamaModels !== null) {
    pass('Local model server (Ollama)', `http://127.0.0.1:11434/v1 (${ollamaModels.join(', ')}) — pass --base-url http://127.0.0.1:11434/v1 --model <name>`)
  } else {
    warn(
      'Local model server',
      `not reachable at ${config.localBaseUrl}. Start mlx_lm.server or Ollama.`,
    )
  }
}

// 6. Subscription CLI comparison harnesses (agent-browser + claude-cli + codex-cli)
const abVer = cliVersion('agent-browser')
if (abVer) pass('agent-browser', abVer)
else warn('agent-browser', 'not installed (needed for claude-cli / codex-cli comparisons: `npm i -g agent-browser`)')

const claudeVer = cliVersion('claude')
if (claudeVer) pass('Claude Code CLI', `${claudeVer} (subscription auth)`)
else warn('Claude Code CLI', 'not installed (optional; needed for `claude-cli` baseline)')

const codexVer = cliVersion('codex')
if (codexVer) pass('OpenAI Codex CLI', `${codexVer} (subscription auth)`)
else warn('OpenAI Codex CLI', 'not installed (optional; needed for `codex-cli` baseline)')

// 7. Cloud API key (optional)
if (config.openaiKey) pass('OPENAI_API_KEY', 'set (cloud API baseline ready)')
else warn('OPENAI_API_KEY', 'not set (optional; only needed for `cloud` API baseline)')

console.log()
if (failures > 0) {
  console.error(`Doctor found ${failures} required issue(s).`)
  process.exit(1)
}
console.log('All required checks passed.')
