// Environment & connectivity health check: npx tsx --env-file-if-exists=.env scripts/doctor.ts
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

// 5. Local LLM server
try {
  const res = await fetch(`${config.localBaseUrl}/models`, { signal: AbortSignal.timeout(3000) })
  if (res.ok) {
    const body = (await res.json().catch(() => null)) as { data?: { id: string }[] } | null
    const models = body?.data?.map((m) => m.id).filter(Boolean) ?? []
    pass('Local model server', `${config.localBaseUrl}${models.length ? ` (${models.join(', ')})` : ''}`)
  } else {
    warn('Local model server', `${config.localBaseUrl} returned HTTP ${res.status}`)
  }
} catch {
  warn(
    'Local model server',
    `not reachable at ${config.localBaseUrl}. Start it with: mlx_lm.server --model ${config.localModel} --port 8080`,
  )
}

// 6. Cloud API key (optional)
if (config.openaiKey) pass('OPENAI_API_KEY', 'set (cloud baseline ready)')
else warn('OPENAI_API_KEY', 'not set (optional; only needed for `cloud` baseline)')

console.log()
if (failures > 0) {
  console.error(`Doctor found ${failures} required issue(s).`)
  process.exit(1)
}
console.log('All required checks passed.')
