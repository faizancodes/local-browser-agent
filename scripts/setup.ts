// One-command setup: installs Playwright Chromium, initializes .env, and optionally builds the macOS OCR helper.
import { execFileSync, spawnSync } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync } from 'node:fs'
import { platform } from 'node:os'

function run(cmd: string, args: string[], label: string): boolean {
  console.log(`\n==> ${label}`)
  const res = spawnSync(cmd, args, { stdio: 'inherit' })
  return res.status === 0
}

// 1. Copy .env.example -> .env if missing
if (!existsSync('.env') && existsSync('.env.example')) {
  copyFileSync('.env.example', '.env')
  console.log('Created .env from .env.example')
} else if (existsSync('.env')) {
  console.log('.env already exists (kept as-is)')
}

// 2. Install Playwright Chromium
if (!run('npx', ['playwright', 'install', 'chromium'], 'Installing Chromium for Playwright')) {
  console.error('\nFailed to install Chromium for Playwright.')
  process.exit(1)
}

// 3. Optional macOS Vision OCR helper
if (platform() === 'darwin') {
  try {
    execFileSync('which', ['swiftc'], { stdio: 'ignore' })
    mkdirSync('bin', { recursive: true })
    if (run('swiftc', ['-O', 'tools/ocrfind.swift', '-o', 'bin/ocrfind'], 'Building optional Apple Vision OCR helper')) {
      console.log('Built bin/ocrfind')
    }
  } catch {
    console.log('\nSkipping optional OCR helper (swiftc not found; install Xcode Command Line Tools if needed).')
  }
}

console.log(`
Setup complete! Next steps:
  1. Verify environment:     npm run doctor
  2. Run model-free tests:   npm run smoke
  3. Start a local model:    mlx_lm.server --model mlx-community/Qwen3.6-35B-A3B-4bit --port 8080
  4. List benchmark suites:  npm run bench -- --list
  5. Run a benchmark:        npm run bench -- local widgets3
`)
