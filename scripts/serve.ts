// Launches a memory-safe MLX local model server tuned for 32 GB Apple Silicon Macs.
//
// Examples:
//   npm run serve                          # starts default preset (gemma4, 14.6 GB QAT 4-bit MoE)
//   npm run serve -- --preset qwen3.5-9b   # ultra-light 5.6 GB model
//   npm run serve -- --preset nemotron     # 15.6 GB Mamba2-MoE hybrid
//   npm run serve -- --model models/minicpm5-15b-4bit --port 8080
//   npm run serve -- --list
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { parseArgs } from 'node:util'

const PRESETS: Record<string, { repo: string; note: string }> = {
  gemma4: {
    repo: 'mlx-community/gemma-4-26B-A4B-it-qat-4bit',
    note: '14.6 GB — 26B MoE (4B active), QAT 4-bit, safe on 32 GB',
  },
  nemotron: {
    repo: 'mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-mxfp4',
    note: '15.6 GB — 30B Mamba2-Attention MoE (3B active), fast long context',
  },
  'qwen3.5-9b': {
    repo: 'mlx-community/Qwen3.5-9B-MLX-4bit',
    note: '5.6 GB — ultra-safe memory footprint even with many desktop apps open',
  },
  'qwen3.5-4b': {
    repo: 'mlx-community/Qwen3.5-4B-MLX-4bit',
    note: '2.9 GB — fastest startup and lowest RAM usage',
  },
  'qwen4-mtp': {
    repo: 'mlx-community/Qwen4-35B-A3B-oQ4e-mtp',
    note: '~20 GB — highest accuracy + MTP self-speculation (close heavy apps first on 32 GB)',
  },
}

const { values } = parseArgs({
  allowPositionals: true,
  options: {
    preset: { type: 'string', short: 'p', default: 'gemma4' },
    model: { type: 'string', short: 'm' },
    port: { type: 'string', default: '8080' },
    'kv-bits': { type: 'string', default: '4' },
    'cache-mb': { type: 'string', default: '500' },
    list: { type: 'boolean', short: 'l', default: false },
  },
})

if (values.list) {
  console.log('Available MLX presets (tuned for 32 GB Apple Silicon):\n')
  for (const [name, info] of Object.entries(PRESETS)) {
    console.log(`  ${name.padEnd(12)} ${info.repo}\n               ${info.note}`)
  }
  process.exit(0)
}

const model = values.model ?? PRESETS[values.preset!]?.repo
if (!model) {
  console.error(`Unknown preset "${values.preset}". Run \`npm run serve -- --list\` to see presets.`)
  process.exit(1)
}

const venvBin = '.venv/bin/mlx_lm.server'
const bin = existsSync(venvBin) ? venvBin : 'mlx_lm.server'
const cacheBytes = String(Math.round(Number(values['cache-mb']) * 1_000_000))

const args = [
  '--model',
  model,
  '--port',
  values.port!,
  '--temp',
  '0.0',
  '--prompt-cache-size',
  '4',
  '--prompt-cache-bytes',
  cacheBytes,
  '--chat-template-args',
  '{"enable_thinking":false}',
]

if (values['kv-bits'] && values['kv-bits'] !== 'none') {
  args.push('--kv-bits', values['kv-bits'], '--quantized-kv-start', '2048')
}

console.log(`Starting MLX server on http://127.0.0.1:${values.port}/v1`)
console.log(`Model: ${model}`)
console.log(`Command: ${bin} ${args.join(' ')}\n`)

const child = spawn(bin, args, { stdio: 'inherit' })
child.on('exit', (code) => process.exit(code ?? 0))
child.on('error', (err) => {
  console.error(`Failed to start ${bin}: ${err.message}`)
  console.error('Install mlx-lm in .venv first: python3 -m venv .venv && .venv/bin/pip install mlx-lm')
  process.exit(1)
})
