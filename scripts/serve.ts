// Launches a memory-safe MLX local model server tuned for 32 GB Apple Silicon Macs.
// Supports both stock `mlx_lm.server` and the steered MLX server (`--steered`, with Lodestar
// residual-stream steering recipes, LoRA adapters, and Token-0 linear probes).
//
// Examples:
//   npm run serve                                            # default: qwen3.5-9b (5.6 GB, zero-lag)
//   npm run serve -- --steered --steering steering/qwen3.5-9b.json
//   npm run serve -- --steered --steering steering/qwen3.5-9b.json --heads steering/qwen3.5-9b-heads.json
//   npm run serve -- --preset gemma4-e4b                     # 4.8 GB
//   npm run serve -- --adapter path/to/lodestar-lora
//   npm run serve -- --list
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { parseArgs } from 'node:util'

const PRESETS: Record<string, { repo: string; note: string }> = {
  'qwen3.5-9b': {
    repo: 'mlx-community/Qwen3.5-9B-MLX-4bit',
    note: '5.6 GB — default: strong browser agent accuracy, zero swap/lag on 32 GB',
  },
  'gemma4-e4b': {
    repo: 'mlx-community/gemma-4-e4b-it-4bit',
    note: '4.8 GB — clean instruction following in under 5 GB RAM',
  },
  'qwen3.5-4b': {
    repo: 'mlx-community/Qwen3.5-4B-MLX-4bit',
    note: '2.9 GB — lightest & fastest startup',
  },
  gemma4: {
    repo: 'mlx-community/gemma-4-26B-A4B-it-qat-4bit',
    note: '14.6 GB — 26B MoE (4B active), QAT 4-bit (needs ~18 GB free RAM)',
  },
  nemotron: {
    repo: 'mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-mxfp4',
    note: '15.6 GB — 30B Mamba2-Attention MoE (3B active, needs ~18 GB free RAM)',
  },
}

const { values } = parseArgs({
  allowPositionals: true,
  options: {
    preset: { type: 'string', short: 'p', default: 'qwen3.5-9b' },
    model: { type: 'string', short: 'm' },
    port: { type: 'string', default: '8080' },
    adapter: { type: 'string', short: 'a' },
    steering: { type: 'string', short: 's' },
    heads: { type: 'string' },
    steered: { type: 'boolean', default: false },
    'kv-bits': { type: 'string', default: '4' },
    'cache-mb': { type: 'string', default: '500' },
    list: { type: 'boolean', short: 'l', default: false },
  },
})

if (values.list) {
  console.log('Available MLX presets (safe for 32 GB Apple Silicon):\n')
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

const useSteered = values.steered || Boolean(values.steering) || Boolean(values.heads)
const venvPy = '.venv/bin/python'
const venvServer = '.venv/bin/mlx_lm.server'

let bin: string
let args: string[]

if (useSteered) {
  bin = existsSync(venvPy) ? venvPy : 'python3'
  args = [
    'scripts/steered_mlx_server.py',
    '--model',
    model,
    '--port',
    values.port!,
    ...(values.adapter ? ['--adapter-path', values.adapter] : []),
    ...(values.steering ? ['--steering', values.steering] : []),
    ...(values.heads ? ['--heads', values.heads] : []),
    ...(values['kv-bits'] && values['kv-bits'] !== 'none' ? ['--kv-bits', values['kv-bits']] : []),
  ]
} else {
  bin = existsSync(venvServer) ? venvServer : 'mlx_lm.server'
  const cacheBytes = String(Math.round(Number(values['cache-mb']) * 1_000_000))
  args = [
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
    ...(values.adapter ? ['--adapter-path', values.adapter] : []),
  ]
  if (values['kv-bits'] && values['kv-bits'] !== 'none') {
    args.push('--kv-bits', values['kv-bits'], '--quantized-kv-start', '2048')
  }
}

console.log(`Starting ${useSteered ? 'Steered MLX' : 'MLX'} server on http://127.0.0.1:${values.port}/v1`)
console.log(`Model: ${model}`)
if (values.adapter) console.log(`LoRA adapter: ${values.adapter}`)
if (values.steering) console.log(`Steering pack: ${values.steering}`)
if (values.heads) console.log(`Causal head map: ${values.heads}`)
console.log(`Command: ${bin} ${args.join(' ')}\n`)

const child = spawn(bin, args, { stdio: 'inherit' })
child.on('exit', (code) => process.exit(code ?? 0))
child.on('error', (err) => {
  console.error(`Failed to start ${bin}: ${err.message}`)
  console.error('Install mlx-lm in .venv first: python3 -m venv .venv && .venv/bin/pip install mlx-lm')
  process.exit(1)
})
