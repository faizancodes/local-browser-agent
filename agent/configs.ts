// Available agent brains for running tasks and benchmarks.
import { config } from '../src/config.ts'
import { cloudBrain } from './cloud-brain.ts'
import { localChatBrain } from './local-brain.ts'
import type { Brain } from './loop.ts'

export interface BrainOverrides {
  model?: string
  server?: string
}

export type BrainFactory = (overrides?: BrainOverrides) => Brain

const createLocal: BrainFactory = (overrides) =>
  localChatBrain({
    name: overrides?.model ? `local-${overrides.model.split('/').pop()}` : 'local',
    model: overrides?.model ?? config.localModel,
    server: overrides?.server,
  })

const createCloud: BrainFactory = (overrides) => cloudBrain(overrides?.model ?? config.cloudModel)

export const BRAINS: Record<string, BrainFactory> = {
  local: createLocal,
  best: createLocal, // alias for backwards compatibility
  cloud: createCloud,
}

export function createBrain(name: string, overrides?: BrainOverrides): Brain {
  const factory = BRAINS[name]
  if (!factory) {
    throw new Error(`Unknown brain "${name}". Available: ${Object.keys(BRAINS).join(', ')}`)
  }
  return factory(overrides)
}
