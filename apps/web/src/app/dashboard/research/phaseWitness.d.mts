import type { Triage } from './phaseModel'

type Span = [number, number]
type Metric = { mean: number; brier: number; logLoss: number }
export interface WindowStudy {
  window: number
  n: number
  systems: number
  conflicts: number
  model: Metric
  spaceGroup: Metric
  constant: Metric
  gain: number
  interval: Span
  confirmed: number
  uncertain: number
  bounds: Span
  pairCount: number
  pairSystems: number
  pairInside: number
  pairConflicts: number
  mixtures: { scale: number; mean: number; interval: Span }[]
}
export const windows: number[]
export const scales: number[]
export function bounds(known: number[], optional: number[]): Span
export function evaluate(
  data: Triage,
  window: number,
  signal?: AbortSignal,
): Promise<WindowStudy>
export function witnessStudy(
  data: Triage,
  signal?: AbortSignal,
): Promise<WindowStudy[]>
export function witnessPacket(
  data: Triage,
  credit: string,
  series: WindowStudy[],
  window: number,
  scale: number,
): object
