interface Weights {
  'element.weight': number[][]
  'sg.weight': number[][]
  'readout.0.weight': number[][]
  'readout.0.bias': number[]
  'readout.2.weight': number[][]
  'readout.2.bias': number[]
  'readout.4.weight': number[][]
  'readout.4.bias': number[]
}
export interface Ensemble {
  element_rows: number[]
  space_group_rows: number[]
  elements: string[]
  models: Weights[]
  examples: [string, number][]
  expected: number[][]
}
export interface Metric {
  ap: number
  roc_auc: number
  prevalence: number
  precision_at_10pct: number
}
export interface Metrics {
  n: number
  train: number
  validation: number
  test: number
  metrics: Record<'gap' | 'hull' | 'joint', Metric>
  seeds: number[]
}
export interface LM {
  base: string
  bootstrap: {
    lora_ap: number[]
    gain_over_ngram: number[]
    gain_over_base: number[]
  }
  train_rows: number
  test_systems: number
  parameters: number
  trainable: number
  selected_epoch: number
  lora: Metric & { n: number }
  ngram: Metric
  adapter_sha256: string
  baseline: Metric
}

function dense(v: number[], w: number[][], bias: number[]) {
  return w.map((row, i) => row.reduce((s, x, k) => s + x * v[k], bias[i]))
}
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x))
const silu = (x: number) => x * sigmoid(x)
export function predict(net: Ensemble, formula: string, sg: number) {
  return forward(net, formula, sg)
}
function forward(
  net: Ensemble,
  formula: string,
  sg: number,
  hidden?: number[],
) {
  const parsed = Array.from(
    formula.matchAll(/([A-Z][a-z]?)([1-9][0-9]{0,3})?/g),
  )
  if (
    !parsed.length ||
    parsed.length > 12 ||
    parsed.map((m) => m[0]).join('') !== formula ||
    new Set(parsed.map((m) => m[1])).size !== parsed.length ||
    sg < 1 ||
    sg > 230 ||
    !Number.isInteger(sg)
  )
    return null
  const counts = parsed.map((m) => [
    net.elements.indexOf(m[1]),
    Number(m[2] || 1),
  ])
  if (
    !net.space_group_rows[sg] ||
    counts.some(([z]) => z <= 0 || !net.element_rows[z])
  )
    return null
  const atoms = counts.reduce((s, [, n]) => s + n, 0)
  const scores = net.models.map((w) => {
    const mean = Array(32).fill(0),
      sum = Array(32).fill(0)
    for (const [z, n] of counts)
      w['element.weight'][z].forEach((v, i) => {
        mean[i] += (v * n) / atoms
        sum[i] += v
      })
    const x = [...mean, ...sum, ...w['sg.weight'][sg]]
    const a = dense(x, w['readout.0.weight'], w['readout.0.bias']).map(silu)
    const b = dense(a, w['readout.2.weight'], w['readout.2.bias']).map(silu)
    hidden?.push(...b)
    return dense(b, w['readout.4.weight'], w['readout.4.bias']).map(sigmoid)
  })
  return [0, 1, 2].map((i) => {
    const v = scores.map((r) => r[i])
    return {
      mean: v.reduce((a, b) => a + b, 0) / v.length,
      min: Math.min(...v),
      max: Math.max(...v),
    }
  })
}

// No structure information. Keep both priors explicit and return each SG score.
export function unknownGroup(net: Ensemble, formula: string) {
  const scores: { sg: number; count: number; score: number }[] = []
  for (let sg = 1; sg <= 230; sg++) {
    const count = net.space_group_rows[sg]
    if (!count) continue
    const result = predict(net, formula, sg)
    if (!result) return null
    scores.push({ sg, count, score: result[0].mean })
  }
  if (!scores.length) return null
  const empirical =
    scores.reduce((a, v) => a + v.count * v.score, 0) /
    scores.reduce((a, v) => a + v.count, 0)
  const uniform = scores.reduce((a, v) => a + v.score, 0) / scores.length
  return {
    empirical,
    uniform,
    flip: empirical >= 0.5 !== uniform >= 0.5,
    scores,
  }
}
export type BlindNet = Pick<Ensemble, 'models'> & { metrics: Metrics }
export function compositionOnly(
  net: Ensemble,
  blind: BlindNet,
  formula: string,
) {
  // A single trained, constant embedding occupies index zero. Map to one
  // only for the validated input path of the shared predictor.
  const models = blind.models.map((w) => ({
    ...w,
    'sg.weight': [[], w['sg.weight'][0]],
  }))
  return predict({ ...net, models, space_group_rows: [0, 1] }, formula, 1)
}

export type SymmetryCase = [
  formula: string,
  alternatives: [
    sg: number,
    hits: number,
    count: number,
    base: number,
    score: number,
    votes: number,
  ][],
]
type Sample = {
  rows: number
  formulas: number
  multi: number
  tied: number
  ambiguous: number
  informative: number
  alternatives: number
  systems: number
  pairs: number
}
type ChoiceQuality = { conditional: number; overall: number; optimal: number }
export interface Symmetry {
  identity: {
    network: string
    input: string
    draws: number
    seed: number
    script: string
  }
  archive: string
  beta: number[]
  heads: string
  train: Sample
  validation: Sample
  penalty: number
  tuning: [number, number][]
  test: Sample & {
    linear: ChoiceQuality
    ensemble: ChoiceQuality
    uniform: Omit<ChoiceQuality, 'optimal'>
    wins: number
    losses: number
    disagree: number
    delta: number
    interval: number[]
  }
  cases: SymmetryCase[]
}

export function parseGroups(value: string) {
  const pieces = value.trim().split(/[,\s]+/)
  if (
    pieces.length < 2 ||
    pieces.length > 230 ||
    pieces.some((x) => !/^\d{1,3}$/.test(x) || Number(x) < 1 || Number(x) > 230)
  )
    return null
  const groups = pieces.map(Number)
  if (new Set(groups).size !== groups.length) return null
  return groups
}

export function symmetryRanker(net: Ensemble, m: Symmetry) {
  const bytes = Uint8Array.from(atob(m.heads), (c) => c.charCodeAt(0))
  const view = new DataView(bytes.buffer)
  const width = m.beta.length
  const n = m.identity.draws
  if (width !== net.models.length * 64 + 3 || bytes.length !== 4 * n * width)
    throw new Error('Invalid comparison coefficients')
  const heads = Float64Array.from({ length: n * width }, (_, i) =>
    view.getFloat32(i * 4, true),
  )
  return (formula: string, groups: number[]) => {
    if (groups.length < 2 || new Set(groups).size !== groups.length) return null
    const list = []
    const winners = new Int32Array(n)
    const high = new Float64Array(n).fill(-Infinity)
    for (const sg of [...groups].sort((a, b) => a - b)) {
      const features: number[] = []
      const scores = forward(net, formula, sg, features)
      if (!scores) return null
      features.push(...scores.map((v) => v.mean))
      const score = m.beta.reduce((s, w, k) => s + w * features[k], 0)
      for (let i = 0; i < n; i++) {
        let value = 0
        for (let j = 0; j < width; j++)
          value += heads[i * width + j] * features[j]
        if (value > high[i]) {
          high[i] = value
          winners[i] = sg
        }
      }
      list.push({ sg, score, baseline: scores[2].mean })
    }
    const votes = new Int32Array(231)
    for (const k of winners) votes[k]++
    return list
      .sort((a, b) => b.score - a.score || a.sg - b.sg)
      .map((r) => ({ ...r, votes: votes[r.sg] }))
  }
}
