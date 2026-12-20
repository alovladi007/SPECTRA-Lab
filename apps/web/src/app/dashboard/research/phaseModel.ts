type Result = {
  n: number
  positive: number
  brier: number
  logLoss: number
  mean: number
}
export type Anchor = {
  key: string
  system: string
  id: string
  sg: number
  observed: 0 | 1
  score: number
  prior: number
  anchor: [number, number, number, number]
  witness: [string, number, number, number, number, number]
  n: number
  hits: number
}
export interface Triage {
  version: number
  inputs: Record<string, string>
  splits: Record<
    'train' | 'validation' | 'test',
    { n: number; positive: number; systems: number }
  >
  variables: string[]
  center: number[]
  scale: number[]
  weights: number[]
  penalty: number
  validation: { brier: number; penalty: number }[]
  metrics: Record<'model' | 'constant' | 'spaceGroup', Result>
  intervals: Record<'constant' | 'spaceGroup', [number, number]>
  deciles: Result[]
  ranking: Anchor[]
}

export function infer(
  data: Triage,
  row: Pick<Anchor, 'key' | 'sg' | 'anchor'>,
) {
  const [formation, gap, direct, hull] = row.anchor
  const atoms = (row.key.match(/\d+/g) ?? []).map(Number)
  const sum = atoms.reduce((a, b) => a + b, 0)
  const sg = row.sg
  if (
    !Number.isInteger(sg) ||
    sg < 1 ||
    sg > 230 ||
    !sum ||
    !row.anchor.every(Number.isFinite) ||
    gap < 0.5 ||
    gap > 3 ||
    direct < gap ||
    direct > gap + 0.05 + 1e-10 ||
    hull < 0 ||
    hull > 0.05
  )
    throw Error('Outside the training screen')
  const raw = [
    gap,
    Math.min(gap - 0.5, 3 - gap),
    direct - gap,
    hull,
    formation,
    atoms.length,
    Math.log(sum),
    Math.max(...atoms) / sum,
    ...[
      [1, 2],
      [3, 15],
      [16, 74],
      [75, 142],
      [143, 167],
      [168, 194],
    ].map(([lo, hi]) => Number(sg >= lo && sg <= hi)),
  ]
  const terms = raw.map((v, i) => ({
    name: data.variables[i],
    raw: v,
    logOdds: ((v - data.center[i]) / data.scale[i]) * data.weights[i + 1],
  }))
  const intercept = data.weights[0]
  const logit = terms.reduce((x, v) => x + v.logOdds, intercept)
  const score = 1 / (1 + Math.exp(-Math.max(-50, Math.min(50, logit))))
  if (!Number.isFinite(score)) throw Error('Invalid model parameters')
  return { terms, intercept, logit, score }
}

function rank(rows: Anchor[], by: 'score' | 'prior') {
  return [...rows].sort(
    (a, b) => b[by] - a[by] || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0),
  )
}
export function review(data: Triage, capacity: number) {
  const rows = data.ranking
  if (!Number.isInteger(capacity) || capacity < 1 || capacity > rows.length)
    throw Error('Invalid capacity')
  const count = (a: Anchor[]) => a.filter((r) => r.observed === 1).length
  function boundary(by: 'prior' | 'score', cutoff: number) {
    const fixed = rows.filter((r) => r[by] > cutoff)
    const tied = rows.filter((r) => r[by] === cutoff)
    const slots = capacity - fixed.length,
      positives = count(tied)
    const locked = count(fixed)
    return {
      cutoff,
      tied: tied.length,
      slots,
      positives,
      low: locked + Math.max(0, slots + positives - tied.length),
      high: locked + Math.min(positives, slots),
      expected: locked + (slots * positives) / tied.length,
    }
  }
  const total = count(rows)
  const model = rank(rows, 'score').slice(0, capacity)
  const prior = rank(rows, 'prior').slice(0, capacity)
  const control = new Set(prior.map((r) => r.key))
  const shared = model.filter((r) => control.has(r.key))
  const hits = count(model),
    priorHits = count(prior)
  return {
    capacity,
    total,
    model,
    prior,
    hits,
    priorHits,
    modelBoundary: boundary('score', model[capacity - 1].score),
    priorBoundary: boundary('prior', prior[capacity - 1].prior),
    shared: shared.length,
    sharedHits: count(shared),
    precision: hits / capacity,
    recall: hits / total,
    random: (capacity * total) / rows.length,
  }
}

export function reviewPacket(
  data: Triage,
  capacity: number,
  rank: number,
  credit: string,
) {
  const result = review(data, capacity)
  if (!Number.isInteger(rank) || rank < 1 || rank > capacity)
    throw Error('Select an included rank')
  const selected = result.model[rank - 1]
  return {
    schema: 'spectra.phase-triage.v1',
    credit,
    inputs: data.inputs,
    task: 'Mixed outcomes at 50 meV/atom among unique passing minima with alternatives, near-direct PBE screen.',
    units:
      'Anchor values are formation (eV/atom), fundamental and direct gaps (eV), hull (eV/atom). Witness values prepend the ID and space group.',
    order: 'Descending score or prior, then ascending reduced key.',
    splits: data.splits,
    metrics: data.metrics,
    intervals: data.intervals,
    penalty: data.penalty,
    validation: data.validation,
    deciles: data.deciles,
    result,
    rank,
    selected,
    calculation: infer(data, selected),
  }
}
