export type Rule = [string, number, number | null, number, number | null]
export type Sample = [
  string,
  number,
  number,
  number | null,
  number | null,
  number | null,
  number,
  number,
]
export type Selection = 'agree' | 'mixed'
interface Cell {
  counts: number[]
  transitions: number[]
  rows: number
  passes: number
  multiGroup: number
  examples: Record<Selection, string[]>
}
export interface RiskAtlas {
  version: number
  database: string
  manifest: string
  credit: string
  windows: number[]
  bins: string[]
  states: string[]
  screens: Rule[]
  totals: { compositions: number; rows: number }
  cells: Cell[][][]
  examples: Record<string, Sample[]>
}
export const labels = [
  'No pass',
  'One pass alone',
  'All pass (2+)',
  'Mixed',
  'Unknown',
]

// Keep reasons separate. One calculation can fail several criteria.
export function inspect(rows: Sample[], rule: Rule, window: number) {
  const [, lower, upper, ceiling, margin] = rule
  const min = Math.min(...rows.map((r) => r[2]))
  return rows.map(([id, sg, formation, gap, direct, hull, shard, ordinal]) => {
    const relative = 1000 * (formation - min)
    const inside = relative <= window + 1e-9
    const reasons: string[] = []
    if (gap !== null && (gap < lower || (upper !== null && gap > upper)))
      reasons.push('Gap')
    if (hull !== null && (hull < 0 || hull > ceiling)) reasons.push('Hull')
    if (
      margin !== null &&
      direct !== null &&
      gap !== null &&
      (direct < gap || direct > gap + margin + 1e-10)
    )
      reasons.push('Directness')
    const unknown =
      gap === null || hull === null || (margin !== null && direct === null)
    return {
      id,
      sg,
      formation,
      gap,
      direct,
      hull,
      shard,
      ordinal,
      relative,
      inside,
      result: unknown
        ? 'Unknown'
        : reasons.length
          ? reasons.join(' + ')
          : 'Pass',
    }
  })
}

export function summarize(data: RiskAtlas, screen: number, bin: number) {
  const groups = data.cells[screen]
  if (
    data.version !== 1 ||
    !groups ||
    !Number.isInteger(bin) ||
    bin < -1 ||
    bin >= groups.length
  )
    throw Error('Unsupported phase study settings')
  const selected = bin === -1 ? groups : [groups[bin]]
  return data.windows.map((window, w) => {
    const cells = selected.map((group) => group[w])
    const sum = (f: (c: Cell) => number) => cells.reduce((n, c) => n + f(c), 0)
    const counts = labels.map((_, i) => sum((c) => c.counts[i]))
    const transitions = labels.map((_, i) =>
      labels.map((_, j) => sum((c) => c.transitions[i * 5 + j])),
    )
    const [, single, agree, mixed] = counts
    const alternatives = agree + mixed
    const examples = (kind: Selection) => cells.flatMap((c) => c.examples[kind])
    return {
      window,
      counts,
      transitions,
      rows: sum((c) => c.rows),
      passes: sum((c) => c.passes),
      multiGroup: sum((c) => c.multiGroup),
      single,
      agree,
      mixed,
      alternatives,
      conflicts: alternatives ? mixed / alternatives : null,
      newlyMixed: w ? transitions[1][3] + transitions[2][3] : null,
      examples: { agree: examples('agree'), mixed: examples('mixed') },
    }
  })
}

export function packet(
  data: RiskAtlas,
  screen: number,
  bin: number,
  step: number,
  kind: Selection,
  key: string,
) {
  const series = summarize(data, screen, bin)
  const current = series[step]
  if (
    !current ||
    (kind !== 'agree' && kind !== 'mixed') ||
    (key
      ? !current.examples[kind].includes(key)
      : current.examples[kind].length > 0)
  )
    throw Error('Example is outside the selected study')
  const [name, gapMin, gapMax, hullMax, directMargin] = data.screens[screen]
  return {
    schema: 'spectra.phase-risk.v1',
    credit: data.credit,
    database: data.database,
    manifest: data.manifest,
    units: {
      gap: 'eV',
      direct: 'eV',
      formation: 'eV/atom',
      hull: 'eV/atom',
      relative: 'meV/atom',
      window: 'meV/atom',
    },
    settings: { screen, bin, step, kind, key },
    rule: { name, gapMin, gapMax, hullMax, directMargin },
    elements: bin === -1 ? 'All' : data.bins[bin],
    window: current.window,
    states: data.states,
    matrix:
      'Rows are the previous window, columns the selected window. First window has no transitions.',
    series,
    example: key
      ? inspect(data.examples[key], data.screens[screen], current.window)
      : [],
    scope:
      'Composition counts cover the selected PBE stratum. Example rows span 0–200 meV/atom. Shards and ordinals start at zero. Calculations may repeat structures.',
  }
}
