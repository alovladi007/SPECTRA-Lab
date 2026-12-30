// Portable inference uses only elemental fractions. Anchor properties are retained
// separately for post-ranking evaluation and source traceability.
type Parameters = {
  embedding: number[][]
  node: number[][]
  nodeBias: number[]
  readout: number[][]
  readoutBias: number[]
  head: number[]
  bias: [number]
}
type Split = { compositions: number; systems: number; calculations: number }
type Metrics = { mae: number; rmse: number; bias: number }
type Network = {
  seed: number
  epoch: number
  validationMAE: number
  parameters: Parameters
}
type Cohort = {
  generalMAE?: number
  generalInside90?: number
  n: number
  outside: number
  rosterSHA256: string
  mae: number
  rmse: number
  ridgeMAE: number
  inside: number[]
}
export type DiscoveryAtlas = {
  schema: 'spectra.discovery.v1'
  target: string
  credit: string
  inputs: { agree: string; mixed: string }
  modelSHA256: string
  splits: Record<'train' | 'validation' | 'calibration' | 'test', Split>
  elements: string[]
  support: [number, number, number][]
  networks: Network[]
  general?: {
    network: Network
    modelSHA256: string
    center: number
    radius90: number
    support: [number, number, number][]
    splits: Record<
      'train' | 'validation' | 'calibration',
      Split & { rosterSHA256: string }
    >
  }
  center: number
  median: number
  ridge: { intercept: number; weights: number[] }
  metrics: Record<'median' | 'ridge' | 'graph', Metrics>
  gainInterval: [number, number]
  calibration: {
    level: number
    rank: number
    radius: number
    systems: number
    rows: number
  }[]
  test: [string, string, number, number, number, number, number][]
  transfer?: {
    systems?: number
    generalSystems90?: number
    database: string
    counts: {
      calculations: number
      compositions: number
      heldOut: number
      missingFormation: number
      unknownScreen: number
      unsupported: number
    }
    cohorts: Record<'selected' | 'single' | 'noPass', Cohort>
  }
}

export type Search = {
  targetMeV: number
  toleranceMeV: number
  budget: number
  level: number
  contains: string
  excludes: string
  arity: number
}
export const defaults: Search = {
  targetMeV: -1500,
  toleranceMeV: 50,
  budget: 20,
  level: 90,
  contains: '',
  excludes: '',
  arity: 0,
}

export type Species = {
  element: string
  index: number
  count: number
  fraction: number
  outside: boolean
}
function gcd(a: number, b: number): number {
  while (b) [a, b] = [b, a % b]
  return a
}

export function parseFormula(data: DiscoveryAtlas, raw: string) {
  const formula = raw.trim()
  if (
    !formula ||
    formula.length > 80 ||
    !/^(?:[A-Z][a-z]?(?:[1-9][0-9]{0,2})?)+$/.test(formula)
  )
    throw new Error(
      'Enter element symbols and positive integer counts, such as Ga2O3.',
    )
  const counts = new Map<string, number>()
  for (const [, element, amount] of formula.matchAll(
    /([A-Z][a-z]?)([0-9]*)/g,
  )) {
    if (!data.elements.includes(element))
      throw new Error(element + ' has no trained embedding in this study.')
    counts.set(element, (counts.get(element) ?? 0) + Number(amount || 1))
  }
  const elements = [...counts.keys()].sort()
  if (elements.length > 7)
    throw new Error('The model supports up to seven distinct elements.')
  const factor = [...counts.values()].reduce(gcd)
  const total = [...counts.values()].reduce((a, b) => a + b, 0) / factor
  if (total > 96)
    throw new Error('Use at most 96 atoms after reducing the formula.')
  const species = elements.map((element) => {
    const index = data.elements.indexOf(element),
      count = counts.get(element)! / factor,
      fraction = count / total
    const [, low, high] = data.support[index]
    return {
      element,
      index,
      count,
      fraction,
      outside: fraction < low || fraction > high,
    }
  })
  return { key: species.map((r) => r.element + r.count).join(''), species }
}
export function displayFormula(key: string) {
  return key.replace(/([A-Z][a-z]?)1(?=[A-Z]|$)/g, '$1')
}

function dense(x: number[], weight: number[][], bias: number[]) {
  const out = bias.slice()
  for (let i = 0; i < x.length; i++) {
    const w = weight[i],
      v = x[i]
    for (let j = 0; j < out.length; j++) out[j] += w[j] * v
  }
  return out.map(Math.tanh)
}

function network(p: Parameters, species: Species[], center: number) {
  const total = p.embedding[0].map(() => 0),
    pooled = p.nodeBias.map(() => 0)
  for (const { fraction, index } of species) {
    const e = p.embedding[index]
    for (let j = 0; j < e.length; j++) total[j] += fraction * e[j]
  }
  for (const { fraction, index } of species) {
    const e = p.embedding[index]
    const messages = total.map((v, j) => v - fraction * e[j])
    const node = dense([...e, ...messages, fraction], p.node, p.nodeBias)
    for (let j = 0; j < node.length; j++) pooled[j] += fraction * node[j]
  }
  const graph = dense(pooled, p.readout, p.readoutBias)
  return graph.reduce((s, h, i) => s + h * p.head[i], p.bias[0] + center)
}

export function predictFormula(data: DiscoveryAtlas, formula: string) {
  const { key, species } = parseFormula(data, formula)
  const members = data.networks.map((n) =>
    network(n.parameters, species, data.center),
  )
  const graph = members.reduce((a, b) => a + b, 0) / members.length
  const ridge = species.reduce(
    (a, v) => a + data.ridge.weights[v.index] * v.fraction,
    data.ridge.intercept,
  )
  if (!Number.isFinite(graph) || !Number.isFinite(ridge))
    throw new Error('Invalid model parameters.')
  return { key, species, members, graph, ridge }
}
export type Prediction = ReturnType<typeof predictFormula>

// The held-out roster has no Yb and exercises only the screened ensemble.
// Pin the entire release, including both centers, every embedding and support
// bound, the ridge baseline and the observations used to evaluate rankings.
export const discoveryReleaseSHA256 =
  '5c4ed9ec0687dfcbb50d89d70222fb7e47b5421e0a01178ed2d41e054ede4c9c'

export async function verifyDiscovery(source: DiscoveryAtlas) {
  // API and offline loaders may change object key order. Preserve array order
  // and use standard JSON.stringify number formatting in every JS runtime.
  const serialized = JSON.stringify(source, (_key, value: unknown) => {
    if (value === null || typeof value !== 'object' || Array.isArray(value))
      return value
    const record = value as Record<string, unknown>
    return Object.fromEntries(
      Object.keys(record)
        .sort()
        .map((key) => [key, record[key]]),
    )
  })
  const crypto = globalThis.crypto?.subtle
  if (!crypto)
    throw Error('Web Crypto is required to verify the Discovery release.')
  const digest = await crypto.digest(
    'SHA-256',
    new TextEncoder().encode(serialized),
  )
  const hex = Array.from(new Uint8Array(digest), (byte) =>
    byte.toString(16).padStart(2, '0'),
  ).join('')
  if (hex !== discoveryReleaseSHA256)
    throw Error('Discovery release fingerprint mismatch.')
  // Use only the snapshot that was hashed, even if the caller has since
  // changed the source object while waiting for the digest.
  const data: DiscoveryAtlas = JSON.parse(serialized)
  return { data, roster: checkedRoster(data) }
}

function checkedRoster(data: DiscoveryAtlas) {
  const keys = new Set<string>()
  if (
    data.schema !== 'spectra.discovery.v1' ||
    data.test.length !== data.splits.test.compositions
  )
    throw new Error('Missing held-out compositions.')
  return data.test.map(([key, id, formation, shard, ordinal, n, reference]) => {
    const estimate = predictFormula(data, key)
    if (
      keys.has(key) ||
      key !== estimate.key ||
      !Number.isFinite(reference) ||
      Math.abs(estimate.graph - reference) > 1e-10
    )
      throw new Error('Frozen predictions do not match the loaded network.')
    keys.add(key)
    return { ...estimate, id, formation, shard, ordinal, n }
  })
}
export type Candidate = ReturnType<typeof checkedRoster>[number]

function signedOrder(a: string, b: string) {
  return a === b ? 0 : a < b ? -1 : 1
}
function distance(value: number, target: number) {
  // Compare at 1e-9 eV resolution to avoid platform-specific last-digit ties.
  return Math.round(Math.abs(value - target) * 1e9)
}
function requireInteger(n: number, lo: number, hi: number) {
  if (!Number.isInteger(n) || n < lo || n > hi)
    throw new Error('Selection outside the study range.')
}

export function search(
  data: DiscoveryAtlas,
  roster: Candidate[],
  settings: Search,
) {
  const { targetMeV, toleranceMeV, level, budget, contains, excludes, arity } =
    settings
  requireInteger(targetMeV, -4500, 0)
  requireInteger(toleranceMeV, 1, 500)
  requireInteger(budget, 1, 100)
  requireInteger(arity, 0, 7)
  if (
    [contains, excludes].some((e) => e !== '' && !data.elements.includes(e)) ||
    (contains !== '' && contains === excludes)
  )
    throw new Error('Choose distinct elements for the two filters.')
  const interval = data.calibration.find((c) => c.level === level)
  if (!interval) throw new Error('Unknown interval level.')
  const target = targetMeV / 1000
  const eligible = roster.filter(
    (r) =>
      (!arity || r.species.length === arity) &&
      (!contains || r.species.some((s) => s.element === contains)) &&
      (!excludes || !r.species.some((s) => s.element === excludes)),
  )
  // No observed formation, anchor IDs, polymorph counts or labels enter ranking.
  function rank(field: 'graph' | 'ridge') {
    return [...eligible]
      .sort(
        (a, b) =>
          distance(a[field], target) - distance(b[field], target) ||
          signedOrder(a.key, b.key),
      )
      .slice(0, budget)
  }
  const graph = rank('graph'),
    ridge = rank('ridge')
  const hit = (r: Candidate) =>
    Math.abs(r.formation - target) <= toleranceMeV / 1000 + 1e-12
  return {
    interval,
    eligible,
    graph,
    ridge,
    hits: graph.filter(hit).length,
    ridgeHits: ridge.filter(hit).length,
    available: eligible.filter(hit).length,
  }
}

function identity(data: DiscoveryAtlas) {
  return {
    modelSHA256: data.modelSHA256,
    credit: data.credit,
    inputs: data.inputs,
    target: data.target,
    units: 'eV/atom unless marked meV/atom',
  }
}

export function searchPacket(
  data: DiscoveryAtlas,
  roster: Candidate[],
  settings: Search,
  selected: string,
) {
  const { graph, ridge, interval, hits, ridgeHits, eligible, available } =
    search(data, roster, settings)
  if (graph.length ? !graph.some((r) => r.key === selected) : selected !== '')
    throw new Error('Choose a shortlisted composition.')
  return {
    schema: 'spectra.discovery-search.v1',
    ...identity(data),
    scope:
      'Retrospective search on held-out systems from the 50 meV/atom near-direct multi-row cohort. Interval calibration uses whole systems before search.',
    settings,
    selected,
    interval,
    eligible: eligible.length,
    available,
    hits,
    ridgeHits,
    candidates: graph.map(({ species, ...r }) => ({
      ...r,
      lower: r.graph - interval.radius,
      upper: r.graph + interval.radius,
      outside: species.filter((s) => s.outside).map((s) => s.element),
    })),
    ridgeOrder: ridge.map((r) => r.key),
  }
}

// A virtual substitution replaces every occurrence of one species. It does not
// select a site, check charge balance or assert that a structure is realizable.
export function substitutions(
  data: DiscoveryAtlas,
  formula: string,
  replace: string,
  targetMeV: number,
  ranking: 'graph' | 'general' = 'graph',
) {
  requireInteger(targetMeV, -4500, 0)
  if (ranking !== 'graph' && (ranking !== 'general' || !data.general))
    throw new Error('Unknown substitution model.')
  const estimate = (formula: string) => {
    const screened = predictFormula(data, formula)
    const broad = data.general
    const general = broad
      ? network(broad.network.parameters, screened.species, broad.center)
      : null
    if (general !== null && !Number.isFinite(general))
      throw new Error('Invalid broad model parameters.')
    const generalOutside = broad
      ? screened.species
          .filter((s) => {
            const [, lo, hi] = broad.support[s.index]
            return s.fraction < lo || s.fraction > hi
          })
          .map((s) => s.element)
      : []
    return { ...screened, general, generalOutside }
  }
  const initial = estimate(formula)
  const used = initial.species.map((r) => r.element)
  if (!used.includes(replace))
    throw new Error('Choose an element in the formula to replace.')
  const alternatives = data.elements
    .filter((e) => !used.includes(e))
    .map((element) => {
      const key = initial.species
        .map((s) => (s.element === replace ? element : s.element) + s.count)
        .join('')
      const { species, ...prediction } = estimate(key)
      return {
        element,
        ...prediction,
        outside: species.filter((s) => s.outside).map((s) => s.element),
      }
    })
    .sort(
      (a, b) =>
        distance(a[ranking]!, targetMeV / 1000) -
          distance(b[ranking]!, targetMeV / 1000) || signedOrder(a.key, b.key),
    )
  return {
    schema: 'spectra.discovery-substitution.v1',
    ...identity(data),
    scope:
      'Hypothetical formula substitutions. Training overlap is possible. No calibrated coverage, site geometry, stability or synthesis claim.',
    generalModelSHA256: data.general?.modelSHA256 ?? null,
    ranking,
    targetMeV,
    replace,
    initial,
    alternatives,
  }
}

// Reuse the same test pool across a fixed target grid so the default setting
// is never the sole basis for an inverse-search performance claim.
export function benchmark(data: DiscoveryAtlas, roster: Candidate[]) {
  const windows = Array.from({ length: 17 }, (_, i) => {
    const targetMeV = -4250 + 250 * i
    const r = search(data, roster, { ...defaults, targetMeV })
    return {
      targetMeV,
      available: r.available,
      hits: r.hits,
      ridgeHits: r.ridgeHits,
      random: (r.available * r.graph.length) / roster.length,
      graphOrder: r.graph.map((c) => c.key),
      ridgeOrder: r.ridge.map((c) => c.key),
    }
  })
  return {
    schema: 'spectra.discovery-grid.v1',
    ...identity(data),
    scope:
      'Fixed targets on one held-out pool. A formula may be selected for multiple targets. Random is the expectation for uniform draws without replacement.',
    settings: { budget: defaults.budget, toleranceMeV: defaults.toleranceMeV },
    windows,
    decisions: windows.length * defaults.budget,
    graphHits: windows.reduce((sum, w) => sum + w.hits, 0),
    ridgeHits: windows.reduce((sum, w) => sum + w.ridgeHits, 0),
    expectedHits: windows.reduce((sum, w) => sum + w.random, 0),
  }
}
