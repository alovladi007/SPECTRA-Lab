// Frozen 50 meV/atom test roster. Only a failure witness identifies first failure.
export const windows = [5, 10, 25, 50]
export const scales = [0, 10, 25, 50] // zero selects equal weights
const draws = 2000
const seed = 5713
const mean = xs => xs.reduce((a, x) => a + x, 0) / xs.length

export function bounds(known, optional) {
  if (!known.length) throw Error('Empty confirmed cohort')
  const sorted = [...optional].sort((a, b) => a - b)
  const sum = known.reduce((a, b) => a + b, 0)
  function extreme(xs, pick) {
    let total = sum, best = sum / known.length
    xs.forEach((x, i) => {
      total += x
      best = pick(best, total / (known.length + i + 1))
    })
    return best
  }
  return [extreme(sorted, Math.min), extreme(sorted.reverse(), Math.max)]
}

function interval(values) {
  values.sort((a, b) => a - b)
  function q(p) {
    const i = (values.length - 1) * p, j = Math.floor(i)
    return values[j] + (values[j + 1] - values[j]) * (i - j)
  }
  return [q(0.025), q(0.975)]
}

// Resample entire element sets. Each column shares the same draws.
async function bootstrap(groups, signal) {
  const rows = [...groups.keys()].sort().map(k => groups.get(k))
  const samples = rows[0].slice(1).map(() => [])
  let state = seed
  for (let i = 0; i < draws; i++) {
    if (signal && i % 128 === 0) {
      await new Promise(resolve => setTimeout(resolve, 0))
      signal.throwIfAborted()
    }
    const sums = Array(rows[0].length).fill(0)
    for (let j = 0; j < rows.length; j++) {
      state ^= state << 13
      state ^= state >>> 17
      state ^= state << 5
      const row = rows[Math.floor((state >>> 0) * rows.length / 4294967296)]
      for (let k = 0; k < row.length; k++) sums[k] += row[k]
    }
    for (let k = 0; k < samples.length; k++) samples[k].push(sums[k+1] / sums[0])
  }
  return samples.map(interval)
}

function add(groups, key, values) {
  if (!groups.has(key)) groups.set(key, Array(values.length + 1).fill(0))
  const row = groups.get(key)
  row[0]++
  values.forEach((v, i) => { row[i+1] += v })
}

function passes([formation, gap, direct, hull]) {
  if (![formation, gap, direct, hull].every(Number.isFinite)) throw Error('Missing value')
  return gap >= 0.5 && gap <= 3 && direct >= gap && direct <= gap + 0.05 + 1e-10 &&
    hull >= 0 && hull <= 0.05
}

export async function evaluate(data, window, signal) {
  if (!windows.includes(window)) throw Error('Unsupported window')
  const rows = data.ranking
  const known = [], optional = [], groups = new Map(), pairs = new Map()
  const weights = scales.map(() => [])
  const prevalence = data.splits.train.positive / data.splits.train.n
  let pairInside = 0, pairConflicts = 0
  const truth = rows.map(r => {
    const delta = 1000 * (r.witness[2] - r.anchor[0])
    const failed = !passes(r.witness.slice(2))
    if (!passes(r.anchor) || !(delta > 0 && delta <= 50 + 1e-9) ||
        Number(failed) !== r.observed || failed !== (r.hits < r.n) ||
        !Number.isInteger(r.hits) || !Number.isInteger(r.n) ||
        r.n < 2 || r.hits < 1 || r.hits > r.n ||
        ![r.score, r.prior].every(x => x > 0 && x < 1))
      throw Error('Invalid witness at ' + r.key)
    const inside = delta <= window + 1e-9
    const y = Number(inside && failed)
    const gain = (r.prior - y) ** 2 - (r.score - y) ** 2
    add(groups, r.system, [gain])
    if (inside) known.push(gain)
    else if (failed && r.hits > 1) optional.push(gain)
    if (r.n === 2) {
      pairInside += Number(inside)
      pairConflicts += y
      const values = scales.map(s => s ? y / (1 + Math.exp(delta / s)) : y / 2)
      add(pairs, r.system, values)
      values.forEach((v, i) => weights[i].push(v))
    }
    return y
  })
  function metric(scores) {
    return {
      mean: mean(scores),
      brier: mean(scores.map((p, i) => (p - truth[i]) ** 2)),
      logLoss: mean(scores.map((p, i) => -Math.log(truth[i] ? p : 1 - p))),
    }
  }
  const model = metric(rows.map(r => r.score))
  const spaceGroup = metric(rows.map(r => r.prior))
  const constant = metric(rows.map(() => prevalence))
  const ci = await bootstrap(pairs, signal)
  return {
    window, n: rows.length, systems: groups.size, conflicts: truth.filter(Boolean).length,
    model, spaceGroup, constant,
    gain: spaceGroup.brier - model.brier, interval: (await bootstrap(groups, signal))[0],
    confirmed: known.length, uncertain: optional.length, bounds: bounds(known, optional),
    pairCount: weights[0].length, pairSystems: pairs.size, pairInside, pairConflicts,
    mixtures: scales.map((scale, i) => ({scale, mean: mean(weights[i]), interval: ci[i]})),
  }
}

export async function witnessStudy(data, signal) {
  const reference = await evaluate(data, 50, signal)
  if (reference.n !== 1957 || reference.systems !== 1525 || reference.conflicts !== 944 ||
      new Set(data.ranking.map(r => r.key)).size !== reference.n)
    throw Error('Unexpected held-out cohort')
  for (const method of ['model', 'constant', 'spaceGroup'])
    for (const k of ['mean', 'brier', 'logLoss'])
      if (!(Math.abs(reference[method][k] - data.metrics[method][k]) < 1e-11))
        throw Error('Baseline mismatch')
  const series = []
  for (const w of windows)
    series.push(w === 50 ? reference : await evaluate(data, w, signal))
  return series
}

export function witnessPacket(data, credit, series, window, scale) {
  if (!windows.includes(window) || !scales.includes(scale)) throw Error('Invalid selection')
  return {
    schema: 'spectra.phase-witness.v1', credit, inputs: data.inputs,
    modelSHA256: '6485173b37f5bfabfdf8f323b0c0275778685cc76cf5c458b4e760dbba5e322b',
    protocol: 'research/phase_witness.md', window, scale,
    units: 'Windows and exponential scales in meV/atom. Scale 0 means equal weights.',
    outcome: 'Any near-direct failure by window on the fixed 50 meV/atom test roster. No alternative counts as no conflict.',
    gain: 'Space-group Brier minus model Brier. Bounds vary unknown eligibility on this roster.',
    mixture: 'Mean failure weight across all exact pairs at 50, including pairs with no alternative inside the chosen window.',
    bootstrap: {draws, seed, generator: 'xorshift32', cluster: 'element set', percentiles: [2.5, 97.5]},
    series,
  }
}
