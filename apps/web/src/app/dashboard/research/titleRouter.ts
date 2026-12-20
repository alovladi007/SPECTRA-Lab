type Quality = {
  n: number
  correct: number
  top3: number
  macro_f1: number
  log_loss: number
}
export interface TitleRouter {
  source_sha256: string
  fields: string[]
  stop: string[]
  terms: string[]
  idf: number[]
  weights: string
  bias: number[]
  scale: number
  temperature: number
  regularization: number
  train: number
  validation: Quality
  test: Quality
  overlap: number
  quantized_top1_changes: number
  decisions: [
    index: number,
    target: number,
    predicted: number,
    score: number,
    known: number,
  ][]
  stress: {
    mask: string[]
    masked: number[]
    correct: number
    empty: number
    seed: number
    control: number[]
  }
}

export function buildRouter(m: TitleRouter) {
  const codes = new Map(m.terms.map((word, i) => [word, i]))
  const stop = new Set(m.stop),
    mask = new Set(m.stress.mask)
  const n = m.fields.length
  const weights = new Int8Array(
    Uint8Array.from(atob(m.weights), (c) => c.charCodeAt(0)).buffer,
  )
  if (
    weights.length !== n * m.terms.length ||
    m.idf.length !== m.terms.length ||
    m.bias.length !== n ||
    !(m.temperature > 0)
  )
    throw new Error('Invalid title weights')
  function features(word: string) {
    const result = ['=' + word],
      pad = '_' + word + '_'
    for (const size of [3, 4])
      for (let i = 0; i + size <= pad.length; i++)
        result.push(pad.slice(i, i + size))
    return result
  }
  return (title: string, hideQueries = false) => {
    const words = (
      title
        .normalize('NFKD')
        .replace(/[\u0300-\u036f]/g, '')
        .toLowerCase()
        .match(/[a-z0-9]{2,}/g) ?? []
    ).filter((w) => !stop.has(w))
    const removed = hideQueries ? words.filter((w) => mask.has(w)) : []
    const used = words.filter((w) => !hideQueries || !mask.has(w))
    const counts = new Map<number, number>()
    for (const w of used)
      for (const term of features(w)) {
        const i = codes.get(term)
        if (i !== undefined) counts.set(i, (counts.get(i) ?? 0) + 1)
      }
    if (!counts.size) return null
    const unique = Array.from(new Set(used))
    const known = unique.filter((w) => codes.has('=' + w))
    // Compute normalized TF-IDF once for each distinct feature. The features
    // can be shared by several words, so explanations divide them by frequency.
    let norm = 0
    const vector = new Map<number, number>()
    for (const [i, count] of counts) {
      const value = (1 + Math.log(count)) * m.idf[i]
      vector.set(i, value)
      norm += value ** 2
    }
    const scale = m.scale / Math.sqrt(norm) / m.temperature
    const logits = m.bias.map((b) => b / m.temperature)
    for (const [i, v] of vector)
      for (let k = 0; k < n; k++) logits[k] += v * scale * weights[i * n + k]
    const highest = Math.max(...logits),
      scores = logits.map((v) => Math.exp(v - highest))
    const total = scores.reduce((a, b) => a + b)
    const ranked = scores
      .map((v, id) => ({ id, field: m.fields[id], score: v / total }))
      .sort((a, b) => b.score - a.score)
    const a = ranked[0].id,
      b = ranked[1].id
    const effect = new Map<string, number>()
    for (const w of used)
      for (const term of features(w)) {
        const i = codes.get(term)
        if (i === undefined) continue
        const value =
          (vector.get(i)! * scale * (weights[i * n + a] - weights[i * n + b])) /
          counts.get(i)!
        effect.set(w, (effect.get(w) ?? 0) + value)
      }
    const contributions = Array.from(effect, ([word, margin]) => ({
      word,
      margin,
    })).sort((x, y) => Math.abs(y.margin) - Math.abs(x.margin))
    return {
      ranked,
      known,
      removed,
      contributions,
      intercept: (m.bias[a] - m.bias[b]) / m.temperature,
      margin: logits[a] - logits[b],
    }
  }
}

export function reviewRule(score: number, known: number, threshold: number) {
  return known < 2 || score * 100 < threshold
}
export function retention(m: TitleRouter, threshold: number) {
  const retained = m.decisions.filter(
    ([, , , p, k]) => !reviewRule(p, k, threshold),
  )
  return {
    n: retained.length,
    correct: retained.filter(([, t, p]) => t === p).length,
  }
}
