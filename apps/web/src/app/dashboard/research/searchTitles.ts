export type Work = [
  doi: string,
  title: string,
  year: number,
  venue: string,
  citations: number,
  sections: string[],
]
export interface Publications {
  sections: string[]
  records: Work[]
}
export interface Latent {
  publication_sha256: string
  stop: string[]
  components: number
  vocabulary: string[]
  idf: number[]
  vectors: string
  basis: string
  explained: number
  cosine_check: number[]
}
const bytes = (x: string) => Uint8Array.from(atob(x), (c) => c.charCodeAt(0))
const unique = <T>(v: T[]) => Array.from(new Set(v))
const magnitude = (x: Float64Array) =>
  Math.sqrt(x.reduce((a, b) => a + b * b, 0))
export function index(data: Publications, model: Latent) {
  const stop = new Set(model.stop)
  const tokens = (s: string) =>
    (
      s
        .normalize('NFKD')
        .replace(/[\u0300-\u036f]/g, '')
        .toLowerCase()
        .match(/[a-z0-9]+/g) ?? []
    ).filter((t) => t.length > 1 && !stop.has(t))
  const terms = data.records.map((r) => tokens(r[1]))
  const vocab = new Map(model.vocabulary.map((v, i) => [v, i]))
  const df = new Map<string, number>()
  for (const row of terms)
    for (const w of unique(row)) df.set(w, (df.get(w) ?? 0) + 1)
  const average = terms.reduce((sum, t) => sum + t.length, 0) / terms.length
  const width = model.components
  const matrix = new DataView(bytes(model.basis).buffer)
  const docs = new Int8Array(bytes(model.vectors).buffer)
  if (
    docs.length !== width * terms.length ||
    matrix.byteLength !== vocab.size * width * 2
  )
    throw new Error('Inconsistent publication index')
  const norms = terms.map((_, i) =>
    Math.sqrt(
      docs
        .subarray(i * width, (i + 1) * width)
        .reduce((sum, n) => sum + n * n, 0),
    ),
  )
  function query(text: string) {
    const doi = text
      .trim()
      .toLowerCase()
      .replace(/^https?:\/\/doi.org\//, '')
    const raw = tokens(text),
      words = unique(raw)
    const weights = words.map((w) =>
      Math.log(
        1 + (terms.length - (df.get(w) ?? 0) + 0.5) / ((df.get(w) ?? 0) + 0.5),
      ),
    )
    const mass = weights.reduce((a, b) => a + b, 0)
    const q = new Float64Array(width)
    for (const t of words) {
      const z = vocab.get(t)
      if (z === undefined) continue
      const weight =
        model.idf[z] * (1 + Math.log(raw.filter((w) => w === t).length))
      for (let j = 0; j < width; j++)
        q[j] += weight * matrix.getInt16((z * width + j) * 2, true)
    }
    const norm = magnitude(q)
    return (i: number, all: boolean) => {
      if (!text.trim()) return 1
      if (doi.startsWith('10.')) return data.records[i][0] === doi ? 1 : 0
      const row = terms[i]
      let bm = 0
      for (let j = 0; j < words.length; j++) {
        let f = 0
        for (const token of row) if (token === words[j]) f++
        if (all && !f) return 0
        if (f)
          bm +=
            (weights[j] * f * 2.2) /
            (f + 1.2 * (0.25 + (0.75 * row.length) / average))
      }
      if (!bm || !mass) return 0
      let dot = 0
      if (norm && norms[i]) {
        for (let j = 0; j < width; j++) dot += q[j] * docs[i * width + j]
        dot /= norm * norms[i]
      }
      return (0.75 * bm) / mass + 0.25 * Math.max(0, dot)
    }
  }
  function search(
    a: string,
    b: string,
    section: string,
    since: number,
    all: boolean,
    sort: string,
  ) {
    const left = query(a),
      right = query(b),
      both = Boolean(b.trim() && a.trim())
    return data.records
      .flatMap((row, i) => {
        if (row[2] < since || (section && !row[5].includes(section))) return []
        const v = left(i, all)
        if (!v) return []
        const w = right(i, all)
        if (!w) return []
        return [{ row, score: both ? (2 * v * w) / (v + w) : a.trim() ? v : w }]
      })
      .sort(
        (x, y) =>
          (sort === 'recent'
            ? y.row[2] - x.row[2]
            : sort === 'cited'
              ? y.row[4] - x.row[4]
              : 0) ||
          y.score - x.score ||
          y.row[2] - x.row[2] ||
          x.row[0].localeCompare(y.row[0]),
      )
  }
  return { search, tokens }
}
