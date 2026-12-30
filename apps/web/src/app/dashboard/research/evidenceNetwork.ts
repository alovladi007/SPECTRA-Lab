import type { Publications } from './searchTitles'
import type { Reports } from './Reported'
import type { Measurements } from './Measured'
import type { Junctions } from './diodeModel'
import type { SemAtlas } from './semModel'
import type { Sky } from './skyModel'
import type { LinkRow } from './Screen'
import type { Materials, MaterialRow, SourceKey } from './materialModel'
import type { StructureRecord } from './structureModel'
import type { Proposals } from './Hypotheses'
import type { Card } from './Evidence'

export type Inputs = {
  materials: Materials
  structures: StructureRecord[]
  links: LinkRow[]
  publications: Publications
  reported: Reports
  measured: Measurements
  junction: Junctions
  sky: Sky
  sem: SemAtlas
  proposals: Proposals
  evidence: Card[]
}
export const kinds = [
  'Material',
  'Calculation',
  'Measurement',
  'Device',
  'Process',
  'Publication',
  'Patent',
  'Study',
  'Topic',
] as const
export type Kind = (typeof kinds)[number]
type Origin = {
  source: SourceKey
  sourceLabel: string
  record: string
  releaseSHA256: string
  archiveSHA256: string
  archiveFile?: string
  shard: number | null
  ordinal: number | null
  cellSHA256?: string
}
export type Entity = {
  id: string
  name: string
  kind: Kind
  note: string
  ref?: string
  area?: string
  formula?: string
  composition?: string
  provenance?: Origin
  gapEV?: number | null
  spaceGroup?: number | null
  cell?: string
}
export type Edge = { from: string; to: string; relation: string; basis: string }
export type Link = { node: string; edge: number }
export type Graph = {
  nodes: Map<string, Entity>
  edges: Edge[]
  neighbors: Map<string, Link[]>
}

export function comparisonFormula(
  node: Entity,
  materials: Materials,
  full: boolean,
) {
  if (!node.composition || (!full && !materials.formulas[node.composition]))
    return undefined
  return node.formula
}

// Subject tags for individual US publication records. Tags do not imply
// coverage, patent family membership, an implementation or a legal conclusion.
const patents: [string, string, string[], string[]][] = [
  ['US2524035A', 'Three-electrode semiconductor circuits', [], ['Transistor']],
  [
    'US2981877A',
    'Integrated semiconductor interconnects',
    [],
    ['Interconnect fabrication'],
  ],
  ['US3025589A', 'Planar semiconductor fabrication', [], ['Diffusion']],
  [
    'US3102230A',
    'Field control of a semiconductor device',
    [],
    ['Field-effect transistor'],
  ],
  [
    'US3356858A',
    'Complementary transistor circuits',
    [],
    ['Field-effect transistor'],
  ],
  ['US3911376A', 'GaAs injection lasers', ['GaAs'], ['Laser diode']],
  [
    'US4098919A',
    'Electroluminescent film processing',
    [],
    ['Thin-film deposition'],
  ],
  [
    'US5880486A',
    'GaN light-emitting semiconductor structures',
    ['GaN'],
    ['Light-emitting diode'],
  ],
  [
    'US20010020485A1',
    'Integrated thin-film silicon solar cells',
    ['Si'],
    ['Solar cell'],
  ],
  [
    'US7727828B2',
    'Gate dielectric fabrication',
    ['HfO2'],
    ['Field-effect transistor', 'Gate dielectric fabrication'],
  ],
  [
    'US20140151634A1',
    'Semipolar GaN emitters',
    ['GaN'],
    ['Light-emitting diode'],
  ],
  ['US11469333B1', 'Counter-doped SiC rectifiers', ['SiC'], ['Schottky diode']],
  ['US11428650B2', 'X-ray overlay metrology', [], ['Overlay metrology']],
  [
    'US12288706B2',
    'Tomography for X-ray scattering metrology',
    [],
    ['X-ray scattering'],
  ],
]
const terms: [string, RegExp, string?][] = [
  [
    'Field-effect transistor',
    /\b(?:(?:MOS|Fin|JF|MIS|HF|H|T|n|p|G|Si|CNT|TF|J)?FETs?|field[ -]effect transistors?)\b/i,
    'SKY130',
  ],
  ['Transistor', /\btransistors?\b/i, 'Transistors'],
  ['Laser diode', /\b(?:laser diodes?|diode lasers?)\b/i],
  ['Schottky diode', /\bSchottky(?: barrier)? diodes?\b/i, 'Diodes'],
  ['Light-emitting diode', /\b(?:light[ -]emitting diodes?)\b/i],
  ['Solar cell', /\bsolar cells?\b/i],
  ['Diode', /\bdiodes?\b/i, 'Diodes'],
]
const processes: [string, RegExp, string?][] = [
  ['Diffusion', /\bdiffusion\b/i],
  ['Interconnect fabrication', /\binterconnects?\b/i],
  [
    'Thin-film deposition',
    /\b(?:thin[ -]film deposition|atomic layer deposition|chemical vapou?r deposition|physical vapou?r deposition)\b/i,
    'Film design',
  ],
  ['Gate dielectric fabrication', /\bgate dielectrics?\b/i],
  [
    'Overlay metrology',
    /\boverlay (?:metrology|measurement|error|accuracy)\b/i,
    'Overlay',
  ],
  [
    'X-ray scattering',
    /\b(?:X[ -]?ray (?:scattering|diffraction)|XRD)\b/i,
    'Diffraction',
  ],
  [
    'Scanning electron microscopy',
    /\bscanning electron microscop(?:e|y)\b/i,
    'SEM metrology',
  ],
]
const plain = (key: string) => key.replace(/(?<![0-9])1(?![0-9])/g, '')
const doi = (s: string) => 'doi:' + s.trim().toLowerCase()
const url = (s: string) =>
  'https://doi.org/' + s.replaceAll('#', '%23').replaceAll('?', '%3F')

// Source display labels can contain a group multiplier, e.g. Na2Zn(GeS3)2.
// Only whole input strings participate. Never run this parser on title text.
function atoms(text: string) {
  if (!text || text.length > 80) return
  const counts = new Map<string, number>()
  let group: Map<string, number> | undefined
  let offset = 0
  for (const match of text.matchAll(/([A-Z][a-z]?|\(|\))([1-9]\d{0,3})?/g)) {
    if (match.index !== offset) return
    const [token, symbol, amount] = match
    offset += token.length
    const n = Number(amount ?? 1)
    if (symbol === '(') {
      if (amount || group) return
      group = new Map()
    } else if (symbol === ')') {
      if (!group?.size) return
      for (const [s, value] of group)
        counts.set(s, (counts.get(s) ?? 0) + value * n)
      group = undefined
    } else {
      const current = group ?? counts
      current.set(symbol, (current.get(symbol) ?? 0) + n)
    }
  }
  if (offset === text.length && !group && counts.size) return counts
}
function composition(counts: ReturnType<typeof atoms>) {
  if (!counts) return undefined
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a)
  const factor = Array.from(counts.values()).reduce(gcd)
  return Array.from(counts.keys())
    .sort()
    .map((s) => s + counts.get(s)! / factor)
    .join('')
}
function parentKey(r: Proposals['shortlist'][number]) {
  const key = composition(atoms(r.parent_formula))
  const candidate = atoms(r.formula)
  const [removed, added] = r.substitution
  // Every shortlisted proposal replaces one complete species. Check the
  // archived parent label independently by undoing that substitution.
  if (!key || !candidate?.has(added) || candidate.has(removed))
    throw Error('Invalid substitution for ' + r.parent)
  candidate.set(removed, candidate.get(added)!)
  candidate.delete(added)
  if (composition(candidate) !== key)
    throw Error(
      'Parent composition disagrees with substitution for ' + r.parent,
    )
  return key
}

type Calculation = Pick<
  MaterialRow,
  | 'id'
  | 'source'
  | 'composition'
  | 'formula'
  | 'method'
  | 'gap'
  | 'sg'
  | 'shard'
> & {
  ordinal: number | null
  cell_digest?: string | null
  area?: string
}
function origin(d: Materials, row: Calculation): Origin {
  const { source, id, shard, ordinal } = row
  const release = d.sources[source]
  const file = shard === null ? undefined : release.files?.[shard]
  if (
    (source === 'pbe'
      ? !Number.isInteger(shard) || !file || ordinal === null
      : shard !== null) ||
    (ordinal !== null &&
      (!Number.isInteger(ordinal) ||
        ordinal < 0 ||
        ordinal >= (file?.[2] ?? release.raw)))
  )
    throw Error('Invalid archive position for ' + id)
  return {
    source,
    sourceLabel: release.label,
    record: id,
    shard,
    ordinal,
    releaseSHA256: release.sha256,
    archiveSHA256: file?.[1] ?? release.sha256,
    archiveFile: file?.[0],
    cellSHA256: row.cell_digest ?? undefined,
  }
}

export function buildGraph(d: Inputs): Graph {
  const nodes = new Map<string, Entity>(),
    edges: Edge[] = [],
    neighbors = new Map<string, Link[]>()
  const seen = new Set<string>()
  function add(node: Entity) {
    if (!nodes.has(node.id)) {
      nodes.set(node.id, node)
      neighbors.set(node.id, [])
    }
    return node.id
  }
  function connect(from: string, to: string, relation: string, basis: string) {
    const key = JSON.stringify([from, to, relation, basis])
    if (seen.has(key)) return
    if (!nodes.has(from) || !nodes.has(to))
      throw Error('Unresolved evidence record ' + from + ' / ' + to)
    seen.add(key)
    const edge = edges.length
    edges.push({ from, to, relation, basis })
    neighbors.get(from)!.push({ node: to, edge })
    neighbors.get(to)!.push({ node: from, edge })
  }
  const names = new Map(Object.entries(d.materials.formulas))
  for (const r of d.links) {
    if (composition(atoms(r.formula)) !== r.composition)
      throw Error('Crosswalk formula disagrees with ' + r.id)
    if (!names.has(r.composition)) names.set(r.composition, r.formula)
  }
  const parents = d.proposals.shortlist.map((r) => {
    const key = parentKey(r)
    if (!names.has(key)) names.set(key, r.parent_formula)
    return { r, key }
  })
  function material(key: string) {
    const name = names.get(key) ?? plain(key)
    return add({
      id: 'composition:' + key,
      kind: 'Material',
      name,
      note: 'Reduced composition · ' + key,
      composition: key,
      // Materials search accepts plain integer formulas.
      formula: name.includes('(') ? plain(key) : name,
    })
  }
  // Keep title mining restricted to the original curated, case-sensitive
  // tokens. New display aliases are for explicit formula searches only.
  const formulas = new Map<string, string>()
  for (const [key, label] of Object.entries(d.materials.formulas)) {
    if (composition(atoms(label)) !== key)
      throw Error('Ambiguous title formula ' + label)
    const id = material(key)
    if (label.length >= 2) formulas.set(label, id)
  }
  const labels = new Map<string, string>()
  for (const [name, , area] of [...terms, ...processes]) {
    const device = terms.some((t) => t[0] === name)
    labels.set(
      name,
      add({
        id: (device ? 'device:' : 'process:') + name,
        name,
        kind: device ? 'Device' : 'Process',
        note: 'Subject heading assigned by SPECTRA',
        area,
      }),
    )
  }
  for (const [record, title, materials, topics] of patents) {
    const id = add({
      id: 'patent:' + record,
      name: record,
      kind: 'Patent',
      note: title,
      ref: 'https://patents.google.com/patent/' + record + '/en',
    })
    for (const formula of materials)
      connect(
        id,
        formulas.get(formula)!,
        'discusses material',
        'Curated subject · ' + title,
      )
    for (const t of topics)
      connect(
        id,
        labels.get(t)!,
        'discusses subject',
        'Curated subject · ' + title,
      )
  }
  for (const [key, title, year, venue, , sections] of d.publications.records) {
    const id = add({
      id: doi(key),
      kind: 'Publication',
      name: title,
      note: [year, venue, key].filter(Boolean).join(' · '),
      ref: url(key),
      area: 'Literature',
    })
    for (const subject of sections) {
      connect(
        id,
        add({
          id: 'topic:' + subject,
          kind: 'Topic',
          name: subject,
          note: 'Crossref search collection',
          area: 'Literature',
        }),
        'indexed under',
        'Publication collection metadata',
      )
    }
    for (const word of new Set(title.match(/[A-Za-z0-9]+/g))) {
      const match = formulas.get(word)
      if (match)
        connect(
          id,
          match,
          'title contains',
          'Exact case-sensitive token · ' + word,
        )
    }
    for (const [label, test] of [...terms, ...processes]) {
      const match =
        title.match(test) ??
        (label === 'Light-emitting diode' ? title.match(/\bLEDs?\b/) : null)
      if (match)
        connect(
          id,
          labels.get(label)!,
          'title mentions',
          'Title text · ' + match[0],
        )
    }
  }
  for (const [key, r] of Object.entries(d.reported.catalog)) {
    for (const [gap, source] of r.examples) {
      const id = add({
        id: doi(source),
        kind: 'Publication',
        name: source,
        note: 'Text-mined band gap example · Dong et al.',
        ref: url(source),
        area: 'Models',
      })
      connect(
        id,
        material(key),
        'reported gap example',
        gap + ' eV · mined DOI summary · ' + d.reported.info.doi,
      )
    }
  }
  for (const [path, key] of d.measured.index) {
    const id = add({
      id: 'xrd:' + path,
      kind: 'Measurement',
      name: path,
      note: 'opXRD · supplied phase label ' + plain(key),
      area: 'Diffraction',
      ref: url(d.measured.doi),
    })
    connect(id, material(key), 'has phase label', 'opXRD record · ' + path)
    connect(
      id,
      labels.get('X-ray scattering')!,
      'uses method',
      'Powder diffraction · opXRD',
    )
  }
  const cells = new Set(d.structures.map((s) => s.id))
  function calculation(r: Calculation) {
    const key = r.source + ':' + r.id
    const prior = nodes.get(key)
    // The portable rows, crosswalk and hypothesis list overlap. Keep the
    // most complete source location and one composition edge per calculation.
    if (prior) {
      const p = prior.provenance
      if (
        !p ||
        prior.composition !== r.composition ||
        prior.gapEV !== r.gap ||
        prior.spaceGroup !== r.sg ||
        p.shard !== r.shard ||
        (r.ordinal !== null && p.ordinal !== r.ordinal) ||
        (r.cell_digest && p.cellSHA256 !== r.cell_digest)
      )
        throw Error('Conflicting calculation metadata for ' + key)
      prior.area ??= r.area
      return key
    }
    const family = material(r.composition)
    const provenance = origin(d.materials, r)
    const id = add({
      id: key,
      kind: 'Calculation',
      name: r.id,
      provenance,
      area: r.area,
      composition: r.composition,
      gapEV: r.gap,
      spaceGroup: r.sg,
      note:
        r.formula +
        ' · ' +
        r.method +
        ' · ' +
        (r.gap === null ? 'gap missing' : r.gap + ' eV gap') +
        (r.shard === null ? '' : ' · shard ' + r.shard) +
        (r.ordinal === null ? '' : ' · row ' + r.ordinal),
      formula: nodes.get(family)!.formula,
      cell:
        (r.source === 'pbe' || r.source === 'bulk') && cells.has(r.id)
          ? r.id
          : undefined,
      ref: url(d.materials.sources[r.source].doi),
    })
    connect(
      id,
      family,
      'has composition',
      provenance.sourceLabel + ' · ' + r.id,
    )
    return id
  }
  for (const r of d.materials.rows) calculation(r)
  for (const r of d.links) {
    const a = calculation({
      id: r.id,
      source: 'pbe',
      formula: r.formula,
      composition: r.composition,
      method: 'PBE',
      shard: r.shard,
      ordinal: r.ordinal,
      gap: r.gap,
      sg: r.sg,
      area: 'Crystal screen',
    })
    const b = calculation({
      id: r.jid,
      source: 'bulk',
      formula: r.formula,
      composition: r.composition,
      method: 'optB88-vdW',
      // Shard and ordinal on a crosswalk row refer to Alexandria only.
      shard: null,
      ordinal: null,
      gap: r.opt,
      sg: r.sg,
      area: 'Crystal screen',
    })
    connect(
      a,
      b,
      'matched to',
      'Unique crosswalk · ' + r.composition + ' · space group ' + r.sg,
    )
  }
  for (const { r, key } of parents) {
    const parent = calculation({
      id: r.parent,
      source: 'pbe',
      formula: r.parent_formula,
      composition: key,
      method: 'PBE',
      shard: r.shard,
      ordinal: r.ordinal,
      gap: r.parent_gap,
      sg: r.sg,
      area: 'Hypotheses',
    })
    const candidate = add({
      id: 'candidate:' + r.formula,
      kind: 'Study',
      name: r.formula,
      note: 'Virtual substitution in ' + r.parent_formula,
      area: 'Hypotheses',
    })
    connect(
      candidate,
      parent,
      'derived from',
      'Proposed substitution · ' + r.substitution.join(' → '),
    )
  }
  d.sky.pairs.forEach((r, index) => {
    const family = r.path.split('/')[2]
    const familyId = add({
      id: 'sky:' + family,
      kind: 'Device',
      name: family,
      note: 'SKY130 measurement family',
      area: 'SKY130',
    })
    connect(
      familyId,
      labels.get('Field-effect transistor')!,
      'is a device family',
      'SKY130 · ' + d.sky.revision,
    )
    const id = add({
      id: 'sky-pair:' + index,
      kind: 'Measurement',
      name: 'SKY130 pair ' + index,
      note: r.points + ' bias points · ' + r.path,
      area: 'SKY130',
    })
    connect(
      id,
      familyId,
      'recorded for',
      'Paired drain and gate sweeps · ' + r.hashes.join(' / '),
    )
  })
  for (const [name, t] of Object.entries(d.junction.traces)) {
    const model = name.split('_')[0].toUpperCase()
    const device = add({
      id: 'diode:' + model,
      kind: 'Device',
      name: model,
      note: 'Spitzlsperger Technologies GmbH',
      area: 'Diodes',
    })
    connect(
      device,
      labels.get('Diode')!,
      'is a device family',
      'Diode I–V measurements',
    )
    const id = add({
      id: 'trace:' + name,
      kind: 'Measurement',
      name,
      note: t.points.length + ' readings',
      area: 'Diodes',
      ref: d.junction.source,
    })
    connect(id, device, 'recorded for', 'Trace SHA-256 · ' + t.sha256)
  }
  for (const image of d.sem.images) {
    const id = add({
      id: 'sem:' + image.sha256,
      kind: 'Measurement',
      name: image.url.split('/').pop()!,
      note: 'University of Bath · ' + d.sem.doi,
      area: 'SEM metrology',
      ref: url(d.sem.doi),
    })
    connect(
      id,
      labels.get('Scanning electron microscopy')!,
      'uses method',
      'Image SHA-256 · ' + image.sha256,
    )
  }
  for (const card of d.evidence) {
    const id = add({
      id: 'study:' + card.id,
      kind: 'Study',
      name: card.title,
      note: card.limit,
      area: card.area,
    })
    connect(
      id,
      add({
        id: 'area:' + card.area,
        kind: 'Topic',
        name: card.area,
        note: 'Research area',
        area: card.area,
      }),
      'reviewed in',
      'SPECTRA evidence cards',
    )
  }
  return { nodes, edges, neighbors }
}

export function find(
  graph: Graph,
  term: string,
  kind: Kind | 'All',
  limit = 20,
) {
  const query = term.trim()
  const q = query.toLowerCase()
  const formula = composition(atoms(query))
  const exact: string[] = [],
    best: string[] = [],
    chemical: string[] = [],
    prefix: string[] = [],
    other: string[] = []
  for (const node of graph.nodes.values()) {
    if (kind !== 'All' && node.kind !== kind) continue
    const name = node.name.toLowerCase(),
      id = node.id.toLowerCase()
    if (formula && node.kind === 'Material' && node.composition === formula)
      exact.push(node.id)
    else if (node.id === query || node.name === query) exact.push(node.id)
    else if (name === q || id === q) best.push(node.id)
    else if (formula && node.composition === formula) chemical.push(node.id)
    else if (name.startsWith(q)) prefix.push(node.id)
    else if ((name + ' ' + id + ' ' + node.note.toLowerCase()).includes(q))
      other.push(node.id)
  }
  return {
    total:
      exact.length +
      best.length +
      chemical.length +
      prefix.length +
      other.length,
    ids: [...exact, ...best, ...chemical, ...prefix, ...other].slice(0, limit),
  }
}
export function trace(
  graph: Graph,
  start: string,
  end: string,
  allowMentions: boolean,
) {
  if (!graph.nodes.has(start) || !graph.nodes.has(end)) return null
  const q = [start],
    seen = new Map<string, Link>()
  for (let i = 0; i < q.length; i++) {
    const id = q[i]
    if (id === end) {
      const hops: Edge[] = []
      let at = id
      while (at !== start) {
        const step = seen.get(at)!
        hops.unshift(graph.edges[step.edge])
        at = step.node
      }
      return hops
    }
    for (const hop of graph.neighbors.get(id) ?? []) {
      if (hop.node === start || seen.has(hop.node)) continue
      const edge = graph.edges[hop.edge]
      if (!allowMentions && /^(title |indexed under)/.test(edge.relation))
        continue
      seen.set(hop.node, { node: id, edge: hop.edge })
      q.push(hop.node)
    }
  }
  return null
}
