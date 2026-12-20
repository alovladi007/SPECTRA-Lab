import type { LinkRow, RecordRow, Row } from './Screen'
import type { CrystalBounds, Sensitivity } from './crystalSelection'

type Engine = Pick<
  typeof import('./crystalSelection'),
  'split' | 'screenCollection' | 'screenSensitivity'
>
type Inputs = {
  manifest: string
  links: LinkRow[]
  geometry: Record<string, { geometry: string; volume_ratio: number }>
  portable: Row[]
  mounted?: (url: string, body: unknown) => Promise<unknown>
}
type Page = { rows: RecordRow[]; more: boolean }
type Selection = ReturnType<Engine['screenCollection']>
export const pageSize = 30
export const methods = [
  'Paired calculations',
  'On-hull index',
  'Full PBE database',
]
export const credit =
  'Alexandria PBE 2025.07.02 · Cavignac et al., doi:10.1088/2515-7639/ae6620 · CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ · SPECTRA projection and screening. JARVIS-DFT doi:10.6084/m9.figshare.6815699.v11 where linked.'

// Both directions use the same fields, page size and attribution.
export function screenArchive(
  settings: {
    mode: number
    grade: string
    query: string
    filters: CrystalBounds
    page: number
    complete: boolean
  },
  inputs: Pick<Inputs, 'manifest' | 'geometry'>,
  result: Selection | Page,
  sensitivity?: Sensitivity,
) {
  const { mode, grade, query, filters, page, complete } = settings
  const offset = complete ? 0 : page * pageSize
  const items =
    complete || mode === 2
      ? result.rows
      : result.rows.slice(offset, offset + pageSize)
  return {
    credit,
    source: methods[mode],
    manifest: mode === 2 ? undefined : inputs.manifest,
    provenance:
      mode === 2
        ? 'Each file and SHA-256 comes from the mounted source table. Shard and ordinal start at zero.'
        : 'Bundled Alexandria manifest SHA-256. Shard and ordinal start at zero.',
    filters,
    geometryFilter: mode === 0 ? grade : null,
    query: mode === 2 ? '' : query,
    units: { gap: 'eV', hull: 'eV/atom', direct_margin: 'eV' },
    scope: complete ? 'cohort' : 'page',
    page: complete ? null : page,
    offset,
    limit: complete ? null : pageSize,
    more: complete
      ? false
      : 'more' in result
        ? result.more
        : offset + pageSize < result.rows.length,
    audit: 'audit' in result ? result.audit : undefined,
    sensitivity,
    rows: items.map((r) =>
      mode === 0 ? { ...r, ...inputs.geometry[r.id] } : r,
    ),
  }
}

function requireMatch(ok: unknown, message: string): asserts ok {
  if (!ok) throw Error(message)
}
function object(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === 'object' && !Array.isArray(v)
}
// Traverse only the expected shape. JSON object order is irrelevant, array
// order is part of the result. Optional fields are omitted by JSON.stringify.
function same(actual: unknown, expected: unknown): boolean {
  if (actual === expected) return true
  if (Array.isArray(expected))
    return (
      Array.isArray(actual) &&
      actual.length === expected.length &&
      expected.every((v, i) => same(actual[i], v))
    )
  if (!object(expected) || !object(actual)) return false
  const keys = Object.keys(expected).filter((k) => expected[k] !== undefined)
  return (
    Object.keys(actual).length === keys.length &&
    keys.every((k) => Object.hasOwn(actual, k) && same(actual[k], expected[k]))
  )
}
function tick(value: unknown, step: number, max: number) {
  requireMatch(
    typeof value === 'number' && value >= 0 && value <= max,
    'Invalid slider bounds.',
  )
  const n = Math.round(value * 1000)
  requireMatch(
    n % step === 0 && n / 1000 === value,
    'A cutoff is between Studio slider steps.',
  )
  return value
}
function bounds(raw: unknown, mode: number): CrystalBounds {
  requireMatch(object(raw), 'Missing crystal filters.')
  const { element, space_group } = raw
  requireMatch(
    element === null ||
      (typeof element === 'string' &&
        element.length > 0 &&
        element.length <= 2 &&
        element.trim() === element &&
        (mode !== 2 || /^[A-Z][a-z]?$/.test(element))),
    'Invalid element filter.',
  )
  requireMatch(
    space_group === null ||
      (typeof space_group === 'number' &&
        Number.isInteger(space_group) &&
        space_group >= 1 &&
        space_group <= 230),
    'Invalid space group.',
  )
  const f = {
    gap_min: tick(raw.gap_min, 50, 10),
    gap_max: tick(raw.gap_max, 50, 10),
    max_hull: tick(raw.max_hull, 5, mode === 1 ? 0 : 0.3),
    space_group,
    direct_margin: tick(raw.direct_margin, 5, 1),
    element,
  }
  requireMatch(
    same(raw, f) && f.gap_min <= f.gap_max,
    'Check the saved filters and gap bounds.',
  )
  return f
}

// Never use imported records as a data source. A mounted page is requested
// through the existing viewer session with only validated scalar filters.
export async function reopenScreen(
  raw: unknown,
  inputs: Inputs,
  engine: Engine,
) {
  requireMatch(
    object(raw) && typeof raw.source === 'string' && Array.isArray(raw.rows),
    'Choose a Studio crystal screen JSON file.',
  )
  const mode = methods.indexOf(raw.source)
  requireMatch(mode >= 0, 'Unknown crystal collection.')
  const filters = bounds(raw.filters, mode)
  const complete = raw.scope === 'cohort'
  const page = complete ? 0 : raw.page
  requireMatch(
    typeof page === 'number' &&
      Number.isSafeInteger(page) &&
      page >= 0 &&
      (complete ||
        (raw.scope === 'page' &&
          raw.offset === page * pageSize &&
          raw.limit === pageSize &&
          raw.rows.length > 0 &&
          raw.rows.length <= pageSize)),
    'Invalid results page.',
  )
  const query = raw.query
  requireMatch(
    typeof query === 'string' &&
      query.length <= 4096 &&
      query === query.trim().toLowerCase(),
    'Invalid saved search.',
  )
  const grade = mode === 0 ? raw.geometryFilter : 'close'
  requireMatch(
    typeof grade === 'string' &&
      ['all', 'close', 'loose', 'unresolved'].includes(grade) &&
      (mode === 0 || raw.geometryFilter === null),
    'Invalid geometry filter.',
  )
  let result: Selection | Page
  let sensitivity: Sensitivity | undefined
  if (mode === 2) {
    requireMatch(
      inputs.mounted,
      'Open this page in signed-in Studio with the full Alexandria index mounted.',
    )
    requireMatch(
      !complete &&
        !query &&
        page * pageSize <= 10000 &&
        !('manifest' in raw || 'audit' in raw || 'sensitivity' in raw),
      'Invalid full-index screen.',
    )
    const params = { ...filters, limit: pageSize, offset: page * pageSize }
    const response = await inputs.mounted('/screen', params)
    requireMatch(
      object(response) &&
        same(response.query, params) &&
        typeof response.more === 'boolean' &&
        Array.isArray(response.rows),
      'Unexpected mounted response.',
    )
    result = { rows: response.rows, more: response.more }
  } else {
    requireMatch(
      raw.manifest === inputs.manifest,
      'This screen uses a different Alexandria release.',
    )
    const source =
      mode === 0
        ? {
            kind: 'pairs' as const,
            links: inputs.links,
            geometry: inputs.geometry,
            grade,
          }
        : {
            kind: 'portable' as const,
            records: inputs.portable.map(engine.split),
          }
    result = engine.screenCollection(source, filters, query)
    requireMatch(
      same(raw.audit, result.audit),
      'The saved filter counts differ from this release.',
    )
    if ('sensitivity' in raw) {
      requireMatch(complete, 'Sensitivity requires a complete screen.')
      sensitivity = engine.screenSensitivity(source, filters, query)
      requireMatch(
        same(raw.sensitivity, sensitivity),
        'The saved cutoff comparison differs.',
      )
    }
  }
  const settings = { mode, grade, query, filters, page, complete }
  const expected = screenArchive(settings, inputs, result, sensitivity)
  requireMatch(
    same(raw, expected),
    'The saved records, order or export metadata differ from the current data.',
  )
  return {
    ...settings,
    count: expected.rows.length,
    sensitivity: sensitivity ?? null,
    remote: 'more' in result ? result : null,
  }
}

// Keep the JSON as the complete description of the screen. The companion CSV
// retains the same membership, row order, units and source positions.
function cell(value: unknown) {
  if (value === null) return ''
  if (value === undefined) throw Error('Missing crystal field.')
  const s = typeof value === 'string' ? value : JSON.stringify(value)
  return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s
}
export function screenTable(data: ReturnType<typeof screenArchive>) {
  const paired = data.source === methods[0]
  const mounted = data.source === methods[2]
  const header = [
    'id',
    'formula',
    'composition',
    'sg',
    'gap_eV',
    'direct_eV',
    'hull_eV_atom',
    'shard',
    'ordinal',
    ...(paired
      ? [
          'jid',
          'opt_eV',
          'mbj_eV',
          'prior_eV_atom',
          'current_eV_atom',
          'reconstructed_eV_atom',
          'geometry',
          'volume_ratio',
          'mixture_json',
        ]
      : ['system', 'formation_eV_atom']),
    ...(mounted ? ['file', 'sha256'] : ['manifest_sha256']),
  ]
  const lines = [header.join(',')]
  for (const row of data.rows) {
    const record: Record<string, unknown> = { ...row }
    const extra = paired
      ? [
          record.jid,
          record.opt,
          record.mbj,
          record.prior,
          record.current,
          record.reconstructed,
          record.geometry,
          record.volume_ratio,
          record.mixture,
        ]
      : [record.system, record.formation]
    lines.push(
      [
        row.id,
        row.formula,
        row.composition,
        row.sg,
        row.gap,
        row.direct,
        row.hull,
        row.shard,
        row.ordinal,
        ...extra,
        ...(mounted ? [record.file, record.sha256] : [data.manifest]),
      ]
        .map(cell)
        .join(','),
    )
  }
  return lines.join('\r\n') + '\r\n'
}
