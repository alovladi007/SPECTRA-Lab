// The band path is for dispersion only. Brillouin-zone integrals use the
// separate irreducible mesh and its normalized multiplicities.
type Spectrum = {
  k: number[][]
  eV: number[][]
  input_sha256: string
  iterations: number
}
type Uniform = Spectrum & { weights: number[]; mesh: number }
export type GroundState = Uniform & {
  cutoff_eV: number
  grid: number[]
  energy_eV_atom: number
}
type Phonons = {
  step_A: number
  mass_u: number
  mesh: number
  cutoff_eV: number
  supercell: number[]
  frequencies_THz: number[][]
  runs: { input_sha256: string; net_force_eV_A: number; iterations: number }[]
  dos: {
    mesh: number
    q: number[][]
    weights: number[]
    frequencies_THz: number[][]
  }
}

export type ReferenceCell = {
  source: {
    id: string
    formula: string
    sg: number
    gap: number
    method: string
    ordinal: number
  }
  source_sha256: string
  source_url: string
  attribution: string
  license: string
  lattice_A: number[][]
  coords: number[][]
  path: QuantumData['path']
  runs: GroundState[]
  bands: Spectrum
}

export type QuantumData = {
  schema: 'spectra-si-1'
  source: {
    material: string
    source_url: string
    attribution: string
    license: string
    gap_eV: number
    direct_eV: number
    volume_A3: number
    sha256: string
    ordinal: number
    shard: number
  }
  method: string
  versions: Record<string, string>
  lattice_A: number[][]
  path: {
    ticks: { index: number; label: string }[]
    distance_invA: number[]
    fractional: number[][]
  }
  electronic: { runs: GroundState[]; bands: Spectrum; dos: Uniform }
  refinement?: {
    runtime: {
      python: string
      libxc: string
      paw_sha256: Record<string, string>
    }
    runs: GroundState[]
    paths: { mesh: number; bands: Spectrum }[]
    cutoffs: GroundState[]
    valley: { mesh: number; path: QuantumData['path']; bands: Spectrum }
    thermal: {
      temperature_K: number[]
      runs: {
        mesh: number
        points: number
        minimum_THz: number
        heat_J_molK: (number | null)[]
      }[]
    }[]
  }
  references?: ReferenceCell[]
  phonons: Phonons[]
}

export const initial = {
  sigmaMeV: 140,
  sigmaTHz: 0.2,
  temperature: 300,
  mass_u: 28.085,
  displacement: 0,
  toleranceMeV: 5,
}
export type Parameters = typeof initial & { densityMesh?: number }

export function defaults(data: QuantumData): Parameters {
  const selected = data.refinement?.paths.at(-1)
  return selected ? { ...initial, densityMesh: selected.mesh } : initial
}

export function densityChoice(data: QuantumData, mesh = 8) {
  const base = data.electronic
  if (mesh === 8)
    return {
      source: base.runs[base.runs.length - 1],
      dos: base.dos,
      bands: base.bands,
    }
  const fixed = data.refinement?.paths.find((item) => item.mesh === mesh)
  const source = data.refinement?.runs.find((item) => item.mesh === mesh)
  if (!fixed || !source) throw Error('No matched band path for this density.')
  return { source, bands: fixed.bands, dos: source }
}

export function matchedPaths(data: QuantumData) {
  const paths = [
    { mesh: 8, bands: data.electronic.bands },
    ...(data.refinement?.paths ?? []),
  ]
  return paths.map(({ mesh, bands }, i) => {
    const edge = edges(bands.eV)
    const previous = paths[i - 1]?.bands
    const prior = previous && edges(previous.eV)
    const shift =
      previous &&
      bands.eV.flatMap((row, j) =>
        row.map(
          (v, k) =>
            1000 * (v - edge.vbm_eV - (previous.eV[j][k] - prior.vbm_eV)),
        ),
      )
    return {
      mesh,
      gap_eV: edge.gap_eV,
      direct_eV: edge.direct_eV,
      delta_gap_meV: previous ? 1000 * (edge.gap_eV - prior.gap_eV) : null,
      maxShift_meV: previous ? Math.max(...shift.map(Math.abs)) : null,
      rmsShift_meV: previous
        ? Math.sqrt(shift.reduce((s, v) => s + v * v, 0) / shift.length)
        : null,
    }
  })
}

export function referenceResult(
  cell: ReferenceCell,
  sigmaMeV: number,
  toleranceMeV: number,
) {
  if (
    !Number.isInteger(sigmaMeV) ||
    sigmaMeV < 40 ||
    sigmaMeV > 400 ||
    !Number.isInteger(toleranceMeV) ||
    toleranceMeV < 1 ||
    toleranceMeV > 50
  )
    throw Error('Invalid reference controls')
  const mesh = cell.runs[cell.runs.length - 1]
  const edge = edges(cell.bands.eV)
  const relative = (row: number[]) => row.map((x) => x - edge.vbm_eV)
  return {
    edge,
    meshEdge: edges(mesh.eV),
    bands: cell.bands.eV.map(relative),
    electronic: density(
      mesh.eV.map(relative),
      mesh.weights,
      sigmaMeV / 1000,
      2,
    ),
    convergence: convergence(cell.runs, toleranceMeV),
  }
}

export function referencePacket(
  data: QuantumData,
  cell: ReferenceCell,
  sigmaMeV: number,
  toleranceMeV: number,
) {
  return {
    schema: 'spectra-reference-1',
    cell,
    versions: data.versions,
    runtime: data.refinement?.runtime,
    method: data.method,
    settings: { sigmaMeV, toleranceMeV },
    result: referenceResult(cell, sigmaMeV, toleranceMeV),
  }
}

export function reopenReference(data: QuantumData, raw: string) {
  if (raw.length > 2 * 1024 * 1024)
    throw Error('Select a quantum run under 2 MiB.')
  const saved = JSON.parse(raw)
  const index =
    data.references?.findIndex((cell) => agrees(cell, saved?.cell)) ?? -1
  const cell = data.references?.[index]
  if (!cell || saved?.schema !== 'spectra-reference-1' || !saved.settings)
    throw Error('The selected run does not match a reference calculation.')
  const { sigmaMeV, toleranceMeV } = saved.settings
  const expected = referencePacket(data, cell, sigmaMeV, toleranceMeV)
  if (!agrees(expected, saved, true))
    throw Error('The saved reference calculation could not be reproduced.')
  return { index, ...expected.settings }
}

export function edges(values: number[][]) {
  if (
    !values.length ||
    values.some(
      (row) =>
        row.length !== 8 ||
        !row.every(Number.isFinite) ||
        row.some((v, i) => i > 0 && v < row[i - 1] - 1e-6),
    )
  )
    throw Error('Expected eight ordered band energies per point')
  let v = 0,
    c = 0,
    d = 0
  values.forEach(([, , , occupied, empty], i) => {
    if (occupied > values[v][3]) v = i
    if (empty < values[c][4]) c = i
    if (empty - occupied < values[d][4] - values[d][3]) d = i
  })
  return {
    vbm: v,
    cbm: c,
    directIndex: d,
    vbm_eV: values[v][3],
    cbm_eV: values[c][4],
    gap_eV: values[c][4] - values[v][3],
    direct_eV: values[d][4] - values[d][3],
  }
}

export function convergence(runs: GroundState[], tolerance: number) {
  return runs.map((row, i) => {
    const prior = runs[i - 1]
    const sameMesh = prior?.mesh === row.mesh
    const sameCutoff = prior?.cutoff_eV === row.cutoff_eV
    const compare = !!prior && sameMesh !== sameCutoff
    const current = edges(row.eV)
    const deltaE = compare
      ? (row.energy_eV_atom - prior.energy_eV_atom) * 1000
      : null
    const deltaGap = compare
      ? (current.gap_eV - edges(prior.eV).gap_eV) * 1000
      : null
    return {
      mesh: row.mesh,
      cutoff_eV: row.cutoff_eV,
      energy_eV_atom: row.energy_eV_atom,
      iterations: row.iterations,
      points: row.k.length,
      ...current,
      changed: !compare ? 'Reference' : sameMesh ? 'Cutoff' : 'k mesh',
      delta_meV_atom: deltaE,
      delta_gap_meV: deltaGap,
      within:
        deltaE === null || deltaGap === null
          ? null
          : Math.max(Math.abs(deltaE), Math.abs(deltaGap)) <= tolerance,
    }
  })
}

// Fit E = a k² + b k + c along Γ–X, in eV and Å⁻¹. Restrict the fit to a
// uniformly spaced, symmetric window about the lowest sampled conduction state.
export function valley(
  path: QuantumData['path'],
  levels: number[][],
  radius: number,
) {
  const xMark = path.ticks.findIndex((t) => t.label === 'X')
  if (
    xMark <= 0 ||
    path.ticks[xMark - 1].label !== 'Γ' ||
    !Number.isInteger(radius) ||
    radius < 1
  )
    return null
  const start = path.ticks[xMark - 1].index,
    end = path.ticks[xMark].index
  let center = start
  for (let i = start; i <= end; i++)
    if (levels[i][4] < levels[center][4]) center = i
  if (center - radius < start || center + radius > end) return null
  const grid = path.distance_invA,
    step = grid[center + 1] - grid[center]
  if (!(step > 0)) return null
  let s2 = 0,
    s4 = 0,
    s0y = 0,
    s1y = 0,
    s2y = 0
  const n = 2 * radius + 1
  for (let i = -radius; i <= radius; i++) {
    const x = i * step,
      y = levels[center + i][4]
    if (Math.abs(grid[center + i] - grid[center] - x) > 1e-9) return null
    s2 += x * x
    s4 += x ** 4
    s0y += y
    s1y += x * y
    s2y += x * x * y
  }
  const a = (n * s2y - s2 * s0y) / (n * s4 - s2 * s2),
    b = s1y / s2,
    c = (s0y - a * s2) / n
  if (!(a > 0) || Math.abs(b / (2 * a)) > step * radius) return null
  const fraction =
    (grid[center] - b / (2 * a) - grid[start]) / (grid[end] - grid[start])
  let error = 0
  for (let i = -radius; i <= radius; i++) {
    const x = i * step
    error += (levels[center + i][4] - (a * x * x + b * x + c)) ** 2
  }
  return {
    center,
    points: n,
    halfWidth_invA: radius * step,
    fraction,
    longitudinal_me: 7.619964221937169 / (2 * a),
    rms_meV: 1000 * Math.sqrt(error / n),
  }
}

export function valleyStudy(
  scan: NonNullable<QuantumData['refinement']>['valley'],
) {
  return [8, 4, 2, 1].map((stride) => {
    const sample = (_: unknown, index: number) => index % stride === 0
    const levels = scan.bands.eV.filter(sample)
    const path = {
      fractional: scan.path.fractional.filter(sample),
      distance_invA: scan.path.distance_invA.filter(sample),
      ticks: scan.path.ticks.map(({ index, label }) => ({
        index: index / stride,
        label,
      })),
    }
    return {
      samples: levels.length,
      step_invA: path.distance_invA[1],
      edge: edges(levels),
      fits: [1, 2, 3].map((r) => valley(path, levels, r)),
    }
  })
}

function checkWeights(rows: number[][], weights: number[]) {
  if (
    !rows.length ||
    weights.length !== rows.length ||
    !rows[0].length ||
    rows.some(
      (row) => row.length !== rows[0].length || !row.every(Number.isFinite),
    ) ||
    weights.some((v) => !Number.isFinite(v) || v <= 0) ||
    Math.abs(weights.reduce((a, b) => a + b, 0) - 1) > 1e-9
  )
    throw Error('Invalid spectrum or integration weights')
}

export type Density = { grid: number[]; perUnit: number[]; integral: number }
// Gaussian σ is a visualization choice. Edge and heat capacity estimates
// below always use unbroadened energies or frequencies.
export function density(
  rows: number[][],
  weights: number[],
  sigma: number,
  multiplicity: number,
): Density {
  checkWeights(rows, weights)
  let min = Infinity,
    max = -Infinity
  for (const row of rows)
    for (const value of row) {
      min = Math.min(min, value)
      max = Math.max(max, value)
    }
  if (
    !Number.isFinite(sigma) ||
    sigma <= 0 ||
    !Number.isFinite(multiplicity) ||
    multiplicity <= 0
  )
    throw Error('Invalid broadening or state multiplicity')
  const first = min - 7 * sigma,
    last = max + 7 * sigma
  const bins = Math.max(800, Math.ceil(((last - first) * 4) / sigma))
  if (!Number.isSafeInteger(bins) || bins > 8000)
    throw Error('Resolution exceeds the supported range')
  const step = (last - first) / bins,
    scale = multiplicity / (sigma * Math.sqrt(2 * Math.PI))
  const grid = Array.from({ length: bins + 1 }, (_, i) => first + i * step)
  const perUnit = Array<number>(bins + 1).fill(0)
  // Equal frequencies recur at symmetry-related samples. Sum their exact
  // weights once, avoiding repeated evaluations during isotope sweeps.
  const states = new Map<number, number>()
  rows.forEach((row, j) => {
    for (const value of row)
      states.set(value, (states.get(value) ?? 0) + weights[j])
  })
  for (const [value, weight] of states) {
    const low = Math.max(0, Math.floor((value - 7 * sigma - first) / step))
    const high = Math.min(bins, Math.ceil((value + 7 * sigma - first) / step))
    for (let i = low; i <= high; i++) {
      const z = (grid[i] - value) / sigma
      perUnit[i] += weight * scale * Math.exp(-0.5 * z * z)
    }
  }
  const integral =
    step *
    (perUnit.reduce((a, b) => a + b, 0) - 0.5 * (perUnit[0] + perUnit[bins]))
  return { grid, perUnit, integral }
}

// Six modes per primitive cell and two atoms. The result is per mole of atoms.
// A negative mode invalidates a harmonic thermodynamic interpretation.
export function heatCapacity(
  rows: number[][],
  weights: number[],
  temperature: number,
) {
  checkWeights(rows, weights)
  if (rows[0].length !== 6 || !Number.isFinite(temperature) || temperature <= 0)
    throw Error('Invalid heat capacity input')
  let sum = 0
  for (let i = 0; i < rows.length; i++)
    for (const value of rows[i]) {
      if (value < 0) return null
      const x = (47.992430733662204 * value) / temperature
      const mode =
        x === 0 ? 1 : x > 400 ? 0 : (x / Math.expm1(-x)) ** 2 * Math.exp(-x)
      sum += weights[i] * mode
    }
  return (sum * 8.31446261815324) / 2
}

function validate(settings: Parameters) {
  const ranges: Record<keyof typeof initial, [number, number]> = {
    sigmaMeV: [40, 400],
    sigmaTHz: [0.05, 0.6],
    temperature: [5, 1200],
    mass_u: [27, 31],
    displacement: [0, 1],
    toleranceMeV: [1, 50],
  }
  if (
    !settings ||
    typeof settings !== 'object' ||
    Object.keys(settings).length !==
      Object.keys(ranges).length +
        Number(Object.hasOwn(settings, 'densityMesh'))
  )
    throw Error('Incomplete quantum settings')
  for (const key of Object.keys(ranges) as (keyof typeof initial)[]) {
    const value = settings[key],
      [low, high] = ranges[key]
    if (
      !Number.isFinite(value) ||
      value < low ||
      value > high ||
      (!['sigmaTHz', 'mass_u'].includes(key) && !Number.isInteger(value))
    )
      throw Error('Invalid quantum settings')
  }
}

// Ordinary THz versus angular wave number in Å⁻¹ requires 2π × 0.1
// to obtain km/s. Fit through the symmetry-enforced acoustic origin.
function acoustics(path: QuantumData['path'], frequencies: number[][]) {
  const gamma = path.ticks[1].index
  return [-1, 1].map((direction) => {
    const first = gamma + direction
    const width = (index: number) =>
      Math.abs(path.distance_invA[index] - path.distance_invA[gamma])
    let xx = 0
    const xy = [0, 0, 0]
    for (let n = 1; n <= 3; n++) {
      const i = gamma + direction * n
      const x = width(i)
      xx += x * x
      for (let j = 0; j < 3; j++) xy[j] += x * frequencies[i][j]
    }
    const slopes = xy.map((sum) => (0.2 * Math.PI * sum) / xx)
    const change = slopes.map((v, i) =>
      Math.abs(v - (0.2 * Math.PI * frequencies[first][i]) / width(first)),
    )
    return {
      direction: direction === -1 ? 'Γ–L' : 'Γ–X',
      speeds_km_s: slopes,
      maxChange_km_s: Math.max(...change),
    }
  })
}

export function calculate(data: QuantumData, settings: Parameters) {
  validate(settings)
  const { bands, dos } = densityChoice(data, settings.densityMesh),
    edge = edges(bands.eV)
  const phonon = data.phonons[settings.displacement]
  const scale = Math.sqrt(phonon.mass_u / settings.mass_u)
  const scaled = (row: number[]) => row.map((f) => f * scale)
  const spectra = phonon.frequencies_THz.map(scaled)
  const mesh = phonon.dos.frequencies_THz.map(scaled)
  const relative = (row: number[]) => row.map((energy) => energy - edge.vbm_eV)
  const other = data.phonons[1 - settings.displacement].frequencies_THz
  const sensitivity = spectra.map((row, i) =>
    Math.max(...row.map((f, j) => Math.abs(f - scale * other[i][j]))),
  )
  const electronic = density(
    dos.eV.map(relative),
    dos.weights,
    settings.sigmaMeV / 1000,
    2,
  )
  const vibrational = density(mesh, phonon.dos.weights, settings.sigmaTHz, 1)
  const thermal = heatCapacity(mesh, phonon.dos.weights, settings.temperature)
  return {
    edge,
    meshEdge: edges(dos.eV),
    bands: bands.eV.map(relative),
    electronic,
    valley: [1, 2, 3].map((r) => valley(data.path, bands.eV, r)),
    convergence: convergence(
      [...data.electronic.runs, ...(data.refinement?.runs ?? [])],
      settings.toleranceMeV,
    ),
    ...(data.refinement
      ? {
          refinement: {
            paired: matchedPaths(data),
            valley: valleyStudy(data.refinement.valley),
            cutoffs: convergence(
              data.refinement.cutoffs,
              settings.toleranceMeV,
            ),
          },
        }
      : {}),
    acoustic: acoustics(data.path, spectra),
    frequencies_THz: spectra,
    vibrational,
    heat_J_molK: thermal,
    sensitivity_THz: sensitivity,
    maxShift_THz: Math.max(...sensitivity),
    massScale: scale,
    minimumMesh_THz: Math.min(...mesh.map((row) => row[0])),
  }
}

export type Calculation = ReturnType<typeof calculate>

export function packet(data: QuantumData, settings: Parameters) {
  return {
    schema: 'spectra-si-run-1',
    settings,
    atlas: data,
    calculation: calculate(data, settings),
    convention:
      'Electronic spectra relative to the path VBM. Weighted DOS per 2-atom cell. Signed phonon frequencies. Heat capacity per mole of atoms.',
  }
}

export function pathCSV(
  data: Pick<QuantumData, 'path'>,
  result: Pick<Calculation, 'bands'> &
    Partial<Pick<Calculation, 'frequencies_THz'>>,
) {
  const labels = [
    's_invA',
    'b1',
    'b2',
    'b3',
    ...Array.from({ length: 8 }, (_, i) => 'E' + (i + 1) + '_minus_VBM_eV'),
    ...Array.from(
      { length: result.frequencies_THz ? 6 : 0 },
      (_, i) => 'mode' + (i + 1) + '_THz',
    ),
  ]
  return (
    [
      labels.join(','),
      ...data.path.fractional.map((k, i) =>
        [
          data.path.distance_invA[i],
          ...k,
          ...result.bands[i],
          ...(result.frequencies_THz?.[i] ?? []),
        ].join(','),
      ),
    ].join('\n') + '\n'
  )
}

export function densityCSV(
  result: Pick<Calculation, 'electronic'> &
    Partial<Pick<Calculation, 'vibrational'>>,
) {
  const { electronic, vibrational } = result,
    rows = [
      'E_minus_VBM_eV,states_per_eV_cell' +
        (vibrational ? ',frequency_THz,modes_per_THz_cell' : ''),
    ]
  for (
    let i = 0;
    i < Math.max(electronic.grid.length, vibrational?.grid.length ?? 0);
    i++
  )
    rows.push(
      [
        electronic.grid[i],
        electronic.perUnit[i],
        ...(vibrational ? [vibrational.grid[i], vibrational.perUnit[i]] : []),
      ].join(','),
    )
  return rows.join('\n') + '\n'
}

// Verify against the current bundled data before taking any settings from
// a local run. Calculated floating-point differences are tolerated across
// JS engines, but changes to the original data are rejected exactly.
function agrees(a: unknown, b: unknown, numeric = false): boolean {
  if (a === b) return true
  if (numeric && typeof a === 'number' && typeof b === 'number')
    return (
      Number.isFinite(b) && Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(a))
    )
  if (
    !a ||
    !b ||
    typeof a !== 'object' ||
    typeof b !== 'object' ||
    Array.isArray(a) !== Array.isArray(b)
  )
    return false
  const left = a as Record<string, unknown>,
    right = b as Record<string, unknown>
  return (
    Object.keys(left).length === Object.keys(right).length &&
    Object.keys(left).every(
      (k) => Object.hasOwn(right, k) && agrees(left[k], right[k], numeric),
    )
  )
}

export function reopen(data: QuantumData, raw: string) {
  if (raw.length > 2 * 1024 * 1024)
    throw Error('Select a quantum run under 2 MiB.')
  const saved = JSON.parse(raw)
  // Older runs precede the extended mesh series. Check their entire
  // original atlas and recompute against that version before reopening.
  const original = { ...data }
  if (saved?.atlas?.refinement === undefined) {
    delete original.refinement
    delete original.references
  }
  if (saved?.schema !== 'spectra-si-run-1' || !agrees(original, saved.atlas))
    throw Error('The selected run does not match this silicon atlas.')
  validate(saved.settings)
  const expected = packet(original, saved.settings)
  if (!agrees(expected, saved, true))
    throw Error(
      'The saved calculation could not be reproduced from its settings.',
    )
  return expected.settings
}
