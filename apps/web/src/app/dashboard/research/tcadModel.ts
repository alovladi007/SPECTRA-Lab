// Equilibrium, classical, nondegenerate silicon under a charge-free planar oxide.
// All calculations use SI units, except explicit user-facing cm^-3 and nm fields.
export const constants = {
  kelvin: 300,
  q_C: 1.602176634e-19,
  k_J_K: 1.380649e-23,
  vacuum_F_m: 8.8541878188e-12,
  siliconRelative: 11.7,
  oxideRelative: 3.9,
  intrinsic_cm3: 9.65e9,
  // These conventional DOS values are used only for a Boltzmann validity warning.
  conductionDOS_cm3: 2.8e19,
  valenceDOS_cm3: 1.04e19,
} as const
export const sources = [
  'https://physics.nist.gov/cuu/pdf/all.pdf',
  'https://doi.org/10.1063/1.1529297',
  'https://courses.ece.ucsb.edu/ECE122/122_F15Banerjee/Slides/Lecture%2011.pdf#page=16',
  'https://web.mit.edu/22.09/ClassHandouts/LBL%20Detector%20Course%20Spieler/IX-2a-Diodes.pdf',
  'https://dunham.ece.uw.edu/ee531/MOS_Basics.pdf',
  'https://engineering.purdue.edu/~ee606/downloads/T6.PDF#page=5',
] as const
const epsSi = constants.vacuum_F_m * constants.siliconRelative
const epsOx = constants.vacuum_F_m * constants.oxideRelative
const vt = (constants.k_J_K * constants.kelvin) / constants.q_C
export const meshes = [96, 192, 384, 768] as const
export const caution = 0.1
export const steps = 60
export const stepV = 0.025
export const probeV = 0.0001
export const depthDebye = 32
export const gradeNm = 0.5
export type Stack = {
  substrate: 'p' | 'n'
  logDoping: number
  oxideNm: number
  flatBandV: number
  cells: number
}
export const defaults: Stack = {
  substrate: 'p',
  logDoping: 16,
  oxideNm: 15,
  flatBandV: -0.15,
  cells: 384,
}

function requireRange(value: number, lo: number, hi: number, name: string) {
  if (!Number.isFinite(value) || value < lo || value > hi)
    throw new Error('Invalid ' + name + '.')
}
export function material(stack: Stack) {
  if (
    !['p', 'n'].includes(stack.substrate) ||
    !meshes.some((v) => v === stack.cells)
  )
    throw new Error('Unknown substrate or mesh.')
  requireRange(stack.logDoping, 14, 17, 'doping exponent')
  requireRange(stack.oxideNm, 5, 30, 'oxide thickness')
  requireRange(stack.flatBandV, -0.5, 0.5, 'flat-band voltage')
  const sign = stack.substrate === 'p' ? 1 : -1
  const doping_cm3 = 10 ** stack.logDoping
  const ni = constants.intrinsic_cm3
  const majority = (doping_cm3 + Math.hypot(doping_cm3, 2 * ni)) / 2
  const minority = (ni * ni) / majority
  const p0_cm3 = sign > 0 ? majority : minority,
    n0_cm3 = sign > 0 ? minority : majority
  const total = majority + minority
  const debyeM = Math.sqrt((epsSi * vt) / (constants.q_C * total * 1e6))
  const chargeScale = (epsSi * vt) / debyeM
  const cox_F_m2 = epsOx / (stack.oxideNm * 1e-9)
  const beta = (cox_F_m2 * debyeM) / epsSi
  const phiV = vt * Math.log(majority / ni)
  return {
    sign,
    doping_cm3,
    p0_cm3,
    n0_cm3,
    phiV,
    thermalV: vt,
    debyeNm: debyeM * 1e9,
    p: p0_cm3 / total,
    n: n0_cm3 / total,
    chargeScale,
    cox_F_m2,
    beta,
    flatCap_F_m2: cox_F_m2 / (1 + beta),
  }
}
export type Material = ReturnType<typeof material>

// Semi-infinite first integral of Poisson's equation. Kept separate from the
// mesh residual and never used as a seed or correction for the numerical solve.
function excess(x: number) {
  return Math.abs(x) < 1e-4
    ? x * x * (0.5 + x * (1 / 6 + x * (1 / 24 + x / 120)))
    : Math.expm1(x) - x
}
function surfaceFlux(m: Material, u: number) {
  return Math.sign(u) * Math.sqrt(2 * (m.p * excess(-u) + m.n * excess(u)))
}
export function reference(m: Material, offsetV: number) {
  requireRange(offsetV, -1.51, 1.51, 'gate offset')
  const g = offsetV / vt
  let lo = Math.min(g, 0),
    hi = Math.max(g, 0)
  for (let i = 0; i < 70; i++) {
    const u = (lo + hi) / 2
    if (u + surfaceFlux(m, u) / m.beta < g) lo = u
    else hi = u
  }
  const u = (lo + hi) / 2,
    d = surfaceFlux(m, u)
  const slope = u === 0 ? 1 : (m.n * Math.expm1(u) - m.p * Math.expm1(-u)) / d
  return {
    surfaceV: u * vt,
    gate_C_m2: d * m.chargeScale,
    cap_F_m2: (m.cox_F_m2 * slope) / (m.beta + slope),
  }
}
export function thresholdV(stack: Stack, m: Material) {
  const u = (2 * m.sign * m.phiV) / vt
  return stack.flatBandV + vt * (u + surfaceFlux(m, u) / m.beta)
}

function mesh(stack: Stack) {
  const m = material(stack),
    N = stack.cells
  // Dimensionless depth x/L_D. The half control volume at the oxide interface
  // retains the mobile charge right up to the silicon boundary.
  const a = gradeNm / m.debyeNm,
    k = Math.log1p(depthDebye / a)
  const z = Float64Array.from(
    { length: N + 1 },
    (_, i) => a * Math.expm1((k * i) / N),
  )
  const edge = Float64Array.from({ length: N }, (_, i) => 1 / (z[i + 1] - z[i]))
  const volume = Float64Array.from(
    { length: N },
    (_, i) => (z[i + 1] - z[Math.max(0, i - 1)]) / 2,
  )
  return { m, N, z, edge, volume, stack }
}
type Mesh = ReturnType<typeof mesh>
function net(m: Material, u: number) {
  return m.p * Math.expm1(-u) - m.n * Math.expm1(u)
}
function region(m: Material, surfaceV: number) {
  const signed = m.sign * surfaceV
  return signed < 0
    ? 'Accumulation'
    : signed === 0
      ? 'Flat band'
      : signed < m.phiV
        ? 'Depletion'
        : signed < 2 * m.phiV
          ? 'Weak inversion'
          : 'Strong inversion'
}

// The Newton Jacobian is symmetric tridiagonal with off-diagonal entries
// -edge[i]. This overwrites the diagonal and right side in place.
function solve(edge: Float64Array, diag: Float64Array, rhs: Float64Array) {
  const n = diag.length
  for (let i = 1; i < n; i++) {
    const a = edge[i - 1] / diag[i - 1]
    diag[i] -= edge[i - 1] * a
    rhs[i] += rhs[i - 1] * a
  }
  rhs[n - 1] /= diag[n - 1]
  for (let i = n - 2; i >= 0; i--)
    rhs[i] = (rhs[i] + edge[i] * rhs[i + 1]) / diag[i]
}

function solveAt(grid: Mesh, offsetV: number, seed?: Float64Array) {
  requireRange(offsetV, -1.51, 1.51, 'gate offset')
  const { N, m, edge, volume, stack } = grid
  const u = seed ? seed.slice() : new Float64Array(N + 1)
  const f = new Float64Array(N),
    diag = new Float64Array(N),
    correctionDiag = new Float64Array(N),
    rhs = new Float64Array(N)
  const g = offsetV / vt
  let iterations = 0,
    residual = 0
  for (;;) {
    residual = 0
    for (let i = 0; i < N; i++) {
      const x = u[i],
        a = i === 0 ? m.beta : edge[i - 1],
        b = edge[i]
      const left = i === 0 ? g : u[i - 1]
      f[i] = net(m, x)
      // Negative residual. At the first node, the left flux comes from Cox.
      rhs[i] = a * (left - x) + b * (u[i + 1] - x) + volume[i] * f[i]
      diag[i] = a + b + volume[i] * (m.p * Math.exp(-x) + m.n * Math.exp(x))
      residual = Math.max(residual, Math.abs(rhs[i]))
    }
    if (!Number.isFinite(residual) || iterations >= 80)
      throw new Error('Nonlinear Poisson iteration failed to converge.')
    // Verify both the local flux residual and the undamped Newton correction.
    correctionDiag.set(diag)
    solve(edge, correctionDiag, rhs)
    let norm = 0
    for (const v of rhs) norm = Math.max(norm, Math.abs(v))
    if (norm < 1e-10 && residual < 1e-8) break
    const damping = Math.min(1, 1.5 / norm)
    for (let i = 0; i < N; i++) u[i] += damping * rhs[i]
    iterations++
  }
  // Implicit derivative with respect to normalized gate voltage. The same
  // converged Jacobian supplies d(psi_i)/d(Vg), including at flat band.
  rhs.fill(0)
  rhs[0] = m.beta
  solve(edge, diag, rhs)
  const surfaceV = vt * u[0]
  const gate_C_m2 = m.cox_F_m2 * (offsetV - surfaceV)
  const silicon_C_m2 =
    m.chargeScale * f.reduce((total, v, i) => total + v * volume[i], 0)
  const back_C_m2 = -m.chargeScale * edge[N - 1] * u[N - 1]
  const balance_C_m2 = gate_C_m2 + silicon_C_m2 + back_C_m2
  const cap_F_m2 = m.cox_F_m2 * (1 - rhs[0])
  const occupancy = Math.max(
    (m.n0_cm3 * Math.exp(u[0])) / constants.conductionDOS_cm3,
    (m.p0_cm3 * Math.exp(-u[0])) / constants.valenceDOS_cm3,
  )
  if (!(
    cap_F_m2 > 0 &&
    cap_F_m2 <= m.cox_F_m2 &&
    Number.isFinite(balance_C_m2)
  ))
    throw new Error(
      'Inconsistent differential capacitance or integrated charge.',
    )
  const point = {
    gateV: stack.flatBandV + offsetV,
    surfaceV,
    gate_C_m2,
    silicon_C_m2,
    back_C_m2,
    balance_C_m2,
    cap_F_m2,
    occupancy,
    iterations,
    residual,
    region: region(m, surfaceV),
    exact: reference(m, offsetV),
  }
  return { u, point, tangent: rhs }
}
export type Bias = ReturnType<typeof solveAt>['point']
export function bias(stack: Stack, offsetV: number) {
  return solveAt(mesh(stack), offsetV).point
}

export function sweep(stack: Stack) {
  const grid = mesh(stack)
  const rows: Bias[] = new Array(2 * steps + 1)
  rows[steps] = solveAt(grid, 0).point
  for (const dir of [-1, 1]) {
    let warm: Float64Array | undefined
    for (let i = 1; i <= steps; i++) {
      const result = solveAt(grid, dir * i * stepV, warm)
      warm = result.u
      rows[steps + dir * i] = result.point
    }
  }
  const { m } = grid
  return {
    material: m,
    thresholdV: thresholdV(stack, m),
    rows,
    summary: {
      maxBalance_C_m2: Math.max(...rows.map((r) => Math.abs(r.balance_C_m2))),
      maxCapFraction: Math.max(
        ...rows.map(
          (r) => Math.abs(r.cap_F_m2 - r.exact.cap_F_m2) / m.cox_F_m2,
        ),
      ),
      maxSurfaceV: Math.max(
        ...rows.map((r) => Math.abs(r.surfaceV - r.exact.surfaceV)),
      ),
      maxIterations: Math.max(...rows.map((r) => r.iterations)),
      maxResidual: Math.max(...rows.map((r) => r.residual)),
      flagged: rows.filter((r) => r.occupancy >= caution).length,
    },
  }
}

export function inspect(stack: Stack, index: number) {
  requireRange(index, 0, 2 * steps, 'sweep point')
  if (!Number.isInteger(index)) throw new Error('Choose a sampled bias.')
  const offsetV = (index - steps) * stepV
  const grid = mesh(stack)
  const { m, N, z, edge } = grid
  const { u, tangent, point } = solveAt(grid, offsetV)
  const profile = Array.from(u, (val, i) => {
    const flux =
      i === 0
        ? point.gate_C_m2 / m.chargeScale
        : i === N
          ? (u[N - 1] - u[N]) * edge[N - 1]
          : (edge[i - 1] ** 2 * (u[i - 1] - val) +
              edge[i] ** 2 * (val - u[i + 1])) /
            (edge[i - 1] + edge[i])
    return {
      depthNm: z[i] * m.debyeNm,
      potentialV: vt * val,
      field_V_m: (flux * vt) / (m.debyeNm * 1e-9),
      electrons_cm3: m.n0_cm3 * Math.exp(val),
      holes_cm3: m.p0_cm3 * Math.exp(-val),
      density_C_m3: net(m, val) * constants.q_C * (m.n0_cm3 + m.p0_cm3) * 1e6,
      response: i === N ? 0 : tangent[i],
    }
  })
  const refinement = meshes.map((cells) => {
    const r = cells === N ? point : bias({ ...stack, cells }, offsetV)
    return { cells, ...r }
  })
  const left = solveAt(grid, offsetV - probeV, u).point.gate_C_m2
  const right = solveAt(grid, offsetV + probeV, u).point.gate_C_m2
  return {
    index,
    point,
    profile,
    refinement,
    left,
    right,
    centered_F_m2: (right - left) / (2 * probeV),
  }
}
export type Study = ReturnType<typeof sweep>
export type Detail = ReturnType<typeof inspect>
export function packet(stack: Stack, index: number) {
  return {
    schema: 'spectra.mos-capacitor.v1',
    scope:
      'Simulated equilibrium silicon at 300 K. Ideal SiO2 and gate work-function shift. Fully ionized uniform doping and Boltzmann carriers. Quasi-static response only.',
    constants,
    sources,
    stack,
    caution,
    depthDebye,
    gradeNm,
    probeV,
    stepV,
    sweep: sweep(stack),
    selected: inspect(stack, index),
  }
}
