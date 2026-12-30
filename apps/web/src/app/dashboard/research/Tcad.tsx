import React, { useMemo, useState } from 'react'
import { Export, Range, Reference, save, Stat } from './common'
import { StudyTable, useStudyWidth } from './StudyViewport'
import { TcadComparison } from './TcadComparison'
import {
  constants,
  defaults,
  inspect,
  meshes,
  caution,
  packet,
  sources,
  steps,
  stepV,
  sweep,
  type Bias,
  type Detail,
  type Stack,
  type Study,
} from './tcadModel'

const initialPoint = 100
const sci = (v: number, places = 2) => (v === 0 ? '0' : v.toExponential(places))
const volts = (v: number) => v.toFixed(3) + ' V'
const cap = (v: number) => (1000 * v).toFixed(4)
const gateIndex = (stack: Stack, v: number) =>
  Math.round((v - stack.flatBandV) / stepV) + steps
const clamp = (n: number, max: number) => Math.max(0, Math.min(n, max))
const rounded = (v: number) => Number(v.toFixed(5))
function attempt<T>(fn: () => T) {
  try {
    return { value: fn() }
  } catch (e) {
    return {
      error: e instanceof Error ? e.message : 'The MOS solution failed.',
    }
  }
}

type PlotProps = {
  label: string
  yTitle: string
  xTitle: string
  ticks: (i: number) => string
  values: number[]
  other?: number[]
  analytic?: boolean
  flagged?: boolean[]
  index: number
  choose: (i: number) => void
}
function Plot({
  label,
  yTitle,
  xTitle,
  ticks,
  values,
  other,
  analytic,
  flagged,
  index,
  choose,
}: PlotProps) {
  const { ref, width } = useStudyWidth(770)
  const count = values.length - 1
  const all = other ? [...values, ...other] : values
  const min = Math.min(...all),
    max = Math.max(...all)
  const lo = min === max ? min - 0.5 : min
  const hi = min === max ? max + 0.5 : max
  const left = 55,
    right = width - 24,
    top = 32,
    bottom = 226
  const x = (i: number) => left + (i / count) * (right - left)
  const y = (v: number) => bottom - ((v - lo) / (hi - lo)) * (bottom - top)
  const line = (vs: number[]) =>
    vs
      .map((v, i) => (i ? 'L' : 'M') + x(i).toFixed(2) + ' ' + y(v).toFixed(2))
      .join('')
  const countTicks = width < 390 ? 2 : width < 570 ? 4 : 6
  const cursor = x(index)
  const yLabel = (v: number) =>
    Math.abs(v) < 0.00000001
      ? '0'
      : Math.abs(v) >= 1000 || Math.abs(v) < 0.01
        ? sci(v, 1)
        : Number(v.toPrecision(3)).toString()
  return (
    <svg
      className="sp-chart sp-study-plot"
      ref={ref}
      viewBox={'0 0 ' + width + ' 282'}
      role="img"
      aria-label={label}
      style={{ cursor: 'crosshair' }}
      onClick={(e) => {
        const box = e.currentTarget.getBoundingClientRect()
        const mouseX = ((e.clientX - box.left) / box.width) * width
        choose(
          clamp(Math.round(((mouseX - left) * count) / (right - left)), count),
        )
      }}
    >
      <text x={left} y={15}>
        {yTitle}
      </text>
      {flagged?.map((v, i) =>
        v ? (
          <rect
            key={i}
            x={x(Math.max(0, i - 0.5))}
            y={top}
            width={x(Math.min(count, i + 0.5)) - x(Math.max(0, i - 0.5))}
            height={bottom - top}
            fill="#fff2d4"
            shapeRendering="crispEdges"
          />
        ) : null,
      )}
      {[0, 1, 2, 3, 4].map((i) => {
        const n = lo + ((hi - lo) * i) / 4
        return (
          <g key={i}>
            <line x1={left} x2={right} y1={y(n)} y2={y(n)} stroke="#dbe4e9" />
            <text x={left - 7} y={y(n) + 4} textAnchor="end">
              {yLabel(n)}
            </text>
          </g>
        )
      })}
      {lo < 0 && hi > 0 && (
        <line
          x1={left}
          x2={right}
          y1={y(0)}
          y2={y(0)}
          stroke="#8596a8"
          strokeDasharray="3 4"
        />
      )}
      {Array.from({ length: countTicks + 1 }, (_, i) => {
        const j = Math.round((count * i) / countTicks)
        return (
          <text key={i} x={x(j)} y={248} textAnchor="middle">
            {ticks(j)}
          </text>
        )
      })}
      <text x={(left + right) / 2} y={272} textAnchor="middle">
        {xTitle}
      </text>
      <path
        d={line(values)}
        stroke="#00756c"
        strokeWidth={2.6}
        strokeLinejoin="round"
        fill="none"
      />
      {other &&
        (analytic ? (
          other.map((v, i) =>
            i % (width < 390 ? 10 : 5) === 0 ? (
              <circle
                key={i}
                cx={x(i)}
                cy={y(v)}
                r={3.3}
                fill="white"
                stroke="#526682"
                strokeWidth={1.6}
              />
            ) : null,
          )
        ) : (
          <path
            d={line(other)}
            stroke="#647aa0"
            strokeDasharray="6 4"
            strokeWidth={2.4}
            fill="none"
          />
        ))}
      <line
        x1={cursor}
        x2={cursor}
        y1={top - 7}
        y2={bottom + 7}
        stroke="#112942"
        strokeDasharray="4 3"
      />
      {other && !analytic && (
        <circle
          cx={cursor}
          cy={y(other[index])}
          r={4.8}
          stroke="white"
          strokeWidth={1.5}
          fill="#647aa0"
        />
      )}
      <circle
        cx={cursor}
        cy={y(values[index])}
        r={5.6}
        stroke="white"
        strokeWidth={1.5}
        fill="#00756c"
      />
    </svg>
  )
}

const curves = [
  {
    title: 'Capacitance',
    axis: 'C / A (fF/µm²)',
    get: (r: Bias['exact']) => 1000 * r.cap_F_m2,
  },
  {
    title: 'Potential',
    axis: 'Surface potential (V)',
    get: (r: Bias['exact']) => r.surfaceV,
  },
  {
    title: 'Charge',
    axis: 'Gate charge (µC/cm²)',
    get: (r: Bias['exact']) => 100 * r.gate_C_m2,
  },
]
function Curve({
  study,
  index,
  choose,
  stack,
}: {
  study: Study
  index: number
  choose: (n: number) => void
  stack: Stack
}) {
  const [metric, setMetric] = useState(0)
  const { rows, thresholdV, summary } = study
  const row = rows[index],
    curve = curves[metric]
  const crossing = gateIndex(stack, thresholdV)
  const inRange =
    crossing >= 0 &&
    crossing < rows.length &&
    thresholdV >= rows[0].gateV &&
    thresholdV <= rows[rows.length - 1].gateV
  return (
    <div className="sp-panel">
      <div className="sp-row">
        <h3>Gate sweep</h3>
        <div className="sp-segment">
          {curves.map(({ title }, i) => (
            <button
              type="button"
              key={title}
              aria-pressed={i === metric}
              onClick={() => setMetric(i)}
            >
              {title}
            </button>
          ))}
        </div>
      </div>
      <div className="sp-stats">
        <Stat label="Capacitance" value={cap(row.cap_F_m2)} detail="fF/µm²" />
        <Stat
          label="Surface"
          value={volts(row.surfaceV)}
          detail="relative to bulk"
        />
        <Stat
          label="Gate charge"
          value={(100 * row.gate_C_m2).toFixed(4)}
          detail="µC/cm²"
        />
      </div>
      <Plot
        label={
          curve.title + ' versus gate bias, ' + volts(row.gateV) + ' selected'
        }
        yTitle={curve.axis}
        xTitle="Gate bias (V)"
        index={index}
        choose={choose}
        ticks={(i) => rows[i].gateV.toFixed(2)}
        values={rows.map(curve.get)}
        other={rows.map((r) => curve.get(r.exact))}
        analytic
        flagged={rows.map((r) => r.occupancy >= caution)}
      />
      <div className="sp-legend">
        <span>Poisson solution</span>
        <div>○ First integral</div>
        {summary.flagged > 0 && (
          <div>
            <b style={{ color: '#b07813' }}>▰</b> Boltzmann caution
          </div>
        )}
      </div>
      <div className="sp-tools" style={{ marginTop: 19 }}>
        <Range
          label="Gate bias"
          min={rounded(rows[0].gateV)}
          max={rounded(rows[rows.length - 1].gateV)}
          value={rounded(row.gateV)}
          change={(v) => choose(gateIndex(stack, v))}
          unit="V"
          step={stepV}
        />
        <div className="sp-row">
          <b aria-live="polite">{row.region}</b>
          <button
            type="button"
            className="sp-link"
            onClick={() => choose(steps)}
          >
            Flat band
          </button>
          {inRange && (
            <button
              type="button"
              className="sp-link"
              onClick={() => choose(crossing)}
            >
              Nearest threshold
            </button>
          )}
        </div>
      </div>
      <p className={row.occupancy >= caution ? 'sp-warning' : 'sp-note'}>
        {row.occupancy >= caution
          ? 'High carrier density at this bias. The classical approximation may distort the result. '
          : ''}
        {summary.flagged} of {rows.length} biases reach {100 * caution}% of a
        band’s effective density of states at the interface.
        {summary.flagged > 0 ? ' Amber marks these biases.' : ''}
      </p>
    </div>
  )
}

const profiles = ['Potential', 'Carriers', 'Field', 'Response', 'Space charge']
function Profile({ detail }: { detail: Detail }) {
  const [mode, setMode] = useState(1)
  const [fraction, move] = useState(0)
  const { profile, point } = detail
  const last = profile.length - 1
  const node = Math.round(fraction * last)
  const at = profile[node]
  const depth = (i: number) =>
    Number(profile[i].depthNm.toPrecision(3)).toString()
  const axis = [
    'Potential (V)',
    'log₁₀ density (cm⁻³)',
    'Field (kV/cm)',
    '∂ψ / ∂Vg (V/V)',
    'Net charge density (kC/m³)',
  ][mode]
  return (
    <div className="sp-panel">
      <div className="sp-row">
        <h3>Silicon at {volts(point.gateV)}</h3>
        <div className="sp-segment">
          {profiles.map((title, i) => (
            <button
              type="button"
              key={title}
              aria-pressed={mode === i}
              onClick={() => setMode(i)}
            >
              {title}
            </button>
          ))}
        </div>
      </div>
      <p>
        Depth starts at the oxide interface. Equal steps on the horizontal axis
        follow the graded mesh, expanding the first few nanometres.
      </p>
      <div className="sp-legend">
        {mode === 1 ? (
          <>
            <span>Electrons</span>
            <span>Holes</span>
          </>
        ) : (
          <span>{profiles[mode]}</span>
        )}
      </div>
      <Plot
        label={profiles[mode] + ' versus depth inside silicon'}
        yTitle={axis}
        xTitle="Depth (nm) · graded mesh"
        index={node}
        choose={(i) => move(i / last)}
        ticks={depth}
        values={profile.map(
          (p) =>
            [
              p.potentialV,
              Math.log10(p.electrons_cm3),
              p.field_V_m / 1e5,
              p.response,
              p.density_C_m3 / 1000,
            ][mode],
        )}
        other={
          mode === 1 ? profile.map((p) => Math.log10(p.holes_cm3)) : undefined
        }
      />
      <label className="sp-range">
        <span>
          Inspect depth<b>{depth(node)} nm</b>
        </span>
        <input
          type="range"
          aria-label="Inspect depth"
          aria-valuetext={depth(node) + ' nm'}
          min={0}
          max={last}
          value={node}
          onChange={(e) => move(+e.target.value / last)}
        />
      </label>
      <div className="sp-readout" style={{ marginTop: 15 }}>
        <b>ψ {volts(at.potentialV)}</b>
        <span>n {sci(at.electrons_cm3)} cm⁻³</span>
        <span>p {sci(at.holes_cm3)} cm⁻³</span>
        <span>E {sci(at.field_V_m / 1e5)} kV/cm</span>
        <span>ρ {sci(at.density_C_m3 / 1000)} kC/m³</span>
        <span>∂ψ/∂Vg {at.response.toFixed(5)}</span>
      </div>
      <p className="sp-note">
        Space charge includes mobile carriers and ionized dopants. Positive
        field points into silicon. The response is the local change in potential
        per volt on the gate, with the bulk potential held at zero.
      </p>
    </div>
  )
}

function Checks({
  detail,
  study,
  stack,
}: {
  detail: Detail
  study: Study
  stack: Stack
}) {
  const { summary, material: m } = study
  const { point: p } = detail
  return (
    <div className="sp-panel">
      <div className="sp-row">
        <h3>Numerical checks at {volts(p.gateV)}</h3>
        <small>Independent solves starting from zero potential</small>
      </div>
      <p>
        The semi-infinite first integral gives {volts(p.exact.surfaceV)} at the
        surface and {cap(p.exact.cap_F_m2)} fF/µm². Each row uses a finer
        silicon mesh. The highlighted row is your selection.
      </p>
      <StudyTable name="Mesh convergence">
        <table>
          <thead>
            <tr>
              <th>Cells</th>
              <th>Newton steps</th>
              <th>Max residual</th>
              <th>|Δψ| (µV)</th>
              <th>C / A (fF/µm²)</th>
              <th>|ΔC| / Cₒₓ</th>
              <th>|ΣQ| (C/m²)</th>
            </tr>
          </thead>
          <tbody>
            {detail.refinement.map((r) => (
              <tr key={r.cells} data-on={r.cells === stack.cells}>
                <td>{r.cells}</td>
                <td>{r.iterations}</td>
                <td>{sci(r.residual)}</td>
                <td>{sci(1e6 * Math.abs(r.surfaceV - r.exact.surfaceV))}</td>
                <td>{(r.cap_F_m2 * 1e3).toFixed(7)}</td>
                <td>
                  {sci(Math.abs(r.cap_F_m2 - r.exact.cap_F_m2) / m.cox_F_m2)}
                </td>
                <td>{sci(Math.abs(r.balance_C_m2))}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </StudyTable>
      <p>
        Two extra solves, 0.1 mV below and above this gate bias, give a centered
        derivative of {(detail.centered_F_m2 * 1e3).toFixed(7)} fF/µm². It
        differs from the Jacobian result by{' '}
        {sci(Math.abs(detail.centered_F_m2 - p.cap_F_m2) / m.cox_F_m2)} of Cₒₓ.
      </p>
      <div className="sp-readout" style={{ marginTop: 15 }}>
        <span>Gate {sci(p.gate_C_m2)} C/m²</span>
        <span>Silicon {sci(p.silicon_C_m2)} C/m²</span>
        <span>Back contact {sci(p.back_C_m2)} C/m²</span>
        <b>Sum {sci(p.balance_C_m2)} C/m²</b>
      </div>
      <p className="sp-note">
        Across the full sweep, the largest potential error is{' '}
        {(summary.maxSurfaceV * 1e6).toFixed(3)} µV and the largest capacitance
        error is {sci(summary.maxCapFraction)} of Cₒₓ. The largest absolute
        charge imbalance is {sci(summary.maxBalance_C_m2)} C/m². Using the
        preceding solution as a starting point took at most{' '}
        {summary.maxIterations} Newton steps per bias.
      </p>
      <details>
        <summary>Model, validity and references</summary>
        <p>
          The one-dimensional Poisson solver uses a charge-free SiO₂ film, a
          metal gate with an adjustable work-function offset and uniform, fully
          ionized silicon. At 300 K the intrinsic density is{' '}
          {sci(constants.intrinsic_cm3)} cm⁻³. Bulk neutrality and np = nᵢ² set
          the carrier concentrations. Inside the silicon n = n₀ exp(ψ/Vₜ) and p
          = p₀ exp(−ψ/Vₜ), where Vₜ = kT/q.
        </p>
        <p>
          The gate imposes Qg = Cₒₓ(Vg − Vfb − ψs) per area. The bulk potential
          is pinned at 32 Debye lengths. Damped Newton steps solve the
          finite-volume equations until the maximum local charge residual
          divided by εSi Vₜ/Lᴅ is below 10⁻⁸ and the largest potential
          correction divided by Vₜ is below 10⁻¹⁰. Differentiating those
          equations gives dQg/dVg. The reference integrates the same equilibrium
          equation analytically into an infinite bulk.
        </p>
        <p>
          The transition to inversion starts when the minority carrier density
          exceeds the majority density at the surface. The strong inversion
          marker uses |ψs| = 2|φF| in that direction. This model assumes the
          carriers follow a slow bias change. It omits interface traps, oxide
          charge, series resistance, confinement, tunnelling and frequency
          dependence. The numerical comparisons test the equations only. Real
          data would be needed for device calibration.
        </p>
        <p>
          <Reference href={sources[0]}>NIST constants</Reference> ·{' '}
          <Reference href={sources[1]}>
            Altermatt et al., intrinsic silicon
          </Reference>{' '}
          · <Reference href={sources[2]}>UCSB dielectric constants</Reference> ·{' '}
          <Reference href={sources[3]}>Spieler, density of states</Reference> ·{' '}
          <Reference href={sources[4]}>Wong, MOS electrostatics</Reference> ·{' '}
          <Reference href={sources[5]}>Purdue, MOS capacitance</Reference>
        </p>
      </details>
    </div>
  )
}

function csv(study: Study, stack: Stack) {
  const rows = study.rows.map((r) =>
    [
      stack.substrate,
      study.material.doping_cm3,
      stack.oxideNm,
      stack.flatBandV,
      stack.cells,
      r.gateV,
      r.region,
      r.surfaceV,
      r.gate_C_m2,
      r.silicon_C_m2,
      r.back_C_m2,
      r.balance_C_m2,
      r.cap_F_m2,
      r.exact.surfaceV,
      r.exact.gate_C_m2,
      r.exact.cap_F_m2,
      r.occupancy,
      r.iterations,
      r.residual,
    ].join(','),
  )
  const header =
    'substrate,doping_cm3,oxideNm,flatBandV,cells,gateV,region,surfaceV,gate_C_m2,silicon_C_m2,back_C_m2,balance_C_m2,cap_F_m2,referenceSurfaceV,referenceGate_C_m2,referenceCap_F_m2,occupancy,iterations,residual'
  save(
    'simulated-mos-300K.csv',
    [header, ...rows].join('\r\n') + '\r\n',
    'text/csv',
  )
}
export function Tcad() {
  const [stack, setStack] = useState<Stack>(defaults)
  const [index, choose] = useState(initialPoint)
  const result = useMemo(() => attempt(() => sweep(stack)), [stack])
  const selected = useMemo(
    () => attempt(() => inspect(stack, index)),
    [stack, index],
  )
  const study = result.value,
    detail = selected.value
  function reset() {
    setStack(defaults)
    choose(initialPoint)
  }
  if (!study || !detail)
    return (
      <div className="sp-panel">
        <p className="sp-warning" role="alert">
          {result.error ?? selected.error}
        </p>
        <button type="button" className="sp-link" onClick={reset}>
          Reset MOS stack
        </button>
      </div>
    )
  const m = study.material
  const update = (values: Partial<Stack>) => setStack({ ...stack, ...values })
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Silicon MOS capacitor</h2>
          <p>
            Simulate a quasi-static C–V curve and inspect the charge beneath the
            gate at 300 K.
          </p>
        </div>
        <div className="sp-row">
          <button
            type="button"
            className="sp-link"
            onClick={() => csv(study, stack)}
          >
            Sweep CSV
          </button>
          <Export
            label="Export MOS study"
            action={() =>
              save(
                'simulated-mos-300K.json',
                JSON.stringify(packet(stack, index)),
                'application/json',
              )
            }
          />
        </div>
      </div>
      <div className="sp-layout">
        <Curve study={study} stack={stack} index={index} choose={choose} />
        <div className="sp-panel sp-tools">
          <div className="sp-row">
            <h3>Ideal stack</h3>
            <button type="button" className="sp-link" onClick={reset}>
              Reset MOS stack
            </button>
          </div>
          <div className="sp-sample">
            <div>
              Metal gate <span>{volts(detail.point.gateV)}</span>
            </div>
            <div>
              SiO₂ <span>{stack.oxideNm} nm</span>
            </div>
            <div>
              {stack.substrate}-Si <span>{sci(m.doping_cm3)} cm⁻³</span>
            </div>
          </div>
          <div
            className="sp-segment"
            role="group"
            aria-label="Silicon substrate"
          >
            {(['p', 'n'] as const).map((substrate) => (
              <button
                type="button"
                key={substrate}
                aria-pressed={substrate === stack.substrate}
                onClick={() => update({ substrate })}
              >
                {substrate}-type
              </button>
            ))}
          </div>
          <Range
            label="Doping log₁₀ (cm⁻³)"
            min={14}
            max={17}
            step={0.25}
            value={stack.logDoping}
            change={(logDoping) => update({ logDoping })}
          />
          <Range
            label="Oxide thickness"
            min={5}
            max={30}
            unit="nm"
            value={stack.oxideNm}
            change={(oxideNm) => update({ oxideNm })}
          />
          <Range
            label="Flat-band voltage"
            min={-0.5}
            max={0.5}
            step={0.05}
            unit="V"
            value={stack.flatBandV}
            change={(v) => {
              const flatBandV = rounded(v)
              choose(
                clamp(
                  gateIndex({ ...stack, flatBandV }, detail.point.gateV),
                  2 * steps,
                ),
              )
              update({ flatBandV })
            }}
          />
          <label>
            Silicon mesh
            <select
              value={stack.cells}
              onChange={(e) => update({ cells: +e.target.value })}
            >
              {meshes.map((n) => (
                <option value={n} key={n}>
                  {n} cells
                </option>
              ))}
            </select>
          </label>
          <div className="sp-readout" style={{ display: 'grid', gap: 7 }}>
            <div className="sp-row">
              <span>Debye length</span>
              <b>{m.debyeNm.toFixed(2)} nm</b>
            </div>
            <div className="sp-row">
              <span>Oxide C / A</span>
              <b>{cap(m.cox_F_m2)} fF/µm²</b>
            </div>
            <div className="sp-row">
              <span>Flat-band C / A</span>
              <b>{cap(m.flatCap_F_m2)} fF/µm²</b>
            </div>
            <div className="sp-row">
              <span>Strong inversion</span>
              <b>{volts(study.thresholdV)}</b>
            </div>
          </div>
        </div>
      </div>
      <TcadComparison study={study} stack={stack} index={index} />
      <Profile detail={detail} />
      <Checks detail={detail} study={study} stack={stack} />
    </>
  )
}
