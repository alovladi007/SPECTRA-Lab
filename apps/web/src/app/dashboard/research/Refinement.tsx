import React from 'react'
import { Range } from './common'

export type Trajectory = {
  formula: string
  params: {
    h: number
    force_limit: number
    mesh: number[]
    gpaw: string
    method: string
  }
  restart_after?: number[]
  steps: {
    energy: number
    gap: number
    max_force: number
    max_displacement: number
    coords: [number, number, number][]
    scf: number
    converged: boolean
  }[]
}

function Trace({
  label,
  values,
  step,
  digits,
}: {
  label: string
  values: number[]
  step: number
  digits: number
}) {
  const low = Math.min(...values),
    high = Math.max(...values)
  const x = (i: number) => 10 + (240 * i) / Math.max(values.length - 1, 1)
  const y = (v: number) => 86 - (76 * (v - low)) / (high - low || 1)
  return (
    <div className="sp-stat">
      <span>{label}</span>
      <b>{values[step].toFixed(digits)}</b>
      <svg
        viewBox="0 0 260 96"
        role="img"
        aria-label={label + ' versus ionic step'}
      >
        <path
          d="M10 10H250 M10 48H250 M10 86H250"
          stroke="#dce6ed"
          fill="none"
        />
        <polyline
          points={values.map((v, i) => [x(i), y(v)].join(',')).join(' ')}
          fill="none"
          stroke="#00746c"
          strokeWidth="2.5"
        />
        <line
          x1={x(step)}
          x2={x(step)}
          y1="5"
          y2="91"
          stroke="#b05818"
          strokeDasharray="4 3"
        />
        <circle
          cx={x(step)}
          cy={y(values[step])}
          r="4"
          stroke="white"
          fill="#b05818"
        />
      </svg>
      <small>
        Range {low.toFixed(digits)} to {high.toFixed(digits)}
      </small>
    </div>
  )
}
export function Refinement({
  data,
  step,
  change,
}: {
  data: Trajectory
  step: number
  change: (i: number) => void
}) {
  const { params, steps } = data,
    last = steps[steps.length - 1],
    active = steps[step]
  return (
    <section className="sp-panel">
      <h3>Atomic relaxation · {data.formula}</h3>
      <p>
        Fixed lattice, Γ only, {params.method}, {params.h} Å grid target. Select
        an ionic step to view the corresponding cell above and export its
        coordinates.
      </p>
      <Range
        label="Ionic step"
        value={step}
        min={0}
        max={steps.length - 1}
        change={change}
        unit={'of ' + (steps.length - 1)}
      />
      <div className="sp-stats">
        <Trace
          label="Energy change · meV/atom"
          values={steps.map((s) => (s.energy - steps[0].energy) * 1000)}
          step={step}
          digits={2}
        />
        <Trace
          label="Peak force · eV/Å"
          values={steps.map((s) => s.max_force)}
          step={step}
          digits={3}
        />
        <Trace
          label="Γ gap · eV"
          values={steps.map((s) => s.gap)}
          step={step}
          digits={3}
        />
      </div>
      <p>
        Step {step} took {active.scf} electronic iterations. The largest atomic
        displacement since the start is {active.max_displacement.toFixed(3)} Å.{' '}
        {data.restart_after?.length
          ? 'BFGS restarted after step ' + data.restart_after.join(', ') + '.'
          : ''}
      </p>
      <p className="sp-warning">
        The final step {last.converged ? 'meets' : 'does not meet'} the{' '}
        {params.force_limit} eV/Å force criterion. Sampling a single k point can
        miss the band extrema and change the forces. Compare with the
        independent k meshes below.
      </p>
    </section>
  )
}
