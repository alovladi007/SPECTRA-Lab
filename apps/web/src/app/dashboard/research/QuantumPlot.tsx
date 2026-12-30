import React, { useEffect, useId, useRef, useState } from 'react'
import type { Calculation, Density, QuantumData } from './quantumModel'

const occupied = '#00756c',
  empty = '#304f91',
  guide = '#dbe4e9'

/** Dispersion uses reciprocal distance. Density retains the same vertical
 * axis but has its own horizontal scale and integration grid. */
export function QuantumPlot({
  path,
  rows,
  density,
  point,
  select,
  vibration = false,
  zoom = false,
  gap = 0,
  material = 'Silicon',
}: {
  path: QuantumData['path']
  rows: number[][]
  density: Density
  point: number
  select: (i: number) => void
  vibration?: boolean
  zoom?: boolean
  gap?: number
  material?: string
}) {
  const { frame, width } = usePlotWidth()
  const id = useId()
  const mobile = width < 440
  const left = mobile ? 31 : 40,
    top = 32,
    bottom = mobile ? 268 : 318
  const right = width - 10
  const boundary = Math.round(right * (mobile ? 0.72 : 0.74)),
    dosX = boundary + (mobile ? 13 : 23)
  const distance = path.distance_invA
  const xmax = distance[distance.length - 1]
  const x = (index: number) =>
    left + (distance[index] / xmax) * (boundary - left)
  const increment = zoom ? 1 : vibration ? 4 : 5
  const low = zoom
    ? -3
    : increment *
      Math.floor(
        Math.min(density.grid[0], ...rows.map((row) => row[0])) / increment,
      )
  const high = zoom
    ? Math.max(5, Math.ceil(gap + 2))
    : increment *
      Math.ceil(
        Math.max(
          density.grid[density.grid.length - 1],
          ...rows.map((row) => row[row.length - 1]),
        ) / increment,
      )
  const y = (v: number) => bottom - ((v - low) / (high - low)) * (bottom - top)
  const scale = Math.max(...density.perUnit)
  const dos = (v: number) => dosX + (v / scale) * (right - dosX)
  const lines = Array.from(
    { length: 1 + (high - low) / increment },
    (_, i) => low + i * increment,
  )
  const color = (column: number) =>
    column < (vibration ? 3 : 4) ? occupied : empty
  const inspect = (e: React.PointerEvent<SVGSVGElement>) => {
    const bounds = e.currentTarget.getBoundingClientRect()
    const target = ((e.clientX - bounds.left) * width) / bounds.width
    if (target < left - 5 || target > boundary + 5) return
    let i = 0
    for (let j = 1; j < distance.length; j++)
      if (Math.abs(x(j) - target) < Math.abs(x(i) - target)) i = j
    select(i)
  }
  const unit = vibration ? 'THz' : 'eV'
  return (
    <svg
      ref={frame}
      viewBox={'0 0 ' + width + ' ' + (bottom + 53)}
      role="img"
      className="sp-chart"
      style={{ margin: '12px 0 4px' }}
      aria-label={
        vibration
          ? material + ' phonon dispersion and vibrational density of states'
          : material + ' Kohn–Sham bands and electronic density of states'
      }
      onPointerDown={inspect}
      onPointerMove={(e) => {
        if (e.buttons === 1) inspect(e)
      }}
    >
      <defs>
        <clipPath id={id}>
          <rect
            x={left - 3}
            y={top}
            width={right - left + 6}
            height={bottom - top}
          />
        </clipPath>
      </defs>
      <g fill="none" stroke={guide}>
        {!vibration && gap > 0 && (
          <rect
            x={left}
            y={y(gap)}
            width={right - left}
            height={y(0) - y(gap)}
            fill="#e1f6ed"
            stroke="none"
          />
        )}
        {lines.map((value) => (
          <path
            key={value}
            d={'M' + left + ' ' + y(value) + 'H' + right}
            stroke={value === 0 ? '#7c90a6' : guide}
            strokeDasharray={value === 0 ? '4 3' : undefined}
          />
        ))}
        {path.ticks.map((t) => (
          <path key={t.index} d={'M' + x(t.index) + ' ' + top + 'V' + bottom} />
        ))}
        <path d={'M' + dosX + ' ' + top + 'V' + bottom + 'H' + right} />
      </g>
      <g textAnchor="middle">
        {lines.map((value) => (
          <text
            key={value}
            x={left - 7}
            y={y(value) + 4}
            textAnchor="end"
            style={{ fontSize: 12 }}
          >
            {value}
          </text>
        ))}
        {path.ticks.map((t) => (
          <text
            key={t.index}
            x={x(t.index)}
            y={bottom + 18}
            style={{ fontSize: 13 }}
          >
            {t.label}
          </text>
        ))}
        <text x={left} y={17} textAnchor="start" style={{ fontSize: 12 }}>
          {vibration ? 'Frequency · THz' : 'E − VBM · eV'}
        </text>
        <text x={(dosX + right) / 2} y={17} style={{ fontSize: 12 }}>
          DOS
        </text>
        <text x={dosX} y={bottom + 18} style={{ fontSize: 11 }}>
          0
        </text>
        <text
          x={right}
          y={bottom + 18}
          textAnchor="end"
          style={{ fontSize: 11 }}
        >
          {scale.toFixed(1)}
        </text>
        <text
          x={(left + boundary) / 2}
          y={bottom + 41}
          style={{ fontSize: 11 }}
        >
          {vibration ? 'q' : 'k'} path · Å⁻¹
        </text>
        <text
          x={right}
          y={bottom + 41}
          textAnchor="end"
          style={{ fontSize: 11 }}
        >
          cell⁻¹ {unit}⁻¹
        </text>
      </g>
      <g clipPath={'url(#' + id + ')'}>
        <polygon
          points={[
            [dosX, y(density.grid[0])],
            ...density.grid.map((v, i) => [dos(density.perUnit[i]), y(v)]),
            [dosX, y(density.grid[density.grid.length - 1])],
          ]
            .map((pair) => pair.join(','))
            .join(' ')}
          stroke="#355880"
          fill="#dae8f6"
          strokeWidth="1.35"
          strokeLinejoin="round"
        />
        {rows[0].map((_, column) => (
          <polyline
            key={column}
            points={rows.map((r, i) => x(i) + ',' + y(r[column])).join(' ')}
            fill="none"
            stroke={color(column)}
            strokeWidth={mobile ? 1.5 : 1.9}
            strokeLinejoin="round"
          />
        ))}
        <path
          d={'M' + x(point) + ' ' + top + 'V' + bottom}
          stroke="#b15c1b"
          strokeDasharray="3 3"
        />
        {rows[point].map((value, i) => (
          <circle
            key={i}
            cx={x(point)}
            cy={y(value)}
            r={mobile ? 3 : 4}
            fill={color(i)}
            stroke="white"
            strokeWidth="1.2"
          />
        ))}
      </g>
    </svg>
  )
}

function usePlotWidth() {
  const frame = useRef<SVGSVGElement>(null)
  const [width, resize] = useState(680)
  useEffect(() => {
    if (!frame.current || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver((entries) =>
      resize(Math.max(238, Math.round(entries[0].contentRect.width))),
    )
    observer.observe(frame.current)
    return () => observer.disconnect()
  }, [])
  return { frame, width }
}

export function MeshTrend({
  rows,
  tolerance,
}: {
  rows: Calculation['convergence']
  tolerance: number
}) {
  const { frame, width } = usePlotWidth()
  const steps = rows.filter((row) => row.changed === 'k mesh')
  const metrics = [
    {
      label: 'Energy · meV/atom',
      values: steps.map((row) => Math.abs(row.delta_meV_atom!)),
      color: occupied,
    },
    {
      label: 'Gap · meV',
      values: steps.map((row) => Math.abs(row.delta_gap_meV!)),
      color: empty,
    },
  ]
  const changes = metrics.flatMap((m) => m.values)
  const floor = Math.floor(
    Math.log10(Math.min(tolerance, ...changes.filter((v) => v > 0))),
  )
  const peak = Math.max(
    floor + 1,
    Math.ceil(Math.log10(Math.max(tolerance, ...changes))),
  )
  const top = 10,
    bottom = 215,
    left = 45,
    right = width - 12
  const x = (i: number) => left + ((right - left) * i) / (steps.length - 1)
  const y = (v: number) =>
    bottom -
    ((bottom - top) * (Math.log10(Math.max(10 ** floor, v)) - floor)) /
      (peak - floor)
  const ticks = Array.from(
    { length: peak - floor + 1 },
    (_, i) => 10 ** (floor + i),
  )
  return (
    <figure style={{ margin: '20px auto 16px', maxWidth: 860 }}>
      <div className="sp-row" style={{ justifyContent: 'flex-start' }}>
        {metrics.map(({ label, color }, index) => (
          <small key={label} style={{ color }}>
            {index ? '■' : '●'} {label}
          </small>
        ))}
        <small style={{ color: '#8d521d' }}>┄ Tolerance</small>
      </div>
      <svg
        ref={frame}
        role="img"
        aria-label="Logarithmic energy and gap changes with silicon mesh refinement"
        viewBox={'0 0 ' + width + ' ' + (bottom + 30)}
        className="sp-chart"
      >
        {ticks.map((value) => (
          <g key={value}>
            <path
              d={'M' + left + ' ' + y(value) + 'H' + right}
              stroke={guide}
            />
            <text
              x={left - 7}
              y={y(value) + 4}
              textAnchor="end"
              style={{ fontSize: 11 }}
            >
              {value < 0.001
                ? value.toExponential(0)
                : String(Number(value.toPrecision(1)))}
            </text>
          </g>
        ))}
        <path
          d={'M' + left + ' ' + y(tolerance) + 'H' + right}
          stroke="#b15c1b"
          strokeDasharray="5 4"
          strokeWidth={1.5}
        />
        {steps.map((row, i) => (
          <text
            key={row.mesh}
            x={x(i)}
            y={bottom + 20}
            textAnchor="middle"
            style={{ fontSize: 11 }}
          >
            {row.mesh}³
          </text>
        ))}
        {metrics.map(({ label, values, color }, j) => (
          <g key={label}>
            <polyline
              points={values.map((value, i) => x(i) + ',' + y(value)).join(' ')}
              fill="none"
              stroke={color}
              strokeWidth={1.8}
            />
            {values.map((value, i) => (
              <g
                key={i}
                transform={'translate(' + x(i) + ' ' + y(value) + ')'}
                fill={color}
                stroke="white"
              >
                <title>
                  {steps[i].mesh}³ · {label} · {value.toPrecision(4)}
                </title>
                {j === 0 ? (
                  <circle r={4} />
                ) : (
                  <rect x={-4} y={-4} width={8} height={8} />
                )}
              </g>
            ))}
          </g>
        ))}
      </svg>
      <figcaption>
        <small>
          Each mark gives the absolute change from the previous mesh at{' '}
          {steps[0].cutoff_eV} eV. Equal vertical intervals show factors of ten.
        </small>
      </figcaption>
    </figure>
  )
}
