'use client'

/**
 * Domain-true SVG visuals for the marketing site. Deterministic (seeded
 * pseudo-random) so server and client render identically — no hydration
 * mismatch, no Math.random flicker.
 */

// Small deterministic PRNG (mulberry32) — visuals must be stable.
function rng(seed: number) {
  let a = seed
  return () => {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Wafer bin map: a die grid clipped to a circle, with a handful of
 *  flagged dies and an edge-exclusion ring. Reads as metrology, not decor. */
export function WaferMap({ className = '' }: { className?: string }) {
  const size = 420
  const cells = 21
  const cell = size / cells
  const r = size / 2
  const rand = rng(42)

  const dies: Array<{ x: number; y: number; kind: 'ok' | 'warn' | 'fail' }> = []
  for (let i = 0; i < cells; i++) {
    for (let j = 0; j < cells; j++) {
      const cx = (i + 0.5) * cell - r
      const cy = (j + 0.5) * cell - r
      const d = Math.sqrt(cx * cx + cy * cy)
      if (d > r - cell * 0.9) continue // edge exclusion
      const roll = rand()
      const kind = roll > 0.985 ? 'fail' : roll > 0.955 ? 'warn' : 'ok'
      dies.push({ x: i * cell, y: j * cell, kind })
    }
  }

  return (
    <svg
      viewBox={`0 0 ${size} ${size}`}
      className={className}
      role="img"
      aria-label="Wafer bin map"
    >
      <defs>
        <clipPath id="wafer-clip">
          <circle cx={r} cy={r} r={r - 2} />
        </clipPath>
      </defs>
      <circle cx={r} cy={r} r={r - 1} fill="#101319" stroke="#2a2f3a" strokeWidth="1.5" />
      <g clipPath="url(#wafer-clip)">
        {dies.map((d, idx) => (
          <rect
            key={idx}
            x={d.x + 1}
            y={d.y + 1}
            width={cell - 2}
            height={cell - 2}
            rx={1.5}
            fill={d.kind === 'fail' ? '#f87171' : d.kind === 'warn' ? '#fbbf24' : '#1c2230'}
            stroke={d.kind === 'ok' ? '#262d3d' : 'none'}
            strokeWidth="0.5"
            opacity={d.kind === 'ok' ? 1 : 0.9}
          />
        ))}
      </g>
      {/* notch */}
      <circle cx={r} cy={size - 6} r={5} fill="#0b0d12" stroke="#2a2f3a" strokeWidth="1.5" />
    </svg>
  )
}

/** SPC control chart: centerline, ±3σ limits, a drifting series with one
 *  Western-Electric violation flagged. */
export function SPCChart({ className = '' }: { className?: string }) {
  const w = 560
  const h = 220
  const pad = { l: 44, r: 14, t: 18, b: 26 }
  const iw = w - pad.l - pad.r
  const ih = h - pad.t - pad.b
  const n = 32
  const mean = 0.5
  const rand = rng(7)

  const pts: number[] = []
  for (let i = 0; i < n; i++) {
    const drift = i > 22 ? (i - 22) * 0.028 : 0
    pts.push(mean + (rand() - 0.5) * 0.16 + drift)
  }
  const y = (v: number) => pad.t + ih - ((v - 0.1) / 0.8) * ih
  const x = (i: number) => pad.l + (i / (n - 1)) * iw
  const path = pts.map((v, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ')
  const violationIdx = n - 1

  const gridLabels = [
    { v: 0.8, label: 'UCL', color: '#f87171' },
    { v: 0.5, label: 'CL', color: '#3f4756' },
    { v: 0.2, label: 'LCL', color: '#f87171' },
  ]

  return (
    <svg viewBox={`0 0 ${w} ${h}`} className={className} role="img" aria-label="SPC control chart">
      <rect x="0" y="0" width={w} height={h} rx="10" fill="#101319" stroke="#2a2f3a" />
      {gridLabels.map((g) => (
        <g key={g.label}>
          <line
            x1={pad.l}
            x2={w - pad.r}
            y1={y(g.v)}
            y2={y(g.v)}
            stroke={g.color}
            strokeWidth={g.label === 'CL' ? 1 : 1}
            strokeDasharray={g.label === 'CL' ? '0' : '5 4'}
            opacity={g.label === 'CL' ? 0.9 : 0.55}
          />
          <text x={10} y={y(g.v) + 4} fill="#6b7382" fontSize="11" fontFamily="ui-monospace, monospace">
            {g.label}
          </text>
        </g>
      ))}
      <path d={path} fill="none" stroke="#7dd3fc" strokeWidth="1.8" />
      {pts.map((v, i) => (
        <circle
          key={i}
          cx={x(i)}
          cy={y(v)}
          r={i === violationIdx ? 4 : 2.2}
          fill={i === violationIdx ? '#f87171' : '#7dd3fc'}
        />
      ))}
      <text
        x={x(violationIdx) - 8}
        y={y(pts[violationIdx]) - 10}
        fill="#f87171"
        fontSize="11"
        fontFamily="ui-monospace, monospace"
        textAnchor="end"
      >
        WE rule 5 · drift
      </text>
    </svg>
  )
}

/** Terminal-style audit strip: what an honest platform's log looks like. */
export function AuditStrip({ className = '' }: { className?: string }) {
  const rows = [
    ['14:02:11', 'run.created', 'ellipsometry · W-2231-D4 · engineer@lab'],
    ['14:02:38', 'result.written', 'thickness 102.44 nm · MSE 0.0021'],
    ['14:03:05', 'spc.evaluated', 'X̄-R in control · Cpk 1.71'],
    ['14:03:06', 'audit.appended', 'sha256 · row 84,112 · org-scoped'],
  ] as const
  return (
    <div
      className={`overflow-hidden rounded-xl border border-white/10 bg-[#0e1117] font-mono text-[12.5px] leading-6 ${className}`}
    >
      <div className="flex items-center gap-1.5 border-b border-white/10 px-4 py-2.5">
        <span className="h-2.5 w-2.5 rounded-full bg-zinc-700" />
        <span className="h-2.5 w-2.5 rounded-full bg-zinc-700" />
        <span className="h-2.5 w-2.5 rounded-full bg-zinc-700" />
        <span className="ml-3 text-zinc-500">audit — live</span>
      </div>
      <div className="px-4 py-3">
        {rows.map((r) => (
          <div key={r[0]} className="flex gap-3 whitespace-nowrap">
            <span className="text-zinc-600">{r[0]}</span>
            <span className="text-emerald-400/90">{r[1]}</span>
            <span className="text-zinc-400">{r[2]}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
