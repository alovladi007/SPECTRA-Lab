import React, { useId, useMemo, useRef, useState } from 'react'
import { RotateCcw, Minus, Plus } from 'lucide-react'
import { cartesian, census, minus, shift, times } from './structureModel'
import type { Frame, Neighbor, Vec } from './structureModel'

const palette = [
  '#087e81',
  '#bb6d16',
  '#5352ae',
  '#3871b4',
  '#b53458',
  '#51823d',
  '#8a6178',
  '#555b68',
]
const axes = ['a', 'b', 'c']
const initial = { yaw: 18, pitch: 18, zoom: 1 }
const limit = 160
type Mark = { xyz: Vec; site: number; image: boolean; tag: string }
function scene(
  frame: Frame,
  focus: number,
  rows: Neighbor[],
  local: boolean,
  cutoff: number,
) {
  const center = frame.sites[focus].xyz
  const marks: Mark[] = []
  const contacts = new Map<number, string>()
  rows.slice(0, limit).forEach((row, i) => {
    const tag = String(i + 1)
    if (!row.image.some(Boolean)) contacts.set(row.site, tag)
    else
      marks.push({
        xyz: shift(center, row.delta),
        site: row.site,
        image: true,
        tag,
      })
  })
  frame.sites.forEach(({ xyz }, site) => {
    if (!local || site === focus || contacts.has(site))
      marks.push({ xyz, site, image: false, tag: contacts.get(site) ?? '' })
  })
  const corners = local
    ? []
    : Array.from({ length: 8 }, (_, i) =>
        cartesian(frame.lattice, [i & 1, (i >> 1) & 1, (i >> 2) & 1]),
      )
  const origin = local ? center : times(corners[7], 0.5)
  // Show only in-cell contacts for context. The selected site alone includes
  // periodic images. Drop the context layer on dense cells to keep it readable.
  const context: [Vec, Vec][] = []
  if (!local) {
    for (let i = 0; i < frame.sites.length; i++) {
      const a = frame.sites[i]
      if (!a.element || i === focus) continue
      for (let j = 0; j < i; j++) {
        const b = frame.sites[j]
        if (
          b.element &&
          j !== focus &&
          Math.hypot(...minus(a.xyz, b.xyz)) <= cutoff + 1e-9
        ) {
          context.push([a.xyz, b.xyz])
          if (context.length > 600)
            return { origin, corners, marks, center, context: null }
        }
      }
    }
  }
  return { origin, corners, marks, center, context }
}

export function CrystalStructureView({
  frame,
  rows,
  focus,
  cutoff,
  choose,
}: {
  frame: Frame
  rows: Neighbor[]
  focus: number
  cutoff: number
  choose: (i: number) => void
}) {
  const [camera, setCamera] = useState(initial)
  const [local, setLocal] = useState(false)
  const [labels, setLabels] = useState(false)
  const drag = useRef<{
    x: number
    y: number
    id: number
    site: number
    yaw: number
    pitch: number
    moved: boolean
  } | null>(null)
  const uid = useId().replace(/[^a-zA-Z0-9]/g, '')
  const { origin, corners, marks, center, context } = useMemo(
    () => scene(frame, focus, rows, local, cutoff),
    [frame, focus, rows, local, cutoff],
  )
  const angles = [camera.yaw, camera.pitch].map((a) => (a * Math.PI) / 180)
  const [cy, cp] = angles.map(Math.cos),
    [sy, sp] = angles.map(Math.sin)
  function rotate(p: Vec) {
    const [x, y, z] = minus(p, origin)
    const d = x * sy + y * cy
    return {
      x: x * cy - y * sy,
      y: d * sp - z * cp,
      depth: d * cp + z * sp,
    }
  }
  const points = corners.concat(marks.map((m) => m.xyz)).map(rotate)
  const scale =
    Math.min(
      277 / Math.max(0.5, ...points.map((p) => Math.abs(p.x))),
      177 / Math.max(0.5, ...points.map((p) => Math.abs(p.y))),
    ) * camera.zoom
  function project(p: Vec) {
    const { x, y, depth } = rotate(p)
    return { x: 320 + x * scale, y: 229 + y * scale, depth }
  }
  const coords = corners.map(project),
    focusPoint = project(center)
  const dots = marks
    .map((m) => ({ ...m, ...project(m.xyz) }))
    .sort((a, b) => a.depth - b.depth)
  const chemical = census(frame.structure.species)
  const legend = new Set(frame.sites.map((site) => site.original))
  chemical.forEach(({ element }) => legend.add(element))
  const colors = chemical.map(
    ({ element }) =>
      palette[Array.from(legend).indexOf(element) % palette.length],
  )
  const radiusPx = Math.min(23, Math.max(4.8, 0.37 * scale))
  const zoom = (step: number) =>
    setCamera((c) => ({
      ...c,
      zoom: Math.max(0.65, Math.min(3, c.zoom + step)),
    }))
  return (
    <>
      <div className="sp-row">
        <div role="group" aria-label="Crystal view" className="sp-segment">
          <button
            type="button"
            aria-pressed={!local}
            onClick={() => setLocal(false)}
          >
            Cell
          </button>
          <button
            type="button"
            aria-pressed={local}
            onClick={() => setLocal(true)}
          >
            Neighbors
          </button>
        </div>
        <div className="sp-segment sp-crystal-zoom">
          <button
            type="button"
            onClick={() => zoom(-0.25)}
            disabled={camera.zoom <= 0.65}
            aria-label="Zoom out"
          >
            <Minus size={16} />
          </button>
          <button
            type="button"
            onClick={() => zoom(0.25)}
            disabled={camera.zoom >= 3}
            aria-label="Zoom in"
          >
            <Plus size={16} />
          </button>
          <button
            type="button"
            onClick={() => setCamera(initial)}
            aria-label="Reset camera"
          >
            <RotateCcw size={16} />
          </button>
          <button
            type="button"
            onClick={() => setLabels(!labels)}
            aria-pressed={labels}
          >
            Labels
          </button>
        </div>
      </div>
      <svg
        className="sp-crystal-scene"
        viewBox="0 0 640 458"
        role="img"
        aria-label={
          'Rotatable crystal, site ' +
          (focus + 1) +
          ' with ' +
          rows.length +
          ' periodic neighbors'
        }
        onPointerDown={(e) => {
          if (!e.isPrimary || e.button !== 0) return
          const hit = (e.target as Element).closest('[data-site]')
          drag.current = {
            id: e.pointerId,
            x: e.clientX,
            y: e.clientY,
            site: hit ? Number(hit.getAttribute('data-site')) : -1,
            yaw: camera.yaw,
            pitch: camera.pitch,
            moved: false,
          }
          e.currentTarget.setPointerCapture(e.pointerId)
        }}
        onPointerMove={(e) => {
          const d = drag.current
          if (!d || d.id !== e.pointerId) return
          const dx = e.clientX - d.x,
            dy = e.clientY - d.y
          if (!d.moved && Math.hypot(dx, dy) < 4) return
          d.moved = true
          setCamera((c) => ({
            ...c,
            yaw: ((((d.yaw + dx * 0.65 + 180) % 360) + 360) % 360) - 180,
            pitch: Math.max(-90, Math.min(90, d.pitch + dy * 0.65)),
          }))
        }}
        onPointerUp={(e) => {
          const d = drag.current
          if (!d || d.id !== e.pointerId) return
          drag.current = null
          if (!d.moved && d.site >= 0) choose(d.site)
        }}
        onLostPointerCapture={() => {
          drag.current = null
        }}
      >
        <defs>
          {colors.map((color, i) => (
            <radialGradient
              id={uid + '-orb-' + i}
              key={i}
              cx=".33"
              cy=".25"
              r=".78"
            >
              <stop offset="0" stopColor="#fff" />
              <stop offset=".36" stopColor={color} />
              <stop offset=".67" stopColor={color} />
              <stop offset="1" stopColor="#132947" />
            </radialGradient>
          ))}
        </defs>
        {coords.map((p, i) =>
          [1, 2, 4].map((bit, j) => {
            if ((i & bit) !== 0) return null
            const q = coords[i + bit]
            return (
              <g key={i + '-' + j}>
                <line
                  x1={p.x}
                  y1={p.y}
                  x2={q.x}
                  y2={q.y}
                  stroke={i === 0 ? '#416183' : '#98afc1'}
                  strokeWidth={i === 0 ? 2.3 : 1.1}
                />
                {i === 0 && (
                  <text
                    x={p.x * 0.37 + q.x * 0.63 + 7}
                    y={p.y * 0.37 + q.y * 0.63 - 6}
                    fill="#355976"
                    fontSize="17"
                    fontWeight="650"
                  >
                    {axes[j]}
                  </text>
                )}
              </g>
            )
          }),
        )}
        {context && (
          <path
            d={context
              .map(([a, b]) => {
                const p = project(a),
                  q = project(b)
                return 'M' + p.x + ',' + p.y + 'L' + q.x + ',' + q.y
              })
              .join(' ')}
            fill="none"
            stroke="#7d9bad"
            opacity=".64"
            strokeWidth="2.8"
          />
        )}
        {dots
          .filter((p) => p.tag)
          .map((p) => (
            <line
              key={p.tag}
              x1={focusPoint.x}
              y1={focusPoint.y}
              x2={p.x}
              y2={p.y}
              stroke={p.image ? '#657aa5' : '#00796e'}
              strokeWidth={4}
              strokeDasharray={p.image ? '7 5' : undefined}
              strokeLinecap="round"
            />
          ))}
        {dots.map(({ x, y, site, tag, image }) => {
          const { element, original } = frame.sites[site]
          const selected = site === focus && !image
          const i = chemical.findIndex((c) => c.element === element)
          const changed = original !== element
          const r = radiusPx * (selected ? 1.24 : 1)
          return (
            <g
              key={image ? 'image' + tag : 'cell' + site}
              data-site={site}
              transform={'translate(' + x + ' ' + y + ')'}
              style={{ cursor: 'pointer' }}
            >
              <title>
                {(element ?? 'Vacancy') +
                  ' · site ' +
                  (site + 1) +
                  (image ? ' · periodic image' : '') +
                  (tag ? ' · neighbor ' + tag : '')}
              </title>
              {selected && (
                <circle
                  r={r + 5}
                  fill="#fabf4929"
                  stroke="#c77913"
                  strokeWidth="2.6"
                />
              )}
              {element ? (
                <circle
                  r={r}
                  fill={'url(#' + uid + '-orb-' + i + ')'}
                  stroke={changed ? '#d54c25' : '#fff'}
                  strokeWidth={changed ? 3 : 1}
                />
              ) : (
                <g stroke="#bd4928" strokeWidth={2}>
                  <circle r={r} fill="#fff5f1" strokeDasharray="4 2" />
                  <path
                    d={
                      'M' +
                      -r / 2 +
                      ',' +
                      -r / 2 +
                      'l' +
                      r +
                      ',' +
                      r +
                      'm0,' +
                      -r +
                      'l' +
                      -r +
                      ',' +
                      r
                    }
                  />
                </g>
              )}
              {(labels || (local && tag && dots.length < 25)) && (
                <text
                  y={-r - 6}
                  textAnchor="middle"
                  fill="#1f415d"
                  fontWeight="650"
                  fontSize="18"
                  stroke="white"
                  strokeWidth="3"
                  paintOrder="stroke"
                >
                  {element ?? '□'}
                  {tag ? ' · ' + tag : ''}
                </text>
              )}
            </g>
          )
        })}
      </svg>
      <div className="sp-crystal-key">
        {chemical.map(({ element, count }, i) => (
          <span key={element}>
            <i style={{ background: colors[i] }} />
            {element} × {count}
          </span>
        ))}
        <span>
          <i className="sp-crystal-focus" />
          Selected site
        </span>
        <span>
          <i className="sp-crystal-image" />
          Periodic image
        </span>
      </div>
      <p>
        <small>
          Drag to rotate. Select an atom to inspect its site. Lines mark
          contacts within the cutoff.{' '}
          {context === null
            ? 'Only the selected site has contact lines in this dense cell.'
            : 'Only the selected site includes periodic images.'}{' '}
          Sphere sizes are illustrative.
        </small>
      </p>
      {rows.length > limit && (
        <p className="sp-warning">
          Showing the closest {limit} contacts. The table and exports retain all{' '}
          {rows.length}.
        </p>
      )}
      <div className="sp-crystal-pair">
        <label>
          Rotation · {Math.round(camera.yaw)}°
          <input
            type="range"
            min={-180}
            max={180}
            value={Math.round(camera.yaw)}
            aria-label="Crystal rotation"
            onChange={(e) => setCamera({ ...camera, yaw: +e.target.value })}
          />
        </label>
        <label>
          Tilt · {Math.round(camera.pitch)}°
          <input
            type="range"
            min={-90}
            max={90}
            value={Math.round(camera.pitch)}
            aria-label="Crystal tilt"
            onChange={(e) => setCamera({ ...camera, pitch: +e.target.value })}
          />
        </label>
      </div>
    </>
  )
}
