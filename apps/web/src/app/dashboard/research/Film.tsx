import React, { useMemo, useState } from 'react'
import { RefreshCw } from 'lucide-react'
import { Export, Range, Stat, Reference, save, mean, pct } from './common'
import { spectra, Optics } from './optics'

import { FilmSearch } from './FilmSearch'
import type { Confirmation, FilmGrid, ProcessStudy } from './filmGrid'
export function Film({
  data,
  grid,
  study,
  confirmation,
}: {
  data: Optics
  grid: FilmGrid
  study: ProcessStudy
  confirmation: Confirmation
}) {
  const [search, showSearch] = useState(false)
  const top = React.useRef<HTMLHeadingElement>(null)
  const [design, select] = useState(0),
    [angle, setAngle] = useState(0),
    [tol, setTol] = useState(3)
  const pair = data.designs[design],
    [d, setD] = useState(pair.nm)
  const [index, hover] = useState(46)
  const plot = useMemo(
    () => spectra(data, pair.films, d, angle, tol),
    [data, pair, d, angle, tol],
  )
  const roof = Math.max(
    0.5,
    Math.ceil(10 * Math.max(...plot.high, ...plot.bare)) / 10,
  )
  const x = (i: number) => 46 + (i * 586) / (data.wavelength.length - 1),
    y = (v: number) => 239 - (v / roof) * 213
  const points = (v: number[]) => v.map((a, i) => [x(i), y(a)].join(','))
  const csv = () =>
    save(
      'SPECTRA-reflectance.csv',
      [
        'wavelength_nm,bare_R,coated_R,min_R,max_R,top,top_nm,lower,lower_nm,incidence_deg,tolerance_nm,data_revision',
        ...data.wavelength.map((w, i) =>
          [
            w,
            plot.bare[i],
            plot.line[i],
            plot.low[i],
            plot.high[i],
            pair.films[0],
            d[0],
            pair.films[1],
            d[1],
            angle,
            tol,
            data.revision,
          ].join(','),
        ),
      ].join('\n'),
      'text/csv',
    )
  function choose(i: number) {
    select(i)
    setD(data.designs[i].nm)
  }
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2 ref={top} tabIndex={-1}>
            Silicon antireflection coatings
          </h2>
          <p>Compare two-film designs in air from 400 to 1,000 nm.</p>
        </div>
        <Export action={csv} label="Export spectrum" />
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          <div className="sp-stats">
            <Stat
              label="Mean reflectance"
              value={pct(plot.mean)}
              detail={'Bare Si  ' + pct(mean(plot.bare))}
            />
            <Stat
              label="Worst sampled mean"
              value={pct(plot.worst)}
              detail={'±' + tol + ' nm at ' + angle + '°'}
            />
            <Stat
              label="Stack thickness"
              value={(d[0] + d[1]).toFixed(2) + ' nm'}
              detail="Two coherent films"
            />
          </div>
          <div className="sp-legend">
            <span>Coated Si</span>
            <span>Uncoated Si</span>
            <span>Thickness range</span>
          </div>
          <svg
            viewBox="0 0 656 284"
            className="sp-chart"
            role="img"
            aria-label="Modeled unpolarized reflectance versus wavelength"
            onPointerMove={(e) => {
              const r = e.currentTarget.getBoundingClientRect()
              hover(
                Math.min(
                  120,
                  Math.max(
                    0,
                    Math.round(
                      ((((e.clientX - r.left) / r.width) * 656 - 46) / 586) *
                        120,
                    ),
                  ),
                ),
              )
            }}
          >
            <defs>
              <linearGradient id="visible">
                <stop stopColor="#8d69e8" />
                <stop offset=".13" stopColor="#268dee" />
                <stop offset=".24" stopColor="#12ba84" />
                <stop offset=".32" stopColor="#ffc044" />
                <stop offset=".47" stopColor="#ef6558" />
                <stop offset=".61" stopColor="#b8c5d6" />
                <stop offset="1" stopColor="#dde6f0" />
              </linearGradient>
            </defs>
            {Array.from({ length: 6 }, (_, i) => (i * roof) / 5).map((v) => (
              <g key={v}>
                <line x1={46} y1={y(v)} x2={632} y2={y(v)} stroke="#dfe7ec" />
                <text x="38" y={y(v) + 4} textAnchor="end">
                  {pct(v, 0)}
                </text>
              </g>
            ))}
            <rect
              x="46"
              y="246"
              width="586"
              height="4"
              rx="2"
              fill="url(#visible)"
            />
            {data.wavelength.map(
              (v, i) =>
                i % 20 === 0 && (
                  <text key={v} x={x(i)} y="268" textAnchor="middle">
                    {v}
                  </text>
                ),
            )}
            <polygon
              points={[
                ...points(plot.low),
                ...points(plot.high).reverse(),
              ].join(' ')}
              fill="#a2e3d8"
            />
            <polyline
              points={points(plot.bare).join(' ')}
              stroke="#788aaa"
              strokeWidth={2}
              strokeDasharray="6 5"
              fill="none"
            />
            <polyline
              points={points(plot.line).join(' ')}
              stroke="#007f78"
              strokeWidth={2.6}
              fill="none"
            />
            <path
              d={'M' + x(index) + ' 24V239'}
              stroke="#9cabbf"
              strokeDasharray="3 3"
            />
            <circle
              cx={x(index)}
              cy={y(plot.line[index])}
              r="4.5"
              fill="#007f78"
              stroke="white"
              strokeWidth="2"
            />
          </svg>
          <div className="sp-readout">
            <b>{data.wavelength[index]} nm</b>
            <span>Coated {pct(plot.line[index])}</span>
            <span>Bare {pct(plot.bare[index])}</span>
          </div>
          <p className="sp-note">
            Calculated power reflectance for smooth, isotropic films on
            semi-infinite silicon. Equal weights across wavelengths and
            polarizations. Shading spans nine sampled thickness combinations at
            this angle.
          </p>
        </section>
        <section className="sp-panel sp-tools">
          <div className="sp-row">
            <h3>Film stack</h3>
            <button
              className="sp-link"
              onClick={() => {
                choose(design)
                setAngle(0)
                setTol(3)
              }}
            >
              <RefreshCw size={13} /> Reset
            </button>
          </div>
          <label>
            Film pair, top first
            <select value={design} onChange={(e) => choose(+e.target.value)}>
              {data.designs.map((v, i) => (
                <option key={i} value={i}>
                  {v.films.join(' / ')}
                </option>
              ))}
            </select>
          </label>
          <div className="sp-sample">
            {pair.films.map((v, i) => (
              <div key={v} style={{ height: 22 + d[i] * 0.17 }}>
                <span>{v}</span>
                <span>{d[i]} nm</span>
              </div>
            ))}
            <div>Si substrate</div>
          </div>
          <Range
            label="Top film"
            value={d[0]}
            change={(v) => setD([v, d[1]])}
            min={10}
            max={200}
            step={0.005}
            unit="nm"
          />
          <Range
            label="Lower film"
            value={d[1]}
            change={(v) => setD([d[0], v])}
            min={10}
            max={200}
            step={0.005}
            unit="nm"
          />
          <Range
            label="Incidence"
            value={angle}
            change={setAngle}
            min={0}
            max={70}
            unit="°"
          />
          <Range
            label="Thickness tolerance"
            value={tol}
            change={setTol}
            min={0}
            max={9}
            unit="nm"
          />
        </section>
      </div>
      <div className="sp-segment" role="group" aria-label="Coating studies">
        <button aria-pressed={!search} onClick={() => showSearch(false)}>
          Starting points
        </button>
        <button aria-pressed={search} onClick={() => showSearch(true)}>
          Tolerance search
        </button>
      </div>
      {search ? (
        <FilmSearch
          study={study}
          confirmation={confirmation}
          data={data}
          grid={grid}
          apply={(i, nm, angle, tolerance) => {
            select(i)
            setD(nm)
            setAngle(angle)
            setTol(tolerance)
            top.current?.focus({ preventScroll: true })
            top.current?.scrollIntoView({ block: 'center' })
          }}
        />
      ) : (
        <section className="sp-panel">
          <h3>Optimized starting points</h3>
          <p>
            Click any pair to load the modeled thicknesses. Rankings use the
            largest band mean over 0°, 20° and 40° at nine ±3 nm thickness
            combinations. Controls above affect only the live spectrum.
          </p>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Top / lower</th>
                  <th>Thicknesses (nm)</th>
                  <th>Normal</th>
                  <th>Worst mean</th>
                  <th>2° angle check</th>
                </tr>
              </thead>
              <tbody>
                {data.designs.map((v, i) => (
                  <tr key={i} data-on={i === design}>
                    <td>
                      <button className="sp-link" onClick={() => choose(i)}>
                        {v.films.join(' / ')}
                      </button>
                    </td>
                    <td>{v.nm.join(' / ')}</td>
                    <td>{pct(v.normal)}</td>
                    <td>{pct(v.worst)}</td>
                    <td>{pct(v.dense)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="sp-note">
            Optical constants from RefractiveIndex.INFO (CC0).{' '}
            {['Si', ...pair.films].map((k) => (
              <React.Fragment key={k}>
                <Reference
                  href={
                    'https://github.com/polyanskiy/refractiveindex.info-database/blob/' +
                    data.revision +
                    '/' +
                    data.sources[k].path
                  }
                >
                  {k}
                </Reference>{' '}
              </React.Fragment>
            ))}{' '}
            Measure deposited film constants before fabrication. MgF₂ uses the
            ordinary ray as a scalar approximation.
          </p>
        </section>
      )}
    </>
  )
}
