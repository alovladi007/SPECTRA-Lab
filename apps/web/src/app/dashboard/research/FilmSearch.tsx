import { StudyTable } from './StudyViewport'
import React, { useState } from 'react'
import { Export, Stat, fmt, mean, pct, save } from './common'
import {
  gridRanking,
  driftRanking,
  recheck,
  type Confirmation,
  type FilmGrid,
  type ProcessStudy,
} from './filmGrid'
import { reflectance, type Optics } from './optics'

export function FilmSearch({
  grid,
  study,
  confirmation,
  data,
  apply,
}: {
  grid: FilmGrid
  study: ProcessStudy
  confirmation: Confirmation
  data: Optics
  apply: (
    design: number,
    nm: [number, number],
    angle: number,
    tolerance: number,
  ) => void
}) {
  const [threshold, setThreshold] = useState(0)
  const [cap, angle] = useState(40),
    [tol, tolerance] = useState(3),
    [budget, limit] = useState(400),
    [id, inspect] = useState(-1)
  const [order, sort] = useState('peak')
  const byRate = driftRanking(
    gridRanking(grid, cap, tol, budget),
    study,
    threshold,
  )
  const comparison = recheck(byRate, confirmation, threshold)
  const ranking =
      order === 'peak'
        ? [...byRate].sort((a, b) => a.gridRank - b.gridRank)
        : byRate,
    choice = ranking.find((r) => r.design === id) ?? ranking[0]
  const { design, films, nm, worst, atWorst } = choice
  const nominal = reflectance(data, films, nm, 0)
  const stressed = reflectance(data, films, atWorst, choice.angle)
  const replay = mean(stressed)
  const offsets = atWorst.map((v, j) => v - nm[j])
  const ok = Math.abs(replay - worst) < 1e-9
  const count = (2 * tol * grid.subdivisions + 1) ** 2 * (cap + 1)
  const trace = grid.tolerances.map(
    (value) =>
      gridRanking(grid, cap, value, budget).find((r) => r.design === design)!,
  )
  const scenarios = study.designs[design].rows[choice.index].map(
    ([median, q95, q99, max, maxIndex, ...counts], i) => ({
      mode: study.modes[i],
      median,
      q95,
      q99,
      max,
      maxIndex,
      counts,
      within: counts[threshold] / study.n,
    }),
  )
  function download() {
    save(
      'SPECTRA-coating-search.json',
      JSON.stringify(
        {
          opticalConstants: data.sources,
          revision: data.revision,
          opticsSha256: grid.source,
          kernelSha256: grid.kernel,
          searchSha256: grid.code,
          angleLimitDeg: cap,
          angleStepDeg: 1,
          toleranceNm: tol,
          nominalBudgetNm: budget,
          nominalThicknessNm: [10, 200],
          thicknessStepNm: 1 / grid.subdivisions,
          conditionsPerDesign: count,
          objective:
            'Maximum over sampled angles and thickness offsets of equally weighted unpolarized band mean reflectance in air on silicon.',
          ranking,
          order,
          confirmation: comparison && {
            ...comparison,
            n: confirmation.n,
            seeds: confirmation.seeds,
            script: confirmation.script,
            process: confirmation.process,
            note: 'Fixed choices on fresh scrambled points. Minimum of pooled shares over the three error scenarios. Changes compare per-sequence minima.',
          },
          selected: choice,
          nominalNormal: nominal,
          wavelengthNm: data.wavelength,
          worstSpectrum: stressed,
          replay,
          processSensitivity: {
            scenarios,
            threshold: study.limits[threshold],
            limits: study.limits,
            n: study.n,
            seed: study.seed,
            code: study.script,
            grid: study.grid,
            assumptions:
              'Uniform angle in degrees, uniform marginal thickness errors. Scrambled Sobol samples. Simulated fractions only.',
          },
          sensitivity: trace.map((row, i) => ({
            toleranceNm: grid.tolerances[i],
            ...row,
          })),
        },
        null,
        2,
      ),
      'application/json',
    )
  }
  return (
    <>
      <section className="sp-panel">
        <div className="sp-heading">
          <div>
            <h3>Coating tolerance search</h3>
            <p>
              Minimize the largest band mean over every sampled angle and
              thickness deviation. Each film may vary independently.
            </p>
          </div>
          <Export label="Export coating search" action={download} />
        </div>
        <div className="sp-fields">
          <label>
            Angle range
            <select
              value={cap}
              onChange={(e) => {
                angle(+e.target.value)
                inspect(-1)
              }}
            >
              {grid.angle_caps.map((a) => (
                <option key={a} value={a}>
                  {a ? '0° to ' + a + '°' : 'Normal incidence'}
                </option>
              ))}
            </select>
          </label>
          <label>
            Deposition tolerance
            <select
              value={tol}
              onChange={(e) => {
                tolerance(+e.target.value)
                inspect(-1)
              }}
            >
              {grid.tolerances.map((v) => (
                <option key={v} value={v}>
                  ±{v} nm
                </option>
              ))}
            </select>
          </label>
          <label>
            Nominal stack limit
            <select
              value={budget}
              onChange={(e) => {
                limit(+e.target.value)
                inspect(-1)
              }}
            >
              {grid.budgets.map((v) => (
                <option key={v} value={v}>
                  {v} nm
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="sp-row">
          <h3>
            {films.join(' / ')} · rank {ranking.indexOf(choice) + 1} of{' '}
            {ranking.length}
          </h3>
          <button className="sp-link" onClick={() => inspect(-1)}>
            Show first-ranked pair
          </button>
        </div>
        <div className="sp-stats">
          <Stat
            label="Nominal films"
            value={nm.join(' / ')}
            detail="nm · air side first"
          />
          <Stat
            label="Nominal at 0°"
            value={pct(mean(nominal), 3)}
            detail="Unpolarized band mean"
          />
          <Stat
            label="Worst sampled mean"
            value={pct(worst, 3)}
            detail={fmt(count) + ' conditions per design'}
          />
        </div>
        <p>
          The largest mean occurs at {choice.angle}° with actual thicknesses of{' '}
          {atWorst.join(' and ')} nm. The offsets are{' '}
          {offsets.map((x) => (x > 0 ? '+' : '') + x).join(' and ')} nm. The
          browser solver gives {pct(replay, 3)} under those conditions.
        </p>
        {!ok ? (
          <p role="alert">
            The live solver disagrees with this record. Check the data revision
            before using the result.
          </p>
        ) : (
          <button
            className="sp-action"
            onClick={() => apply(design, nm, choice.angle, tol)}
          >
            Load nominal films at {choice.angle}°
          </button>
        )}
        <details>
          <summary>What is included in the search?</summary>
          <p>
            Each nominal film spans 10–200 nm in {1 / grid.subdivisions} nm
            steps. The sum limit applies before perturbation. The offline
            calculation samples every 1° and every {1 / grid.subdivisions} nm in
            the requested tolerance square. Each mean includes 121 wavelengths,
            400–1,000 nm at 5 nm intervals, and both polarizations with equal
            weights.
          </p>
          <p>
            The spectrum above samples nine offsets at one angle after loading.
            The search checks intermediate offsets too. Its finite grid leaves
            gaps between samples. The search allows any error combination in the
            tolerance square. Roughness and changes in deposited optical
            constants are outside this model.
          </p>
        </details>
      </section>
      <section className="sp-panel">
        <div className="sp-heading">
          <div>
            <h3>How does shared thickness drift affect this pair?</h3>
            <p>
              {films.join(' / ')} · {nm.join(' / ')} nm · {fmt(study.n)}{' '}
              simulated conditions per scenario
            </p>
          </div>
          <label>
            Band mean limit
            <select
              value={threshold}
              onChange={(e) => setThreshold(+e.target.value)}
            >
              {study.limits.map((v, i) => (
                <option key={v} value={i}>
                  {pct(v, 1)}
                </option>
              ))}
            </select>
          </label>
        </div>
        <StudyTable name="Deposition sensitivity">
          <table>
            <thead>
              <tr>
                <th>Thickness errors</th>
                <th>Median</th>
                <th>95th percentile</th>
                <th>99th percentile</th>
                <th>At or below limit</th>
              </tr>
            </thead>
            <tbody>
              {scenarios.map((row, i) => (
                <tr key={row.mode}>
                  <td>
                    {['Independent', 'Same offset', 'Opposite offsets'][i]}
                  </td>
                  <td>{pct(row.median, 3)}</td>
                  <td>{pct(row.q95, 3)}</td>
                  <td>{pct(row.q99, 3)}</td>
                  <td>
                    {pct(row.within, 1)}
                    <span className="sp-meter">
                      <span style={{ width: pct(row.within) }} />
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </StudyTable>
        <p>
          Each error is uniform between −{tol} and +{tol} nm. The angle is
          sampled uniformly from 0° through {cap}°. These scenarios hold the
          nominal design fixed. They do not estimate fabrication yield.
        </p>
        <details>
          <summary>Continuous sampling and grid limits</summary>
          <p>
            Scrambled Sobol points sample between the grid values. Both films
            use the same error magnitude in the last two scenarios. Their signs
            agree in one and differ in the other. A shared point sequence keeps
            the angle and top-film error fixed across scenarios.
          </p>
          <p>
            The largest simulated mean is{' '}
            {pct(Math.max(...scenarios.map((r) => r.max)), 4)}. The finite
            grid’s largest mean is {pct(worst, 4)}. Either can miss the
            continuous maximum. The exported report includes the quantiles and
            counts at each limit.
          </p>
        </details>
        <div className="sp-row">
          <label>
            Rank film pairs by
            <select
              value={order}
              onChange={(e) => {
                sort(e.target.value)
                inspect(-1)
              }}
            >
              <option value="peak">Lowest worst sampled mean</option>
              <option value="share">Highest minimum share meeting limit</option>
            </select>
          </label>
          <button
            className="sp-link"
            onClick={() => {
              angle(60)
              tolerance(1)
              limit(400)
              setThreshold(2)
              sort('share')
              inspect(-1)
            }}
          >
            Load a ranking disagreement
          </button>
        </div>
        <p>
          {comparison
            ? 'The two criteria select different film pairs.'
            : 'The two criteria select the same film pair.'}{' '}
          The minimum share is the lowest fraction meeting the{' '}
          {pct(study.limits[threshold], 1)} limit across the three thickness
          scenarios. Ties favor the lower worst sampled mean. The comparison
          uses one fixed thickness design per pair.
        </p>
        {comparison && (
          <>
            <h3>Check on fresh samples</h3>
            <p>
              The choices below were fixed before testing{' '}
              {confirmation.seeds.length} new scrambled sequences of{' '}
              {fmt(confirmation.n)} points. Each share pools all sequences
              within a scenario and then takes the smallest of the three shares.
            </p>
            <StudyTable name="Coating confirmation">
              <table>
                <thead>
                  <tr>
                    <th>Criterion</th>
                    <th>Inspect pair</th>
                    <th>Worst grid mean</th>
                    <th>Initial minimum share</th>
                    <th>Fresh minimum share</th>
                  </tr>
                </thead>
                <tbody>
                  {[comparison.base, comparison.target].map((r, i) => (
                    <tr key={r.design} data-on={r.design === design}>
                      <td>
                        {i ? 'Highest minimum share' : 'Lowest worst mean'}
                      </td>
                      <td>
                        <button
                          className="sp-link"
                          onClick={() => inspect(r.design)}
                        >
                          Inspect {r.films.join(' / ')}
                        </button>
                      </td>
                      <td>{pct(r.worst, 3)}</td>
                      <td>{pct(r.minimum, 2)}</td>
                      <td>
                        {pct(
                          (i ? comparison.alternative : comparison.original)
                            .minimum,
                          2,
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </StudyTable>
            <p>
              The share-based choice changed the fresh minimum by{' '}
              {comparison.gain > 0 ? '+' : ''}
              {(100 * comparison.gain).toFixed(2)} percentage points. In
              individual paired sequences it scored higher {comparison.positive}{' '}
              times and tied {comparison.ties} times. These repeats test
              integration variability under the same optical model.
            </p>
          </>
        )}
      </section>
      <div className="sp-layout">
        <section className="sp-panel">
          <h3>Ranked designs</h3>
          <p>
            Sorted by{' '}
            {order === 'peak'
              ? 'lowest worst sampled mean'
              : 'highest minimum share meeting the limit'}
            . Select a pair to inspect it above.
          </p>
          <StudyTable name="Ranked film designs">
            <table>
              <thead>
                <tr>
                  <th>Top / lower</th>
                  <th>Nominal (nm)</th>
                  <th>Worst mean</th>
                  <th>Angle</th>
                  <th>Minimum share</th>
                </tr>
              </thead>
              <tbody>
                {ranking.map((row) => (
                  <tr key={row.design} data-on={design === row.design}>
                    <td>
                      <button
                        className="sp-link"
                        aria-pressed={design === row.design}
                        onClick={() => inspect(row.design)}
                      >
                        {row.films.join(' / ')}
                      </button>
                    </td>
                    <td>{row.nm.join(' / ')}</td>
                    <td>{pct(row.worst, 3)}</td>
                    <td>{row.angle}°</td>
                    <td>{pct(row.minimum, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </StudyTable>
        </section>
        <aside className="sp-panel">
          <h3>Cost of tolerance</h3>
          <p>
            Best worst-case mean for {films.join(' / ')} after optimizing this
            pair again at each tolerance. Shorter bars indicate less reflection.
          </p>
          <div className="sp-tolerance">
            {trace.map((v, i) => (
              <button
                key={i}
                aria-pressed={i === tol}
                className="sp-budget"
                onClick={() => {
                  tolerance(i)
                  inspect(design)
                }}
              >
                <span>±{i} nm</span>
                <span className="sp-meter">
                  <span
                    style={{
                      width: pct(v.worst / trace[trace.length - 1].worst),
                    }}
                  />
                </span>
                <b>{pct(v.worst, 2)}</b>
              </button>
            ))}
          </div>
          <p className="sp-note">
            The optical constants come from RefractiveIndex.INFO. Measure the
            deposited films before applying these design values.
          </p>
        </aside>
      </div>
    </>
  )
}
