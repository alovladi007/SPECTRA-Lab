import { Measured, Example, Measurements } from './Measured'
import React, { useMemo, useState } from 'react'
import {
  solve,
  synthetic,
  parseScan,
  Window,
  traceCsv,
  PowderData,
} from './powderModel'
import { Reference, fmt, pct, Stat, Export, Range, save } from './common'

interface Cohort {
  n: number
  top1: number
  top5: number
  both: number
  gain_cut: number
  match_cut: number
  correct_support: number
  offset: number
}
export interface PowderCheck {
  pure: Cohort
  mixed: Cohort
  missing: Cohort
  gain_threshold: number
  score_threshold: number
}
function Plot({ y, fit, span }: { y: number[]; fit: number[]; span: Window }) {
  const hi = Math.max(...y, ...fit)
  const points = (a: number[], base: number) =>
    a
      .map(
        (v, i) =>
          (52 + (i / 1700) * 776).toFixed(2) +
          ',' +
          (base - ((base === 257 ? 41 : 164) * v) / hi).toFixed(2),
      )
      .join(' ')
  return (
    <svg
      role="img"
      aria-label="Background-corrected pattern, reference fit and signed residual versus two theta"
      viewBox="0 0 850 344"
      width="100%"
    >
      {[5, 10, 20, 30, 40, 50, 60, 70, 80, 90].map((k) => (
        <g
          key={k}
          transform={'translate(' + (52 + ((k - 5) / 85) * 776) + ' 0)'}
        >
          <path d="M0 19 V303" stroke="#d5e3ea" strokeDasharray="3 4" />
          <text y="321" textAnchor="middle" fontSize="13" fill="#466078">
            {k}°
          </text>
        </g>
      ))}
      <path d="M52 190H828M52 257H828" stroke="#b6c7d1" />
      <polyline
        points={points(y, 190)}
        stroke="#006d67"
        strokeWidth="1.8"
        fill="none"
      />
      <polyline
        points={points(fit, 190)}
        stroke="#c3630d"
        strokeWidth="1.35"
        fill="none"
      />
      <polyline
        points={points(
          y.map((v, i) => v - fit[i]),
          257,
        )}
        stroke="#526593"
        strokeWidth="1.25"
        fill="none"
      />
      <rect
        x={52}
        width={(span[0] / 1700) * 776}
        y="14"
        height="290"
        fill="#e5edf3"
        opacity=".95"
      />
      <rect
        x={52 + (span[1] / 1700) * 776}
        width={((1700 - span[1]) / 1700) * 776}
        y="14"
        height="290"
        fill="#e5edf3"
        opacity=".95"
      />
      <g fontSize="13" fill="#345065">
        <text x="7" y="20">
          I
        </text>
        <text x="8" y="258">
          Δ I
        </text>
        <text x="430" y="341" textAnchor="middle">
          2θ · degrees
        </text>
      </g>
    </svg>
  )
}
export function Powder({
  data,
  check,
  measurements,
}: {
  data: PowderData
  check: PowderCheck
  measurements: Measurements
}) {
  const [a, setA] = useState('GaN'),
    [b, setB] = useState('AlN'),
    [fraction, portion] = useState(30),
    [shift, offset] = useState(3),
    [noise, disturb] = useState(2)
  const [scan, setScan] = useState<{
      raw: number[]
      span: Window
      example?: Example
    } | null>(null),
    [message, notice] = useState(''),
    [width, setWidth] = useState(100),
    [maxShift, limit] = useState(6),
    [mixed, pair] = useState(true)
  const raw = useMemo(
    () =>
      scan?.raw ??
      synthetic(data, a, b, fraction / 100, shift * 0.05, noise / 100),
    [scan, data, a, b, fraction, shift, noise],
  )
  const span = useMemo<Window>(() => scan?.span ?? [0, 1700], [scan])
  const [mode, selectIndex] = useState('xbandgap')
  const internal = mode !== 'xbandgap'
  const source = scan?.example
  const subset = useMemo(
    () =>
      measurements.index.filter(([id, key]) =>
        mode === 'omit'
          ? key !== source?.key
          : mode === 'repeat'
            ? id !== source?.source
            : true,
      ),
    [measurements, mode, source],
  )
  const bank = useMemo<PowderData>(
    () =>
      internal
        ? {
            ...data,
            doi: measurements.doi,
            sha256: measurements.source_sha256,
            reference: subset.map(([, key, points]) => [key, 0, points]),
          }
        : data,
    [internal, data, measurements, subset],
  )
  const result = useMemo(
    () => solve(bank, raw, width / 1000, maxShift, span),
    [bank, raw, width, maxShift, span],
  )
  const { best, hits, fit, firstFit, y, gain } = result
  const usePair = mixed && gain >= check.gain_threshold && best.b >= 0
  const top = hits[0]
  const name = (i: number) => bank.reference[i][0]
  const gate = measurements.calibration[internal ? 'opxrd' : 'xbandgap']
  const calibrated = !usePair && width === 100 && maxShift === 6
  const evidence = calibrated && top.score > gate.threshold
  const warning = calibrated
    ? evidence
      ? 'Single-reference score exceeds the missing-formula cutoff. Confirm against a second measurement.'
      : 'Inconclusive. A missing formula can produce a score this high.'
    : 'No missing-formula cutoff applies to pairs or modified search settings.'
  const method = usePair ? name(best.a) + ' + ' + name(best.b) : name(top.index)
  const displacement = usePair ? best.shift : top.shift
  const deg = (s: number) => (s * 0.05).toFixed(2) + '°'
  const match = usePair ? Math.sqrt(best.explained) : top.score
  const fields = Object.keys(data.samples).map((k) => (
    <option key={k}>{k}</option>
  ))
  async function load(file?: File) {
    if (!file) return
    notice('')
    try {
      if (file.size > 2000000) throw Error('Choose a scan under 2 MB.')
      const profile = parseScan(await file.text())
      solve(data, profile.raw, width / 1000, maxShift, profile.span)
      selectIndex('xbandgap')
      setScan(profile)
    } catch (e) {
      notice((e as Error).message + ' Previous scan retained.')
    }
  }
  const output = () =>
    save(
      'SPECTRA-diffraction.json',
      JSON.stringify(
        {
          source: scan?.example
            ? 'opXRD'
            : scan
              ? 'Local scan'
              : 'Simulated from XBandgap source profiles',
          experimentalSource: scan?.example
            ? {
                doi: measurements.doi,
                file: scan.example.source,
                structureFormula: scan.example.key,
                primaryAngstrom: scan.example.wavelength,
                secondaryAngstrom: scan.example.secondary,
              }
            : undefined,
          simulation: scan
            ? undefined
            : {
                a,
                b,
                secondFraction: fraction / 100,
                offsetDeg: shift * 0.05,
                noisePercent: noise,
              },
          wavelengthAngstrom: data.wavelength,
          sourceSha256: bank.sha256,
          doi: bank.doi,
          referenceMode: mode,
          screen: {
            cutoff: calibrated ? gate.threshold : null,
            exceeds: calibrated ? evidence : null,
            statement: warning,
          },
          settings: {
            widthDeg: width / 1000,
            offsetLimitDeg: maxShift * 0.05,
            allowPair: mixed,
            gainThreshold: check.gain_threshold,
          },
          axis: {
            min: 5 + span[0] / 20,
            max: 5 + span[1] / 20,
            step: 0.05,
            unit: '2theta_deg',
          },
          input: raw.slice(span[0], span[1] + 1),
          corrected: y.slice(span[0], span[1] + 1),
          fit: (usePair ? fit : firstFit).slice(span[0], span[1] + 1),
          candidates: hits.map((h) => ({
            formula: name(h.index),
            sourceFile: internal ? subset[h.index][0] : undefined,
            score: h.score,
            offsetDeg: h.shift * 0.05,
          })),
          selected: method,
          fitCosine: match,
          offsetDeg: displacement * 0.05,
          extraFitGain: gain,
          amplitudes: usePair ? [best.x, best.z] : [top.score],
          caution:
            'Similarity search only. Amplitudes are projections onto unit-norm patterns and cannot give phase or mass fractions.',
        },
        null,
        2,
      ),
    )
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>Powder diffraction</h2>
          <p>
            Search {fmt(bank.reference.length)} recomputed powder references at{' '}
            {data.wavelength} Å. Scan data stays in this browser.
          </p>
        </div>
        <Export label="Export diffraction fit" action={output} />
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          <h3>
            {scan?.example
              ? 'Measured scan'
              : scan
                ? 'Imported scan'
                : 'Simulated scan'}{' '}
            · {method}
          </h3>
          <div className="sp-stats">
            <Stat label="Fit cosine" value={match.toFixed(3)} />
            <Stat label="Estimated zero shift" value={deg(displacement)} />
            <Stat
              label="Two-phase gain"
              value={pct(gain)}
              detail="Squared cosine"
            />
          </div>
          <p>
            <b style={{ color: '#006d67' }}>Observed profile</b> ·{' '}
            <b style={{ color: '#ac5100' }}>Reference fit</b> ·{' '}
            <b style={{ color: '#526593' }}>Residual × 0.25</b>
          </p>
          {scan?.example && (
            <p className="sp-warning">
              opXRD · {scan.example.source} · supplied formula{' '}
              {scan.example.key} · {scan.example.wavelength} Å.{' '}
              {internal
                ? mode === 'omit'
                  ? 'Same-formula references are withheld.'
                  : mode === 'repeat'
                    ? 'Own file withheld. Another structure may be equivalent.'
                    : 'Library includes supplied structures. This is an internal consistency check.'
                : scan.example.represented
                  ? 'The library has a matching formula. Check the phase and scan conditions.'
                  : 'No matching formula exists in this library. Treat the result as a false match.'}
            </p>
          )}
          {scan && (
            <small>
              Observed 2θ range {(5 + span[0] / 20).toFixed(2)}–
              {(5 + span[1] / 20).toFixed(2)}°. Shaded regions are excluded.
            </small>
          )}
          <Plot span={span} y={y} fit={usePair ? fit : firstFit} />
          <p className={evidence ? 'sp-readout' : 'sp-warning'}>
            {warning}
            {calibrated ? ' Cutoff · ' + gate.threshold.toFixed(4) : ''}
          </p>
          {match < check.score_threshold && (
            <p className="sp-warning">
              Weak match. Check for texture, a different structure, incompatible
              wavelength or a missing reference.
            </p>
          )}
          {Math.abs(displacement) === maxShift && maxShift > 0 && (
            <p className="sp-warning">
              The best offset is on the search boundary. Check calibration
              before interpreting the match.
            </p>
          )}
          <p className="sp-note">
            {usePair
              ? 'The pair improves squared cosine by at least four percentage points. Its amplitudes depend on texture, structure factors and normalization. Do not infer mass fractions.'
              : 'Showing the strongest single reference. A second component must improve squared cosine by four percentage points and be enabled.'}{' '}
            Similar patterns can have different compositions.
          </p>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Single reference</th>
                  <th>Cosine</th>
                  <th>Offset</th>
                  <th>{internal ? 'Source file' : 'Source agreement'}</th>
                </tr>
              </thead>
              <tbody>
                {hits.slice(0, 5).map((row) => (
                  <tr key={row.index}>
                    <td>{name(row.index)}</td>
                    <td>{row.score.toFixed(4)}</td>
                    <td>{deg(row.shift)}</td>
                    <td>
                      {internal
                        ? subset[row.index][0]
                        : data.reference[row.index][1].toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
        <section className="sp-panel sp-tools">
          <h3>Scan source</h3>
          <label>
            Structure library
            <select
              value={mode}
              onChange={(e) => {
                selectIndex(e.target.value)
                pair(false)
                setWidth(100)
                limit(6)
              }}
            >
              <option value="xbandgap">
                XBandgap · {fmt(data.reference.length)}
              </option>
              <option value="opxrd">
                opXRD · {fmt(measurements.index.length)}
              </option>
              {source && (
                <>
                  <option value="repeat">opXRD · omit source file</option>
                  <option value="omit">opXRD · omit formula</option>
                </>
              )}
            </select>
          </label>
          <small>
            Changing libraries restores the benchmark single-phase settings.
            Imports and examples start in XBandgap.
          </small>
          <label>
            Import 2θ scan
            <input
              type="file"
              accept=".csv,text/csv"
              onChange={(e) => {
                void load(e.target.files?.[0])
                e.target.value = ''
              }}
            />
          </label>
          <small>
            CSV with columns two_theta_deg,intensity. Cover at least 30° within
            5–90° in steps up to 0.1°, with nonnegative intensity. Limit 2 MB.
          </small>
          {message && <p role="alert">{message}</p>}
          <Export
            label="Export scan CSV"
            action={() =>
              save('SPECTRA-scan.csv', traceCsv(raw, span), 'text/csv')
            }
          />
          {scan ? (
            <button
              className="sp-link"
              onClick={() => {
                selectIndex('xbandgap')
                setScan(null)
                notice('')
              }}
            >
              Return to simulated scan
            </button>
          ) : (
            <>
              <label>
                First reference
                <select value={a} onChange={(e) => setA(e.target.value)}>
                  {fields}
                </select>
              </label>
              <label>
                Second reference
                <select value={b} onChange={(e) => setB(e.target.value)}>
                  {fields}
                </select>
              </label>
              <Range
                label="Second intensity"
                unit="%"
                value={fraction}
                min={0}
                max={100}
                change={portion}
              />
              <Range
                label="Applied shift"
                unit="°"
                value={Number((shift * 0.05).toFixed(2))}
                min={-0.5}
                max={0.5}
                step={0.05}
                change={(v) => offset(Math.round(v * 20))}
              />
              <Range
                label="Noise ceiling"
                unit="%"
                value={noise}
                min={0}
                max={30}
                change={disturb}
              />
            </>
          )}
          <h3>Fit settings</h3>
          <Range
            label="Peak FWHM"
            unit="°"
            value={width / 1000}
            min={0.06}
            max={0.5}
            step={0.01}
            change={(v) => setWidth(Math.round(v * 1000))}
          />
          <Range
            label="Offset limit"
            unit="°"
            value={Number((maxShift * 0.05).toFixed(2))}
            min={0}
            max={0.6}
            step={0.05}
            change={(v) => limit(Math.round(v * 20))}
          />
          <label>
            <input
              type="checkbox"
              checked={mixed}
              onChange={(e) => pair(e.target.checked)}
            />{' '}
            Allow two phases
          </label>
        </section>
      </div>
      <Measured
        audit={measurements}
        choose={(example) => {
          const raw = Array(1701).fill(0)
          selectIndex('xbandgap')
          raw.splice(example.start, example.values.length, ...example.values)
          setScan({
            raw,
            span: [example.start, example.start + example.values.length - 1],
            example,
          })
          setWidth(100)
          limit(6)
          pair(false)
          notice('')
          document
            .querySelector('.sp-work h2')
            ?.scrollIntoView({ block: 'start' })
        }}
      />
      <section className="sp-panel">
        <h3>Simulated recovery tests</h3>
        <p>
          With simulated single phases, the correct reference ranked first in{' '}
          {fmt(check.pure.top1)} of {fmt(check.pure.n)} searches. The two-phase
          rule added an extra component in{' '}
          {pct(check.pure.gain_cut / check.pure.n)}. It recovered both
          components in {pct(check.mixed.correct_support / check.mixed.n)} of{' '}
          {fmt(check.mixed.n)} mixtures at 70∶30 relative intensity.
        </p>
        <p className="sp-warning">
          When the correct reference was withheld,{' '}
          {fmt(check.missing.match_cut)} of {fmt(check.missing.n)} single-phase
          scans still scored at least {check.score_threshold.toFixed(2)}. A high
          cosine alone cannot identify a phase.
        </p>
        <details>
          <summary>Validation, limitations and attribution</summary>
          <p>
            The pipeline checks the CIF composition and recomputes the
            diffraction profile. {fmt(data.rows - data.reference.length)} source
            rows were excluded. Source agreement compares those profiles with
            the original simulations. Each library entry keeps up to 28 maxima.
            Search subtracts a smooth local baseline, correlates peaks across
            shifts, then fits nonnegative amplitudes on a shortlist with a
            shared shift. Broad or amorphous features can be suppressed.
          </p>
          <p>
            The benchmark uses the supplied simulations with a sloped
            background, uniform noise up to 2.5% and offsets up to ±0.30°.
            Original and recomputed profiles use the same structures. Transfer
            to production tools, thin films, texture, strain and unseen
            polymorphs remains untested. Use an independent standard for
            calibration.
          </p>
          <p>
            <Reference href={'https://doi.org/' + data.doi}>
              XBandgap 1.0 · Tawfik and Badawy
            </Reference>{' '}
            ·{' '}
            <Reference href="https://creativecommons.org/licenses/by/4.0/">
              CC BY 4.0
            </Reference>
            . SPECTRA recomputed patterns from the supplied cells, compressed
            peaks and generated test mixtures. Band gaps are excluded from
            matching.
          </p>
        </details>
      </section>
    </>
  )
}
