import { checksum } from './fileDigest'
import { SkyGuard } from './SkyGuard'
import type { Guard } from './skySensitivity'
import { LayoutTest, transferTrace } from './skyModel'
import React, { useState, useMemo, useRef } from 'react'
import { fmt, pct, Export, Reference, save } from './common'
import { Sky, SkyPair, inspectBlock, skyPair } from './skyModel'

const colors = ['#006f69', '#ad4d08', '#5566ab']
const unit = (i: number) =>
  Math.abs(i) >= 0.001
    ? (i * 1000).toFixed(3) + ' mA'
    : Math.abs(i) >= 1e-6
      ? (i * 1e6).toFixed(3) + ' µA'
      : (i * 1e9).toFixed(3) + ' nA'
const file = (name: string) =>
  name.split('/').pop()!.replace('sky130_fd_pr__', '').replace('.mdm', '')
function Signal({
  plots,
  caption,
  left,
  right,
  yLabel,
}: {
  plots: number[][]
  caption: string
  left: string
  right: string
  yLabel: string
}) {
  const high = Math.max(1e-10, ...plots.flat().map(Math.abs)),
    digits = high >= 1000 ? high.toExponential(1) : high.toFixed(2)
  const x = (i: number) => 84 + (590 * i) / (plots[0].length - 1)
  const y = (v: number) => 105 - (80 * v) / high
  return (
    <figure style={{ margin: '16px 0' }}>
      <figcaption>{caption}</figcaption>
      <svg width="100%" viewBox="0 0 700 220" role="img" aria-label={caption}>
        <g fill="#526a7e" fontSize="12">
          <path d="M84 25H674 M84 185H674" stroke="#dae3eb" fill="none" />
          <path d="M84 25V185M84 105H674" stroke="#abbaca" />
          <text x="73" y="28" textAnchor="end">
            {digits}
          </text>
          <text x="73" y="109" textAnchor="end">
            0
          </text>
          <text x="73" y="188" textAnchor="end">
            −{digits}
          </text>
          <text x="84" y="210">
            {left}
          </text>
          <text x="674" textAnchor="end" y="210">
            {right}
          </text>
          <text x="378" y="210" textAnchor="middle">
            {yLabel}
          </text>
        </g>
        {plots.map((trace, j) => (
          <polyline
            fill="none"
            stroke={colors[j]}
            strokeWidth="1.9"
            strokeLinejoin="round"
            strokeDasharray={j === 2 ? '4 3' : undefined}
            key={j}
            points={trace.map((v, i) => x(i) + ',' + y(v)).join(' ')}
          />
        ))}
      </svg>
    </figure>
  )
}
const experiments = {
  primary: 'Zero gate and body',
  body: 'Other body bias',
  on: 'Maximum |gate|',
  linear: 'Linear detrending',
  trim4: 'Trim four rows',
}
function Study({ data }: { data: Sky }) {
  const x = data.results.primary,
    t = data.transfer.overall
  return (
    <section className="sp-panel">
      <div className="sp-heading">
        <div>
          <h3>Does the fluctuation repeat on all terminals?</h3>
          <p>
            We compared the strongest Fourier component of each terminal after
            removing a quadratic voltage trend. The comparison uses row order.
            The archive gives no sample clock.
          </p>
        </div>
        <Export
          label="Export cohort"
          action={() =>
            save(
              'SPECTRA-SKY130-cohort.json',
              JSON.stringify({ ...data, examples: undefined }, null, 2),
            )
          }
        />
      </div>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Condition</th>
              <th>All three agree</th>
              <th>Other-file expectation</th>
              <th>Shuffle 95th</th>
              <th>Half-sweep gain</th>
              <th>Control gain</th>
            </tr>
          </thead>
          <tbody>
            {(Object.keys(experiments) as (keyof typeof experiments)[]).map(
              (key) => {
                const r = data.results[key]
                return (
                  <tr key={key}>
                    <td>{experiments[key]}</td>
                    <td>
                      {r.same} / {r.n}
                    </td>
                    <td>{r.expected.toFixed(1)}</td>
                    <td>{r.permuted95}</td>
                    <td>{pct(r.median_gain, 1)}</td>
                    <td>{pct(r.control_gain, 1)}</td>
                  </tr>
                )
              },
            )}
          </tbody>
        </table>
      </div>
      <p>
        At zero gate and body voltage, {x.above} of {fmt(x.replicates)}{' '}
        within-group permutations reached the observed count. Measurements were
        grouped by device family, voltage grid, applied biases and instrument
        channel assignments. {data.pairs.length - x.total} pairs lacked a body
        readout and {x.total - x.n} lacked another matched file.
      </p>
      <h3>Transfer to a different body bias</h3>
      <p>
        Fit a two-input ridge regression on the zero-body trace. Apply its
        coefficients to simultaneous gate and body residuals at the other body
        voltage, with gate bias held at zero. This reduced squared error in{' '}
        {t.improved} of {t.n} files. Median reduction was {pct(t.median[0], 1)}.
        Substituting another file’s channels at evaluation gave{' '}
        {pct(t.median[2], 1)}.
      </p>
      <details>
        <summary>Transfer by family and comparison methods</summary>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Device</th>
                <th>Improved</th>
                <th>Same file</th>
                <th>Control fit</th>
                <th>Channels swapped</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(data.transfer.families).map(([id, r]) => (
                <tr key={id}>
                  <td>{id}</td>
                  <td>
                    {r.improved} / {r.n}
                  </td>
                  {r.median.map((x, k) => (
                    <td key={k}>{pct(x, 1)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          The spectral test drops two points per end, removes a quadratic and
          locates the strongest positive-frequency bin. The expectation excludes
          each file itself. Random permutations keep the gate and body together
          and allow fixed points. Counts describe files and may include related
          devices.
        </p>
        <p>
          The half-sweep test fits standardized gate and body residuals in the
          first half to drain residuals, then scores the second half with both
          channels observed. The two halves are detrended independently. The
          penalty on the two unit-norm regressors is 0.05. Gain is one minus
          squared prediction error divided by squared drain residual, summarized
          by the median. A negative value means worse than a zero residual. The
          control fit uses both channels from the next file in each group,
          wrapping around. The final column swaps channels only at evaluation.
        </p>
      </details>
      <p className="sp-warning">
        Shared fluctuations could come from the measurement chain, device
        coupling, acquisition order or a combination. Verify with an independent
        setup, changed integration time, open terminals and interleaved bias
        order before interpreting a physical cause.
      </p>
      <h3>Agreement where voltage triples match</h3>
      <p>
        Compare the two drain readings directly at equal gate, drain and body
        voltages. Group by the larger absolute current. Relative difference uses
        that magnitude as its denominator.
      </p>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Maximum |Iᴅ|</th>
              <th>Comparisons</th>
              <th>Opposite signs</th>
              <th>Median |ΔIᴅ|</th>
              <th>Median relative</th>
              <th>95th percentile</th>
            </tr>
          </thead>
          <tbody>
            {data.bands.map((r, i) => (
              <tr key={i}>
                <td>{['Below 10 nA', '10 nA to <1 µA', 'At least 1 µA'][i]}</td>
                <td>{fmt(r.n)}</td>
                <td>{fmt(r.sign)}</td>
                <td>{unit(r.median_A)}</td>
                <td>{pct(r.median_relative)}</td>
                <td>{pct(r.p95_relative)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="sp-note">
        Google LLC, SkyWater Technology Foundry and CoolCAD Electronics LLC ·{' '}
        <Reference
          href={
            'https://github.com/google/skywater-pdk-sky130-raw-data/tree/' +
            data.revision
          }
        >
          SKY130 raw data
        </Reference>{' '}
        ·{' '}
        <Reference href="https://www.apache.org/licenses/LICENSE-2.0">
          Apache 2.0
        </Reference>
        . SPECTRA pairs the source files and computes these diagnostics.
      </p>
    </section>
  )
}
function GeometryTest({
  study,
  example,
  select,
}: {
  study: LayoutTest
  example: ReturnType<typeof transferTrace> | null
  select: (id: number) => void
}) {
  const r = study.overall
  const s = study.length_sensitivity.overall
  const { all, passes, flagged } = study.diagnostic
  return (
    <section className="sp-panel">
      <div className="sp-heading">
        <div>
          <h3>Does the signal transfer to an unseen geometry?</h3>
          <p>
            For each test file, withhold all devices of that width and length,
            including other multiplicities. Learn only at zero gate and body
            voltage. Reconstruct the drain fluctuation at another body bias.
          </p>
        </div>
        <Export
          label="Export geometry test"
          action={() =>
            save(
              'SPECTRA-SKY130-geometries.json',
              JSON.stringify({ study, example }, null, 2),
            )
          }
        />
      </div>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Exclusion</th>
              <th>Files improved</th>
              <th>Layouts</th>
              <th>Median gain</th>
              <th>Shifted channels</th>
            </tr>
          </thead>
          <tbody>
            {[r, s].map((v, i) => (
              <tr key={i}>
                <td>
                  {i
                    ? 'All of the same length'
                    : 'All of the same width and length'}
                </td>
                <td>
                  {v.improved} / {v.n}
                </td>
                <td>{v.layouts}</td>
                <td>{pct(v.gain, 1)}</td>
                <td>{pct(v.control, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Resampling layout groups gave a descriptive 95% interval of{' '}
        {pct(study.interval[0], 1)} to {pct(study.interval[1], 1)} for the first
        median. The test uses simultaneous gate and body readings. Shifting them
        together by half a sweep breaks their alignment with the drain channel.
      </p>
      <h3>Can an earlier sweep warn of a bad transfer?</h3>
      <p>
        Apply the same frozen coefficients at zero body bias on the held-out
        device. Flag the file if this fails to reduce squared error. The second
        sweep supplies the results below. Severe means at least twice the
        squared error of predicting zero residual.
      </p>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Zero-body check</th>
              <th>Files</th>
              <th>Improved</th>
              <th>Severe</th>
              <th>Worst error ratio</th>
              <th>Peak at zero lag</th>
            </tr>
          </thead>
          <tbody>
            {[all, passes, flagged].map((m, i) => (
              <tr key={i}>
                <td>{['All files', 'Passed', 'Flagged'][i]}</td>
                <td>{m.n}</td>
                <td>{m.improved}</td>
                <td>{m.severe}</td>
                <td>{fmt(Math.round(m.worst_ratio))}×</td>
                <td>
                  {m.zero_peak} / {m.n}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Among {all.n} files, the unshifted prediction had the strongest
        alignment in {all.zero_peak}. A uniformly random peak position would
        give {all.expected_peak.toFixed(1)} on average. Circular shifts preserve
        both auxiliary traces together. An acquisition row is not a clock
        reading.
      </p>
      <p className="sp-note">
        This exploratory rule was chosen after inspecting this archive.{' '}
        {passes.severe} severe failures passed. It cannot establish that a
        reading is valid.
      </p>
      <div className="sp-segment">
        <button onClick={() => select(34)}>Open positive example</button>
        <button onClick={() => select(141)}>Open native-device failure</button>
        <button onClick={() => select(316)}>Open missed failure</button>
      </div>
      {example ? (
        <>
          {example.before && (
            <>
              <p>
                <strong>
                  Zero-body check ·{' '}
                  {example.before.gain > 0 ? 'Passed' : 'Flagged'}
                </strong>{' '}
                · error ratio {(1 - example.before.gain).toPrecision(4)}×
              </p>
              <Signal
                plots={[example.before.actual, example.before.predicted]}
                caption="Zero body bias · measured drain in teal, frozen prediction in amber"
                yLabel="Drain bias · residuals in nA"
                left={example.before.drain[0] + ' V'}
                right={
                  example.before.drain[example.before.drain.length - 1] + ' V'
                }
              />
            </>
          )}
          <Signal
            plots={[example.actual, example.predicted]}
            caption={
              'Body bias ' +
              example.body +
              ' V · measured drain in teal, cross-layout prediction in amber'
            }
            yLabel="Drain bias · residuals in nA"
            left={example.drain[0] + ' V'}
            right={example.drain[example.drain.length - 1] + ' V'}
          />
          <p className="sp-readout">
            {example.row.family} · {example.row.layout} µm ·{' '}
            {example.row.other_layouts} other layouts for training ·{' '}
            {example.gain < -1
              ? 'Error multiplied by ' + fmt(Math.round(1 - example.gain))
              : pct(example.gain, 1) + ' gain'}
          </p>
          <small>
            The geometry test always uses the zero-gate trace under the other
            body bias for the selected public file, independent of the drain
            sweep selector.
          </small>
        </>
      ) : (
        <p>
          Select an eligible archive pair to inspect this comparison. Local
          files are excluded from the frozen evaluation.
        </p>
      )}
      <p className="sp-warning">
        The native 3.3 V family produced severe overcorrection. A zero gate
        setting can leave a native transistor conducting. Applying a shared
        correction to device data could erase real electrical behavior. SPECTRA
        preserves the measurements.
      </p>
      <details>
        <summary>Family results and exclusions</summary>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Family</th>
                <th>Improved</th>
                <th>Median squared error ratio</th>
                <th>Shift control ratio</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(study.families).map(([k, v]) => (
                <tr key={k}>
                  <td>{k}</td>
                  <td>
                    {v.improved} / {v.n}
                  </td>
                  <td>{(1 - v.gain).toFixed(3)}</td>
                  <td>{(1 - v.control).toFixed(3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          A ratio above one indicates harm. The primary test omitted 20 files
          without paired body biases, seven without dimensions and 39 with fewer
          than two other compatible training layouts. Matching uses device
          family, voltage grid, body bias and instrument assignments.
          Coefficients are median values within each training layout and then
          across layouts. Related lots may occur in both sets. The interval
          resamples recorded outcomes without refitting.
        </p>
      </details>
    </section>
  )
}

export function SkyBench({
  study,
  guard,
  data,
  offline,
  fetcher,
}: {
  data: Sky
  guard: Guard
  study: LayoutTest
  offline: boolean
  fetcher: (url: string) => Promise<unknown>
}) {
  const [pair, update] = useState<SkyPair & { localHashes?: string[] }>(
      data.examples[0],
    ),
    [picked, change] = useState(0),
    [msg, notice] = useState(''),
    [filter, restrict] = useState('')
  const token = useRef(0)
  const info = useMemo(() => skyPair(pair.files), [pair])
  const trace = info.output[picked]
  const f = useMemo(() => inspectBlock(trace), [trace])
  const comparison = useMemo(() => {
    const row = study.records.find((r) => Number(r.specimen) === pair.id)
    return row ? transferTrace(info.output, row) : null
  }, [study, info, pair.id])
  const record = data.pairs[pair.id]
  const choices = offline
    ? data.examples.map((r) => r.id)
    : data.pairs.map((_, i) => i)
  const shown = choices.filter((id) =>
    data.pairs[id].path.toLowerCase().includes(filter.toLowerCase().trim()),
  )
  const meta = record?.path
  const commit = (r: typeof pair) => {
    const input = skyPair(r.files)
    const zero = input.output.findIndex((v) => v.held === 0 && v.body === 0)
    change(Math.max(0, zero))
    update(r)
    notice('')
  }
  const load = async (id: number) => {
    const job = ++token.current
    notice('Opening pair…')
    try {
      const response =
        data.examples.find((x) => x.id === id) ??
        ((await fetcher('/sky130/' + id)) as SkyPair)
      if (job !== token.current) return
      if (response.id !== id)
        throw Error('Received a different measurement pair.')
      commit(response)
    } catch (e) {
      if (job === token.current) notice((e as Error).message)
    }
  }
  const local = async (files: File[]) => {
    const job = ++token.current
    try {
      if (files.length !== 2 || files.some((x) => x.size > 1600000))
        throw Error('Choose exactly two IC-CAP files under 1.6 MB each.')
      const entries = await Promise.all(
        files.map(async (file) => {
          const bytes = await file.arrayBuffer()
          const text = new TextDecoder('utf-8', {
            fatal: true,
            ignoreBOM: true,
          }).decode(bytes)
          const axis = text.match(/BEGIN_DB[^#]*#\s*(VD|VG)\b/)?.[1]
          const hash = globalThis.crypto?.subtle
            ? await checksum(bytes)
            : undefined
          return { text, axis, hash }
        }),
      )
      if (entries[0].axis === 'VG') entries.reverse()
      const [d, g] = entries
      if (d.axis !== 'VD' || g.axis !== 'VG')
        throw Error('Use one drain sweep and one gate sweep.')
      if (job === token.current)
        commit({
          id: -1,
          files: [d.text, g.text],
          localHashes: d.hash && g.hash ? [d.hash, g.hash] : undefined,
        })
    } catch (e) {
      if (job === token.current)
        notice((e as Error).message + ' Previous pair retained.')
    }
  }
  const output = () =>
    save(
      'SPECTRA-SKY130.json',
      JSON.stringify(
        {
          source: record
            ? { revision: data.revision, path: meta, sha256: record.hashes }
            : 'Local IC-CAP files',
          fileSha256: pair.localHashes,
          units: 'V, A for terminal currents. Residuals and predictions in nA.',
          selected: picked,
          settings: { trimEachEnd: 2, polynomialDegree: 2, ridge: 0.05 },
          analysis: f,
          ...info,
        },
        null,
        2,
      ),
    )
  const r = f.prediction
  return (
    <>
      <div className="sp-heading">
        <div>
          <h2>SKY130 terminal measurements</h2>
          <p>
            {fmt(data.counts.readings)} current readings ·{' '}
            {fmt(data.counts.points)} bias points · {data.pairs.length} pairs of
            drain and gate sweeps
          </p>
        </div>
        <Export label="Export terminal analysis" action={output} />
      </div>
      <div className="sp-layout">
        <section className="sp-panel">
          <h3 style={{ overflowWrap: 'anywhere' }}>
            {meta ? file(meta) : 'Local IC-CAP pair'}
          </h3>
          <p>
            Gate {trace.held} V · body {trace.body} V · {trace.v.length} drain
            voltages · {info.intersections.length} exact voltage matches across
            files
          </p>
          <Signal
            plots={f.traces.map((t, i) => t.map((v) => v / (f.rms[i] || 1)))}
            left={trace.v[2] + ' V'}
            right={trace.v[trace.v.length - 3] + ' V'}
            caption="Fluctuations after removing a quadratic trend"
            yLabel="Drain bias · traces in RMS units"
          />
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>Terminal</th>
                  <th>RMS</th>
                  <th>Strongest bin</th>
                  <th>Power share</th>
                </tr>
              </thead>
              <tbody>
                {f.peaks.map((p, j) => (
                  <tr key={j}>
                    <td>
                      <b style={{ color: colors[j] }}>
                        {['Drain', 'Gate', 'Body'][j]}
                      </b>
                    </td>
                    <td>{unit(f.rms[j] * 1e-9)}</td>
                    <td>{p ? p.k + ' / ' + f.traces[j].length : 'Flat'}</td>
                    <td>{p ? pct(p.share, 1) : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {r ? (
            <>
              <Signal
                plots={[r.held, r.predicted]}
                caption="Held-out half · measured drain in teal, prediction in amber"
                left={trace.v[trace.v.length - 2 - r.held.length] + ' V'}
                right={trace.v[trace.v.length - 3] + ' V'}
                yLabel="Drain bias · residuals in nA"
              />
              <div className="sp-readout">
                Squared error reduction · {pct(r.gain, 1)}
              </div>
              <p className="sp-note">
                The model sees gate and body readouts from the held-out half. It
                cannot forecast future measurements. The displayed currents
                retain their measured values.
              </p>
            </>
          ) : (
            <p>
              Two varying auxiliary channels are required for the regression.
            </p>
          )}
        </section>
        <section className="sp-panel sp-tools">
          <h3>Measurement pair</h3>
          <label>
            Filter files
            <input
              type="search"
              placeholder="Family or device code"
              value={filter}
              onChange={(e) => restrict(e.target.value)}
            />
          </label>
          <label>
            Device pair
            <select
              value={shown.includes(pair.id) ? pair.id : ''}
              onChange={(e) => void load(Number(e.target.value))}
            >
              <option value="" disabled>
                {shown.length ? 'Select a pair' : 'No matching files'}
              </option>
              {shown.map((id) => (
                <option value={id} key={id}>
                  {file(data.pairs[id].path)}
                </option>
              ))}
            </select>
          </label>
          <small>
            {offline
              ? data.examples.length +
                ' example pairs are embedded. The full service has all ' +
                data.pairs.length +
                '.'
              : 'Select any indexed pair to load the original files.'}
          </small>
          <label>
            Drain sweep
            <select
              value={picked}
              onChange={(e) => change(Number(e.target.value))}
            >
              {info.output.map((s, i) => (
                <option key={i} value={i}>
                  VG {s.held} V · VB {s.body} V
                </option>
              ))}
            </select>
          </label>
          <label>
            Local MDM pair
            <input
              type="file"
              multiple
              accept=".mdm,text/plain"
              onChange={(e) => {
                void local(Array.from(e.target.files ?? []))
                e.target.value = ''
              }}
            />
          </label>
          <small>
            Choose matching IDVD and IDVG files with a grounded source. Check
            both belong to the same device. Files stay in this browser.
          </small>
          {msg && <span role="status">{msg}</span>}
          <details>
            <summary>Verify this terminal analysis</summary>
            <p>
              The export includes the measured currents from both files. Keep it
              with the original sweeps.
            </p>
            {meta || pair.localHashes ? (
              <>
                <p>From the repository root, run</p>
                <code>
                  python -m research.replay_sky SPECTRA-SKY130.json
                  {!meta && ' --drain SPECTRA-IDVD.mdm --gate SPECTRA-IDVG.mdm'}
                </code>
                <p className="sp-note">
                  {meta
                    ? 'Uses the released SKY130 archive.'
                    : 'Use the two MDM downloads below or substitute the paths to your original files.'}{' '}
                  Checks both file digests, exact voltage matches and the
                  selected drain sweep.
                </p>
              </>
            ) : (
              <p>
                Local file hashes are unavailable. Open the Studio in a secure
                browser context and load both files again to enable replay.
              </p>
            )}
          </details>
          <Export
            label="Drain sweep MDM"
            action={() => save('SPECTRA-IDVD.mdm', pair.files[0])}
          />
          <Export
            label="Gate sweep MDM"
            action={() => save('SPECTRA-IDVG.mdm', pair.files[1])}
          />
          {meta && (
            <Reference
              href={
                'https://github.com/google/skywater-pdk-sky130-raw-data/blob/' +
                data.revision +
                '/' +
                encodeURI(meta)
              }
            >
              Source record
            </Reference>
          )}
        </section>
      </div>
      <section className="sp-panel">
        <details>
          <summary>Raw terminal currents and exact voltage matches</summary>
          <p>
            Signed values from both files at identical voltage settings. No
            interpolation or subtraction of a fitted background.
          </p>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>VB (V)</th>
                  <th>VG (V)</th>
                  <th>VD (V)</th>
                  <th>Drain sweep</th>
                  <th>Gate sweep</th>
                  <th>Difference</th>
                </tr>
              </thead>
              <tbody>
                {info.intersections.map((v, i) => (
                  <tr key={i}>
                    <td>{v.vb}</td>
                    <td>{v.vg}</td>
                    <td>{v.vd}</td>
                    <td>{unit(v.output)}</td>
                    <td>{unit(v.transfer)}</td>
                    <td>{unit(v.difference)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>Selected drain sweep</p>
          <div className="sp-scroll">
            <table>
              <thead>
                <tr>
                  <th>VD (V)</th>
                  <th>Drain</th>
                  <th>Gate</th>
                  <th>Body</th>
                </tr>
              </thead>
              <tbody>
                {trace.v.map((v, i) => (
                  <tr key={i}>
                    <td>{v}</td>
                    <td>{unit(trace.ID[i])}</td>
                    <td>{unit(trace.IG[i])}</td>
                    <td>{trace.IB ? unit(trace.IB[i]) : 'Unavailable'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </section>
      <GeometryTest
        study={study}
        example={comparison}
        select={(id) => {
          restrict('')
          void load(id)
        }}
      />
      <SkyGuard
        study={study}
        guard={guard}
        choices={choices}
        select={(id) => {
          restrict('')
          void load(id)
        }}
      />
      <Study data={data} />
    </>
  )
}
