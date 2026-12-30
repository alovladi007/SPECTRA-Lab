import React, { useMemo, useState } from 'react'
import { Export, Range, Reference, Stat, save } from './common'
import { RunPicker, useQuantumImport } from './QuantumImport'
import { QuantumPlot } from './QuantumPlot'
import {
  densityCSV,
  pathCSV,
  referencePacket,
  referenceResult,
  reopenReference,
  type QuantumData,
  type ReferenceCell,
  type convergence,
} from './quantumModel'

const signed = (value: number | null) =>
  value === null
    ? '—'
    : (value > 0 ? '+' : '') +
      (value !== 0 && Math.abs(value) < 0.001
        ? value.toExponential(2)
        : value.toFixed(3))

export function SweepTable({
  rows,
  label,
}: {
  rows: ReturnType<typeof convergence>
  label: string
}) {
  return (
    <div className="sp-scroll" style={{ maxHeight: 'none' }}>
      <table aria-label={label}>
        <thead>
          <tr>
            <th>Change</th>
            <th>PW · eV</th>
            <th>k grid</th>
            <th>Reduced k</th>
            <th>SCF</th>
            <th>E · eV/atom</th>
            <th>ΔE · meV/atom</th>
            <th>Gap · eV</th>
            <th>Δgap · meV</th>
            <th>Both within</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} data-on={row.within === true}>
              <td>{row.changed}</td>
              <td>{row.cutoff_eV}</td>
              <td>{row.mesh}³</td>
              <td>{row.points}</td>
              <td>{row.iterations}</td>
              <td>{row.energy_eV_atom.toFixed(6)}</td>
              <td>{signed(row.delta_meV_atom)}</td>
              <td>{row.gap_eV.toFixed(4)}</td>
              <td>{signed(row.delta_gap_meV)}</td>
              <td>{row.within === null ? '—' : row.within ? 'Yes' : 'No'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function ReferenceStudy({
  data,
  open,
}: {
  data: QuantumData
  open?: (id: string) => void
}) {
  const cells = data.references!
  const [index, pick] = useState(0)
  const [sigmaMeV, setWidth] = useState(140)
  const [toleranceMeV, setLimit] = useState(5)
  const reader = useQuantumImport((raw) => {
    const settings = reopenReference(data, raw)
    pick(settings.index)
    setWidth(settings.sigmaMeV)
    setLimit(settings.toleranceMeV)
  })
  const update = (set: (value: number) => void) => (value: number) => {
    reader.cancel()
    set(value)
  }
  const cell = cells[index]
  const result = useMemo(
    () => referenceResult(cell, sigmaMeV, toleranceMeV),
    [cell, sigmaMeV, toleranceMeV],
  )
  const last = result.convergence.at(-1)!
  return (
    <>
      <section className="sp-panel">
        <div className="sp-row">
          <h3>Fixed-cell PAW-PBE comparison</h3>
          {open && (
            <button className="sp-link" onClick={() => open(cell.source.id)}>
              View reference structure
            </button>
          )}
          <Export
            label="Export reference run"
            action={() =>
              save(
                'spectra-' + cell.source.id + '-run.json',
                JSON.stringify(
                  referencePacket(data, cell, sigmaMeV, toleranceMeV),
                ),
                'application/json',
              )
            }
          />
        </div>
        <div className="sp-fields">
          <label>
            Reference semiconductor
            <select
              value={index}
              onChange={(e) => update(pick)(+e.target.value)}
            >
              {cells.map(({ source }, i) => (
                <option key={source.id} value={i}>
                  {source.formula === 'C' ? 'Diamond' : 'Cubic SiC'} ·{' '}
                  {source.id}
                </option>
              ))}
            </select>
          </label>
          <Range
            label="Reference broadening σ"
            min={40}
            max={400}
            step={10}
            unit="meV"
            value={sigmaMeV}
            change={update(setWidth)}
          />
          <Range
            label="Reference tolerance"
            min={1}
            max={50}
            unit="meV/atom and meV"
            value={toleranceMeV}
            change={update(setLimit)}
          />
        </div>
        <p>
          Both cells use the same reduced L–Γ–X–W–K–Γ path. The reciprocal
          distance scale follows each cell’s lattice. The final {last.mesh}³
          calculation at {last.cutoff_eV} eV supplies the density and weighted
          DOS.
        </p>
      </section>
      <ReferencePlot key={cell.source.id} cell={cell} result={result} />
      <section className="sp-panel">
        <h3>Cutoff and mesh changes · {cell.source.formula}</h3>
        <p role="status">
          The final mesh step is {last.within ? 'within' : 'outside'} the
          current tolerance. Both total energy per atom and the sampled gap must
          meet their respective thresholds.
        </p>
        <SweepTable
          rows={result.convergence}
          label="Reference convergence series"
        />
        <p className="sp-warning">
          JARVIS reports {cell.source.gap.toFixed(3)} eV with{' '}
          {cell.source.method}. Our PBE calculation uses its primitive volume
          and ideal cubic symmetry. Differences include the functional, basis
          and sampling. These are computational comparisons.
        </p>
        <div className="sp-fields">
          <RunPicker label="Reopen a reference run locally" reader={reader} />
          <div className="sp-row" style={{ justifyContent: 'flex-start' }}>
            <Export
              label="Path CSV"
              action={() =>
                save(
                  'spectra-' + cell.source.id + '-path.csv',
                  pathCSV(cell, result),
                  'text/csv',
                )
              }
            />
            <Export
              label="DOS CSV"
              action={() =>
                save(
                  'spectra-' + cell.source.id + '-density.csv',
                  densityCSV(result),
                  'text/csv',
                )
              }
            />
          </div>
        </div>
        <small role="status">
          {reader.message ||
            'Reopening compares the complete cell and raw values to the atlas, then repeats the analysis locally.'}
        </small>
        <p className="sp-note">
          <Reference href={cell.source_url}>{cell.attribution}</Reference>
          {' · '}
          <Reference href={cell.license}>CC BY 4.0</Reference>
          {' · '}
          <span>
            Source row {cell.source.ordinal}, zero-based. Open {cell.source.id}{' '}
            in Crystal structures to inspect the supplied geometry.
          </span>
        </p>
      </section>
    </>
  )
}

function ReferencePlot({
  cell,
  result,
}: {
  cell: ReferenceCell
  result: ReturnType<typeof referenceResult>
}) {
  const [point, select] = useState(result.edge.cbm)
  const [zoom, focus] = useState(false)
  const levels = result.bands[point]
  return (
    <section className="sp-panel">
      <div className="sp-stats">
        <Stat
          label="Path gap"
          value={result.edge.gap_eV.toFixed(4)}
          detail="eV"
        />
        <Stat
          label="Direct on path"
          value={result.edge.direct_eV.toFixed(4)}
          detail="eV · minimum"
        />
        <Stat
          label="DOS mesh gap"
          value={result.meshEdge.gap_eV.toFixed(4)}
          detail="eV"
        />
      </div>
      <div className="sp-row">
        <h3>
          {cell.source.formula} · {cell.source.id}
        </h3>
        <label>
          <input
            type="checkbox"
            checked={zoom}
            onChange={(e) => focus(e.target.checked)}
          />
          Zoom to band edges
        </label>
      </div>
      <div style={{ maxWidth: 950, margin: 'auto' }}>
        <QuantumPlot
          path={cell.path}
          rows={result.bands}
          density={result.electronic}
          point={point}
          select={select}
          zoom={zoom}
          gap={result.edge.gap_eV}
          material={cell.source.formula}
        />
      </div>
      <div className="sp-readout">
        <b>
          k (
          {cell.path.fractional[point]
            .map((v) => Number(v.toFixed(4)))
            .join(', ')}
          )
        </b>
        <span>Occupied edge {levels[3].toFixed(4)} eV</span>
        <span>Empty edge {levels[4].toFixed(4)} eV</span>
        <span>
          Integrated DOS {result.electronic.integral.toFixed(3)} states / cell
        </span>
      </div>
      <div className="sp-fields">
        <Range
          label="Reference wave vector k"
          min={1}
          max={result.bands.length}
          value={point + 1}
          unit={'of ' + result.bands.length}
          change={(i) => select(i - 1)}
        />
        <div className="sp-segment">
          <button
            aria-pressed={point === result.edge.vbm}
            onClick={() => select(result.edge.vbm)}
          >
            Valence maximum
          </button>
          <button
            aria-pressed={point === result.edge.cbm}
            onClick={() => select(result.edge.cbm)}
          >
            Conduction minimum
          </button>
        </div>
      </div>
      <small>
        Teal lines show four occupied bands and blue lines show four empty bands
        relative to the path valence maximum. The shaded interval marks their
        sampled separation.
      </small>
    </section>
  )
}
