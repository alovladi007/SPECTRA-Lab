import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import {
  measure,
  voltage,
  readJunction,
  spice,
} from '../../apps/web/src/app/dashboard/research/diodeModel.ts'
const data = JSON.parse(
  readFileSync(
    new URL(
      '../../services/analysis/app/research/atlas/junction.json',
      import.meta.url,
    ),
  ),
)
for (const [name, row] of Object.entries(data.traces)) {
  if (!row.reference) continue
  const v = measure(row.points, 1e-5, 0.04, 25)
  for (const k of ['saturation', 'slope', 'series', 'rms']) {
    assert(Math.abs(v.full[k] / row.reference[k] - 1) < 1e-5, k)
  }
  assert.equal(v.n, row.reference.n)
  assert.equal(
    v.blocks.reduce((s, r) => s + r.n, 0),
    v.n,
  )
  assert(spice(v).includes('.model SPECTRA_D'))
  console.log(name, v.ideal, v.full.series, v.plainCV, v.seriesCV)
}
const p = { saturation: 2e-10, slope: 0.032, series: 2 }
const rows = Array.from({ length: 80 }, (_, k) => {
  const i = 10 ** (-6 + k / 20)
  return [0, voltage(p, i), i]
})
const r = measure(rows, 1e-6, 0.01, 25)
assert(r.seriesCV < 1e-8 && r.seriesCV < r.plainCV)
assert(Math.abs(r.full.series - 2) < 1e-6)
const csv =
  'v_meas,i_meas\n' + rows.map((row) => row.slice(1).join(',')).join('\n')
assert.equal(readJunction(csv).points.length, 80)
assert.throws(() => readJunction(csv + '\n0,=bad'))
assert.throws(() => measure(rows, 1e-4, 2e-4, 25))

// Optional independent DC simulation of the exact exported model text.
if (process.env.NGSPICE) {
  const { execFileSync } = await import('node:child_process')
  const { tmpdir } = await import('node:os')
  const { join } = await import('node:path')
  const { mkdtempSync, writeFileSync, rmSync } = await import('node:fs')
  const work = mkdtempSync(join(tmpdir(), 'junction-'))
  try {
    for (const [name, row] of Object.entries(data.traces)) {
      if (!row.reference) continue
      const v = measure(row.points, 1e-5, 0.04, 25)
      writeFileSync(join(work, 'model.lib'), spice(v))
      writeFileSync(
        join(work, 'run.cir'),
        [
          '* SPECTRA diode DC replay',
          '.include model.lib',
          '.temp 25',
          '.option reltol=1e-9 abstol=1e-18 gmin=1e-15',
          'I1 0 a 0',
          'D1 a 0 SPECTRA_D',
          '.control',
          'set wr_singlescale',
          'set numdgt=13',
          'dc I1 10u 39.99m 20u',
          'wrdata output.dat v(a)',
          'quit',
          '.endc',
          '.end',
          '',
        ].join('\n'),
      )
      execFileSync(process.env.NGSPICE, ['-n', '-b', 'run.cir'], { cwd: work })
      const rows = readFileSync(join(work, 'output.dat'), 'utf8')
        .trim()
        .split('\n')
        .map((s) => s.trim().split(/\s+/).map(Number))
      const delta = Math.max(
        ...rows.map(([a, vv]) => Math.abs(voltage(v.full, a) - vv)),
      )
      console.log(name, rows.length, delta)
      assert.equal(rows.length, 2000)
      assert(delta < 2e-5)
    }
  } finally {
    rmSync(work, { recursive: true, force: true })
  }
}
