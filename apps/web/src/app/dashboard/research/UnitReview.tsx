import React, { useState } from 'react'
import { Stat, fmt, pct, Export, save } from './common'
type Part = 'train' | 'validation' | 'test'
type Row = { id: string; formula: string; value: string | null; unit: string }
type Trial = {
  split: Part
  prompt: string
  response: string
  task: string
  view: number
  source: { id: string; shard: number; ordinal: number }[]
}
export type Instructions = {
  partitions: Record<Part, { n: number }>
  baseline_correct: Record<Part, number>
}
export type Contrast = {
  release: string
  partitions: Record<
    Part,
    { groups: number; examples: number; properties: Record<string, number> }
  >
  examples: Trial[][]
  control: {
    groups: number
    n: number
    correct: number
    complete: number
    verified: number
    fields: Record<string, { correct: number; n: number }>
  }
}
function convert(row: Row) {
  return row.value === null
    ? null
    : Number(row.value) / (row.unit.startsWith('meV') ? 1000 : 1)
}
export function UnitReview({
  source,
  data,
}: {
  source: Instructions
  data: Contrast
}) {
  const [which, pick] = useState(0),
    [view, set] = useState(0),
    [answer, choose] = useState('')
  const cases = data.examples[which],
    trial = cases[view]
  const expected = JSON.parse(trial.response) as {
    id: string
    decision: string
  }
  const values = JSON.parse(trial.prompt.split('\n').at(-1)!) as Row[]
  const c = data.control,
    units = values[0].unit.includes('/') ? 'eV/atom' : 'eV'
  const score = source.baseline_correct.test / source.partitions.test.n
  const ignored = values.some((v) => v.value === null)
    ? 'unknown'
    : Number(values[0].value) > Number(values[1].value)
      ? 'yes'
      : 'no'
  function change(n: number) {
    set(n)
    choose('')
  }
  return (
    <section className="sp-panel">
      <div className="sp-heading">
        <div>
          <h3>Evidence check · eV and meV</h3>
          <p>
            Can a model compare two calculations, reverse the order and abstain
            when a value is missing?
          </p>
        </div>
        <Export
          label="Export three questions"
          action={() =>
            save(
              'SPECTRA-unit-questions.json',
              JSON.stringify(
                {
                  release: data.release,
                  cases: cases.map(({ prompt, source }) => ({
                    prompt,
                    source,
                  })),
                },
                null,
                2,
              ),
            )
          }
        />
      </div>
      <div className="sp-stats">
        <Stat
          label="One-record shortcut"
          value={pct(score)}
          detail="Guess by question type"
        />
        <Stat
          label="Held-out pairs"
          value={fmt(c.groups)}
          detail="Three questions per pair"
        />
        <Stat
          label="All answers correct"
          value={pct(c.complete / c.groups)}
          detail="Comparator ignoring units"
        />
        <Stat
          label="All answers correct"
          value={pct(c.verified / c.n)}
          detail="Decimal unit conversion"
        />
      </div>
      <p>
        On the single-record test, guessing the most common training answer per
        question type gets {fmt(source.baseline_correct.test)} of{' '}
        {fmt(source.partitions.test.n)} decisions right. The paired test below
        balances the answers within each pair.
      </p>
      <div className="sp-fields">
        <label>
          Example comparison
          <select
            value={which}
            onChange={(e) => {
              pick(Number(e.target.value))
              change(0)
            }}
          >
            {data.examples.map(([row], i) => (
              <option key={i} value={i}>
                {row.task} · {row.split}
              </option>
            ))}
          </select>
        </label>
        <div className="sp-segment">
          {['Original pair', 'Reverse pair', 'Hide a value'].map((v, i) => (
            <button key={v} aria-pressed={view === i} onClick={() => change(i)}>
              {v}
            </button>
          ))}
        </div>
      </div>
      <p>
        <strong>
          Is the {trial.task} of the first record strictly greater than the
          second?
        </strong>
      </p>
      <div className="sp-scroll">
        <table>
          <thead>
            <tr>
              <th>Structure</th>
              <th>Formula</th>
              <th>Reported value</th>
              <th>Source shard / row</th>
              <th>Converted</th>
            </tr>
          </thead>
          <tbody>
            {values.map((v, i) => (
              <tr key={v.id}>
                <td>{v.id}</td>
                <td>{v.formula}</td>
                <td>
                  {v.value === null ? 'Withheld' : v.value + ' ' + v.unit}
                </td>
                <td>
                  {trial.source[i].shard} / {trial.source[i].ordinal}
                </td>
                <td>
                  {answer && v.value !== null
                    ? Number(convert(v)!.toPrecision(12)) + ' ' + units
                    : '—'}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="sp-segment">
        {['yes', 'no', 'unknown'].map((v) => (
          <button
            key={v}
            aria-label={'Answer ' + v}
            aria-pressed={answer === v}
            onClick={() => choose(v)}
          >
            {v === 'unknown' ? 'Insufficient data' : v === 'yes' ? 'Yes' : 'No'}
          </button>
        ))}
      </div>
      <p aria-live="polite">
        {answer
          ? (answer === expected.decision
              ? 'Correct. '
              : 'Review the units. ') +
            (expected.decision === 'unknown'
              ? 'A required value was withheld.'
              : 'The reference answer is ' +
                expected.decision +
                '. A comparison ignoring units returns ' +
                ignored +
                '.')
          : 'Select an answer to see the conversion.'}
      </p>
      <details>
        <summary>Source coverage and evaluation</summary>
        <p>
          {data.release} · {fmt(data.partitions.train.examples)} training
          prompts, {fmt(data.partitions.validation.examples)} validation prompts
          and {fmt(c.n)} held-out prompts. Pairs stay within a chemical-system
          split. Values are calculated. The missing fields are deliberate. Each
          answer must also copy the correct first record ID.
        </p>
        <div className="sp-scroll">
          <table>
            <thead>
              <tr>
                <th>Test property</th>
                <th>Questions</th>
                <th>Correct without conversion</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(c.fields).map(([k, v]) => (
                <tr key={k}>
                  <td>{k}</td>
                  <td>{fmt(v.n)}</td>
                  <td>{pct(v.correct / v.n)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          Converting both numbers to eV before comparison reproduces all{' '}
          {fmt(c.verified)} source answers. Ignoring units fails at least one
          question in {fmt(c.groups - c.complete)} pairs. Signs and zero values
          can make even a naive comparison work by chance.
        </p>
        <p className="sp-note">
          Both controls are arithmetic routines. These scores do not measure a
          language model. The offline examples use one pair per property and
          split. Export omits the answers.
        </p>
      </details>
    </section>
  )
}
