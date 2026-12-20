import type { Metric, PhaseTransferData } from './PhaseTransfer'

export const predictors = ['model', 'spaceGroup', 'constant'] as const
export type Predictor = (typeof predictors)[number]
export const names = {
  model: 'Anchor model',
  spaceGroup: 'Space group',
  constant: 'Training prevalence',
}
type Interval = [number, number, number]
export type Calibration = {
  version: number
  credit: string
  transfer: string
  cells: {
    window: number
    roster: string
    training: { n: number; positive: number; roster: string }
    adjusted: Record<Predictor, Metric & { offset: number }>
    versusFrozen: Interval
    versusSpaceGroup: Interval
  }[]
}

export function join(fit: Calibration, study: PhaseTransferData) {
  if (
    fit.version !== 1 ||
    fit.credit !== study.credit ||
    fit.transfer !==
      '9a0c38b78cb15ccb21240a25de7302b4e2bea0044836d727c95ac0783ac195ab' ||
    fit.cells.length !== 8 ||
    fit.cells.length !== study.cells.length
  )
    throw new Error('Incompatible calibration release')
  return fit.cells.map((c, i) => {
    const source = study.cells[i]
    const base = source.all
    if (
      source.window !== c.window ||
      base.roster !== c.roster ||
      predictors.some(
        (k) =>
          c.adjusted[k].n !== base[k].n ||
          c.adjusted[k].positive !== base[k].positive,
      ) ||
      Math.abs(c.adjusted.constant.mean - c.training.positive / c.training.n) >
        1e-11 ||
      Math.abs(base.model.brier - c.adjusted.model.brier - c.versusFrozen[0]) >
        1e-11 ||
      Math.abs(
        c.adjusted.spaceGroup.brier -
          c.adjusted.model.brier -
          c.versusSpaceGroup[0],
      ) > 1e-11
    )
      throw new Error('Inconsistent calibration cohort')
    return { ...c, base }
  })
}

export function table(
  fit: Calibration,
  study: PhaseTransferData,
  windowSize: number,
  predictor: Predictor,
) {
  const cells = join(fit, study)
  if (
    !cells.some((c) => c.window === windowSize) ||
    !predictors.includes(predictor)
  )
    throw new Error('Unavailable calibration selection')
  const header = [
    'window_meV_atom',
    'predictor',
    'selected',
    'train_n',
    'train_conflicts',
    'test_n',
    'test_conflicts',
    'element_sets',
    'log_odds_offset',
    'frozen_mean',
    'adjusted_mean',
    'frozen_brier',
    'adjusted_brier',
    'frozen_log_loss',
    'adjusted_log_loss',
    'anchor_gain_vs_frozen',
    'frozen_lo95',
    'frozen_hi95',
    'anchor_gain_vs_adjusted_sg',
    'sg_lo95',
    'sg_hi95',
    'training_roster_sha256',
    'test_roster_sha256',
    'database_sha256',
    'model_sha256',
    'transfer_sha256',
    'source_credit',
  ]
  const rows = cells.flatMap((c) =>
    predictors.map((key) => {
      const m = c.adjusted[key],
        b = c.base[key]
      return [
        c.window,
        key,
        Number(c.window === windowSize && key === predictor),
        c.training.n,
        c.training.positive,
        m.n,
        m.positive,
        c.base.systems,
        m.offset,
        b.mean,
        m.mean,
        b.brier,
        m.brier,
        b.logLoss,
        m.logLoss,
        ...(key === 'model'
          ? [...c.versusFrozen, ...c.versusSpaceGroup]
          : Array(6).fill('')),
        c.training.roster,
        c.roster,
        study.database,
        study.modelHash,
        fit.transfer,
        fit.credit,
      ]
    }),
  )
  return (
    [header, ...rows]
      .map((row) =>
        row
          .map((v) =>
            typeof v === 'number'
              ? String(v)
              : '"' + v.replaceAll('"', '""') + '"',
          )
          .join(','),
      )
      .join('\r\n') + '\r\n'
  )
}
