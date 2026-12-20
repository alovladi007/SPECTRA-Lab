# Does the 50 meV/atom conflict model transfer?

## Protocol recorded before computing transfer scores

This is a retrospective sensitivity study of the existing [Phase study](phase_risk.md).
The 50 meV/atom test outcomes and population curves are already known. Shared
element sets and nested windows mean these are correlated tests, not independent
external validation. Source, license and screening thresholds follow that study.

* Freeze the shipped 50 meV/atom logistic coefficients and normalization.
  Reconstruct training prevalence and the smoothed space-group control (20
  pseudo-observations) from the digest-checked 50 meV/atom expansions.
  Freeze both controls. No refitting, threshold tuning or use of alternatives
  as predictors. Verify the original test roster, scores and labels.
* Use every positive window in the population study. Zero cannot have a
  distinct alternative except for roundoff. Start from the pinned database,
  require a unique passing minimum, complete formation energies, at least
  two rows inside the window and complete near-direct outcomes there.
  The target is any failure inside. Keep the original hash split (test residue 0).
* Primary endpoints are space-group Brier minus model Brier at 25 and 100
  meV/atom on all eligible test compositions. Report paired element-set
  bootstrap intervals (2,000 draws, seed 5713, 2.5 and 97.5 percentiles).
  Intervals are pointwise, conditional on training and the archive. Report
  both results regardless of sign. No joint significance claim.
* Secondary checks include all other windows, log loss, observed versus
  predicted conflict rates, and the common cohort eligible at every positive
  window. The common cohort holds sampling membership fixed. Separately
  report newly eligible test cases beyond the training window. Empty groups
  give no estimate. Compare the population counts with the original atlas
  and independently reconstruct eligible labels with SQL.
* Exploratory calculation mixtures give equal weight per row, equal total
  weight per space group shared among its rows, or exponential weights
  exp(−ΔE/s) for s = 10, 25, 50 meV/atom. Summarize the fraction of weight
  on failures per composition, averaging compositions equally. Include the
  anchor. Compare assumptions and report element-set bootstrap uncertainty.
  These are sensitivity weights, never physical abundances. Duplicate
  structures, missing competitors and errors in the PBE inputs remain possible.

## Results

Open **Phase sensitivity → Eligible cohorts**. Select a test cohort, a
formation window and a weighting method. **Window transfer** separately
answers the [fixed-roster question](phase_witness.md). It keeps all 1,957
original test compositions even when no alternative is in range.

| meV/atom | Eligible test | Conflicts | Model Brier | Gain vs space group | 95% interval |
|---:|---:|---:|---:|---:|---:|
| 5 | 905 | 263 | 0.23611 | −0.00669 | −0.01813 to 0.00426 |
| 10 | 1,218 | 414 | 0.22953 | 0.00184 | −0.00801 to 0.01135 |
| **25** | 1,683 | 706 | 0.22667 | 0.00896 | 0.00112 to 0.01641 |
| 50 | 1,957 | 944 | 0.22154 | 0.01558 | 0.00817 to 0.02309 |
| 75 | 2,127 | 1,194 | 0.22161 | 0.01592 | 0.00916 to 0.02271 |
| **100** | 2,222 | 1,319 | 0.21942 | 0.01822 | 0.01113 to 0.02530 |
| 150 | 2,327 | 1,461 | 0.21841 | 0.01883 | 0.01211 to 0.02522 |
| 200 | 2,390 | 1,534 | 0.21791 | 0.02005 | 0.01360 to 0.02650 |

Both primary comparisons favor the frozen model on squared probability
error. Calibration shifts in opposite directions. At 25 the model predicts
47.58% on average and observes 41.95%. At 100 it predicts 49.43% and
observes 59.36%. The gains do not justify reusing absolute risk thresholds.
The smallest two windows have intervals spanning zero.

The 25 meV/atom gain differs from the fixed-roster estimate of 0.00317.
Here 274 compositions have no alternative inside and leave the denominator.
The full-index gain falls within the previously calculated witness bounds.
The common cohort of 905 holds membership constant through 200.
At 100 there are 265 eligible test compositions absent at 50. Their gain
is 0.04885 (0.03104–0.06806). This subgroup analysis is exploratory.

At 100, mean weight on failures is 29.75% for equal rows, 29.79% for equal
space groups, and 9.94% (9.23–10.68%) for exponential weighting with a
10 meV/atom scale. The mean includes the passing minimum and unanimous
families. It measures sensitivity to a weighting choice. A larger window
can admit new compositions whose alternatives receive little weight.
It need not increase this average.

## Reproduce and inspect

Use the [original CSV instructions](phase_risk.md) for the two frozen controls.
From the repository root run the commands below. Omit --check to regenerate.
For archival comparison use the same NumPy version (2.3.5) and platform as the build
since the check compares floating-point values exactly.

```sh
python -m research.phase_transfer "$db" agree.csv mixed.csv --check
python -m unittest research.tests.test_phase_transfer
python -m research.replay_phase_transfer SPECTRA-phase-transfer.json
```

A filtered scan preserves all rows for compositions with a possible pass.
An independent SQLite window query recomputes eligibility, anchor ID,
multiplicity and pass count for all 143,581 eligible composition-window
pairs across all splits. This count includes repeated compositions.
The program also checks both population outcomes in each window and
every original held-out anchor, prediction, control and label.
Roster digests hash sorted reduced keys joined with line feeds without
a trailing newline. Each export carries all cells, including controls,
bootstrap limits, source digests and the selected settings. The replay
checks against the pinned study and rejects unavailable cohorts.
Valid selections are editable and the download is unsigned.

Source credit goes to the Alexandria Materials Database PBE 2025.07.02,
Cavignac et al., [doi:10.1088/2515-7639/ae6620](https://doi.org/10.1088/2515-7639/ae6620),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SPECTRA
grouped scalar predictions, applied screens, evaluated predictions and
computed the sensitivity summaries.
