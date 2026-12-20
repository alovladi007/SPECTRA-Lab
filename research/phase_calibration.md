# Can one intercept correct the window-dependent prediction bias?

## Protocol before fitting offsets

The [frozen transfer study](phase_transfer.md) already exposed the test
means and Brier scores, including opposite prediction biases at 25 and
100 meV/atom. This follow-up is exploratory. It uses the same correlated
test data. It cannot confirm performance on unseen databases.

* Keep exactly the all-eligible cohorts and original element-set partitions.
  Freeze all slopes, transformations and control frequencies at 50 meV/atom.
  For each of the eight positive windows, adjust the log odds by a single
  additive constant per predictor. Use only eligible **training** compositions
  at that window, each with weight one. Leave validation and test out of
  offset estimation. No parameter search or threshold optimization.
* Solve for mean fitted probability equal to training conflict prevalence.
  Apply the same procedure to the anchor predictor, space-group prior and
  training prevalence. The adjusted constant must equal the new training rate.
  A common offset preserves the ranking within each predictor.
* At 25 and 100 meV/atom report two paired Brier differences on held-out
  element sets. Subtract adjusted anchor error from (i) frozen anchor error
  and (ii) adjusted space-group error. Positive favors the adjusted anchor.
  Use the original 2,000 whole-element-set resamples with seed 5713 and
  percentile 95% limits. Condition on fitting including offset estimation.
  Report all windows regardless of sign, with test means and log losses.
  Check the unadjusted scores against the published transfer study. Check
  every fitted intercept by an independent likelihood solver and verify
  training and test membership against the original SQL eligibility criteria.
* Source, licensing, screening, missingness and cohort restrictions follow
  [Phase sensitivity](phase_risk.md). The procedure needs labeled training
  alternatives at each window. A mean correction need not correct subgroup
  calibration or change which calculations merit review.

## Results

Open **Research studio → Phase sensitivity → Calibration**. Choose a
window and a predictor. The chart plots mean predicted risk minus the
observed conflict rate, in percentage points. Its rows correspond to
different eligible populations. The paired Brier table always evaluates
the adjusted anchor, regardless of which predictor the chart displays.

| meV/atom | Train n | Observed | Frozen mean | Adjusted mean | Adjusted Brier | Gain over frozen (95%) | Gain over adjusted space group (95%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 6,844 | 29.06% | 45.03% | 30.23% | 0.20763 | 0.02848 (0.01924 to 0.03804) | −0.00838 (−0.01841 to 0.00101) |
| 10 | 9,206 | 33.99% | 46.02% | 33.95% | 0.21358 | 0.01595 (0.00873 to 0.02316) | 0.00081 (−0.00856 to 0.00995) |
| **25** | 12,997 | 41.95% | 47.58% | 41.22% | 0.22324 | 0.00342 (0.00025 to 0.00671) | 0.00940 (0.00140 to 0.01684) |
| 50 | 15,354 | 48.24% | 48.21% | 48.21% | 0.22154 | 0.00000 (0.00000 to 0.00000) | 0.01558 (0.00823 to 0.02298) |
| 75 | 16,542 | 56.14% | 48.98% | 55.27% | 0.21655 | 0.00506 (0.00193 to 0.00797) | 0.01478 (0.00825 to 0.02143) |
| **100** | 17,244 | 59.36% | 49.43% | 58.95% | 0.20955 | 0.00987 (0.00567 to 0.01412) | 0.01602 (0.00958 to 0.02210) |
| 150 | 18,015 | 62.78% | 49.71% | 62.18% | 0.20132 | 0.01708 (0.01171 to 0.02236) | 0.01567 (0.00964 to 0.02152) |
| 200 | 18,413 | 64.18% | 49.91% | 63.70% | 0.19753 | 0.02038 (0.01442 to 0.02631) | 0.01617 (0.01077 to 0.02204) |

The fitted anchor offsets were −0.29172 at 25 and +0.43484 at 100.
Both changes reduced absolute mean error to less than one percentage
point. At 50 the anchor offset was zero to numerical precision, as
expected from the original unpenalized intercept. The smoothed space-group
control can still shift at 50. At 5 the adjusted space-group control has
lower point error than the adjusted anchor. The paired intervals at 5
and 10 include zero. All limits are pointwise and conditional.

## Rebuild and verify

For probability p and fitted shift b the adjusted probability is
`p exp(b) / (1 − p + p exp(b))`. The builder bisects the likelihood score
and checks Newton's method agrees within 1e-10 log odds. It verifies the
screen and membership of all 143,581 composition-window pairs by SQL,
compares the stored and reconstructed element sets, and checks the frozen
test metrics against the [transfer archive](phase_transfer.md).
The first command uses NumPy 2.3.5 for a byte-level comparison.

```sh
python -m research.phase_calibration "$db" --check
python -m unittest research.tests.test_phase_calibration
python -m research.tests.check_phase_calibration "$db"
python -m research.replay_phase_calibration SPECTRA-phase-calibration.csv
```

The third command independently reduces 42,575 exported calculation rows
across eight windows, including repeated observations. It rebuilds test
probabilities from odds, verifies log loss and squared error and recomputes
both intervals using resampled element-set multiplicities. It needs no
training CSVs. The last command checks all 24 rows from **Export calibration
CSV** and reports the selected row. The six gain fields apply only to
anchor rows. The selection is editable and the file is unsigned.

Source credit goes to the Alexandria Materials Database PBE 2025.07.02,
Cavignac et al., [doi:10.1088/2515-7639/ae6620](https://doi.org/10.1088/2515-7639/ae6620),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SPECTRA applied
the near-direct screen, grouped alternatives, calibrated model and control
predictions, and estimated test errors and conditional intervals.
