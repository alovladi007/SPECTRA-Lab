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
