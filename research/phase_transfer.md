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
