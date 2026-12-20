# Archived witness sensitivity protocol

Supplement to [the full-index protocol](phase_transfer.md), registered before
computing witness scores. Can be reproduced using the published GitHub files
without restoring the full PBE index. It cannot recover alternatives beyond
50 meV/atom or replace the SQL study.

Use all 1,957 held-out compositions in the original [anchor model](phase_risk.md).
Freeze scores, space-group predictions and training prevalence. The witness
is the nearest failure, or the nearest alternative for unanimous passes.
Therefore conflict by 5, 10, 25 and 50 meV/atom is known for this fixed roster,
even if eligibility at the narrower window is unknown. A composition with
no alternative inside counts as no conflict in this fixed-roster estimand.

Primary supplemental contrast at 25 meV/atom is space-group Brier minus
model Brier. Also report Brier against training prevalence, log loss and
calibration in the large. Use 2,000 paired bootstrap draws of whole element
sets (xorshift32, seed 5713, percentile interval). No refitting. Check
the entire 50 meV/atom baseline before interpreting narrower windows.

As a separate sensitivity check, bound the gain conditional on an in-window
alternative within this roster. A passing alternative might precede a
failure outside the cutoff when multiple passes are present. Bound the
mean over every possible subset of those uncertain members by sorting
their individual gains and scanning prefixes in both directions. These
are missing-information bounds, not confidence intervals.

For mixtures restrict to compositions with exactly two archived rows at
50 meV/atom. Both are observed. Include the anchor and omit an out-of-window
alternative. Compare equal weights with exponential scales 10, 25 and 50
meV/atom. Equal space-group weighting is identical to equal rows for pairs.
Report mean failure weight over this fixed pair cohort with element-set
bootstrap intervals. Do not interpret as equilibrium probabilities.
All analyses reuse PBE predictions from Alexandria, Cavignac et al.,
[doi:10.1088/2515-7639/ae6620](https://doi.org/10.1088/2515-7639/ae6620),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
