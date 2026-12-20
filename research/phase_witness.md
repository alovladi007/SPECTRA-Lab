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

## Results on the fixed test roster

| Window (meV/atom) | Conflicts | Model Brier | Space group | Constant | Gain (95% interval) |
|---:|---:|---:|---:|---:|---:|
| 5 | 263 | 0.26355 | 0.24175 | 0.23655 | −0.02180 (−0.03013 to −0.01348) |
| 10 | 414 | 0.25462 | 0.23958 | 0.23946 | −0.01504 (−0.02302 to −0.00727) |
| 25 | 706 | 0.23641 | 0.23958 | 0.24510 | 0.00317 (−0.00425 to 0.00999) |
| 50 | 944 | 0.22154 | 0.23713 | 0.24969 | 0.01558 (0.00837 to 0.02244) |

The mean frozen prediction stays at 48.21%. At 25 meV/atom only 36.08%
of this roster has a conflict. The small estimated advantage there is
uncertain. The losses at 5 and 10 illustrate why a score trained for 50
should not be interpreted as a calibrated probability for a smaller window.
The bootstrap uses sorted element sets with replacement, resetting the
seed per cohort and window, and linear percentile interpolation. The
original study used NumPy's generator, hence slightly different endpoints.

Restricting to compositions with an alternative changes the question.
At 25, 1,629 are confirmed eligible, 65 have unknown eligibility, and the
remaining 263 have no alternative in range. On this roster every choice
of unknown membership gives a positive sample gain (0.00750 to 0.01312).
This addresses eligibility alone. It cannot establish population superiority.

Among 1,296 exact pairs (1,132 element sets), 356 have a failing alternative
inside 25. Equal weights put 13.73% of the total weight on failures. A
10 meV/atom exponential scale reduces this to 8.39% (7.59–9.28%).
More extensively sampled compositions are excluded from that estimate.

Run from repository root with Node. Omit the filename to check the original
data alone. The replay checks all fields with absolute numeric tolerance
1e-11, including the source and selections. Like any unsigned export, it
cannot detect switching between valid settings that share the same series.

```sh
node research/tests/test_phase_witness.mjs SPECTRA-phase-witness.json
```
