# Phase sensitivity in the semiconductor research studio

Open **Research studio → Phase sensitivity**. Select a rule, element count and energy window. The plot measures how often another calculation changes a promising result. The screen runs on a pinned scalar projection of the [Alexandria PBE release](https://alexandria.icams.rub.de/data/pbe/2025.07.02/). It never combines energies from different functionals.

## What changes when alternative calculations enter?

SPECTRA groups 5,777,914 calculation rows by 3,258,894 reduced compositions. The energy coordinate is the difference from the lowest available formation energy of the same composition, in meV/atom. This coordinate and the reported distance above the convex hull are different quantities. The first chooses which rows enter. The second is a screening criterion.

All four rules require a reported hull in [0, 0.05] eV/atom. Both endpoints are included. Near-direct and narrow-window rules also require a direct minus fundamental gap in [0, 0.05] eV. Direct-gap comparison uses 1e-10 eV upper tolerance and formation windows use 1e-9 meV/atom upper tolerance for floating-point roundoff. There is no lower tolerance on the reported hull. The two tiny negative hull values do not pass.

| Rule | Fundamental gap (eV) | One passing row alone | All rows pass (2+) | Mixed | Mixed share |
|---|---|---:|---:|---:|---:|
| Near-direct | 0.5–3 | 67,342 | 9,991 | 14,874 | 59.82% |
| Narrow window | 1–2 | 28,282 | 3,393 | 7,709 | 69.44% |
| Wide gap | ≥3 | 44,619 | 15,090 | 4,328 | 22.29% |
| Any directness | 0.5–3 | 104,849 | 24,471 | 10,709 | 30.44% |

These counts use a 50 meV/atom formation window. Rules overlap. Mixed share divides mixed outcomes by the sum of mixed and unanimous multi-row passes. A single observation gives no information about agreement. Compositions where no calculation passes are also outside that denominator. Unknown includes any composition missing a formation energy or any included row missing a required field. A family missing formation energy contributes no rows to the window totals.

At 25 meV/atom, the near-direct screen finds 11,265 mixed outcomes. At 50 meV/atom it finds 14,874. Of the increase, 2,581 families previously had only passing rows. The other 1,028 previously had no passing row. The **All transitions** table separates these paths. Each row of that table sums to the earlier count and each column sums to the later count.

Calculations can duplicate a structure, including in the same space group. An energy window is neither a probability distribution nor a finite-temperature free-energy calculation. More extensively sampled compositions have more opportunities for conflicts. Even agreement across these rows cannot demonstrate synthesis, stability in operation or a measured band gap.

## Evidence and reproduction

Every screen shows up to three examples per element-count stratum and outcome. Rank by descending space-group diversity, descending included rows, then ascending reduced key. All 212 distinct examples retain their PBE row IDs, source locations and the full 0–200 meV/atom evidence for the selected compositions. The examples illustrate the study and should not be used to estimate population rates.

Using a restored database, run the following commands from the repository root. The first compares all reconstructed scalar projection digests. The second regenerates all cells from an immutable database and checks the shipped JSON byte for byte. SQLite needs temporary sort space. Leave at least 1 GB available for temporary files.

```bash
db=data-local/pbe/alexandria.sqlite
python -m research.pbe_projections "$db"
python -m research.phase_risk "$db" --check
python -m unittest research.tests.test_phase_risk research.tests.test_phase_sql research.tests.test_phase_exports
node research/tests/test_phase_risk.mjs
```

**Export phase study** records the settings, all nine windows, transitions, selected evidence and provenance. Validate the export offline against the repository study or expand the selected outcome to *every* qualifying calculation. The optional SQL pass starts from the original index, checks its digest, recomputes membership, and publishes a new CSV only after its distinct-composition count matches the export. An empty selection produces a header-only CSV. Keep the JSON next to the CSV for units, rule, source and attribution.

```bash
python -m research.replay_phase_risk SPECTRA-phase-risk.json
python -m research.replay_phase_risk SPECTRA-phase-risk.json --database "$db" --csv evidence.csv
```

The CSV uses one row per calculation. The last three fields are the pass indicator, number of rows inside the composition window and number passing. Shards and positions start at zero. The selected example does not limit CSV coverage. The default mixed selection gives 50,394 rows for 14,874 compositions. SHA-256 is `b52fa6730cfe9b270ffe1e2991c40bed8cf09935fe1a831d50dc4e468936c3e4`.

Source credit goes to the Alexandria Materials Database, PBE 2025.07.02, Cavignac et al., [doi:10.1088/2515-7639/ae6620](https://doi.org/10.1088/2515-7639/ae6620), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SPECTRA reduced compositions, grouped calculations, computed screen outcomes and selected examples.

## Can an initial pass flag a likely disagreement?

Open **Conflict prediction**. This view uses the default near-direct rule with a fixed 50 meV/atom formation window. Changing the population controls does not retrain this model.

Begin with 24,865 multi-row compositions having at least one pass. Exclude 5,654 whose lowest-energy calculation failed and two tied minima. This leaves 19,209 unique passing minima with at least one nearby calculation. The outcome is whether any such alternative fails. The fitted model cannot estimate whether alternatives exist. It estimates disagreement conditional on the archived alternatives being present.

The reduced composition, minimum-energy row and its crystal system supply all predictors. The alternative's ID, energy and outcome, row count and number of passes are reserved for explanation and scoring. Gap features are in eV, hull and formation in eV/atom. Cubic is the reference category. The witness shown in the table is the lowest-energy failure, or the next observation if all pass. Equal energies are ordered by source ID.

| Partition | Element sets | Compositions | Conflicts |
|---|---:|---:|---:|
| Fit | 11,978 | 15,354 | 7,387 |
| Validation | 1,459 | 1,898 | 889 |
| Test | 1,525 | 1,957 | 944 |

Hash the sorted hyphen-separated element set with SHA-256. The first 32 bits as an unsigned big-endian integer modulo ten assign test to 0, validation to 1 and training to the rest. Related chemistries can still cross splits. Train-only means and standard deviations standardize 14 predictors. Logistic regression minimizes summed log loss with an L2 penalty excluding the intercept. Validation Brier score selects 0.1 among 0.1, 1, 10 and 100. The first two validation scores differ by less than 0.000001.

| Held-out method | Brier | Log loss |
|---|---:|---:|
| Training prevalence | 0.2497 | 0.6925 |
| Space-group frequency with 20 training-prevalence pseudo-observations | 0.2371 | 0.6667 |
| Logistic regression | 0.2215 | 0.6328 |

The Brier improvement over the space-group method was 0.0156. Its paired 95% percentile interval across 2,000 bootstrap samples of test element sets was 0.0082–0.0231. Resampling holds training and model selection fixed. It does not cover uncertainty in the underlying calculations.

At 196 reviews the model selected 159 conflicts (81.1% precision, 16.8% recall) compared with 140 using space-group frequency and 94.5 in expectation from uniform random selection. Only 22 compositions were shared by the two ranked lists. Any ordering of ties at the space-group boundary would select 136–142 conflicts. This retrospective comparison has no experimental labels. Changing the budget after seeing test outcomes is exploratory.

### Rebuild the model and inspect a study export

The [archived phase inputs](phase_inputs/README.md) include both training CSVs, source packets and audit results. To repeat the export with the default population settings, save both **Mixed outcomes** and **All pass (2+)** under separate names. The second expansion yields 24,304 rows across 9,991 compositions. The trainer requires the exact SHA-256 digest of each expansion. Preserve the linked JSON files for credit and settings.

```bash
python -m research.replay_phase_risk mixed.json --database "$db" --csv mixed.csv
python -m research.replay_phase_risk agree.json --database "$db" --csv agree.csv
OPENBLAS_NUM_THREADS=1 python -m research.phase_triage agree.csv mixed.csv --output /tmp/triage.json
node research/tests/test_phase_model.mjs
python -m research.replay_phase_triage SPECTRA-conflict-review.json
```

The cross-language test replays 432 population exports and four review budgets. It rejects edits to source rows, transitions, ranks, probabilities and competing calculations. The TypeScript test recomputes all 1,957 test probabilities with a tolerance of 1e-11, checks membership, witness outcomes, calibration groups, Brier scores and review budgets. The offline replay separately verifies the exported lists, overlaps, selected rank and log-odds terms. The study transfers neither an instrument command nor any user data.

```bash
python -m research.preview studio.html --esbuild apps/web/node_modules/.bin/esbuild
python -m research.tests.check_preview studio.html
python -m research.tests.check_phase_browser /path/to/chromium studio.html
```

### Test other formation windows

Use [Eligible cohorts](phase_transfer.md) for eight windows from 5 through
200 meV/atom, with an alternative required at each window. [Window transfer](phase_witness.md)
keeps the original test roster for a separate comparison of narrower
windows. Both views include mixture sensitivity, uncertainty and replayable
downloads. Neither changes the fitted model.

### Compare gap changes across computational sources

[Gap ordering](phase_concordance.md) compares PBE gap changes with two
JARVIS calculations on linked structures. Filter by geometry, separation
and formation window, inspect reversals and replay the full paired export.
The comparison concerns fundamental gaps only.

[Mixture bounds](phase_bounds.md) tests how independently shifting the
relative formation energies of 3,547 alternatives changes failure weights.
It holds the original anchor and screen decisions fixed and includes exact
attainable extrema alongside the nominal study.

### Check calibration and reconstruct the evidence

[Calibration](phase_calibration.md) compares the frozen predictions with
a training-only intercept adjustment at each of the eight positive
windows. It preserves review order. **Export calibration CSV** includes
both controls, all windows, roster digests and paired uncertainty.

[Trace a selected cohort to calculations](phase_transfer.md#trace-a-selected-cohort-to-calculations)
explains how to expand **Export cohort study** into source rows, normalized
weights and individual contributions to the Brier comparison. The browser
test can also verify the selected cohort against a restored index.

```sh
python -m research.tests.check_phase_browser /path/to/chromium studio.html --database "$db"
```
