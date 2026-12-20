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
python -m unittest research.tests.test_phase_risk research.tests.test_phase_sql
node research/tests/test_phase_risk.mjs
```

**Export phase study** records the settings, all nine windows, transitions, selected evidence and provenance. Validate the export offline against the repository study or expand the selected outcome to *every* qualifying calculation. The optional SQL pass starts from the original index, checks its digest, recomputes membership, and publishes a new CSV only after its distinct-composition count matches the export. An empty selection produces a header-only CSV. Keep the JSON next to the CSV for units, rule, source and attribution.

```bash
python -m research.replay_phase_risk SPECTRA-phase-risk.json
python -m research.replay_phase_risk SPECTRA-phase-risk.json --database "$db" --csv evidence.csv
```

The CSV uses one row per calculation. The last three fields are the pass indicator, number of rows inside the composition window and number passing. Shards and positions start at zero. The selected example does not limit CSV coverage. The default mixed selection gives 50,394 rows for 14,874 compositions. SHA-256 is `b52fa6730cfe9b270ffe1e2991c40bed8cf09935fe1a831d50dc4e468936c3e4`.

Source credit goes to the Alexandria Materials Database, PBE 2025.07.02, Cavignac et al., [doi:10.1088/2515-7639/ae6620](https://doi.org/10.1088/2515-7639/ae6620), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SPECTRA reduced compositions, grouped calculations, computed screen outcomes and selected examples.
