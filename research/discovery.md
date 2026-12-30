# Formation energy by composition

Open **Research studio → Discovery**. The signed-in and offline editions run the same model locally. No coordinates, electronic labels or measured properties enter inference. Two polymorphs with the same stoichiometry always get the same prediction.

**Find candidates** compares predicted minimum PBE formation energy with a target in meV/atom. Filter by included and excluded elements or element count, then choose a budget. The model ranks the held-out formulas by absolute distance from the target. Distances are rounded to 10⁻⁹ eV/atom for ranking, with alphabetical reduced keys as the tiebreaker. The observed minimum is used only for scoring. Select a formula in the table to inspect its source ID, zero-based shard and record, or zoom to see the shortlist.

**Substitution study** accepts plain element symbols with positive whole-number counts, up to seven elements and 96 atoms after reduction. Repeated symbols are combined. The tool replaces every occurrence of the selected species with each unused element from the training vocabulary. Switch between the broad and screened networks to compare their predictions. The displayed ranges check single-element fractions in the selected model’s training set. Even a formula inside every range may describe an unfamiliar combination or an impossible stoichiometry. No charge balance, site preference, geometry relaxation, defect energy, phase stability, novelty or synthesis claim follows from a substitution.

**Model checks** includes the trained weights, all test predictions, errors, calibration and the fixed target comparison. Export a search, substitution, target comparison or the complete model package before leaving the study.

## Data and split

The [two phase expansions](phase_inputs/README.md) contain 74,698 Alexandria PBE calculations for 24,865 reduced compositions. The [near-direct selection](phase_risk.md) requires at least two rows within 50 meV/atom of the recorded formation minimum, with at least one passing the gap, directness and hull criteria. The target is the lowest recorded formation energy among these rows, in eV/atom. A failing minimum remains eligible when an alternative passes. Equal minima use ascending Alexandria ID for the displayed source. Each composition contributes once, regardless of calculation count. The minimum is conditional on available calculations.

The first four bytes of the SHA-256 of the sorted, hyphenated element set are interpreted as an unsigned big-endian number modulo ten. This keeps the full chemical system together across all stoichiometries. Related systems can still contain many of the same elements.

| Partition | Residues | Systems | Formulas | Calculations |
| --- | --- | ---: | ---: | ---: |
| Training | 3–9 | 12,866 | 17,423 | 52,431 |
| Epoch selection | 2 | 1,817 | 2,467 | 7,248 |
| Interval calibration | 1 | 1,762 | 2,445 | 7,518 |
| Testing | 0 | 1,869 | 2,530 | 7,501 |

## Network and baselines

Each node represents an element with a trainable 12-dimensional embedding. For each destination, sum the other node embeddings weighted by their atomic fractions. Concatenate the destination embedding, this message and the destination fraction. A 24-unit tanh layer updates the node. Pool node states by atomic fraction, apply a 16-unit tanh readout and a scalar affine layer, then add the training target mean. This gives 2,049 trainable parameters per network. There is no bond graph or three-dimensional structure in this representation.

The [NumPy trainer](discovery.py) differentiates through the embeddings, message aggregation and readout. It uses Huber loss with a transition at 0.15 eV/atom, Adam, batches of 256, and a cosine decay from 0.00935 to 0.00035 over 160 epochs. Seeds 193, 587 and 971 selected epochs 152, 152 and 160 respectively by validation mean absolute error. Average the three predictions. The comparison fits ridge regression on the same 84 fractions with an unpenalized intercept and a 0.1 penalty on the summed squared-error objective.

| Test estimator | MAE (meV/atom) | RMSE (meV/atom) | Bias (meV/atom) |
| --- | ---: | ---: | ---: |
| Training median | 733.13 | 870.23 | −39.22 |
| Ridge on fractions | 191.10 | 279.92 | −5.80 |
| Screened graph ensemble | 25.13 | 41.46 | −1.79 |

The paired MAE improvement over ridge was 165.98 meV/atom. The 95% percentile interval from 2,000 whole-system bootstrap draws was 156.54–175.90 meV/atom. This holds fitted models and model selection fixed.

Across 17 targets from −4.25 through −0.25 eV/atom in 0.25 increments, each estimator selected 20 formulas per target. Within ±50 meV/atom of the recorded target there were 266 graph hits and 59 ridge hits in 340 selections. Uniform sampling without replacement within each target would give 8.13 expected hits. The same pool supplies every target and individual formulas may appear in several lists. These retrospective comparisons measure ranking performance on the existing calculations.

## Calibration and limits

Use the largest absolute residual in each calibration system as its score. For nominal coverage p and n systems use the one-based order statistic ceil((n + 1)p) as a common half-width. Complete-system coverage counts a test system only if all its selected formulas lie inside their intervals.

| Goal | Half-width (meV/atom) | Test systems covered | Test formulas covered |
| --- | ---: | ---: | ---: |
| 80% | 40.44 | 80.52% | 83.12% |
| 90% | 57.14 | 89.57% | 91.42% |
| 95% | 79.28 | 94.70% | 95.77% |

This calibration presumes comparable chemical systems. Filtering, ranking, novel formulas and experimental targets can violate that assumption. The spread of three model outputs is descriptive only.

The [transfer check](discovery_shift.py) reads all 5,777,914 calculations and groups them into 3,258,894 compositions. The test partition contains 327,697 formulas before exclusions. All have complete screen fields and formation energies. Of those, 67 exceed the supported vocabulary or element count. The retained test cohorts are disjoint. The 90% column counts individual formulas using the original screened interval.

| Held-out cohort | Formulas | Screened MAE (meV/atom) | Ridge MAE (meV/atom) | Inside 90% interval |
| --- | ---: | ---: | ---: | ---: |
| Two or more rows with a pass | 2,530 | 25.13 | 191.10 | 91.42% |
| Single row that passes | 6,806 | 30.74 | 190.41 | 87.19% |
| No passing row | 318,294 | 673.24 | 1,331.41 | 12.78% |

The large error outside the original screen makes the screened model unsuitable for unrestricted inverse design. These comparisons all use the same calculation source. Independent experimental validation remains open.

## A broader training sample

After seeing the transfer error, we trained a [second predictor](discovery_general.py) on a sample of complete systems without a gap, directness or hull filter. The first four hash bytes retain the same train, validation, calibration and test partition as above. Keep a non-test system when its second four bytes, interpreted as an unsigned big-endian number, equal zero modulo 32. Apply the same 84-element vocabulary and seven-species limit. Each target is the lowest recorded PBE formation energy over the entire formula group.

The 92,017 sampled formulas split into 71,845 for fitting, 9,867 for validation and 10,305 for calibration. One network with the same architecture used seed 3517 and the 80-epoch cosine schedule. Validation selected epoch 76. The 90% radius from 2,304 calibration systems is 807.76 meV/atom. This wide interval reflects the higher error across diverse chemistries. The comparison is exploratory because the original test results motivated the second fit. The test partition stayed outside both fits and all epoch and interval choices.

| Held-out cohort | Screened MAE (meV/atom) | Broad MAE (meV/atom) | Formulas inside the broad 90% interval |
| --- | ---: | ---: | ---: |
| Two or more rows with a pass | 25.13 | 115.13 | 99.76% |
| Single row that passes | 30.74 | 100.31 | 99.50% |
| No passing row | 673.24 | 149.14 | 97.37% |

The broad network trades precision within the near-direct selection for smaller errors elsewhere. Across the supported held-out partition, all tested formulas fell inside the broad interval in 66,929 of 73,991 systems (90.46%). The substitution view defaults to this broader predictor and lets the user switch ranking models. It displays no calibrated interval for a hypothetical formula.

## Replay

From the repository root, use Python 3.12 and NumPy 2.3.5. Node 22.18 or newer runs the TypeScript checks. The default verifier reconstructs phase targets, partitions, the ridge baseline, all screened predictions, calibration and metrics using the checked-in weights. Checking the broader sample, its calibration and the complete transfer audit requires the [restored database](README.md#restore-the-database-models-and-offline-studio).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m research.discovery
python -m unittest research.tests.test_discovery
node research/tests/test_discovery.mjs
python -m research.discovery_replay SPECTRA-discovery-search.json SPECTRA-discovery-substitution.json SPECTRA-discovery-grid.json SPECTRA-discovery-model.json
python -m research.tests.test_discovery_browser /path/to/chromium studio.html
db=data-local/pbe/alexandria.sqlite
python -m research.discovery --database "$db"
python -m research.discovery --train --output /tmp/screened-graph.json
python -m research.discovery --train --general --database "$db" --output /tmp/discovery.json
```

Before inference the browser uses Web Crypto to check the complete release against the SHA-256 pinned in [discoveryModel.ts](../apps/web/src/app/dashboard/research/discoveryModel.ts). It hashes UTF-8 `JSON.stringify` output with object keys sorted recursively and array order preserved. This covers all four networks and both training means, every element embedding including Yb, support ranges, the ridge baseline and evaluation data. No formula in the screened test roster contains Yb. The browser then recomputes all 2,530 screened test predictions within 10⁻¹⁰ eV/atom. Update the pinned digest after reviewing any change to the release.

The Python replay requires the screened ensemble and broad model fingerprints and all parsed values in a full model export to match the published package exactly. It independently ranks candidates and applies numerical tolerances to recomputed results. New optimization runs can vary with processor and numerical libraries. Use the [frozen model](../services/analysis/app/research/atlas/discovery.json) to reproduce the shipped scores.

Data adapted from the Alexandria Materials Database, PBE 2025.07.02, [Cavignac et al.](https://doi.org/10.1088/2515-7639/ae6620), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SPECTRA grouped and screened the records, fitted predictors, computed uncertainty and evaluated transfer.
