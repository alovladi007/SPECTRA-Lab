# SPECTRA semiconductor research review

## December 30 follow-up on `research/polymorph-atlas`

**The formation-energy model loses precision outside its original screen.**
On 2,530 held-out formulas meeting the original selection, the composition network
predicts the minimum formation energy with a mean absolute error of
25.13 meV/atom. Ridge regression gives 191.10. On 318,294 formulas with no
passing row the same network's error is 673.24. A [broader training
sample](../research/discovery.md) reduces that error to 149.14 while
raising error on the original selection to 115.13. The broader model was
developed after seeing the transfer failure. A separate prospective dataset
is still needed. Neither model distinguishes polymorphs at fixed stoichiometry.

**The simpler gap screen remains competitive.** The [frozen evaluation](../research/lm_transfer.md)
used 2,048 calibration systems and 8,192 additional test systems absent
from the development shard. A character model ranked 552 positives in
the first 819 calculations. The SPECTRA language adapter averaged 513.04
under random tie breaking. The combined model found 557. Its average
precision of 0.6672 is close to the character model’s 0.6626. The paired
95% interval for the improvement spans −0.39 to +1.34 percentage points.
Use the inexpensive character model as a baseline for prospective checks.
The label is a calculated PBE gap of at least 0.5 eV.

| Evidence | Verified scope | Remaining limitation |
| --- | --- | --- |
| [Archive search](../research/materials.md) | 6,812,491 searchable calculations from five releases, 3,870 in the portable comparison | Archives overlap. Rows are calculations and cannot be counted as distinct materials. |
| [Structure inspection](../research/structures.md) | Periodic positions, contacts, substitutions, vacancies, POSCAR interchange and 36 portable binary envelopes plus eight ternary systems | Edited cells need relaxation. Temperature, pressure and kinetics can change the phase interpretation. |
| [Quantum calculations](../research/quantum.md) | Silicon passed three successive mesh comparisons through 28³ at 400 eV. The fixed path gives 0.605593 eV. Cubic SiC passed the last grid and cutoff comparisons. | Diamond initially failed both checks. The [24³, 700 eV follow-up](../research/diamond.md) passed both energy and gap thresholds. A higher band at Γ still moved by 5.30 meV. |
| [Device simulation](../research/tcad.md) | Maximum 3.58 µV surface-potential error over 121 default MOS biases against the independent first integral. Imported quasi-static C–V data can be compared at 300 K with separate sweeps. | This measures numerical error within a classical equilibrium model. Device qualification requires measurements. |
| [Measured STEM](../research/microscopy.md) | Six calibrated HAADF-STEM fields from two alloys, with local frequency, contrast and OME-TIFF export | A bright region alone does not identify a phase or composition. |
| [Evidence links](../research/knowledge_graph.md) | 39,501 nodes and 47,783 directed links, including calculation, publication, patent and measurement records | A title match is a search lead. Follow each edge's evidence before drawing a conclusion. |

The [Studio walkthrough](../research/README.md#materials-research) includes
verification and export steps. The historical report below describes the
earlier branch and its original archive. Its totals and release links belong
to that snapshot.

## December 18–20 baseline

**Research branch · 18 December 2026 · Recovery and verification updated 20 December 2026**
Base [SPECTRA-Lab at fa1bbde](https://github.com/alovladi007/SPECTRA-Lab/tree/fa1bbde6865287d3c1be706e4d766f3c621bb2ad) · Branch `research/semiconductor-discovery`

## What is worth testing first

Start with the **transistor comparison** and **release audit**. Both show how an engineering decision can change even when the underlying input device or structure stays fixed. A partner can replay those checks without transferring sensitive design data. The **diffraction** and **diode** tools are ready for controlled comparisons with reference instruments. The two proposed crystal families are computational leads with unresolved numerical questions.

| Area | Result in this release | Decision it supports |
| --- | --- | --- |
| Measured terminal currents | Shared residual structure transferred across body bias in 415 of 495 matched files | Retest with independent channel assignments and preserve all original currents |
| Low-current simulation | 21,046 of 25,924 low-current comparisons moved by more than the reference magnitude when numerical conductance changed | Require a numerical sensitivity sweep before interpreting sub-100 pA discrepancies |
| Database provenance | 7,246 of 12,104 paired records crossed the same energy cutoff | Pin the release and recompute the reference energy before selecting materials |
| Crystal screening | The top tenth of a held-out computational set contained 45.65% joint positives versus 4.83% overall | Prioritize expensive calculations while keeping independent controls |
| Powder diffraction | A withheld correct reference still yielded a single-phase cosine ≥0.80 in 147 of 714 cases | Require a standard, a residual check and independent evidence for phase identification |
| Film stack design | A modeled two-layer coating reduced mean reflectance from 35.27% to 2.26% in the specified band | Test the design on a witness coupon after measuring the actual deposited optical constants |

## Review of the existing platform

The repository already had a Next.js and React dashboard, Python analysis services, a laboratory information management system (LIMS), process control, PostgreSQL, Celery and ML training code. I kept those boundaries. A new dashboard route at `/dashboard/research` uses authenticated, read-only FastAPI endpoints. The standalone HTML embeds the same React components and a smaller atlas for offline review. It cannot control equipment. File imports in the new overlay, diode, SEM, SKY130 and diffraction areas are processed locally. Reloading or leaving a tool discards its local state. Export work first.

Two problems in the original ML paths merited code changes before adding models.

- Manufacturing preprocessing could learn from held-out values, and rare defects or legitimate zeros could be lost. The new path separates fitting from transformation, preserves rare labels and handles a zero metric explicitly. Regression tests exercise missing labels, duplicate row indexes and held-out outliers.
- The supervised instruction-tuning path needed an explicit boundary between prompt and answer. Training now masks prompt and padding positions, preserves the end-of-answer target and uses device-aware execution. A tiny local training test exercises this path separately from the fitted adapters.

This was a targeted review of the scientific and integration paths. Production deployment, tenant-by-tenant authorization of proprietary data, disaster recovery, factory qualification, formal security testing and customer acceptance remain separate work. The public atlas is common to signed-in users. Keep partner data outside that atlas.

## What the experiments found

### A shared fluctuation in SKY130 terminal measurements

**First validation target for a measurement partner.** Test whether oscillations in nominally steady terminal currents persist when acquisition timing, instrument assignment and device bias change. The data show a repeatable statistical association. Establishing its origin requires independently collected traces.

I paired 518 drain sweeps with their corresponding gate sweeps in the [SKY130 raw archive](https://github.com/google/skywater-pdk-sky130-raw-data/tree/1f7214f2f81a0629303947a07e1ec00a28ae8a33). The 1,036 files contain 9,124 bias sweeps, 659,764 voltage points and 1,973,372 terminal readings. Individual files are byte-distinct. Several can come from related devices or a common test session. The totals count measurements, not independent samples.

At 8,292 identical tuples of gate, drain and body voltage, the two sweep directions provide an unusually useful quality check. Where both absolute drain readings were below 10 nA, 1,000 of 2,123 comparisons had opposite signs. Where either reached 1 µA, only 6 of 5,735 did. Median absolute disagreement divided by the larger magnitude fell from 91.8% to 0.26%. Neither cutoff establishes a universal instrument floor.

At zero gate and body bias, I removed a quadratic trend from each terminal separately and compared the largest nonzero Fourier bin in sample order. Twenty pairs lacked body readouts. Three others had no suitable match in their instrument and device group. The remaining 495 files were grouped by family, voltage grid, applied biases and instrument assignment. The control keeps body and gate together and compares the drain against these channels from a different file in that group.

| Condition | Three channels agree | Expected with other files | Median change in held-out squared error |
| --- | ---: | ---: | ---: |
| Zero gate and body | 252 / 495 | 61.8 | 57.0% reduction |
| Other body setting, gate at zero | 275 / 495 | 66.8 | 54.7% reduction |
| Largest gate magnitude, body at zero | 9 / 495 | 10.4 | 4.3% increase |

None of 1,999 within-group permutations reached the zero-bias count. Changing the detrending degree or removing more end samples gave 248 and 253 agreements, respectively. These are exploratory checks following inspection of the same archive. The sweeps lack clock timing. Their frequency bins cannot be converted to hertz, and the shuffle does not establish a physical mechanism.

**Does the relation transfer?** A two-input ridge regression learns a drain residual from simultaneous gate and body residuals. The final column above trains on one half and evaluates on the other, with separate detrending in each. In a second test, I trained on the entire zero-body sweep and applied the coefficients to the other body setting. Median squared error fell by 52.8%, with improvement in 415 of 495 files. Substituting another file’s auxiliary channels at evaluation increased the median error by 51.6%. The median improvement was positive in 15 of 17 device families. The two exceptions, nfet_03v3_nvt and nfet_20v0_nvt, suffered large losses. Zero gate voltage need not turn a native transistor off.

**What happens on unseen dimensions?** I grouped equivalent decimal encodings together and withheld all files of the same width and length regardless of multiplicity. I used zero-body fits from at least two other geometries at the same voltage grid and channel assignment. Of 518 possible cases, 20 lacked the required bias pair, seven lacked dimensions and 39 had too few compatible layouts. Across 452 files representing 190 held-out geometries, 385 improved. Median squared error fell 53.66%. Resampling geometries gave a descriptive 48.57–59.18% interval. Shifting both auxiliary traces together by half a sweep increased median error 56.98%. With every device of the same length excluded, 348 of 415 improved, with a 54.08% median reduction.

**Failure case.** In the eight eligible native 3.3 V files, cross-layout regression helped only three. The extreme result at archive index 141 had a squared error ratio of about 114,098. Very different terminal magnitudes make cross-device coefficients dangerous. The workbench exposes this file alongside a successful case. These findings argue for a diagnostic that flags shared structure and requires human review. The repository includes an offline protocol and scoring tool for independent replication in another laboratory.

**Can an additional measurement flag the worst failures?** I kept the coefficients fixed and checked their performance at zero body bias on the held-out device. This uses a measurement of the test device for screening, never to refit the coefficients. The check flags files when the zero-body reconstruction does no better than a zero residual. The other body setting determines the outcomes. This is a retrospective analysis. The archive does not establish measurement order.

| Check at zero body bias | Files | Improved at other bias | At least twice the squared error | Largest error ratio |
| --- | ---: | ---: | ---: | ---: |
| Pass | 385 | 368 | 4 | 136.27× |
| Flagged | 67 | 17 | 19 | 114,098.01× |

The rule flagged 19 of 23 severe failures but also flagged 17 useful fits. The largest missed failure was file 7. In the workbench, file 316 demonstrates another miss. A 67.7% reduction at zero body bias preceded an 11.48× error ratio in the other condition when evaluated in this order. Four severe cases also passed when holding out entire lengths. Independent prospective evaluation is necessary.

The prediction had its unique largest dot product with the drain at zero offset in 315 of 452 files under all circular shifts. Uniform peak location would give 9.07 on average. This descriptive comparison preserves the shape of each trace. Sweep endpoints, shared voltage-dependent structure and acquisition order can make circular shifts unrealistic. This comparison alone cannot distinguish electronics from device physics.

**Engineering decision.** Treat a large shared component as a reason to inspect the measurement setup. Preserve the signed readings. Blindly subtracting the fit could remove real terminal coupling or leakage. On an independent lot, include open and reference loads and vary only one of integration time, voltage order, channel assignment or fixture grounding per comparison. Freeze thresholds and predict the second acquisition before reading its drain values. Retain time stamps, range changes and settling flags. Compare the strength of the effect by device family and instrument before considering a correction.

### Photoresist linewidth and image curvature

In four [University of Bath micrographs](https://doi.org/10.15125/BATH-00363), a 50% intensity crossing on the mean bright-line profile produced widths of 227.82, 185.75, 152.41 and 120.54 nm, with a mean absolute difference of 5.83 nm from the author’s dose table. Scale-bar pitches ranged from 376.96 to 384.54 nm against the nominal 400 nm. The interface exposes both scale choices. The nominal setting forces pitch agreement and cannot independently validate calibration.

I detrended both edges of every complete line, fitted one quadratic to the other line centers and scored the omitted line. At four-pixel pooling, mean squared displacement fell by 36.5%, 23.7% and 27.2% on the three horizontal images. Error rose by 1.4% on the vertical image. The direction held in all 12 threshold and pooling combinations per frame. Trimming 128 pixels from both ends reduced the horizontal gains to 2.5%, −0.4% and 12.9%. The same four frames are reused in these sensitivity tests. A dose effect cannot be separated from orientation here.

To distinguish specimen shape from the imaging chain, reacquire the same region after rotating the specimen and reversing the scan axis. Register fiducials and score the pattern once in image coordinates and once in specimen coordinates. The reported three-sigma roughness measures include instrument noise and blur.

### Measured diffraction and missing references

The [opXRD archive](https://doi.org/10.5281/zenodo.15298026) yielded 388 distinct measured scans across 307 formulas under the metadata and sampling restrictions. Simulations were usable for 381. The search returned the supplied reduced formula first in 353 of those 381. When another record with that formula was available and we removed the source file, the result was 72 of 107. Related scans and duplicate structures may remain. Some structural metadata could itself come from the same experiment.

When all same-formula references were removed, 46 of 381 still scored at least 0.80. A stricter cutoff estimated from 167 calibration formulas used one maximum false score per formula. On 133 held-out absent formulas, 19 exceeded 0.80 and three exceeded 0.89032. The cost is substantial. Restoring the correct references left only 38 of 170 test scans above the new cutoff, all with correct formula labels. Element combinations were kept apart across the two splits.

The independent XBandgap library contained only four of the 388 reported formulas by scan count. None of those four searches ranked the supplied formula first. Its cutoff reduced false calls from 17 to 13 on a separate 133-formula absence test. These results justify a reference-coverage check and an inconclusive result. A formula match alone cannot identify a polymorph.

### Transistor and diode metrology

The [GF180MCU regression sweeps](https://github.com/google/globalfoundries-pdk-libs-gf180mcu_fd_pr/tree/9f992d5a9186d1f7820c58f039c484ad35b2edea) provided 331,218 typical-corner model comparisons. We reproduced signed bias conventions and disabled stochastic variation. Changing ngspice GMIN from 10⁻¹² S to 10⁻¹⁵ S shifted 81.2% of the nonzero points below 100 pA by more than the reference magnitude. None of 250,509 points at or above 1 µA met that criterion. The low-current changes tracked the conductance change times drain-to-body voltage. This is a simulator sensitivity result. It cannot establish actual wafer leakage. The compressed paired table, explanations, notices and rerun scripts are included.

The [independent SMU collection](https://github.com/blueberrye-io/diode-iv-measurements) contains 533 finite readings across six traces. Four contiguous current holdouts exposed an important difference. Adding a series resistance reduced the SB560 voltage error from 8.39 to 6.42 mV but increased the 1N4004 error from 15.32 to 35.21 mV. Check out-of-range errors before reusing the exported SPICE card. The replay validates the equation and units. The fitted parameters still depend on the chosen current window, temperature and measurements.

### A database change can reverse a shortlist

We compared two [NIST JARVIS](https://jarvis.nist.gov/) snapshots with 75,993 and 93,902 records. The audit paired 12,104 IDs with identical stored geometry, formation value and gap in the selected gap window. At 50 meV/atom above the convex hull, 6,885 entries left the shortlist and 361 entered. The hull measures energy relative to a candidate decomposition into known phases. A changed reference set alone can change that distance.

A second test examined 5,797 groups with the same reduced composition and a formation-energy spread of at least 50 meV/atom. Within a group, formation energy minus distance above hull should recover a common reference if both share the same units and reference construction. The median within-group spread rose from 0.040 to 159.560 meV/atom. Dividing the newer formation field by the reduced formula atom count before taking the difference sharply reduced this spread. This is evidence to inspect normalization and conventions. It does not establish the cause or justify silently rescaling the source. The workbench retains both reported fields and a separately reconstructed hull.

The join to [Alexandria PBE](https://alexandria.icams.rub.de/data/pbe/2025.07.02/) found 4,646 one-to-one formula and space-group matches. Geometry checking yielded 3,789 close matches, 646 loose matches and 211 unresolved cases. The default screen selects 537 close pairs. One useful audit case is Sn₂GeTe₃, agm003195681 and JVASP-100808. Three calculated gaps cluster between 0.5127 and 0.5320 eV, while the published hull values differ sharply. Agreement on one property does not validate another.

### Models that can be checked against evidence

Three neural networks trained on 4,613,129 PBE structures. Another 582,466 were used for validation and 582,319 for testing. The partition keeps each set of elements together. The top 58,231 test structures contained 26,582 cases satisfying both a gap ≥0.5 eV and a reported hull ≤50 meV/atom. The 95% interval for precision among those selected rows was 44.98–46.28% under resampling by chemical system. This enrichment is useful for choosing subsequent calculations. No deposition process or yield follows from it.

The experimental transfer check uses 452 [Matbench](https://doi.org/10.1038/s41524-020-00406-3) entries in the unseen element-set fold. There were 196 reported gaps ≥0.5 eV. The two symmetry-weighted models average over the same 227 supported space groups. The third strategy retrains three networks while hiding the group.

| Strategy | Average precision | Hits among top 45 | True positives at score 0.5 | False positives | Missed positives |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training-frequency weights | 70.39% | 38 | 20 | 4 | 176 |
| Equal weights | 76.44% | 39 | 89 | 26 | 107 |
| Composition only | 83.06% | 44 | 89 | 14 | 107 |

The composition-only experiment followed the first two results. Its gain over equal weighting had a paired 95% interval of 2.54–10.58 percentage points within the same test collection. This is exploratory. The follow-up [text-mined literature check](https://doi.org/10.1038/s41597-022-01294-6) excluded all Matbench chemical systems. Of 164 eligible formulas, 144 were positive. The same contrast was essentially zero, with a paired interval from −0.77 to +0.72 points. Text mining can misattribute gaps, and the papers can mix calculations with measurements. Obtain new experimental data before making this a selection policy.

Two Qwen2.5 instruction models received task-specific low-rank adaptations (LoRA) for binary gap ranking. They use the same 2,048 held-out rows. The smaller adapter improved average precision from 7.15% to 51.37%, and the larger one improved from 8.42% to 41.23%. Their matched character baselines achieved 54.86% and 52.58%. The models used different training budgets. Neither earned a recommendation to replace the cheaper classifier. On 36 authored questions the separate constrained Qwen evidence selector matched 21 expected routes versus 32 for keyword retrieval. Keyword routing remains the browser default. No foundation model was pretrained for this release.

The **Compare screening lists** panel traces the six archived rankings to all 2,048 source records. At 204 reviews the small adapter and its matched baseline found 94 and 106 qualifying calculations respectively. Even choosing the best possible tie order for the adapter raises its count only to 95. The larger adapter and its baseline found 87 and 102. These are model comparisons on a shared computational test set. Hardware-dependent numerical differences can change individual selections on replay.

### What a high instruction score can hide

I generated one evidence-reading task per Alexandria structure and counted all outcomes. A classifier using the most frequent training label for each question type, with no scientific values, could get **526,124 of 582,319 decisions right (90.35%)**. All 194,314 test questions about whether the direct gap was at least the fundamental gap had the same answer. Treat a high aggregate score on this task as inconclusive.

The revised benchmark pairs two real structures in the same split. Questions compare gaps, formation energies or energies above hull. Each pair is shown in both orders with different units in each column. A third view hides a required value. Each trio has one yes, one no and one unknown answer. Scoring also requires the correct first source ID. Across 2,888,956 pairs, this yields 6,919,692 training prompts, 873,699 validation prompts and 873,477 test prompts. These are reproducible transformations of the original rows. They do not represent additional measurements or research papers.

An arithmetic routine using the printed digits without unit conversion got 80.47% of individual test responses right but only 41.40% of the 291,159 complete trios. It missed at least one decision on 170,616 pairs. Independent conversion to common units recovered all 873,477 test responses. These scores evaluate the benchmark controls. Training an accelerator-scale model on the paired corpus remains open. Under **Models**, the browser lets you reverse a comparison, withhold a value and inspect both sources.

### Two crystal leads and a falsification plan

Substitution screening identified 8,975 compositions absent from both indexed snapshots. That is a database-coverage statement. No claim of scientific novelty, patentability or manufacturability follows. Twelve candidates underwent two independent starting configurations. Five met the consistency conditions. Both the candidates and their competitors need stronger physical checks.

- **NaYGeSe₄** appears as GeNaSe4Y in exported files. Frozen-geometry PAW-PBE calculations gave 1.219 and 1.221 eV on two meshes. Peak forces of 0.450 and 0.432 eV/Å and a weak negative zone-boundary mode under the learned potential warrant further work. The Γ-only ionic trajectory is a sensitivity study. At step 75 the Γ gap was 1.544 eV and the peak residual force was 0.134 eV/Å. The 0.05 eV/Å target was still unmet. Compare both endpoints on a common multi-point mesh before interpreting the gap change.
- **NaYSiTe₄** appears as NaSiTe4Y. It was the only screened composition with positive nontranslational minima at all eight sampled points for both displacements under CHGNet. One frozen-geometry calculation gave 0.823 eV versus 1.257 eV for the parent. The candidate's residual force was 0.505 eV/Å. The coarse PAW energies favor three competing mixtures by about 36–40 meV/atom. A small set of positive vibration frequencies cannot establish thermodynamic stability.

The energy analysis stores separate terms for each balanced reaction. A coarse NaYSe₂ reference shifted by 851 meV/atom on grid refinement. The first attempted refinement of a skew GeSe₂ reference produced a clearly anomalous energy. Its grid had 60 × 60 × 32 points despite equal reciprocal vector norms. That result was excluded. A balanced 48 × 48 × 48 repeat is recorded with the rejected result in `research/grid_review.json`. The NaYSe₂ and GeSe₂ mixture moved from a coarse −669 meV/atom margin to +11.14 meV/atom on the adjusted grid. The sign change removes the apparent stability advantage. The NaYSiTe₄ comparison against one mixture moved from +40.16 to +70.83 meV/atom. Treat unpaired and grid-sensitive margins as unresolved.

Before fabrication, relax cells and competitors at matched settings, test denser k meshes and basis sets, assess spin–orbit effects, recompute phonons on a denser mesh, examine defects, and compare with independent calculations and experimentally known phases. Reject a candidate if an accessible competing mixture remains favored outside numerical uncertainty.

### Other work areas

- **Optics** uses optical constants from [RefractiveIndex.INFO](https://doi.org/10.1038/s41597-023-02898-2). The selected air/SiO₂/TiO₂/Si design uses 104.78 and 57.08 nm layers. The sampled mean spans 400–1,000 nm at 5 nm intervals. The worst sampled band mean across 0–40° and ±3 nm thickness perturbations was 2.74%. Actual film density, roughness and process variation require measurements.
- **Powder diffraction** recomputed 3,567 composition-consistent [XBandgap](https://doi.org/10.5281/zenodo.20777921) patterns and excluded four entries. The selected fit identified both components in 3,455 of 3,567 two-phase simulations. It also added a second component to 201 of 3,567 single-phase scans. Reference and query come from the same underlying structures. Independent diffractometer validation is still needed.
- **Overlay** accepts site-level CSV and compares corrections against spatial holdouts. The bundled wafer is explicitly simulated. The 2D interface builder searches integer supercells across 829 entries and exports POSCAR. Geometric matching alone cannot establish interface adhesion or electronic alignment.
- **Yield** uses 1,567 historical [SECOM](https://doi.org/10.24432/C54305) examples with 104 failures. Review four chronological windows and the error costs before considering a process change. The anonymous channels do not identify physical failure mechanisms.
- **Literature and evidence** provide search over 18,139 DOI-linked bibliographic records, source hashes, calculations and exportable review packets. Search results are leads for reading. No publisher full text is included.

## How to use and verify the release

The [complete Git archive](https://github.com/alovladi007/SPECTRA-Lab/tree/artifacts/semiconductor-discovery/artifacts) contains the source, offline Studio, full SQLite index, training partitions and both Qwen checkpoints. It also includes the adapters and their test predictions. For offline recovery, clone the archive branch once. Use Python 3.11 or newer with SQLite and LZMA. Reserve approximately 16 GB for the Git objects, working tree and installed files together.

```bash
git clone --single-branch --depth 1 --branch artifacts/semiconductor-discovery https://github.com/alovladi007/SPECTRA-Lab.git
cd SPECTRA-Lab
python -m research.restore_assets --plan
python -m research.restore_assets --offline
python -m research.restore_assets --check
python -m research.verify --db data-local/pbe/alexandria.sqlite
```

For a smaller installation, use the [research source branch](https://github.com/alovladi007/SPECTRA-Lab/tree/research/semiconductor-discovery). Run `python -m research.restore_assets studio` for just the portable edition. Open **data-local/SPECTRA-Studio.html** in a modern browser. It includes 58,546 filtered calculations, all 4,646 geometric links and the analysis panels. Use **Evidence** to start from an answered research question.

Run `python -m research.restore_assets database` for full queries. The read-only database contains scalar values, source positions and IDs for 5,777,914 calculations across 58 verified PBE shards and 3,258,894 reduced compositions. It omits the upstream volumetric data and full atomic geometries. The verifier reconstructs each shard's original scalar CSV stream and compares its hash with the import record.

The SHA-256 of the compressed archive is `ac5d6029165008f038be1cef9a183c69a9a061a442e42b47653c7644080e45b5`. The database hash is `9f5162b5b425baccf3685c5f4b9fe907509a5bd7df60ab3d89cccf289bc55f2c`.

See the [research guide](../research/README.md) for setup, pinned sources, training instructions, credits and reproduction stages. From the source branch, restore the 1.5B and 0.5B weights with `python -m research.restore_assets model` and `python -m research.restore_assets small`. Publicly accessible datasets and model licenses differ. Preserve the source notices and review each dataset's terms before distributing an industry product.

## Validation and limits

The tests exercised the original analysis unit suite, local model training, browser inference, an offline Chromium session including mobile widths, exported model replay with ngspice 44.2, TypeScript, ESLint and data integrity. The integrated service test uses ephemeral credentials and a local PostgreSQL instance. The [December 20 Studio verification](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50604362245/job/156146234432) exercised all 15 areas both offline and through the authenticated dashboard with LIMS, analysis and simulated process control. The rebuilt standalone file matched the independent local build byte for byte. The same Studio job passed 134 Python tests, the application type check and lint on the updated workbench. It verified 50 embedded datasets, all 12,288 model and cutoff combinations and 216 pairwise budget comparisons. The numerical model replays are separate checks. Docker and a connected fab were outside these tests.

For an industrial pilot, start with one instrument family and one predeclared decision. Freeze the input files, measurement procedure and error budget before fitting. Reserve entire later lots and an unseen tool for testing. Compare against an independent reference and the incumbent workflow. Report false alarms, missed defects, drift, operator overrides, cost per inspection and intervals by lot. Require metrology review and change control before moving from read-only analysis to a production decision. No company has endorsed or qualified this work.
