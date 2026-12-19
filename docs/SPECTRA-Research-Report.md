# SPECTRA semiconductor research review

**Research branch · 18 December 2026**
Base [SPECTRA-Lab at fa1bbde](https://github.com/alovladi007/SPECTRA-Lab/tree/fa1bbde6865287d3c1be706e4d766f3c621bb2ad) · Branch `research/semiconductor-discovery`

## What is worth testing first

Start with the **transistor comparison** and **release audit**. Both show how an engineering decision can change even when the underlying input device or structure stays fixed. A partner can replay those checks without transferring sensitive design data. The **diffraction** and **diode** tools are ready for controlled comparisons with reference instruments. The two proposed crystal families are computational leads with unresolved numerical questions.

| Area | Result in this release | Decision it supports |
| --- | --- | --- |
| Low-current simulation | 21,046 of 25,924 low-current comparisons moved by more than the reference magnitude when numerical conductance changed | Require a numerical sensitivity sweep before interpreting sub-100 pA discrepancies |
| Database provenance | 7,246 of 12,104 paired records crossed the same energy cutoff | Pin the release and recompute the reference energy before selecting materials |
| Crystal screening | The top tenth of a held-out computational set contained 45.65% joint positives versus 4.83% overall | Prioritize expensive calculations while keeping independent controls |
| Powder diffraction | A withheld correct reference still yielded a single-phase cosine ≥0.80 in 147 of 714 cases | Require a standard, a residual check and independent evidence for phase identification |
| Film stack design | A modeled two-layer coating reduced mean reflectance from 35.27% to 2.26% in the specified band | Test the design on a witness coupon after measuring the actual deposited optical constants |

## Review of the existing platform

The repository already had a Next.js and React dashboard, Python analysis services, a laboratory information management system (LIMS), process control, PostgreSQL, Celery and ML training code. I kept those boundaries. A new dashboard route at `/dashboard/research` uses authenticated, read-only FastAPI endpoints. The standalone HTML embeds the same React components and a smaller atlas for offline review. It cannot control equipment. File imports in the new overlay, diode and diffraction areas are processed locally. Reloading or leaving a tool discards its local state. Export work first.

Two problems in the original ML paths merited code changes before adding models.

- Manufacturing preprocessing could learn from held-out values, and rare defects or legitimate zeros could be lost. The new path separates fitting from transformation, preserves rare labels and handles a zero metric explicitly. Regression tests exercise missing labels, duplicate row indexes and held-out outliers.
- The supervised instruction-tuning path needed an explicit boundary between prompt and answer. Training now masks prompt and padding positions, preserves the end-of-answer target and uses device-aware execution. A tiny local training test exercises this path separately from the fitted adapters.

This was a targeted review of the scientific and integration paths. Production deployment, tenant-by-tenant authorization of proprietary data, disaster recovery, factory qualification, formal security testing and customer acceptance remain separate work. The public atlas is common to signed-in users. Keep partner data outside that atlas.

## What the experiments found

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

### Two crystal leads and a falsification plan

Substitution screening identified 8,975 compositions absent from both indexed snapshots. That is a database-coverage statement. No claim of scientific novelty, patentability or manufacturability follows. Twelve candidates underwent two independent starting configurations. Five met the consistency conditions. Both the candidates and their competitors need stronger physical checks.

- **NaYGeSe₄** appears as GeNaSe4Y in exported files. Frozen-geometry PAW-PBE calculations gave 1.219 and 1.221 eV on two meshes. Peak forces of 0.450 and 0.432 eV/Å and a weak negative zone-boundary mode under the learned potential warrant further work. The Γ-only ionic trajectory is a sensitivity study. Its gap should be compared on the same k mesh before interpreting the effect of relaxation.
- **NaYSiTe₄** appears as NaSiTe4Y. It was the only screened composition with positive nontranslational minima at all eight sampled points for both displacements under CHGNet. One frozen-geometry calculation gave 0.823 eV versus 1.257 eV for the parent. The candidate's residual force was 0.505 eV/Å. The coarse PAW energies favor three competing mixtures by about 36–40 meV/atom. A small set of positive vibration frequencies cannot establish thermodynamic stability.

The energy analysis stores separate terms for each balanced reaction. A coarse NaYSe₂ reference shifted by 851 meV/atom on grid refinement. The first attempted refinement of a skew GeSe₂ reference produced a clearly anomalous energy. Its grid had 60 × 60 × 32 points despite equal reciprocal vector norms. That result was excluded. A balanced 48 × 48 × 48 repeat is recorded with the rejected result in `research/grid_review.json`. Treat unpaired and grid-sensitive margins as unresolved.

Before fabrication, relax cells and competitors at matched settings, test denser k meshes and basis sets, assess spin–orbit effects, recompute phonons on a denser mesh, examine defects, and compare with independent calculations and experimentally known phases. Reject a candidate if an accessible competing mixture remains favored outside numerical uncertainty.

### Other work areas

- **Optics** uses optical constants from [RefractiveIndex.INFO](https://doi.org/10.1038/s41597-023-02898-2). The selected air/SiO₂/TiO₂/Si design uses 104.78 and 57.08 nm layers. The sampled mean spans 400–1,000 nm at 5 nm intervals. The worst sampled band mean across 0–40° and ±3 nm thickness perturbations was 2.74%. Actual film density, roughness and process variation require measurements.
- **Powder diffraction** recomputed 3,567 composition-consistent [XBandgap](https://doi.org/10.5281/zenodo.20777921) patterns and excluded four entries. The selected fit identified both components in 3,455 of 3,567 two-phase simulations. It also added a second component to 201 of 3,567 single-phase scans. Reference and query come from the same underlying structures. Independent diffractometer validation is still needed.
- **Overlay** accepts site-level CSV and compares corrections against spatial holdouts. The bundled wafer is explicitly simulated. The 2D interface builder searches integer supercells across 829 entries and exports POSCAR. Geometric matching alone cannot establish interface adhesion or electronic alignment.
- **Yield** uses 1,567 historical [SECOM](https://doi.org/10.24432/C54305) examples with 104 failures. Review four chronological windows and the error costs before considering a process change. The anonymous channels do not identify physical failure mechanisms.
- **Literature and evidence** provide search over 18,139 DOI-linked bibliographic records, source hashes, calculations and exportable review packets. Search results are leads for reading. No publisher full text is included.

## How to use and verify the release

1. Open **SPECTRA-Studio.html** in a modern browser. The offline version includes 58,546 filtered calculations, all 4,646 geometric links and the analysis panels. Use **Evidence** to start from an answered research question.
2. Use **SPECTRA-Lab.zip** for the source snapshot. To preserve Git history, use the bundle instead. Run these commands inside a clean clone containing the base commit. The first command checks the prerequisite without changing branches.

```bash
git bundle verify /path/to/SPECTRA-Research.bundle
git fetch /path/to/SPECTRA-Research.bundle refs/heads/research/semiconductor-discovery:refs/heads/research/semiconductor-discovery
git switch research/semiconductor-discovery
python -m research.verify
```

3. For full queries, unpack **SPECTRA-Alexandria-PBE.tar.xz** in its own directory. The SQLite file contains scalar values, source positions and IDs for 5,777,914 structures across 58 verified archives and 3,258,894 reduced compositions. It omits the upstream volumetric data. The service uses a read-only mount. Its integrity can be checked with the following commands.

```bash
mkdir -p data-local
tar -xJf /path/to/SPECTRA-Alexandria-PBE.tar.xz -C data-local
(cd data-local && sha256sum -c SHA256SUMS)
python -m research.verify --db data-local/alexandria.sqlite
```

The SHA-256 of the compressed archive is `ac5d6029165008f038be1cef9a183c69a9a061a442e42b47653c7644080e45b5`. The database hash is `9f5162b5b425baccf3685c5f4b9fe907509a5bd7df60ab3d89cccf289bc55f2c`.

See `research/README.md` in the source package for setup, pinned sources, training instructions, credits and reproduction stages. The release includes fitted adapters, prediction files and the trained small networks. Obtain the separately pinned Qwen base weights with the provided downloader. Publicly accessible datasets and model licenses differ. Preserve the source notices and review each dataset's terms before distributing an industry product.

## Validation and limits

The tests exercised the original analysis unit suite, local model training, browser inference, an offline Chromium session including mobile widths, exported model replay with ngspice 44.2, TypeScript, ESLint and data integrity. The integrated service test uses ephemeral credentials and a local PostgreSQL instance. The earlier 12-area build passed with LIMS, analysis and simulated process control. The 13-area build passed standalone browser tests. Docker and a connected fab were outside these tests.

For an industrial pilot, start with one instrument family and one predeclared decision. Freeze the input files, measurement procedure and error budget before fitting. Reserve entire later lots and an unseen tool for testing. Compare against an independent reference and the incumbent workflow. Report false alarms, missed defects, drift, operator overrides, cost per inspection and intervals by lot. Require metrology review and change control before moving from read-only analysis to a production decision. No company has endorsed or qualified this work.
