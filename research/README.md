# SPECTRA semiconductor research studio

Use the signed-in **Research studio** dashboard entry or open the standalone HTML in a modern browser. Both render the same React components. The offline build decompresses its own data in memory. It does not require a key, a local server, a database or a cloud model. Download exports before switching tabs. Component-local state, including imported traces and reading lists, is transient.

## Try the research tools

1. In **Crystal screen**, start with the close geometry filter. Select a match, inspect all three gap calculations and compare the two source hull fields with the reconstruction. Export the page with the screening bounds.
2. In **Hypotheses**, select ranks 1 and 5. Rotate the unit cell, compare the two starts, inspect the periodic vibration table, then export a POSCAR. The parent button exports the unsubstituted parent. For rank 1 the ionic slider selects a distinct geometry at every step. The validation panel identifies which geometry was used.
3. In **Transistors**, switch polarity and temperature and compare the low-current regions under two numerical conductances. In **Diodes**, change the forward current interval, check the four withheld intervals, and export an exploratory SPICE card. Data imports use terminal voltage and current in V and A.
4. In **Overlay**, download the explicitly simulated template. Supply local site measurements in its units and compare the raw map, spatial holdouts and sparse design. Neither this tool nor the diode reader uploads your file. Use the standalone edition for an isolated review.

5. In **Diffraction**, inspect a 70∶30 simulated GaN and AlN intensity mixture, change its offset, export the scan, and import a CSV from a compatible powder instrument. The matcher uses the same angular grid for both. Interpret the false matches below the plot before deciding what to measure next.
6. In **Models**, compare the given space group, two ways of averaging over alternatives and a separately trained composition-only ensemble. Open the DOI examples and compare their extracted gap values with the source papers.

In **Evidence**, search the findings, inspect the numerical sources and save records to an exportable review packet. Export it before opening a linked work area. The other work areas provide film design, a 2D interface builder, chronological yield review, a release audit, composition inference and DOI search. No research endpoint writes to a recipe, wafer record, job queue or instrument.

## Run against the existing services

Rebuild the web and analysis services from this branch using the repository quick start. A valid SPECTRA access token is required. The new API is under `/api/v1/research`. Its dependency is the existing current-user check. All authorized users see the same public atlas. This endpoint is unsuitable for customer-specific datasets. Keep tenant data in separate storage with its own access checks.

The checked-in atlas under `services/analysis/app/research/atlas` includes 58,546 PBE records with zero published hull, gap at least 0.1 eV and direct gap at least the fundamental gap. It also contains the 4,646 links, study outputs and all supporting data used by the offline UI. PBE 2025.07.02 is pinned throughout. A calculation row represents a structure. Different structures can share a formula.

The optional **SPECTRA-Alexandria-PBE.tar.xz** contains the full indexed scalar projection, 5,777,914 rows over 58 verified archives. It omits original tensors, electron densities and atomic structures. The per-row source position is sufficient to fetch a selected source geometry. Source ordinals are zero-based. Index units and hashes are also included in the archive.

```bash
mkdir -p data-local
tar -xJf SPECTRA-Alexandria-PBE.tar.xz -C data-local
(cd data-local && sha256sum -c SHA256SUMS)
python -m research.verify --db data-local/alexandria.sqlite
export ALEXANDRIA_HOST_FILE="$PWD/data-local/alexandria.sqlite"
docker compose -f docker-compose.yml -f research/compose.index.yml up -d --build
```

For native execution set `SPECTRA_ALEXANDRIA_DB` to the absolute SQLite path before starting the analysis service. Keep the file immutable while the service runs. The manifest pins the exact distributed file. SQLite builds with different library versions can produce bytewise different databases. Check rebuilt indexes against source hashes, row counts and reference queries in a separate checkout. Stop services before replacing an index.

| Method | Research path | Purpose |
| --- | --- | --- |
| GET | `/status` | Whether a database file is configured and present |
| GET | `/atlas/{key}` | Fetch a named artifact from the allowlist |
| POST | `/screen` | Bounded scalar query with optional exact element and space group |
| GET | `/record/{id}` | Return the matching record with upstream file name and SHA-256 |

Use eV for gaps and direct margin, eV/atom for maximum hull. The UI converts meV to eV. Up to 200 records per call and 10,000 offset are supported. A five-second SQLite execution budget bounds broad queries. Use a local analysis job for scans of the entire database. To retrieve a structure using the index in data-local, run the following command from the repository root.

```bash
python -m research.extract data-local agm003195681 > POSCAR
```

The extraction verifies the requested source archive, row position, material ID and fully occupied sites before writing a structure. A source archive will be downloaded if absent.

## Verify the shipped artifacts

Run these commands from the repository root. Standard Python 3.12 suffices for the first command. For the web build install the project's locked dependencies in apps/web. Use Node 22.18+ with TypeScript stripping and an esbuild executable. The optional NGSPICE environment variable should name an absolute executable path. Tests that use Python scientific packages require the separate regeneration environment. The live browser test also needs the normal analysis service dependencies, a Chromium installation and a local test checkout. It launches loopback processes with an ephemeral user, JWT key and temporary SQLite login database.

```bash
python -m research.verify
(cd apps/web && npm ci && npm run typecheck)
for f in research/tests/test_*.mjs; do node --experimental-strip-types "$f"; done
NGSPICE="$(command -v ngspice)" node --experimental-strip-types research/tests/test_junction.mjs
python -m research.preview SPECTRA-Studio.html --esbuild "$(command -v esbuild)"
export PYTHONPATH="$PWD:$PWD/services/analysis:$PWD/services/shared"
python -m pytest -q -o addopts='' services/analysis/tests/unit research/tests
python research/tests/smoke_studio.py SPECTRA-Studio.html --browser "$(command -v chromium)" --db data-local/alexandria.sqlite
```

Omit `--db` for the offline browser test alone. Omit `--browser` to use Playwright's installed Chromium. For a test with real PostgreSQL, LIMS, analysis and simulated process control, add `--stack` to the browser command. Install each service's dependencies and provide PostgreSQL tools or pgserver 0.1.4. Run as a non-root user. The reference browser environment paired Playwright 1.53 with Chromium 138. Add `--live-only` to skip the standalone test. The live test requires no existing production credentials. It checks anonymous and refresh-token rejection, reads an authenticated source record, exercises the portal and invokes pagination. Use `--record` on the verifier only when deliberately establishing a newly reviewed release. Rehashing modified files is not validation.

## Reproduce the computations

The service does not require PyTorch, GPAW or ngspice to serve the released results. Use a dedicated CPU environment for regeneration. Install the appropriate PyTorch build and `python -m pip install -r research/requirements.txt`. The pinned Python versions describe the recorded environment. GPAW also requires compatible PAW setups, localized basis files, libxc and numerical libraries. The reference jobs used GPAW 25.7.0, gpaw-data 1.2.1 and libxc 5.2.3. Regeneration can require substantial disk, memory and CPU time. Run stages sequentially on smaller hosts. Use an empty cache for new inputs or dependency versions. Caches are trusted local intermediates.

```bash
bash research/reproduce.sh /absolute/path/to/cache index
```

Use the same directory with the next stage name. Reproduction writes generated results into the checkout. Preserve the released manifest and compare outputs in a separate worktree.

| Stage | Prerequisite | Work |
| --- | --- | --- |
| index | Network and disk for the full release | Verify compressed and projected hashes and assemble the read-only index |
| catalog | index | Fetch JARVIS and SECOM, audit, solve hulls, build the 2D and yield sets, verify matched geometries |
| ensemble | catalog | Fit three networks, export to the browser, evaluate by chemical system, propose substitutions |
| candidates | ensemble | Retrieve selected parents, relax two starts, compute Γ and eight-point phonon screens |
| competition | candidates | Select competing phases by linear programming, retrieve and independently relax each phase |
| dft | competition and GPAW | Calculate electronic structure and ionic trajectory |
| languages | index | Verify public base checkpoints, train both adapters and export paired comparisons |
| devices | ngspice 44.2 | Run the signed GF180MCU comparison, including the duplicate baseline |
| junction | Git | Check six source CSVs and independently fit the forward traces with SciPy |
| diffraction | Python and Node | Recompute powder patterns, stream noisy simulated scans and benchmark the browser solver |
| evidence | All atlas stages and the 1.5B checkpoint | Recompute answers and evaluate the constrained router |
| films | Git | Retrieve optical data, optimize ordered film pairs and sample fabrication deviations |
| titles | Crossref access | Refresh title metadata and refit the latent index. Live results and citation counts can change |

The numerical jobs use deterministic seeds where applicable. Basis libraries, CPU instructions, threading, software versions and changing metadata can affect results. Do not feed a changed source into a released model without review.

## Model cards

### Composition ensemble

Three independently initialized networks use stoichiometry-weighted and presence sums over learned elemental embeddings and a space group embedding. A shared nonlinear readout predicts three binary targets. These are a PBE gap of at least 0.5 eV, a reported hull at most 50 meV/atom, and both together. Two tiny negative hull values pass the training tolerance. The display retains the original values. A model score estimates a pattern in this particular computational archive. It cannot determine a polymorph or an experimental gap from a formula.

The first eight hex digits of SHA-256 of the sorted, hyphen-delimited chemical system modulo ten assign fold 0 to test, 1 to validation and 2 through 9 to training. This keeps all stoichiometries and polymorphs of an element set together. Elements and related chemistries still cross folds. Seeds 17, 37 and 73 run five epochs. Weights ship as NumPy arrays and as browser JSON. The TypeScript inference implementation is compared to Python outputs on reference cases.

### When space group is unknown

The independent composition-only control keeps the same train, validation and test populations, seeds, optimizer, input widths and labels. A constant embedding replaces the space group. Regenerating the input in shard and ordinal order from the SQLite database gives a NumPy SHA-256 of `90a34a8540049d800f8bc6be5bfd389f6270131a29c7d3e7b55eb21196683448` in the recorded environment. The loader checks elemental and group counts against the original. For the symmetry-aware ensemble, average the gap scores over supported groups equally or in proportion to the frequency of each group in the training rows.

The transfer test uses the Matbench experimental gap collection and the same deterministic element-set partition, with a threshold of 0.5 eV. Neither method fits experimental data. This custom task differs from the standard Matbench regression benchmark. The symmetry-free rerun followed inspection of the two weighting strategies. The 1,000-replicate paired bootstrap resamples complete chemical systems and does not account for adaptive model selection.

The second screen uses text-mined values in electronvolts. It requires two parser flags, a DOI, one numeric value between 0 and 15 eV and a simple multi-element formula in the training vocabulary. Each DOI contributes one median per reduced formula. The external check excludes all systems in the first transfer collection. It can mix computed gaps, experimentally reported results and extraction errors. A cohort with fewer than 50 entries or fewer than five positive or negative labels omits ranking metrics. The UI displays only repeated reports, with up to three example DOIs and the median across all paper medians.

### Diffraction reference audit

The input archive contains 1,701 simulated intensities per row spanning 5–90° in 0.05° steps. The final band-gap column is excluded from search. We recomputed each composition-consistent CIF with pymatgen at 1.5406 Å and compared Gaussian profiles (σ 0.037°) to the supplied data. Parser warning counts and exclusion reasons are available in powder.json. Retain up to 28 maxima above 1% with eight-bit intensities. Search subtracts a morphological opening from the query, scores shifted references against a Gaussian-blurred trace, then recomputes normalized fits on the best 24. The pair solver combines the best eight single references with eight residual matches and solves two-column nonnegative least squares on each common offset. Report a second component at a squared-cosine gain of at least 0.04. This heuristic does not model preferred orientation, microstrain or absorption.

The benchmark takes all retained original profiles in seeded order. Each appears once alone and once mixed with its next neighbor at a 70∶30 peak-intensity ratio. Apply the same integer-bin shift to both components, a linear background and random noise. Every fifth single-phase case repeats with the correct entry removed. See powder_validation.json for complete counts and research/powder_bench.mjs for per-row export. These are same-structure simulations. Real instrument validation is outstanding.

### Qwen2.5 screening adapters

The two LoRA adapters target the query and value projections in the last six or four blocks. Rank 8 and scale parameter 16 are used. The training question asks whether a particular formula and space group has a calculated PBE gap of at least 0.5 eV. The model score is the logit for the token “ yes” minus that for “ no”. It is uncalibrated. The language models are restricted to this task. Their base weights and tokenizer files are downloaded separately and checked against exact revisions and SHA-256 hashes.

```bash
python -m research.weights cache/base-medium 1.5B
python -m research.score cache/base-medium 1.5B Si:227 GaN:186
PYTHONPATH=. python research/tests/check_streaming.py cache/base-medium 1.5B
```

Use 0.5B and a separate base directory for the smaller model. All weights and analysis stay local after the initial download. The reference training prompts come from the first 100,000-row Alexandria projection only. Sampling is balanced for training. Validation and testing retain natural class imbalance. The 0.5B run uses 8,192 training rows and two epochs. The larger run uses 4,096 rows and one epoch. Both are evaluated on the same 2,048 rows from 1,823 unseen chemical systems. This is not a controlled size-scaling experiment. Pretraining overlap is unknown.

The bounded-memory trainer groups equal sequence lengths and saves frozen hidden states using safetensors. Each restart verifies the cohort and prefix depth. Only the trainable suffix and two output rows are used for scoring. The supplied parity test compares a normal PEFT load with streamed inference on six prompts. Each adapter directory contains the configuration, adapter tensors, metrics and per-record test scores. The release includes 1,000 chemical-system bootstrap replicates summarized as percentile intervals. The matched character baseline uses 1–4 character TF-IDF features and logistic regression. The composition network has far more labeled training examples and a different test population.

### Evidence routing

The browser uses local keyword retrieval. A separate CLI optionally loads the original 1.5B instruction checkpoint and constrains it to one evidence ID or an abstention token. The classifier adapter is reserved for band gap prompts. The router verifies source hashes before serving evidence. Its cache is limited to the common catalog prefix. It cannot run a user-supplied tool or write to manufacturing services. It can select an irrelevant result, so read the displayed research question before relying on an answer.

```bash
python -m research.investigate "Are simulated leakage currents sensitive to GMIN?"
python -m research.investigate --base cache/base-medium "What were the measured diode fits?"
python -m research.investigate --base cache/base-medium --bench results.json
```

The 36 authored routing probes cover 16 topics plus four unsupported questions. The evaluation measures which catalog entry is selected. It does not assess open-domain reasoning or independent discovery. Refresh the numerical answers and source digests with `python -m research.evidence` after a reviewed regeneration.

## Sources and redistribution

Retain attribution and bundled notices when redistributing. The dataset licenses are independent of the repository code. Public access does not imply public domain status, permission to use a supplier's marks, or authorization to fabricate.

| Input | Source and terms | Changes in SPECTRA |
| --- | --- | --- |
| Alexandria PBE 2025.07.02 | [Cavignac et al.](https://doi.org/10.1088/2515-7639/ae6620), [release](https://alexandria.icams.rub.de/data/pbe/2025.07.02/), [terms](https://alexandria.icams.rub.de/about.html), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Scalar projections, index, joined rows, fitted weights, selected structures and derived geometries |
| JARVIS-DFT | [NIST JARVIS](https://jarvis.nist.gov/), [data registry](https://github.com/usnistgov/jarvis/blob/master/jarvis/db/figshare.py), files 38521619, 64391379 and 38521268 | Matched properties, derived hulls, cell filtering and layer builds |
| Matbench | [Dunn et al.](https://doi.org/10.1038/s41524-020-00406-3), [Zhuo et al.](https://doi.org/10.1021/acs.jpclett.8b00124) | Derived transfer metrics only. Fetch the original separately |
| Literature gap records | [Dong et al.](https://doi.org/10.1038/s41597-022-01294-6), [source](https://github.com/QingyangDong-qd220/BandgapDatabase1/tree/fc4046aea2d190253dcd32f1a38f469431bbac97) | Numeric aggregates and DOI examples only. No sentence text |
| XBandgap | [Tawfik and Badawy, v1.0](https://doi.org/10.5281/zenodo.20777921), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | New diffraction calculations, compressed references, normalized source examples and synthetic validation |
| SECOM | [McCann and Johnston, UCI](https://doi.org/10.24432/C54305), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Windowed test predictions, labels and summary counts |
| Optical constants | [RefractiveIndex.INFO database](https://github.com/polyanskiy/refractiveindex.info-database/tree/e6d15e364f70de1cad8a96a20f75689f2fba8b21), CC0 | Interpolated Green, Malitson, Luke, Al-Kuhaili, Siefke and Dodge data on a common wavelength grid |
| GF180MCU | [Attribution, changes and methods](gf180/README.md), [Apache 2.0](gf180/LICENSE) | Signed reference sweeps, ngspice results and comparative statistics |
| SMU traces | [Spitzlsperger Technologies GmbH, blueberrye.io](https://github.com/blueberrye-io/diode-iv-measurements/tree/eb3630f1bc57d71ea3b39652beac6ad36ab29a6e), CC BY 4.0 for data | Finite terminal readings, JSON conversion and new fits |
| Publications | [Crossref REST metadata](https://www.crossref.org/documentation/retrieve-metadata/rest-api/), [metadata terms](https://www.crossref.org/documentation/retrieve-metadata/metadata-license-information/) | Deduplicated bibliographic fields, topic tags and title-only search. No abstracts or paper texts |
| Base models | [Qwen2.5 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [Apache 2.0](models/LICENSE) | Task-specific LoRA deltas, local inference and evaluations |
| Scientific software | [CHGNet](https://doi.org/10.1038/s42256-023-00716-3), [ASE](https://ase-lib.org/), [GPAW LCAO](https://gpaw.readthedocs.io/documentation/lcao/lcao.html), [pymatgen](https://pymatgen.org/) | External runtime dependencies used to produce numerical results |
