# SPECTRA semiconductor research studio

Use the signed-in **Research studio** dashboard entry or open the standalone HTML in a modern browser. Both render the same React components. The offline build decompresses its own data in memory. Both versions load at most two datasets at a time for the active tab and release its decoded data on navigation. Returning to a tab reloads it from the service or the embedded archive. It does not require a key, a local server, a database or a cloud model. Download exports before switching tabs. Component-local state, including imported traces and reading lists, is transient.

## Materials research

Start with [Materials search](materials.md) to compare calculations across five historical archives and estimate binary phase fractions. Open an available cell in [Crystal structures](structures.md) to measure periodic contacts, modify a supercell or export a POSCAR. [Discovery](discovery.md) evaluates composition models, their coverage and how ranking changes on a broader population.

Use the **Research area** menu to jump between 23 areas. The arrow buttons
move the visible row of tools. Each area has a stable fragment, such as
`/dashboard/research#area=materials-search`. Back, Forward and reload restore
the area only. Export a study before switching. Query text, measurement
inputs, imported structures and session credentials stay out of the fragment.

| Question | Where to start | What to check |
| --- | --- | --- |
| Are two candidate structures the same? | [Materials search](materials.md) | Inspect source, normalization, periodic geometry and energy convention. The portable selection is smaller than the mounted indexes. |
| Does a calculated gap depend on sampling? | [Quantum simulation](quantum.md) | Compare three mesh changes, then switch to diamond. The small energy change can conceal a large gap change. |
| Which observations support a link? | [Knowledge graph](knowledge_graph.md) | Export the directed path, distinguish title mentions from curated links and inspect source identifiers. |
| Is a contrast change local? | [STEM microscopy](microscopy.md) | Compare windows inside the measured field and export calibrated coordinates, contrast and spatial frequencies. |
| Does the electrostatic solution converge? | [MOS capacitor](tcad.md) | Check charge, differential capacitance and residuals against the first integral. Inspect classical carrier limits before interpreting a curve. |
| Do the predictors transfer? | [Discovery](discovery.md) and [Models](lm_transfer.md) | Contrast the screened and broader populations. Keep gap ranking separate from energy prediction. |

For the **current** offline edition, use the repository source and the
verified atlas on this branch. The restore command below recovers an older,
pinned edition for reproducing its release.

```sh
python -m research.verify
python -m research.preview SPECTRA-Materials-Studio.html --esbuild "$(command -v esbuild)"
python -m research.tests.check_preview SPECTRA-Materials-Studio.html --release
python -m research.tests.test_navigation_browser /path/to/chromium SPECTRA-Materials-Studio.html
```

To compare the complete December 30 HTML file, including JavaScript,
styles and notices, run the following from the same release checkout.

```sh
python -m research.tests.check_preview SPECTRA-Materials-Studio.html --published
```

The [publication receipt](studio_release.json) records its exact byte count,
SHA-256 and tool versions. The full-file check also checks all embedded
data. For a custom build with another bundler version, use `--release`
alone to verify the input datasets and decoded values.

## Restore the database, models and offline Studio

The [complete archive](https://github.com/alovladi007/SPECTRA-Lab/tree/artifacts/semiconductor-discovery/artifacts) lives in this repository. From the code branch, run `python -m research.restore_assets` for all files, or select `database`, `model`, `small`, `indexes` or `studio`. On the complete archive branch, add `--offline` to restore from the checked-out parts. Use `python -m research.restore_assets --check` to verify a complete installation. The default output directory is `data-local`. The two base directories are `base-medium` and `base-small`. For the reproduction commands below you can use `root="$PWD/data-local"` and point the inference commands at the restored base directories.

### Estimate space and check interrupted transfers

```bash
python -m research.restore_assets --plan
python -m research.restore_assets model --plan --output data-local
```

The first command covers the whole archive. The second covers the 1.5B model. Both read local output files and verify SHA-256 values without creating directories, downloading data or contacting GitHub. They can take time when the output already includes large models.

A fresh full restore currently requires about 5.53 GB beyond the checkout, including the compressed database and the extracted SQLite index. Leave additional space for filesystem overhead. The JSON field `additional_bytes` counts file contents still needed after crediting verified files and the usable prefix of each partial transfer. `source_bytes` counts parts to read from a local checkout, Git objects or HTTPS. It can exceed the actual network transfer. The free space and shortfall fields refer to the filesystem containing the output directory or its closest existing parent.

| File state | What the next restore will do |
| --- | --- |
| verified | Reuse the file after checking its size and digest |
| assemble | Read the corresponding source parts |
| resume | Reuse consecutive verified parts and replace any incomplete or invalid tail |
| extract | Recover this database member from the verified archive |
| blocked | Stop at a conflicting destination. Choose a different `--output` to preserve both versions. |

A blocked plan lists the conflicts, leaves the totals for remaining work unset, and exits with code 1. Otherwise the plan is informational, including when space is short. Run the restore with the same selection and output directory, omitting `--plan`, once space is available. A valid extracted database can be reused without a second compressed copy.

### Verify the archived parts

The standard `python -m research.verify` check compares the recovery manifest with the required checkpoint files, training partitions, database members and standalone Studio. It checks source shard provenance, weight digests, part order and declared lengths without downloading anything. This tests the inventory. Run the audit below to check the actual bytes.

For a read-only check of the source archive, run `python -m research.restore_assets --audit --offline` from the complete checkout. This reads one part at a time and compares both individual parts and concatenated files with their pinned sizes and SHA-256 digests. No second copy or extraction is required. Omit `--offline` on the code branch to retrieve any missing parts from the pinned GitHub revision. A full audit can transfer about 4.6 GB. Use `model --audit` or another selection to limit the transfer. Use `--check` separately to check installed files, including the unpacked SQLite database.

### Verify the reconstructed PBE rows

```bash
python -m research.pbe_projections data-local/pbe/alexandria.sqlite
python -m research.verify --db data-local/pbe/alexandria.sqlite
```

The first command streams the SQLite rows in import order and recreates the exact 13-column CSV bytes used during assembly. It checks every shard and ordinal, compares the source table with the original import record, and verifies each CSV against the projection digest recorded in `research/alexandria.json`. All 58 digests matched in the restored snapshot, covering 5,777,914 rows and 620,423,061 CSV bytes. The command does not write CSV files. This verifies the scalar projection, including record locations. It does not reconstruct atomic geometries or the original compressed archives.

The second command includes the same row check and also verifies the database file digest, SQLite integrity, the archived file inventory and the released research artifacts. Keep the database immutable while either check is running.

### Verify compatibility after restoring an archive

The following commands use the standard library. The first reads the model configurations and first verified part of each weight file. It checks the complete declared tensor layout against the archived byte counts, including every query and value projection used by the three adapters. Omit `--offline` for a code-only checkout. It needs about 24 MB of source data. Run the full audit above to verify every weight byte. Use the separate inference checks in the model sections to test scores.

The second rebuilds both training indexes in temporary directories from the restored SQLite database. It compares the generated manifests and train, validation and test offsets with all eight archived digests. It independently checks per-task labels and membership against the database. The original files remain read-only.

```bash
python -m research.tests.check_adapter_shapes --offline
PYTHONPATH=.:services/analysis python -m research.tests.check_index_rebuild data-local/pbe/alexandria.sqlite
```

## Archive coverage and separate downloads

The [combined archive](https://github.com/alovladi007/SPECTRA-Lab/tree/artifacts/semiconductor-discovery)
contains the [phase training data](phase_inputs/README.md), runtime assets and
89 original files. The [originals verification](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50674788278)
reassembled and hashed each file in a fresh checkout. The [runtime verification](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50674491337)
checked 398 parts, reproduced the published phase fit byte for byte with single-threaded
BLAS and exercised thirteen Studio downloads.

Two upstream files are retrieved separately following the
[source and redistribution notes](#sources-and-redistribution).
Use Python 3.11 or later. Run the first command once with network access.
The second command only verifies the two local files. Use the same cache
directory when running the transfer and literature studies.

```sh
python3 -m research.restore_benchmarks data-local
python3 -m research.restore_benchmarks data-local --offline
```

| Cache file | Bytes | Study |
| --- | ---: | --- |
| matbench_expt_gap.json.gz | 37,200 | Matbench, 4,604 experimental gap records |
| dong.zip | 23,714,038 | Dong et al. literature database, including source text |

The [download check](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50675385865)
verified both original SHA-256 digests, the Matbench schema and the literature
ZIP integrity. The helper refuses to replace a conflicting local file.

The [Crossref manifest](crossref.json) records 72 original queries and response
hashes. The [frozen title index](../services/analysis/app/research/atlas/publications.json)
is included. The original HTTP response bodies were unavailable at archival time.
All 72 replayed requests returned different bytes. A metadata refresh is a new
observation and can change retrieval order and citation counts.

## Phase sensitivity and conflict prediction

Open **Phase sensitivity** to compare near-minimum PBE calculations across all 3,258,894 reduced compositions, inspect transitions as the energy window changes and export traceable evidence. **Conflict prediction** evaluates a fixed model on 1,957 held-out compositions with a passing minimum and nearby alternatives. The [study guide](phase_risk.md) includes the cohort definitions, SQL export, training method, test results and independent replay commands.

## Try the research tools

1. In **Crystal screen**, start with the close geometry filter. Select a match, inspect all three gap calculations and compare the two source hull fields with the reconstruction. Export the page with the screening bounds.
2. In **Hypotheses**, select ranks 1 and 5. Rotate the unit cell, compare the two starts, inspect the periodic vibration table, then export a POSCAR. The parent button exports the unsubstituted parent. For rank 1 the ionic slider selects a distinct geometry at every step. The validation panel identifies which geometry was used.
3. In **Transistors**, switch polarity and temperature and compare the low-current regions under two numerical conductances. In **Diodes**, change the forward current interval, check the four withheld intervals, and export an exploratory SPICE card. Data imports use terminal voltage and current in V and A.
4. In **Overlay**, download the explicitly simulated template. Supply local site measurements in its units and compare the raw map, spatial holdouts and sparse design. Neither this tool nor the diode reader uploads your file. Use the standalone edition for an isolated review.
5. In **Diffraction**, inspect a 70∶30 simulated GaN and AlN intensity mixture, change its offset, export the scan, and import a CSV from a compatible powder instrument. The matcher uses the same angular grid for both. Interpret the false matches below the plot before deciding what to measure next.
6. In **Models**, compare the given space group, two ways of averaging over alternatives and a separately trained composition-only ensemble. Open the DOI examples and compare their extracted gap values with the source papers.
7. In **SEM metrology**, compare the supplied grating images, toggle edges, change scale calibration and vary the end trimming. Import a local grating and export the crossings and residuals.
8. In **SKY130**, pick a device, inspect both sets of signed currents at matching voltages and compare the held-out residual against its prediction. Download original IDVG and IDVD files separately or import a matched pair.

In **Evidence**, search the findings, inspect the numerical sources and save records to an exportable review packet. Export it before opening a linked work area. The other work areas provide film design, a 2D interface builder, chronological yield review, a release audit, composition inference and DOI search. No research endpoint writes to a recipe, wafer record, job queue or instrument.

## Run against the existing services

Rebuild the web and analysis services from this branch using the repository quick start. A valid SPECTRA access token is required. The new API is under `/api/v1/research`. Its dependency is the existing current-user check. All authorized users see the same public atlas. This endpoint is unsuitable for customer-specific datasets. Keep tenant data in separate storage with its own access checks.

The checked-in atlas under `services/analysis/app/research/atlas` includes 58,546 PBE records with zero published hull, gap at least 0.1 eV and direct gap at least the fundamental gap. It also contains the 4,646 links, study outputs and all supporting data used by the offline UI. PBE 2025.07.02 is pinned throughout. A calculation row represents a structure. Different structures can share a formula.

The optional **SPECTRA-Alexandria-PBE.tar.xz** contains the full indexed scalar projection, 5,777,914 rows over 58 verified archives. It omits original tensors, electron densities and atomic structures. The per-row source position is sufficient to fetch a selected source geometry. Source ordinals are zero-based. Index units and hashes are also included in the archive.

```bash
python -m research.restore_assets database
(cd data-local/pbe && sha256sum -c SHA256SUMS)
python -m research.verify --db data-local/pbe/alexandria.sqlite
export ALEXANDRIA_HOST_FILE="$PWD/data-local/pbe/alexandria.sqlite"
docker compose -f docker-compose.yml -f research/compose.index.yml up -d --build
```

The signed-in Studio enables the full-index collection after the service matches the database SHA-256, opens SQLite read-only, checks the projection columns, matches the ordered metadata for all 58 source shards and counts 5,777,914 rows. A missing configuration keeps portable mode available. An invalid mount returns HTTP 503 on the status check and Studio displays a notice. The service caches successful checks by file identity and timestamps. Use `python -m research.verify --db PATH` to recheck release integrity and row projections separately.

Mounted screen, record and family responses carry the archive filename, SHA-256, shard and zero-based ordinal from the mounted index. Missing source metadata, malformed digests or out-of-range positions return HTTP 503 so a partial family cannot be mistaken for a complete one. Full-index exports retain each row’s source fields and avoid attributing a locally mounted index to the portable manifest.

To test the authenticated service without starting Next.js, run `PYTHONPATH=.:services/analysis python research/tests/check_mounted_studio.py data-local/pbe/alexandria.sqlite` in the analysis environment. It uses a temporary local viewer, checks anonymous and refresh-token rejection, and reconciles two result pages and sampled families to the repository source manifest.

Append `--parity` with Node.js 22.18+ to cross-check the portable projection against the pinned SQLite release. The test runs the actual TypeScript selector on the authenticated atlas, verifies all 11 fields of every on-hull calculation against a sequential database scan, and walks the corresponding API pages with a temporary viewer. It tests element tokens (C and Cl), space groups, exact band-gap bounds, a direct-gap boundary and an empty result. The whole-projection pass uses the broader API bounds to include gaps above the interactive slider range. The two views can order equal gaps differently. The verifier checks portable release order and the API’s direct-gap and row ID tie breaks separately. Anonymous and refresh-only requests must return HTTP 401 for both the atlas and screen.

For a browser check, install Playwright for Python and the web dependencies. Append `--browser /path/to/chromium --esbuild apps/web/node_modules/.bin/esbuild` to the same command. It bundles the dashboard research page, starts a temporary loopback API and verifies the viewer header and seven JSON downloads across Crystal screen, Yield review, Models and Overlay. One test follows a parenthesized source formula from the screening list into the candidate export and checks both the reduced composition and space group. The separate `smoke_studio.py` live check includes the Next.js shell and proxy.

To include the Next.js GET and POST handlers in the loopback test, append `--proxy` alongside the two browser options. With the locked web dependencies installed, Node constructs NextRequest objects and forwards browser calls through the repository API route to the authenticated research router. This checks request bodies, authorization and downloads independently of the full dashboard shell.

For a separate run comparing shared downloads, append `--compare-preview SPECTRA.html` to the browser command with a trusted local preview built from the same checkout. This option runs the full shared workflow in place of the focused browser studies. It verifies all atlas blocks, opens the file and the loopback dashboard in separate browser sessions, then compares action labels, filenames, sizes and SHA-256 digests in order. Full-index pages, the mounted family export and a service-only SKY130 example are checked separately. The harness uses temporary local viewer credentials. Only the loopback origin receives those credentials.

For native execution set `SPECTRA_ALEXANDRIA_DB` to the absolute SQLite path before starting the analysis service. Keep the file immutable while the service runs. The manifest pins the exact distributed file. SQLite builds with different library versions can produce bytewise different databases. Check rebuilt indexes against source hashes, row counts and reference queries in a separate checkout. Stop services before replacing an index.

| Method | Research path | Purpose |
| --- | --- | --- |
| GET | `/status` | Whether the mounted index matches the release catalog and row count |
| GET | `/atlas/{key}` | Fetch a named artifact from the allowlist |
| POST | `/screen` | Bounded scalar query with optional exact element and space group |
| GET | `/record/{id}` | Return the matching record with upstream file name and SHA-256 |
| GET | `/record/{id}/family` | Return all calculations at the same reduced composition, ordered by formation energy and ID. Requires the full index. Groups above 4,096 records return HTTP 413. |

Use eV for gaps and direct margin, eV/atom for maximum hull. The UI converts meV to eV. The screening endpoint allows up to 200 records per call and an offset up to 10,000. A five-second SQLite execution budget bounds broad queries. Use a local analysis job for scans of the entire database. To retrieve a structure using the index in data-local, run the following command from the repository root.

```bash
python -m research.extract data-local/pbe agm003195681 > POSCAR
```

The extraction verifies the requested source archive, row position, material ID and fully occupied sites before writing a structure. A source archive will be downloaded if absent.

## Verify the shipped artifacts

Run these commands from the repository root. Standard Python 3.12 suffices for the first command. For the web build install the project's locked dependencies in apps/web. Use Node 22.18+ with TypeScript stripping and an esbuild executable. The optional NGSPICE environment variable should name an absolute executable path. Tests that use Python scientific packages require the separate regeneration environment. The live browser test also needs the normal analysis service dependencies, a Chromium installation and a local test checkout. It launches loopback processes with an ephemeral user, JWT key and temporary SQLite login database.

```bash
python -m research.verify
(cd apps/web && npm ci && npm run typecheck)
for f in research/tests/test_*.mjs; do node --experimental-strip-types "$f"; done
node --experimental-strip-types research/tests/check_film_process.mjs
NGSPICE="$(command -v ngspice)" node --experimental-strip-types research/tests/test_junction.mjs
python -m research.preview SPECTRA-Studio.html --esbuild "$(command -v esbuild)"
export PYTHONPATH="$PWD:$PWD/services/analysis:$PWD/services/shared"
python -m pytest -q -o addopts='' services/analysis/tests/unit research/tests
python research/tests/smoke_studio.py SPECTRA-Studio.html --browser "$(command -v chromium)" --db data-local/pbe/alexandria.sqlite
```

Add `--replay-reports` to the smoke test to independently recompute 35 numerical downloads with NumPy and Pillow. After closing the browser, the test checks the captured bytes for paired and on-hull pages, cohorts, companion tables and cutoff studies. It also verifies the wafer audit, split comparisons, geometry and confirmations against the actual downloaded plans. It checks the SEM sweep, calibration and local-image report against the original bitmaps. Temporary local copies are removed after replay. The mounted-only pages are covered by the separate full-index tests.

The preview check below uses `--release` to verify the set of atlas inputs and each source SHA-256 in `research/release.json` before comparing decoded data. The browser download comparison enables this check automatically. For an intentionally modified local dataset, run `check_preview` without that flag to compare the build with the local files. These checks cover the data only. Use a trusted Studio build when running the browser tests.

For the smaller portable build, append `--compact` to the preview command. This preserves the same data and controls. Python uses LZMA for each block and embeds the bundled MIT-licensed decoder only in this file. The default preview continues to use native gzip streams. Run `python -m research.tests.check_preview SPECTRA-Studio.html` to compare every block to the source release. Compact verification runs both Python and Node decoders. The production dashboard keeps using the authenticated service.

Omit `--db` for the offline browser test alone. Omit `--browser` to use Playwright's installed Chromium. For a test with real PostgreSQL, LIMS, analysis and simulated process control, add `--stack` to the browser command. Install each service's dependencies and provide PostgreSQL tools or pgserver 0.1.4. Run as a non-root user. The reference browser environment paired Playwright 1.53 with Chromium 138. Add `--live-only` to skip the standalone test. The live test requires no existing production credentials. It checks anonymous and refresh-token rejection, reads an authenticated source record, exercises the portal and invokes pagination. Use `--record` on the verifier only when deliberately establishing a newly reviewed release. Rehashing modified files is not validation.

### Reproduce the archived Studio byte for byte

Use the locked web dependencies and esbuild **0.25.12** for the compact release referenced by `research/asset_manifest.json`. The minifier version changes the emitted JavaScript. For example, 0.28.2 reproduced all 50 data blocks but produced a different executable bundle. The following check uses a new output directory and leaves the archive untouched.

```bash
build=$(mktemp -d)
npm install --prefix "$build/tools" --no-audit --no-fund --save-exact esbuild@0.25.12
python -m research.preview "$build/SPECTRA-Studio.html" --compact \
  --esbuild "$build/tools/node_modules/.bin/esbuild"
python -m research.tests.check_preview "$build/SPECTRA-Studio.html" --release
python -m research.restore_assets studio --check --output "$build"
```

The first check decodes every data block in Python and Node. The last command compares the complete HTML size and SHA-256 with the local manifest, including the application, styles and notices. It makes no download. A source change after an archive snapshot can legitimately change this digest. Use the corresponding research revision to reproduce that snapshot.

## Reproduce the computations

The service does not require PyTorch, GPAW or ngspice to serve the released results. Use a dedicated CPU environment for regeneration. Install the appropriate PyTorch build and `python -m pip install -r research/requirements.txt`. The pinned Python versions describe the recorded environment. GPAW also requires compatible PAW setups, localized basis files, libxc and numerical libraries. The reference jobs used GPAW 25.7.0, gpaw-data 1.2.1 and libxc 5.2.3. Regeneration can require substantial disk, memory and CPU time. Run stages sequentially on smaller hosts. Use an empty cache for new inputs or dependency versions. Caches are trusted local intermediates.

```bash
bash research/reproduce.sh /absolute/path/to/cache index
```

Use the same directory with the next stage name. Reproduction writes generated results into the checkout. Preserve the released manifest and compare outputs in a separate worktree.

### Check existing study checkpoints

The [study ZIP](https://github.com/alovladi007/SPECTRA-Lab/raw/0aec15255eff8c3125b8c4ce77a7affc2a19aa0e/artifacts/studies/SPECTRA-Study-Checkpoints.zip) contains 336 original checkpoint files, two control reports and 27 earlier trials in a separate directory. It is an optional supplement to the main restore. See the [file guide and extraction instructions](https://github.com/alovladi007/SPECTRA-Lab/blob/0aec15255eff8c3125b8c4ce77a7affc2a19aa0e/artifacts/studies/README.md).

Run `python -m research.tests.check_study_archive` to verify the ZIP without installing it. The command uses the local archive first, otherwise it reads about 2.58 MB from the pinned Git revision. Add `--offline` to prohibit downloads. Use `--source PATH` to select another archive checkout. It checks the outer digest and all 366 internal checksums, compares the symmetry fit and both control rankings with the source files, then verifies the three studies below in a temporary directory. It does not train models or rerun the optical simulations.

Run any subset of these checks from the repository root. They use the Python standard library and leave both the atlas and the cache unchanged.

```bash
python -m research.checkpoints --family-study data-local/family-study \
  --feedback data-local/feedback --overlay data-local/overlay
```

The checker compares the final composition cursor and count arrays, reconstructs the chronological UCI row order and all daily ranks for 213 fits, and compares the 24 simulation batches with all 648 frozen summaries. Missing or changed checkpoints cause a nonzero exit. For a partial wafer run it reports the matched count and missing batch names. These checks establish agreement with the release. To independently regenerate results, run the stages below in an isolated checkout with a new cache.

### Resume the 4,096-seed wafer comparison

From the repository root with Node.js 22.18 or later, run the following command. The two directories may be empty for a fresh run.

```bash
node research/tests/replay_wafer.mjs data-local/overlay data-local/overlay-seeds
```

The launcher runs the original calculation in a temporary directory. It checks the study against the release manifest, the historical engine against the published engine hash, and the driver against the original checkpoint producer hash. The two byte-exact snapshots in `research/tests/wafer_release/` are replay fixtures. Keep both unchanged. Studio continues to use the current numerical module. Existing checkpoints from the original driver can be resumed without rewriting them. The test for this command also generates a fresh 128-seed block of 3,456 fits and checks reuse after an interrupted run.

The first directory holds original trial batches. The verifier compares each available batch with the release and regenerates only missing batches. It never writes the original trials or the atlas. For each missing combination of model order, robust fit and simulated field, it checkpoints paired RMS and peak errors for all 27 designs every 128 seeds in the second directory. Restart the same command to resume. Each block binds the study metadata, code hashes, fit settings, starting offset and values to a checksum. Use a new seed directory after changing the driver.

The final comparison requires exact agreement on all 648 rows, including paired changes, Monte Carlo standard errors, win and tie counts, and worst seeds. The report separates rows checked from existing summaries from rows reconstructed from individual seeds. The Python checkpoint command above checks only original trial files. Run `node research/tests/test_wafer_resume.mjs` for fast cache integrity tests.

### Reproduction stages

| Stage | Prerequisite | Work |
| --- | --- | --- |
| index | Network and disk for the full release | Verify compressed and projected hashes and assemble the read-only index |
| families | restored SQLite index | Compare gap ranges by formation energy, composition and space group |
| family-sensitivity | restored SQLite index and Node.js 22.18+ | Recompute and compare all 180 sampling-intensity results with the CSV and Studio |
| overlay-study | Node.js 22.18+ | Compare three sampling plans on paired simulated fields and replay extreme cases |
| coating-grid | released optics.json and a C99 compiler | Exhaustive tolerance search across all 20 material orders |
| daily-inspection | research/secom/secom.zip | Resample historical days, refit, archive ranks and reconcile review queues |
| catalog | index | Fetch JARVIS and SECOM, audit, solve hulls, build the 2D and yield sets, verify matched geometries |
| sky-guard | bundled SKY130 pairs and original held-out study | Estimate agreement across other layouts and replay amplitude limits |
| symmetry | restored SQLite index and ensemble | Train the relative symmetry ranker and resample chemical systems |
| ensemble | catalog | Fit three networks, export to the browser, evaluate by chemical system, propose substitutions |
| candidates | ensemble | Retrieve selected parents, relax two starts, compute Γ and eight-point phonon screens |
| competition | candidates | Select competing phases by linear programming, retrieve and independently relax each phase |
| dft | competition and GPAW | Calculate electronic structure and ionic trajectory |
| instructions | index | Build and audit a question for each calculation |
| contrast | index | Prepare paired unit questions and independently grade the full test partition |
| languages | index | Verify public base checkpoints, train both adapters and export paired comparisons |
| screening | restored SQLite index and both archived test CSVs | Recreate the matched shortlists for the Models panel |
| sky130 | Git and Node | Pair 1,036 IC-CAP files and validate the terminal reconstruction on every device |
| sem | Python and Node | Verify original bitmaps and audit 48 combinations of threshold and pooling |
| measured | ensemble and diffraction | Stream the opXRD archive, simulate structures and benchmark missing references |
| title-router | frozen publications.json | Fit the full-title classifier and run fixed-length masking controls |
| topics | titles | Fit and evaluate the title adapter using calendar splits |
| devices | ngspice 44.2 | Run the signed GF180MCU comparison, including the duplicate baseline |
| junction | Git | Check six source CSVs and independently fit the forward traces with SciPy |
| diffraction | Python and Node | Recompute powder patterns, stream noisy simulated scans and benchmark the browser solver |
| evidence | All atlas stages and the 1.5B checkpoint | Recompute answers and evaluate the constrained router |
| films | Git | Retrieve optical data, optimize ordered film pairs and sample fabrication deviations |
| titles | Crossref access | Refresh title metadata and refit the latent index. Live results and citation counts can change |

The numerical jobs use deterministic seeds where applicable. Basis libraries, CPU instructions, threading, software versions and changing metadata can affect results. Do not feed a changed source into a released model without review.

## Model cards

### Crystal filter counts and complete exports

In **Crystal screen**, open **How the filters affected this collection**. The counts follow the order in the table. Each calculation leaves the cohort only on its first failed criterion. A different filter order can change those intermediate counts. The composition count uses the reduced composition field, so several calculations can count as one composition.

**Export all matches** includes every result in the selected bundled collection, even beyond the current page. It also supports empty selections. **Export page** includes up to 30 rows and records a zero-based page number, offset and a flag for additional results. The mounted index retains its existing authenticated page limits. The full database menu does not expose a bulk export. Each mounted row carries its source archive and checksum.

**Reopen and verify a saved screen** accepts a Studio page, complete cohort or sensitivity JSON up to 24 MiB. For the paired and on-hull collections, Studio reruns the filters on the embedded records. It checks the manifest identifier, units, first-exclusion counts, ordered results and any saved one-step sensitivity analysis before applying the settings. Empty cohorts reopen too. A complete export opens on the first page. A page export returns to its original position.

For a full-index page, open the file in a signed-in session with the index mounted. Studio sends the validated scalar filters, limit and offset to the existing screen endpoint. It compares the returned records, including archive names and hashes, before replacing the current view. A changed file or an unavailable release leaves the current selection intact. Run `node research/tests/test_screen_archive.mjs` for regression checks. Use the Python verifier below to check the pinned database file itself.

**All matches CSV** saves one row per matching calculation for a bundled collection in the same order as **Export all matches**. An empty result still includes a header. For the full index use **Page CSV** with **Export page**. Those two downloads share the same page limits. Keep the JSON for the filters, licensing, source information and any sensitivity analysis.

The CSV includes the zero-based shard and ordinal. Bundled rows repeat the manifest identifier. Mounted rows use the archive filename and SHA-256. Blank numeric fields indicate missing values. The paired CSV also contains the JARVIS identifier, OptB88vdW and mBJ gaps, prior and current reported hull fields, reconstructed hull energy, geometry class, volume ratio and a JSON array of mixture components. As in the release audit, the reported hull fields are interpreted as eV/atom. Different databases and releases can use different reference phases.

Python replay enforces the Studio slider increments of 50 meV for band gaps, 5 meV for the direct margin and 5 meV/atom for the hull cutoff. It checks both source labels when either is present. Minimal numerical test inputs without either label remain supported. The file readers reject duplicate JSON keys and non-finite numbers, including in local cohort receipts and saved sensitivity results.

Check both files together. The verifier recomputes the JSON selection before comparing CSV headers, ordered values, missing data and source positions. It accepts equivalent decimal formatting. Byte identity of a reformatted CSV is a separate question.

```bash
python -m research.replay_screen SPECTRA-screen-cohort.json --csv SPECTRA-screen-cohort.csv
python -m research.replay_screen SPECTRA-screen.json --csv SPECTRA-screen.csv --db data-local/pbe/alexandria.sqlite
```

The default close-geometry comparison starts with 4,646 pairs. After geometry, three-gap bounds, both hull checks and the direct gap margin, 537 calculations remain across 527 reduced compositions. The on-hull screen starts with 58,546 PBE calculations and retains 22,435 across 22,425 compositions at the default bounds. Run `node research/tests/test_crystal_selection.mjs` to reproduce selection checks.

To check a page or full portable cohort independently, run the corresponding command from the repository root.

```bash
python -m research.replay_screen SPECTRA-screen-cohort.json
python -m research.replay_screen SPECTRA-screen.json
python -m research.replay_screen SPECTRA-screen.json --db data-local/pbe/alexandria.sqlite
```

Use the last command for a mounted page. It checks the SQLite file against the pinned release before using a read-only connection. Bundled exports use the local atlas, check the source manifest identifier and recompute the filter audit. Both paths check ordered records, pagination and continuation. This tests reproducibility under the supplied filters. It cannot authenticate the author or prove that the filters, attribution or local source files have never changed.

### Check how a single slider step affects the results

In **Crystal screen**, open **How sensitive is this screen to the cutoffs?** and select **Compare one-step changes**. Each row moves one slider up or down by one allowed tick. The gap limits move by 0.05 eV, the direct margin by 5 meV and the maximum hull by 5 meV/atom. A step outside the allowed range or across the other gap bound is skipped. The on-hull collection keeps its fixed zero hull limit. Geometry, search, element and space group stay fixed.

**Export sensitivity** saves the complete baseline selection, the changed counts and the sorted Alexandria IDs of the calculations that pass every check. Verify the JSON with `python -m research.replay_screen SPECTRA-screen-sensitivity.json`. Each distinct composition counted in the intersection must have at least one individual calculation that passed all settings. Different polymorphs passing different checks do not qualify. The union includes the baseline and each single-step screen. It excludes candidates that require relaxing two cutoffs at once.

For **Full PBE database**, use the exported page and a local release copy. The command below checks the release SHA-256 and the page, then streams candidate rows in composition order. The local report contains counts and source hashes. It omits individual IDs. Use a fresh filename for the first command.

```bash
python -m research.screen_sensitivity SPECTRA-screen.json data-local/pbe/alexandria.sqlite > sensitivity.json
python -m research.screen_sensitivity SPECTRA-screen.json data-local/pbe/alexandria.sqlite --verify sensitivity.json
```

| Default screen | Single-step changes | Baseline calculations | Pass all | Pass at least one | Compositions passing all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Close pairs | 8 | 537 | 494 | 580 | 484 |
| On-hull | 6 | 22,435 | 21,059 | 23,848 | 21,051 |
| Full PBE | 8 | 115,590 | 103,139 | 127,956 | 82,562 |

The default full screen uses 0.5–3 eV, a 50 meV direct margin and a 50 meV/atom hull ceiling. Lowering the hull ceiling to 45 meV/atom removes 5,312 calculations. Raising it to 55 adds 4,923. These numbers measure dependence on chosen cutoffs within this calculation release. They provide no experimental confidence interval or evidence of synthesizability.

### Reproduce the entire authenticated selection locally

Select **Full PBE database** in Crystal screen and use **Export page** on any nonempty page. Keep that original JSON. If you also have the restored SQLite release, the following commands expand the page locally and verify the result. Supply a new directory on the first invocation. No service credentials are needed to read your local copy.

```bash
python -m research.screen_cohort SPECTRA-screen.json data-local/pbe/alexandria.sqlite cohort
python -m research.screen_cohort SPECTRA-screen.json data-local/pbe/alexandria.sqlite cohort --verify
```

The export includes earlier and later matches, even beyond the interactive offset limit. It does not request any additional pages from the service. It checks the pinned database hash and saved page, verifies shard metadata and source ordinals for each match, and counts distinct compositions with a temporary SQLite table. Allow space for the CSV and temporary data. The command refuses to overwrite an existing directory. Use a local immutable copy throughout.

- `calculations.csv` uses UTF-8, LF endings and a header. The order is ascending gap, hull, direct gap and SQLite row ID. Formation energy is blank when missing. Shards and ordinals start at zero. The final checksum column identifies each row’s upstream source archive.
- `receipt.json` records the original page hash, database and catalog hashes, filters, units, row count, distinct composition count, counts by shard, missing formation energies and the complete CSV hash. Keep the receipt with both the input and output. Verification checks the saved bytes, repeats the full query and compares the regenerated receipt. A matching receipt establishes reproducibility against the local release, without proving authorship or the time of collection.

At Studio defaults (0.5–3 eV, direct gap margin 0.05 eV, maximum hull energy 0.05 eV/atom, no element or space group filter), the released index yields 115,590 calculations across 92,208 compositions and all 58 shards. One formation energy is missing. The filters here allow positive hull energies. The bundled on-hull collection requires zero.

The frozen population summary records 115,560 for `direct_window`. Its original subtraction test excluded 30 of the 59 calculations whose gap difference is exactly 0.0500 eV in the reported decimals. The binary subtraction error at these 30 records ranges from 4.16 × 10⁻¹⁷ to 2.64 × 10⁻¹⁶ eV. Current Studio queries, cohort exports and future catalog builds include the boundary with a 10⁻¹⁰ eV comparison tolerance. The archived payload is unchanged.

The mounted `--parity` check reproduces this count with decimal arithmetic and queries all 30 affected IDs through the signed-in route at 45 and 50 meV. It also checks the uniqueness and projected fields of each of the 4,646 PBE matches to the bundled crosswalk. The geometry labels comprise 3,789 close, 646 relaxed and 211 unresolved pairs. These checks use the released JARVIS labels. Repeating structure matching requires the original structures and the separate geometry workflow.

Run `python -m unittest research.tests.test_screen_cohort` for fast checks. To verify a second page from an authenticated test viewer, run `PYTHONPATH=.:services/analysis python research/tests/check_mounted_studio.py data-local/pbe/alexandria.sqlite --cohort`. The test checks all 21,329,467 CSV bytes against the regression digest, verifies the output again and tests corruption beyond the anchor page.

### Alternative structures at fixed composition

Group the released Alexandria PBE calculations by their sorted integer element ratios reduced to lowest terms. Display formulas can differ at the same composition. For each group, subtract the lowest reported formation energy per atom from every reported value. This is a within-composition difference. The published energy above hull measures a different quantity involving competing compositions. No phase stability or thermal probability is inferred from the energy window.

The families stage reads the SQLite file in immutable mode. It exports all calculations of compositions represented by the paired links, including alternatives outside the original gap and hull filters. A second pass streams the complete index in reduced composition order. Every 10,000 complete compositions it saves the cumulative counts and last key to an atomic checkpoint. A restart requires the same database, link file, program and thresholds. Run `bash research/reproduce.sh data-local families` after restoring the index.

For each inclusive window from 0 to 200 meV/atom, count a composition as comparable if at least two calculations have both a gap and a formation energy in range. A reported formation energy still anchors the minimum if the corresponding gap is missing. Each comparable composition counts once. The spread is the largest minus the smallest fundamental PBE gap. The within-group test asks whether any two calculations sharing a valid space-group number meet the spread threshold. Repeated calculations need not correspond to distinct polymorphs, and a shared space-group number does not imply identical atomic coordinates. A separate count records families spanning the 0.1 eV cutoff, with the upper side including equality. Compare the linked subset to the full archive to see the effect of selecting compositions through cross-database links.

Use the space-group selector to restrict search results to a single group (1–230). In the portable on-hull collection, exported screen bounds always specify zero hull distance. The population study stays independent of those search filters. Choose an element count, spread threshold and energy window to rank qualifying linked compositions. The study export includes the ranked list and every calculation for the selected example, including any outside the window, with source shard and row numbers.

Choose **Compare gaps within the same space group** to rank each linked composition by its largest spread within a single group. The minimum formation energy still comes from the whole composition. Tied spreads within 10⁻¹² eV favor the smaller group number. The table identifies the low and high endpoints. The export includes both Alexandria IDs and the winning group for each ranked composition. At 50 meV/atom and a 0.5 eV threshold, 107 of the 956 qualifying linked compositions meet the threshold within a single group.

At 50 meV/atom, 17,911 of 465,022 comparable compositions have a gap spread of at least 0.5 eV (3.85%). That includes 3,035 where the spread occurs within one space group. For the subset linked to JARVIS, 956 of 2,465 meet the same threshold (38.78%). This comparison is sensitive to the original selection criteria. Requiring at least one gap of 0.1 eV or more changes the denominators to 73,923 and 2,429. The corresponding fractions are 24.23% and 39.36%. Neither fraction estimates experimental reproducibility.

**Linked versus unlinked compositions** subtracts linked counts from the full release before comparing cohorts. Both standardized shares use the pooled distribution of eligible compositions across element-count groups with coverage on both sides. Empty groups carry no weight. When there is no common support the difference is unavailable. The export retains the exact counts, weights, exclusions and rates as fractions. The within-group option changes the numerator to compositions meeting the spread threshold within at least one space group.

At 50 meV/atom and a 0.5 eV spread, 956 of 2,465 linked and 16,955 of 462,557 unlinked compositions qualify. Standardizing for element count gives 34.64% versus 3.66%, a difference of 30.97 percentage points before rounding. Requiring a gap of at least 0.1 eV in each eligible composition changes this difference to 5.21 points. This sensitivity reflects the selection of the comparison population. Other differences in composition, screening criteria and calculation coverage remain. Run `node research/tests/test_disjoint.mjs` to reconcile all 1,080 settings.

### Does the number of calculations explain the gap-spread difference?

A composition with more eligible calculations has more opportunities to show a large gap spread. The [sampling-intensity report](family_sensitivity.csv) compares the linked and unlinked cohorts across all nine formation-energy windows, five spread thresholds, two eligibility rules and two space-group settings in Crystal screen.

For each composition, count every calculation with a reported gap and formation energy inside the window. Repeated structures count toward this number. For the within-group outcome, use the same eligibility count and require both endpoints to share a valid space group. Each composition still contributes one vote.

Read the three difference columns from left to right. All differences are linked minus unlinked, in percentage points.

1. `element_only_pp` reproduces the Studio comparison using the element bins 1, 2, 3, 4 and 5+.
2. `retained_element_only_pp` repeats that calculation after excluding combinations of element bin and exact calculation count without enough compositions in both cohorts.
3. `matched_difference_pp` uses those same retained compositions and weights each joint stratum by its share of the pooled retained population. A blank indicates no common support.

At 50 meV/atom and a 0.5 eV spread, requiring at least one gap ≥0.1 eV gives the following results. The 60 shared strata retain 2,411 of 2,429 linked and 70,899 of 71,494 unlinked compositions.

| Outcome | Element bins | Retained, element bins | Retained, both factors |
| --- | ---: | ---: | ---: |
| Any space groups | +5.21 | +5.44 | +1.45 |
| Within one space group | −1.97 | −1.77 | −2.88 |

The fully matched any-group rates are 25.44% and 23.99%. Sparse strata can have large weights. Requiring 20 compositions per cohort per stratum reduces the difference to +0.20 points and retains 2,202 linked and 61,178 unlinked compositions. This sensitivity cannot establish causation, eliminate chemistry differences or identify distinct polymorphs.

Run the first command to verify the frozen report without writing to the atlas. The second exports all stratum sizes and event counts for the 20-composition sensitivity check. It refuses to replace an existing output file. The independent SQLite scan checks the release digest, uses temporary disk space for sorting and reconciles the counts with the frozen study before reporting.

```bash
bash research/reproduce.sh data-local family-sensitivity
python -m research.family_sensitivity data-local/pbe/alexandria.sqlite \
  --window 50 --spread 0.5 --minimum 20 --strata --output matched-strata.csv
```

### Fixed audit on a measured wafer

In **Overlay**, choose **Run fixed audit** to compare all three sampling plans and every feasible study budget on the same measured marks. The ordinary unsampled RMS changes its test set as the budget changes. The fixed audit reserves approximately one fifth of the marks in each of six angular sectors before any plan selects sites. It orders sites by x and then y, shuffles within each sector using the chosen seed and reserves at least one mark per sector. The pool stays in coordinate order to resolve design ties consistently under CSV row permutations. All fits exclude the reserved marks.

The error table uses the measured vector minus the prediction at each reserved site. The signed means show directional bias. The sector with the largest RMS can have few sites, so examine its count. The five splits can overlap and share measurement noise. Confirm a selected plan on later wafers. The separate fixed audit JSON contains the current wafer, indices, coefficients, every reserved residual and sector summaries. Local measurements stay out of the simulated study export.

Run `node research/tests/test_wafer_audit.mjs` for the independent polynomial, holdout isolation, CSV permutation, geometry and budget checks.

Open **Compare all five audit splits** for the selected mark count. The table reports the mean, range and number of splits attaining the lowest error for each plan. Changing the metric updates all five columns. Each tied minimum counts for every tied plan. The splits reuse one wafer. Overlap counts indicate the number of shared reserved marks, and the mean weights each split equally. The JSON download contains all measured rows, the five sets of audit indices, a symmetric overlap matrix, all 15 fits and their residuals. Opening the comparison leaves the locked plan unchanged. Run `node research/tests/test_wafer_splits.mjs` for numerical and permutation checks.

Replay the comparison with `python -m research.replay_wafer_splits SPECTRA-wafer-splits.json`. This verifies the split sequence and common model settings, reconstructs all 15 designs, evaluates the fits with NumPy and checks overlap, means, extrema and tied minimum counts. The example wafer has 138 unique reserved positions, with 6 to 11 in common per pair of splits. Run `python -m unittest research.tests.test_split_replay` to test all three metrics, exact ties and changed exports.

To independently reconstruct every budget and plan from the reference wafer, run the following with NumPy installed. Export the audit with the same budget that you lock for later measurements. Omit the optional confirmation argument to check only the reference.

```bash
python -m research.replay_fixed_audit SPECTRA-fixed-wafer-audit.json --confirmation SPECTRA-wafer-confirmation.json
python -m unittest research.tests.test_fixed_audit_replay
```

The checker regenerates the split using integer arithmetic. At each information step it recomputes the regularized information matrix and evaluates gains by Cholesky factorization. Gains within 1e-6 relative or 1e-7 absolute tolerance of the maximum allow for numerical ties. Coverage steps require the first farthest site in coordinate order. Each shorter design must be a prefix of the longest one. The checker recomputes every fit and reserved score and, if supplied, checks the confirmation against the reference measurements, split, model, selected budget and coefficients. Matching exports establish internal consistency. They cannot prove collection time or independence.

### Confirmation on later wafers

In **Overlay**, run the fixed audit and select a budget. Under **Confirm a plan on later wafers**, choose a strategy and a positive RMS limit in nanometres before locking the plan. Export the required positions. The roles identify which marks will be used to fit the model and which marks must remain reserved for evaluation. Keep wafer diameter, origin, orientation and units consistent across files. The example wafer offers eight additional simulations with seeds 414–421.

**Export locked plan** saves the full reference wafer with its model, split, strategy, fit and reserved sites, coefficients and refit limit. Keep that JSON private. Record the displayed SHA-256 independently before collecting the later wafers. A hash links exact files. It cannot identify the operator or establish when a decision was made.

In another session use **Overlay → Distortion model → Open locked plan**. Opening a valid file replaces the current analysis and clears the later batch. Studio reconstructs the design from the full reference and requires the original export including its formatting and fitted values. Keep the original file unchanged. Numerical differences between browser engines can prevent exact restoration. Confirm that the displayed hash matches the one recorded earlier, especially for the chosen limit and unused reference measurements. Those settings can change without altering the fitted model.

With NumPy installed, verify the reference before collection and later check the linked confirmation.

```bash
python -m research.replay_wafer_plan SPECTRA-wafer-plan.json
python -m research.replay_wafer_plan SPECTRA-wafer-plan.json --confirmation SPECTRA-wafer-confirmation.json
```

Append `--sha256` followed by the independently recorded digest to check the original file identity. The verifier reconstructs the split and selection, checks the frozen fit and, for a linked confirmation, checks all later fits and signed errors. Linked verification requires Web Crypto at the time of confirmation. An earlier unlinked export remains compatible with the separate replay command below.

Select 1–32 later CSV files with the same four columns as the reference (`x_mm,y_mm,dx_nm,dy_nm`), 24–1,500 unique marks per file and up to 300 kB each. The browser matches numeric positions exactly, in any row order. Include all required positions. Extra marks do not affect the results. Missing or repeated positions and exact repeats of the complete required measurement vectors invalidate the batch. These checks cannot establish that files are independent wafers.

The frozen score applies the reference coefficients to the later wafer. The refit score estimates new coefficients on that wafer’s locked training sites. Both use the same reserved marks and include measurement noise. A negative change means the refit reduced RMS. The inclusive limit applies to each refit RMS. Each wafer has equal weight in the mean change. Select a wafer number to inspect all six sectors. Treat results as exploratory if you change a plan after looking at the later wafers.

The confirmation JSON includes the fitted coefficients, settings, required measurements and signed residuals. File names and unused measurements are excluded. Changing the reference, model, split or selected budget clears the batch. Export before switching tabs. The standalone archive in the asset manifest is a frozen release. Rebuild from this branch to use the new controls.

For two or more later wafers, **Compare residuals at the same marks across wafers** ranks the ten largest errors for either the frozen or refitted model. Each mean vector averages the signed x and y errors at one reserved position. Variation is the root mean square distance from that mean vector, with the number of later wafers as the denominator. At each position, squared total RMS equals squared mean vector length plus squared variation. The same identity holds when pooling all positions with equal weight.

The confirmation JSON includes every reserved location for both models under `siteResiduals`. Its value is null for one wafer. Replay checks the table against newly fitted residuals and accepts earlier reports without this field. Run `node research/tests/test_wafer_residuals.mjs` for translation, localization and alignment checks. A consistent offset in this batch can arise from the wafer, tool, alignment or model. Attribution needs separate measurements.

Run `node research/tests/test_wafer_confirmation.mjs` to check known translations, reserved-site perturbations, row permutations, duplicate rejection, 200 and 300 mm wafers and the batch limit.

To recompute the exported fits and audit errors with a second solver, run `python -m research.replay_wafer_confirmation SPECTRA-wafer-confirmation.json` with NumPy installed. The independent implementation uses least squares on the weighted matrix, verifies the reference and each later fit, checks sector labels and reproduces signed residuals, summary metrics and limit decisions. Numeric comparisons use absolute and relative tolerances of 1e-8. Limit decisions and ties use the checked exported scores. The verifier treats the chosen locations as inputs. It cannot reconstruct unused sites, authenticate a file or prove that the split was chosen before later measurements. Run `python -m unittest research.tests.test_confirmation_replay` for cross-language parity and corruption tests.

The [later-wafer simulation study](wafer_confirmation.md) compares the three fixed designs with a fourth rule that chooses the lowest reference RMS. Across four scenarios with 36 fit marks, the reference winner repeated on 32.7% to 33.7% of later wafers. The report includes [all 48 summaries](wafer_confirmation.csv), paired Monte Carlo errors, independent scoring tests and rerun commands.

The [five-split follow-up](wafer_split_study.md) uses 1,024 new seed pairs in each of the same four scenarios. It compares choosing a common strategy across the five splits with selecting a separate reference winner on each split and using D-optimal throughout. The [paired results](wafer_split_study.csv) include split agreement, out-of-sample error and uncertainty calculated across wafer pairs.

#### Precision of a locked sampling plan

Open **How much does each fit mark affect precision?** after locking a plan. The calculation uses the fit and reserved positions only. For a fit matrix X = QR and reserved polynomial basis vector z, solve Rᵀv = z. The prediction noise factor is the Euclidean length of v. Independent errors with standard deviation σ per measured component contribute a standard deviation of σ times that factor to the corresponding prediction. The RMS factor pools the variances across reserved marks before taking a square root. A separate factorization after removing each fit mark shows which omissions would hurt that precision most. A failed coverage check has no numerical score. Every required measurement is still mandatory for confirmation.

This is an equal-weight baseline even when robust fitting is enabled. It excludes correlation, spatial bias, model mismatch and noise at the reserved positions. These sources can substantially change measured residuals. **Export plan geometry** saves all reserved factors and every omission with the locked plan fingerprint. Verify the report with both files and NumPy.

```bash
python -m research.replay_wafer_geometry SPECTRA-wafer-plan.json SPECTRA-wafer-geometry.json
node research/tests/test_plan_geometry.mjs
OPENBLAS_NUM_THREADS=1 python -m research.check_wafer_geometry
```

The last command checks 405 simulated plans from five splits, three polynomial orders, nine budgets and three strategies on the 213-mark reference. It independently reconstructs the plans and the minimum-norm weights for 22,770 single-mark omissions. All retained spatial coverage on this grid. The table counts the lowest RMS factor among the three plans at fixed order, split and budget. Ties within 10⁻⁹ are counted separately. The split layouts overlap.

| Design condition | D-optimal | Space filling | Alternating | Ties |
| --- | ---: | ---: | ---: | ---: |
| Complete | 118 | 7 | 10 | 0 |
| Worst single omission per design | 113 | 7 | 15 | 0 |

A low prediction noise factor does not guarantee small errors on a physical wafer. Use the reserved measurements and later wafers to evaluate the locked plan.

#### Check the precision calculation on independent simulated audit marks

Run `node research/tests/test_wafer_precision.mjs` to repeat 24,576 ordinary cubic fits from the released study. Each design uses 36 of 213 measured marks and predicts both components at the 208 shifted noiseless locations. The test reproduces the published mean RMS, worst RMS and worst seed for every row below. It also squares each wafer's vector RMS before averaging. Squaring the published mean RMS would give a different statistic.

For each measured component, a unit perturbation at one fit mark gives its influence on every prediction. With independent component errors, sum the squared influences times the corresponding variances and average across prediction locations. Include both components. For a uniform standard deviation of 0.28 nm, this reduces to twice the variance times the squared RMS prediction factor. For the edge-noise trial the component standard deviation at normalized radius r is 0.28 × (1 + 3r⁴) nm. Each row uses 4,096 seeds. The discrepancy column divides the observed minus predicted mean squared error by its Monte Carlo standard error across seeds.

| Field | Plan | Predicted nm² | Observed nm² | Discrepancy in standard errors |
| --- | --- | ---: | ---: | ---: |
| Smooth | D-optimal | 0.036682 | 0.036979 | 1.256 |
| Smooth | Space filling | 0.036391 | 0.036198 | −1.005 |
| Smooth | Alternating | 0.034984 | 0.034951 | −0.160 |
| Edge noise | D-optimal | 0.198051 | 0.199289 | 1.156 |
| Edge noise | Space filling | 0.257700 | 0.257230 | −0.330 |
| Edge noise | Alternating | 0.215186 | 0.214936 | −0.219 |

The lowest observed mean squared error moves from alternating to D-optimal as the noise pattern changes. Studio's equal-variance diagnostic alone cannot predict that change. This comparison is limited to the simulated cubic fields and ordinary fits. Robust fitting, localized model errors and tool correlation require separate checks.

### Reproduce the main wafer analysis

The primary **Overlay → Export analysis** report now records the design order. Studio sorts the main analysis by y then x in ascending order for site selection, fitting and numerical reductions. This matches the simulation generator. Output vectors, weights and site indices follow the uploaded row order. The fixed audit keeps its own x then y ordering. Both paths assign coordinates with either spelling of zero to the same angular sector.

Before this correction, reversing the 213 rows in the seed-413 simulation changed 13 of the 36 D-optimal locations, 29 space-filling locations and 19 alternating locations under the cubic robust model. The exact same inputs now give identical chosen coordinates and error summaries under reversal and permutation. This addresses ordering dependence. It does not correct a change of wafer origin or orientation.

Run `python -m research.replay_overlay SPECTRA-overlay.json` to recompute the fit, weights, six held-out sector errors, selected sites, sparse coefficients and unsigned distance summaries. When the comparison is available, the verifier also reconstructs the set excluded by all three designs, checking each strategy's error on those sites. An empty common set has null scores. A report without comparison data is identified separately. Earlier reports without a design order are checked using input order. Re-export CSVs containing signed zero if an earlier report used a different sector convention.

### Overlay sampling study

Use **How many marks meet an error target?** to compare the nine simulated budgets. Choose the metric above the plot, then set an inclusive limit in nm. The first crossing can be temporary. For example, with quadratic vector Huber fits and local excursions, space filling first reaches a mean RMS of at most 0.84 nm at 48 marks but exceeds it at 120. No tested budget sustains that target through all larger counts. Requiring every simulated field takes the maximum of the four scenario summaries at each budget, without pooling their distributions. Select a count to inspect the simulation. Only the separate **Use** buttons change sampling on the current wafer. The JSON records the target, metric, scenario indices, limiting field and results at each budget. A missing crossing is null.

The original overlay panel reports errors on the open wafer, including its six withheld sectors. Apply a strategy from **Sampling plans across simulated wafers** to change the sparse design on that wafer. The uploaded displacements, the separate sector fits and the full-data fit stay unchanged. The study itself always uses simulated 300 mm wafers. The JSON export includes every summary and the observations, noiseless field, site selections and coefficients for one deliberately extreme replicate. It excludes uploaded measurements.

Each of four scenarios shares 4,096 seeds across all three polynomial orders, both estimators, nine site budgets and three selection methods. That gives 2,654,208 fits. Each draws from 213 noisy candidate marks on an 18 mm grid. All plans begin with the same greedy information-based anchors, one for each term. D-optimal continues that rule. Space filling adds the point farthest from the selected set. Alternating starts with space filling after the anchors, then alternates with the information rule. All plans select by position alone. Score the predicted displacement against the noiseless underlying field at 208 different points shifted by 9 mm along both axes.

All cases include a smooth cubic distortion, random shift, rotation and independent Gaussian noise of 0.28 nm per component. The local excursion adds a 2–4 nm Gaussian bump with a random direction and location. Edge noise scales the noise standard deviation by 1 + 3r⁴ for normalized radius r. In the mark error case, 3.5% of marks in expectation acquire an offset of (+6, −5) nm. RMS is the square root of the mean squared vector length. Percentiles use the nearest rank across wafers. The paired change reports the mean RMS difference from D-optimal plus or minus one Monte Carlo standard error. These results apply to the stated simulation assumptions. Validate with independent measured lots before choosing a sampling plan.

The replay table uses the simulated wafer with the largest audit RMS for the active plan at the selected settings. It refits all three plans on that seed and checks the active RMS against the archive. Choosing the worst seed for one plan biases the comparison. Use the paired summary for average performance.

For a robust cubic fit with 36 marks, space filling lowers mean RMS compared with D-optimal by 0.01215 nm (Monte Carlo standard error 0.00053 nm) under a localized excursion. With larger edge noise it raises mean RMS by 0.05561 nm (standard error 0.00158 nm). The comparison uses the same 4,096 seeds for each method. Both differences concern the simulated noiseless audit points.

### Finite-grid coating study

Open **Film design → Tolerance search**. Select the highest incidence angle, independent deposition tolerances and a nominal stack thickness cap. Choose a row to inspect a worst sampled condition, replay it in the browser and load the nominal settings in the original spectrum panel. The spectrum panel retains its existing nine-point tolerance sampling. The search checks interior offsets as well.

The search minimizes the largest mean unpolarized power reflectance on 121 equally weighted wavelengths from 400 through 1,000 nm. It covers 20 material orders, with each nominal film from 10 through 200 nm in 0.125 nm steps. Actual thicknesses can extend 9 nm either way. For each angle from 0° through 70° in 1° steps, compute the entire reflectance surface over actual thicknesses. Accumulate the maximum and its angle. Apply square maximum filters to that envelope at the requested tolerance, then minimize among nominal stacks under the selected limit. Break ties by upper and lower thickness in ascending order. Nominal thickness limits exclude the perturbations. The 6,400 records are finite-grid solutions. No continuum guarantee, process distribution or measured coating performance is implied.

The C kernel only accelerates regeneration. The Python driver records completed pairs in the cache, validates sampled points against the existing analysis service and replays every reported worst case. The browser test repeats the latter check with a separate admittance calculation. Run the coating-grid stage on a machine with NumPy, SciPy and a C99 compiler. Set `--subdivisions 8` for both direct commands when invoking `research.film_grid` without the stage script.

The continuous sensitivity study holds each selected nominal design fixed. For a 4,096-point scrambled Sobol sequence, sample angle in degrees uniformly from zero to the cap, and each thickness error uniformly within tolerance. Compare independent errors, identical signed errors and errors of opposite sign. All three share the same angular and upper-film samples. A zero tolerance makes the three results identical. Counts at the 13 selectable limits are unrounded comparisons. These simulated fractions depend on the chosen distributions. They are neither measured fabrication yields nor bounds on continuous extrema. The cached search and process stages can restart after any complete pair.

The default 40° cap, ±3 nm tolerance and 400 nm thickness limit select 105.875 nm SiO₂ above 57.875 nm TiO₂ on silicon. The largest sampled band mean is 2.6569% at 40° with both films 3 nm thin. At the 2.5% example threshold, 3,926 of 4,096 continuous draws meet the target under independent errors, 3,771 with equal offsets and 4,006 with opposite offsets. This comparison shares the same set of incidence angles.

#### Choosing between two film objectives

Use **Load a ranking disagreement** to compare the lowest worst sampled mean with the highest minimum fraction meeting a reflectance limit. The second rule takes the smallest pass fraction across independent, equal and opposite thickness errors. Both rules rank the same 20 candidates per setting, each already optimized on the grid. This comparison does not search for a new thickness optimum under the second rule.

The two rules select different film orders at 83 of 4,160 combinations of angle, tolerance, thickness cap and reflectance limit. After locking the choices, the confirmation run uses 32 new scrambled Sobol sequences of 4,096 points. It shares draws between paired choices and reuses identical calculations across limits, giving 18,874,368 additional simulated spectra. The minimum of the three pooled pass fractions improved in all 83 cases. On individual scrambles it improved in 32 of 32 runs for 81 cases and at least 25 runs for the other two. Settings share designs and draws, so these counts describe this grid and cannot be interpreted as independent trials.

For 60°, ±1 nm, a 400 nm nominal cap and a 4% band-mean limit, MgF₂/TiO₂ at 136.125/60.375 nm gives a lower worst sampled mean (5.1392% versus 5.7193%). SiO₂/TiO₂ at 122.875/59.5 nm increases the minimum pass fraction from 65.90% to 89.80%, a gain of 23.90 percentage points. Neither design meets the limit at every sampled point. These estimates concern the stated optical and variation models. They do not measure fabrication yield.

### Daily inspection stability

The original window replay ranks all tests in a forward window. Daily inspection ranks only the rows for one calendar date, using the original window scores and ascending source line for ties. A capacity of *p* percent grants floor(*p* × rows so far / 100) minus slots used on earlier days in the window. Fractional carry resets at each of the four boundaries. Changing capacity can move a slot between dates. The conditional random comparison convolves hypergeometric distributions over those dates.

For each of 512 draws per window, resample complete historical days with replacement, fit preprocessing and all three estimators again and rank the original future tests. Independent seeds identify the draw and window. The refit range uses lower empirical quantiles at 2.5% and 97.5% of captured failures. Repeat selection measures the expected fraction of the original queue selected again. Both statistics condition on these future observations and exclude uncertainty about process drift, simulator assumptions and production readiness. No lab or manufacturing system receives these queues.

At 10% capacity the original logistic model found 12 of 46 failures. Across the 512 refits the median number of failures found was 8 with a central percentile range of 5–12. The mean fraction of original inspections selected again was 50.46%. A random inspector with the same daily capacities would find 4.76 failures on average under the conditional comparison.

The daily-inspection stage resumes fingerprinted checkpoints. Use `python -m research.secom_release CACHE/refits` for the final release including the raw ranks, replay quantiles and source cross-checks. The standard-library verifier checks every rank permutation and reconciles it with the source dates and labels.

### How reporting delays change yield review

Open **Yield review → Daily inspection** below the original window study. Both panels use the same model and capacity controls. The initial seven-day lag can be changed by selecting a table cell. Inspect a date for training coverage, the selected source rows and any missed failures. Export the current daily queues, the zero-delay control, comparison counts and conditional random distribution together. The random reference convolves hypergeometric counts for independent daily draws without replacement, conditional on each day’s failure count and review slots.

**Inspection limits.** Compare failures found with the range attainable under the same daily slot counts. For a date with *N* rows, *F* failures and *S* slots, reviewing passes first gives at least max(0, S − (N − F)) failures. Reviewing failures first gives at most min(S, F). Sum each bound across dates. Pooling rows and slots separately within each forward window gives a second upper bound that allows reviews to move between days. All bounds use labels in hindsight. They do not predict future performance or attribute individual misses to the schedule.

With the default 10% budget, window refits and seven-day delay, logistic regression finds 6 of 46 failures. Perfect rankings could find 38 at the same daily allocations and 46 if slots could move within each window. The daily inspection export partitions the 40 misses into 0 beyond whole-window capacity, 8 more beyond daily capacity and 32 below the daily upper bound. Run `node research/tests/test_capacity.mjs` to reconstruct both extreme orderings and the window bound at all 16,200 settings.

The capacity table keeps the daily rankings fixed and compares each integer capacity with the previous percentage point. The first step compares 1% with no reviews. The cumulative allowance is rounded down within each forward window. One day can lose a slot even when the window gains slots. In the seven-day, all-history logistic replay with window refits, moving from 12% to 13% increases reviews from 132 to 143. Sixteen rows enter and five leave. Failure 827 on September 13, 2008 leaves the queue, reducing the total caught from seven to six. Select a decline to update both replays or select a failed row to inspect the affected date. The daily JSON includes all 100 steps, the expected number of failures under random daily selection and the failed source IDs gained or lost. Run `node research/tests/test_capacity.mjs` to compare every step with independent queue differences across all policies and methods.

To regenerate the 54 schedules independently of the separate bootstrap study, run `python -m research.secom_feedback CACHE/feedback` followed by `node research/tests/test_inspection.mjs`. The feedback release uses the original SECOM archive, with no network access or GPU required.

Use **Refit stability** to compare 512 resampled training histories against the original daily rankings. The date buttons expose selected rows, failures, the random control and per-row selection frequencies. The stability estimates use the original window refits and immediate historical labels. The separate reporting controls change the inspection replay only.

Compare refits at the start of a forward window, the first observed test date of each ISO week or each observed day. For a delay of *D* calendar days, the fit excludes the anchor date and the preceding *D* days. Use all earlier labels or only the 14 or 28 calendar days immediately before the cutoff. Every model ranks the same daily cohort and receives exactly the same inspection capacity. The 54 schedules use 213 distinct training intervals across 51 future test dates. The release check recomputes the date boundaries and training counts, checks the daily membership and matches the zero-delay, all-history window rankings to the original study.

At 10% capacity the four windows allocate 111 reviews over 1,117 tests with 46 failures. With all history and no extra lag, logistic regression found 12 failures with four window refits, 8 with eight weekly refits and 8 with 51 daily refits. With a seven-day lag those counts were 6, 9 and 9. This retrospective comparison uses the same dates repeatedly. A new evaluation period would be needed to estimate the performance of a policy chosen from the table.

The paired window table compares each delayed queue with zero delay at the same cadence, history, method and capacity. In the all-history logistic window replay at 10% capacity, the seven-day changes were 0, −2, −1 and −3 failures found. Omitting each window in turn from both totals gives −6, −4, −5 and −3. Every omission retains a deficit. The fits and their earlier labels stay fixed, so this checks sensitivity to the evaluation period only. Select a window to inspect its first date. The JSON includes the selected date, shared review counts and source IDs of failures gained or lost per window.

### Composition ensemble

Three independently initialized networks use stoichiometry-weighted and presence sums over learned elemental embeddings and a space group embedding. A shared nonlinear readout predicts three binary targets. These are a PBE gap of at least 0.5 eV, a reported hull at most 50 meV/atom, and both together. Two tiny negative hull values pass the training tolerance. The display retains the original values. A model score estimates a pattern in this particular computational archive. It cannot determine a polymorph or an experimental gap from a formula.

The first eight hex digits of SHA-256 of the sorted, hyphen-delimited chemical system modulo ten assign fold 0 to test, 1 to validation and 2 through 9 to training. This keeps all stoichiometries and polymorphs of an element set together. Elements and related chemistries still cross folds. Seeds 17, 37 and 73 run five epochs. Weights ship as NumPy arrays and as browser JSON. The TypeScript inference implementation is compared to Python outputs on reference cases.

#### Recover the composition inputs and replay both ensembles

In the research environment with Node.js 22.18 or later, run the following from the repository root. The replay uses the restored read-only database and a temporary directory. Allow 400 MB of temporary disk space.

```bash
python -m research.tests.check_crystal_replay data-local/pbe/alexandria.sqlite
```

The checker reconstructs the 28-column training array in import order and verifies its SHA-256 against the symmetry study. It sends only reduced formulas and space groups to the Studio predictors. It separately evaluates all six archived NumPy checkpoints in PyTorch, using a constant group for the composition-only model. The comparison covers every test row. Task order is gap, hull, then both. Score differences or changes in the published aggregate metrics above 0.00001 fail the check. The diagnostic also counts changes at a score threshold of 0.5.

Studio declines to predict for elements or space groups missing from training. The checker requires exactly those abstentions. Two of the 582,319 test rows use space group 222, absent from the training fold. The composition-only control uses no measured space group. The original PyTorch metrics include all test rows, including both of these cases.

Top-decile precision now uses the original test order for exact score ties. In the composition-only hull ranking, six calculations of As₂MnO₇Zn compete for the last five places. Five meet the hull limit, and one, `agm013241013`, is above it at 0.05056131 eV/atom. Changing NumPy's CPU sorting path on identical scores gave 52,389 or 52,390 qualifying records in the first 58,231. Stable ordering gave the published 52,389 in each trial. The replay prints both the stable result and the default sort, the full tie range and per-metric differences. No score rounding is used to create ties.

To retain the input for later work, use a directory with the restored database and no import CSVs. The first command below writes `training.npy` without fitting or replacing model weights. A partial set of import CSVs is an error. A complete set takes precedence over the database.

```bash
python -m research.composition data-local/pbe --prepare-only
python -m research.tests.check_crystal_replay data-local/pbe --prepared
```

### Same formula, different space groups

Under **Models → Compare space groups**, supply alternative space-group numbers for a single composition. “Held-out cases” provides the 2,996 test formulas with different pass fractions. A group passes with the observed fraction of its indexed records meeting both thresholds. This representation omits coordinates. It cannot resolve different structures assigned to the same formula and group.

The additional linear score uses the three frozen networks’ final hidden activations and three mean outputs. It compares alternatives within a formula. The training set contains 23,331 informative formulas and 138,335 unequal pairs. Each formula has equal mass, divided among its pairs in proportion to the absolute difference in pass fractions. Fit a penalty on the standardized coefficients using the validation partition. The 256 refits resample training chemical systems while keeping the feature extractor, feature scales and penalty fixed. Browser votes use the exported float32 refits. Exact ties select the lowest group number.

On the reused test set, 66,836 of 69,832 formulas with multiple space groups have identical fractions across groups. Across all multi-group formulas the new and original choices respectively give 6.840% and 6.801% mean pass fractions. On the smaller, label-selected subset the means are 77.46% and 76.54%. The new choice has a higher fraction on 105 formulas and a lower fraction on 77. The paired difference on that subset is 0.92 percentage points with a 95% interval from 0.08 to 1.78 points, resampling 1,958 complete chemical systems 4,096 times. This interval conditions on the fitted models and evaluation subset. It excludes model-selection uncertainty. The comparison remains exploratory.

The release archives the full training history and all coefficients under `research/models/symmetry/`. The browser parity test checks all 11,975 alternatives, including every refit vote. Regeneration uses the same hash-partitioned training array as the symmetry-free control.

### When space group is unknown

The independent composition-only control keeps the same train, validation and test populations, seeds, optimizer, input widths and labels. A constant embedding replaces the space group. Regenerating the input in shard and ordinal order from the SQLite database gives a NumPy SHA-256 of `90a34a8540049d800f8bc6be5bfd389f6270131a29c7d3e7b55eb21196683448` in the recorded environment. The loader checks elemental and group counts against the original. For the symmetry-aware ensemble, average the gap scores over supported groups equally or in proportion to the frequency of each group in the training rows.

The transfer test uses the Matbench experimental gap collection and the same deterministic element-set partition, with a threshold of 0.5 eV. Neither method fits experimental data. This custom task differs from the standard Matbench regression benchmark. The symmetry-free rerun followed inspection of the two weighting strategies. The 1,000-replicate paired bootstrap resamples complete chemical systems and does not account for adaptive model selection.

The second screen uses text-mined values in electronvolts. It requires two parser flags, a DOI, one numeric value between 0 and 15 eV and a simple multi-element formula in the training vocabulary. Each DOI contributes one median per reduced formula. The external check excludes all systems in the first transfer collection. It can mix computed gaps, experimentally reported results and extraction errors. A cohort with fewer than 50 entries or fewer than five positive or negative labels omits ranking metrics. The UI displays only repeated reports, with up to three example DOIs and the median across all paper medians.

### Diffraction reference audit

The input archive contains 1,701 simulated intensities per row spanning 5–90° in 0.05° steps. The final band-gap column is excluded from search. We recomputed each composition-consistent CIF with pymatgen at 1.5406 Å and compared Gaussian profiles (σ 0.037°) to the supplied data. Parser warning counts and exclusion reasons are available in powder.json. Retain up to 28 maxima above 1% with eight-bit intensities. Search subtracts a morphological opening from the query, scores shifted references against a Gaussian-blurred trace, then recomputes normalized fits on the best 24. The pair solver combines the best eight single references with eight residual matches and solves two-column nonnegative least squares on each common offset. Report a second component at a squared-cosine gain of at least 0.04. This heuristic does not model preferred orientation, microstrain or absorption.

The benchmark takes all retained original profiles in seeded order. Each appears once alone and once mixed with its next neighbor at a 70∶30 peak-intensity ratio. Apply the same integer-bin shift to both components, a linear background and random noise. Every fifth single-phase case repeats with the correct entry removed. See powder_validation.json for complete counts and research/powder_bench.mjs for per-row export. These are same-structure simulations. Real instrument validation is outstanding.

### SKY130 cross-terminal checks

The SKY130 workbench reads IDVD and IDVG IC-CAP files. Use one matched pair from the same device and acquisition plan. Only grounded source sweeps with a fixed body bias per block and optional zero SUB are supported. Columns are matched by name. The parser rejects repeated bias tuples, missing columns, nonfinite values, irregular sampling and unmatched pairs. Exact comparisons use numerical equality on the three voltages. The instrument values are in V and A.

The full archive is in `services/analysis/app/research/atlas/sky130.zip`. It contains the original 1,036 files under their source paths plus LICENSE and AUTHORS. The service endpoint `GET /api/v1/research/sky130/{pair_id}` accepts an integer in the 0–517 manifest range, reads two fixed ZIP entries without extracting them and validates both digests. Local files are never sent there. Six source pairs and all aggregate results are included in the standalone HTML.

The default profile removes two rows at each end. Each terminal is projected off a constant, a line and a quadratic independently. For N retained samples, the dominant bin maximizes squared Fourier magnitude over integers 1 through floor(N/2). Reported shares divide by the sum over these positive bins. They are descriptive and carry no sample-clock calibration. The null experiment permutes file IDs within exact strata while keeping gate and body channels paired. Its sampled permutations include fixed points. The separately reported other-file expectation excludes self-matches.

For the prediction test, detrend each half independently. Divide each of the two auxiliary first-half residual vectors by its Euclidean norm. Solve ridge regression on the two resulting columns with a 0.05 diagonal penalty and translate coefficients back to the input units. Evaluate once on the remaining half, retaining its simultaneous auxiliary channels. For cross-bias transfer the two whole sweeps replace the two halves. Control fits take the next file in sorted stratum order with wraparound. The gain is one minus residual error energy divided by drain energy after detrending. This is conditional reconstruction. Sensitivity to shared signals is useful even if the correct physical explanation is unknown. No channel is automatically corrected.

#### Independently verify a terminal export

Use **Export terminal analysis**. For a released device the first command retrieves both original sweeps from the checksum-verified local ZIP. For an imported pair use the second command with the two matching files. The browser orders file hashes as IDVD then IDVG regardless of upload order. Web Crypto must be available when loading local files. An earlier local report without file hashes requires a fresh export.

```bash
python -m research.replay_sky SPECTRA-SKY130.json
python -m research.replay_sky SPECTRA-SKY130.json --drain SPECTRA-IDVD.mdm --gate SPECTRA-IDVG.mdm
```

The report contains the raw currents. Keep it with the original MDM files under the same access policy. This replay compares voltage, current and intersection values exactly, including gate currents below one nA. It independently fits and checks the selected drain sweep with NumPy least squares, a real FFT and a two-variable ridge solve. The derived quantities use an absolute and relative tolerance of 1e-8 in their displayed units. Hash agreement cannot establish whether two locally supplied sweeps came from the same physical specimen.

Run `python -m unittest research.tests.test_sky_replay` and `node research/tests/test_sky.mjs` for parser and replay checks. For an end-to-end comparison, use `PYTHONPATH=.:services/analysis python research/tests/check_mounted_studio.py data-local/pbe/alexandria.sqlite --sky`. The regression reads all 518 authenticated pairs and compares the six embedded pairs byte for byte. It checks all 659,764 bias points, 8,292 intersections and 6,096 drain sweeps. Of these sweeps 5,976 support the conditional reconstruction. Others do not yield predictions.

### Transfer failure review

This exploratory replay preserves all 452 eligible SKY130 tests. It fits to the same archive used to design the checks. Withhold the complete target layout, resample the remaining layout medians with replacement 2,048 times, and count how often their coefficients reduce earlier zero-body drain residual energy. Votes are correlated. Some families have only two other layouts available.

The original positive-gain screen retained 385 files, including four severe misses. Requiring unanimity retained 331 and missed the same four. Among those retained, limiting predicted amplitude to the previous drain norm reduced the severe count from four to three. The largest error ratio fell from 136.27 to 11.48. Cases 316, 474 and 486 illustrate why the limit can fail. The measured drain amplitude can collapse between sweeps or the prediction can reverse alignment. A cap is not an error guarantee.

The replay uses second-sweep gate and body readings for the prediction, and zero-body drain data for the scale limit. Second-sweep drain data enter scoring and the original flat-signal exclusion only. If the frozen prediction is P and the observed drain residual is D, the fractional energy reduction at scale a is 2a(D·P)/(D·D) − a²(P·P)/(D·D). The same identity supplies the half-sweep shift control. No correction is applied to raw files. The unchanged pilot protocol remains the independent measurement path.

### SEM edge and curvature checks

The four source bitmaps are retained byte-for-byte in `sem.json`. Read their white scale ticks using the pinned image layout. Use 10 pixels of margin except for 60 at the bottom. Find the primary orientation by comparing standard deviations of row and column means. Interpolate linearly at intensity crossings between the fifth and 95th profile percentiles at the chosen fractional threshold. Discard incomplete boundary lines. Require at least three lines and reject pitch variation greater than 25%. The reference widths come from the author's separate text table. Raw dose images are the independent units.

In each along-line block choose the nearest same-direction crossing within 20% of the median pitch. Retain blocks only when all edges are present. Require at least 12 blocks and 80% coverage. Remove a separate straight line from each edge, then average paired residuals for each center trace. Withhold each line when fitting a common quadratic to the others. Report the aggregate reduction in squared center displacement over all withheld lines. The display curve uses all lines. A separate 499-repetition circular-shift diagnostic measures the alignment of the mean displacement with a one-count tail adjustment. It is unavailable with incomplete blocks. These image metrics are sensitive to blur, sampling and charging.

Open **Does trimming change the conclusion?** in the four-frame test. Compare each end trim with the untrimmed field at the same threshold and pooling length. The table counts strict improvements in held-out squared center displacement. Change is the median of the paired differences in percentage points. The final column counts improvements at every trim among settings with complete data. Changing this comparison leaves the active measurement and its export unchanged.

| Dose (mJ/cm²) | Full field | Trim 16 px | Trim 40 px | Trim 80 px | Trim 128 px | Positive at all five |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 0/12 | 0/12 | 12/12 | 12/12 | 10/12 | 0/12 |
| 60 | 12/12 | 12/12 | 12/12 | 12/12 | 11/12 | 11/12 |
| 70 | 12/12 | 12/12 | 12/12 | 12/12 | 5/12 | 5/12 |
| 80 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 | 12/12 |

At 50 mJ/cm² all 12 classifications change when trimming 40 pixels from each end. At 70 mJ/cm² seven improvements disappear at 128 pixels. The counts describe 12 analyses of one image at each dose. They provide no estimate of between-image repeatability. The 50 mJ/cm² exposure is also the only vertical frame. Keep crop selection independent of the outcome when evaluating new images. Run `node research/tests/test_sem_sensitivity.mjs` to verify the counts and incomplete-case handling.

#### Compare linewidth scales

In the four-frame study, open **Does the calibration change the linewidth ordering?** to inspect bright lines from the original Bath bitmaps. Slide from 35% to 65% in steps of one percentage point. The scale-bar measurement uses the spacing of the outermost scale ticks. The second estimate assumes a 400 nm pitch and recomputes the pixel scale from the median observed period at each threshold. Change is the second estimate minus the first.

The higher-dose image has narrower lines in all 62 paired settings at each step. Allowing each image its own threshold and scale gives 3,844 comparisons per pair. The smallest differences are 9.83 nm at 50 to 60 mJ/cm², 11.09 nm at 60 to 70 and 12.06 nm at 70 to 80. These are extrema on the tested grid. One frame per dose and the change in orientation prevent attribution to dose alone. The reported widths come from the archived curve. Agreement with a reported width cannot validate either calibration independently.

**Export calibration comparison** saves every setting, the source identifiers and the range summaries. Run `python -m research.replay_sem_calibration SPECTRA-SEM-calibration.json` to check the source bitmaps, repeat all 248 width estimates and compare every independent pair in NumPy. Run `python -m unittest research.tests.test_sem_calibration` for the cross-language regression.

#### Independent SEM replay

Run from the repository root with NumPy. The first command verifies the checked-in sensitivity sweep. The other two commands check the corresponding JSON files from the SEM metrology panel.

```bash
python -m research.replay_sem
python -m research.replay_sem SPECTRA-SEM-sweep.json
python -m research.replay_sem SPECTRA-SEM.json
python -m unittest research.tests.test_sem_replay
```

The verifier checks the complete SEM atlas against the SHA-256 in `research/release.json` before using its dose table. It rejects conflicting local and archived source labels, unrecognized proof fields, thresholds between integer percentages and changes to the instrument-blur notice. The wafer, SEM and crystal file readers reject duplicate JSON fields and non-finite numbers. These checks establish consistency with the supplied data. They do not certify a physical scale or a tool calibration.

The verifier reads the embedded grayscale bitmaps, checks each original byte digest against `sem_sources.json`, and independently locates the 11 scale-bar ticks. It reconstructs the line profiles, crossing coordinates, block tracking and separate least-squares edge trends. The curvature fit is scored by leaving one line out at a time. The 499 circular shifts use the same deterministic seed as the Studio, and the test is omitted for incomplete blocks. A report with fewer than 12 complete blocks or under 80% coverage must omit the fitted model and tracks. The raw sweep contains 48 combinations and 240 trim cases including zero trim.

The replay covers the four bundled Bath exposures, both contrast directions and both calibration settings. The reference widths come from the archived dose table in the atlas. The comparison checks numerical reproducibility on the same pixels. It cannot independently establish calibration accuracy, material properties or the physical cause of an observed pattern.

#### Replay an analysis of a local grating

Keep the original image. In a secure browser context, **Export SEM analysis** saves the file name, dimensions, SHA-256 of the original bytes and SHA-256 of the decoded opaque RGBA pixels. It also contains the measured profiles, coordinates and scores. The original image is excluded. Treat these measurements and file identifiers as potentially sensitive. Opening a different image supersedes pending reads and prevents a stale selection from replacing the latest analysis.

Run the command with the original file and the saved report. The local decoder requires Pillow in addition to NumPy. The four bundled images use the native BMP reader and need only NumPy.

```bash
python -m research.replay_sem SPECTRA-SEM.json --image grating.png
python -m unittest research.tests.test_sem_local
```

Use a single opaque BMP, PNG or JPEG with the same bytes as the selected file. The verifier applies EXIF orientation and checks both file and pixel digests before replaying the measurement. It stops on decoder differences, including those caused by color profiles, rounding or JPEG decoding. Use a lossless grayscale PNG or BMP for future comparisons if necessary. Reanalyze after changing an image. A report without checksums needs a new export from a secure context. Manual nm/px is a supplied input and cannot be independently certified by this check. With no manual scale, measurements remain in pixels.

#### Full threshold and polarity study

The [40-row grid](sem_grid.csv) covers all 4,960 combinations of the four images, two contrast directions, 31 integer percentage thresholds (35–65%), four pooling lengths and five trims. It is a separate reproducibility experiment. The Studio’s original 48-row sweep and source release remain unchanged. Run from the repository root with Node.js 22.18+ and NumPy.

```bash
set -e
out=$(mktemp -d)
node research/sem_grid.mjs > "$out/settings.ndjson"
python -m research.check_sem_grid "$out/settings.ndjson"
python -m unittest research.tests.test_sem_grid
```

The first command calls the native Studio code on the source images. The second independently recalculates each value from the bitmaps and compares the regenerated summary with the CSV. Add `--output "$out/summary.csv"` to write a fresh summary. Each row aggregates 31 thresholds × 4 pool lengths. A positive value means the withheld-line error was lower after applying a curvature prediction trained on other lines. Gained and lost counts compare against zero trim for the same image, contrast direction, threshold and pooling length. Median change is a paired difference in percentage points. Width ranges use either the printed scale or a nominal 400 nm pitch. Trimming and pooling only affect tracking, so the ranges repeat across crops.

On the vertical 50 mJ/cm² frame, 0 of 124 full-field bright-line settings improve. Trimming 40 pixels from both ends gives 124 of 124. On the horizontal 70 mJ/cm² frame, trimming 128 pixels leaves 39 of 124 bright-line and 14 of 124 dark-space settings with improvement. Bright lines and dark spaces can differ in count because incomplete features are excluded. All 4,960 cases have complete tracking. The grid measures sensitivity to analysis choices. Each image still represents just one exposure.

### Measured diffraction

The streaming importer verifies archive MD5 and SHA-256 before publication. It requires explicit non-simulated status, one labeled phase, a fully occupied supported basis, 1.539–1.543 Å primary wavelength, increasing samples spaced by at most 0.101° and a usable window of at least 30° within 5–90°. It linearly resamples only inside measured support and deduplicates by the window and 16-bit normalized intensities. Counts for all exclusions are in `measured.json`. Most rejected records lack exactly one labeled phase. This is a narrow metadata-defined subset.

The reference simulator uses the coordinates as supplied, without space-group expansion or refinement against observed intensities. It skips sparse patterns and cells with more than 150 Å³ per listed site. Formula labels reduce the counts in the supplied basis. A missing symmetry mate or incomplete basis can invalidate them. The browser and batch benchmark use the same single-reference ranking over the observed window. Individual outcomes are in `research/opxrd_results.ndjson.gz`. Each example starts against XBandgap. The opXRD menu also permits dropping a file or an entire formula.

Within each missing-reference benchmark, group by the concatenated element symbols in sorted order. Assign groups by the low bit of the first 32 bits of the SHA-256 digest, with even values reserved for calibration. Use the ascending rank ceiling of 0.95 × (n + 1) among calibration maxima. Flag a match only if its single-reference score strictly exceeds that cutoff with the fixed 0.10° width and ±0.30° limit. The cutoff is an empirical comparison, with no formal coverage guarantee for a new acquisition. All evaluation sets come from the same release.

### Qwen2.5 screening adapters

For results on 8,192 systems outside the original development shard, see
the [transfer evaluation and score replay](lm_transfer.md). The **Models**
area compares the base checkpoint, the adapter, a character model and a
calibrated combination at six review budgets.

Both trainers accept the original `00000.csv` in the data directory or a restored `alexandria.sqlite` if the CSV is absent. The fallback reads only the first 100,000 records, checks their source locations and reproduces the original CSV digest before sampling. A numeric zero gap is retained. A missing gap is excluded. No replacement CSV is written. The same deterministic split from the CSV and SQLite paths gives 8,192 initial training rows, 2,048 validation rows and 2,048 test rows. The medium trainer selects its usual 4,096 training and 1,024 validation examples from those pools. Both evaluate the same 2,048 materials.

The two LoRA adapters target the query and value projections in the last six or four blocks. Rank 8 and scale parameter 16 are used. The training question asks whether a particular formula and space group has a calculated PBE gap of at least 0.5 eV. The model score is the logit for the token “ yes” minus that for “ no”. It is uncalibrated. The language models are restricted to this task. Both base checkpoints and tokenizers are stored on the artifacts branch and checked against exact revisions and SHA-256 hashes. Use `python -m research.restore_assets model` or `python -m research.restore_assets small` to recover them. The commands below also work with a separate cache populated from the pinned upstream release.

```bash
python -m research.weights cache/base-medium 1.5B
python -m research.score cache/base-medium 1.5B Si:227 GaN:186
PYTHONPATH=. python research/tests/check_streaming.py cache/base-medium 1.5B
```

Use 0.5B and a separate base directory for the smaller model. All weights and analysis stay local after the initial download. The reference training prompts come from the first 100,000-row Alexandria projection only. Sampling is balanced for training. Validation and testing retain natural class imbalance. The 0.5B run uses 8,192 training rows and two epochs. The larger run uses 4,096 rows and one epoch. Both are evaluated on the same 2,048 rows from 1,823 unseen chemical systems. This is not a controlled size-scaling experiment. Pretraining overlap is unknown.

The bounded-memory trainer groups equal sequence lengths and saves frozen hidden states using safetensors. Each restart verifies the cohort and prefix depth. Only the trainable suffix and two output rows are used for scoring. The supplied parity test compares a normal PEFT load with streamed inference on six prompts. Each adapter directory contains the configuration, adapter tensors, metrics and per-record test scores. The release includes 1,000 chemical-system bootstrap replicates summarized as percentile intervals. The matched character baseline uses 1–4 character TF-IDF features and logistic regression. The composition network has far more labeled training examples and a different test population.

#### Compare screening lists at a fixed budget

In **Models → Compare screening lists**, compare any two of the six archived predictors on the same 2,048 calculations. There are 156 calculated gaps of at least 0.5 eV. Raise or lower the number of records to review. The curves show cumulative hits and the dotted reference gives the expected count for a uniformly random selection. The table can show disagreements, shared records or misses. Its filters never re-rank the cohort.

The default budget is 204, the integer part of 10% of the cohort. The smaller adapter and its character model share 141 records, including 82 hits. The adapter alone adds 12 hits and the character model alone adds 24. The larger adapter and its control also share 141 records, with 74 common hits and 13 versus 28 additional hits. Both comparisons favor the character control at this budget. The two training schedules differed, so comparisons between sizes cannot isolate model scale.

Scores descend within each model. Use original test CSV order for ties. The small adapter allocates one remaining slot among eight records at the cutoff of 2.5. Three of those records qualify. Selecting uniformly there would yield 94.375 hits on average, with 94 or 95 possible. The displayed count is 94. These limits describe tie order only and do not quantify sampling or model uncertainty.

Use **Export screening comparison** for both rankings, model scores in the named column order, source IDs and positions, first-shard and prediction file digests, selection flags, matching IDs and cutoff statistics. Select a formula to load the verified reduced integer counts and space group into the three-network candidate panel. This preserves parenthesized source formulas in the table while avoiding manual conversion.

```bash
python -m research.screening_cohort data-local/pbe/alexandria.sqlite
node --experimental-strip-types research/tests/test_screening.mjs
```

The first command compares the release with the SQLite projection and the original score files. The second checks all 12,288 budget and ranking combinations, including independent positive-first and negative-first resolutions of tied scores, and verifies all 2,048 candidate inputs. The browser uses the frozen scores. Running the neural models on different CPUs can change individual ranks.

#### Replay both screening experiments

```bash
for size in 0.5B 1.5B; do
  python -m research.tests.check_screening_replay data-local "$size" --inputs-only
  python -m research.tests.check_screening_replay data-local "$size" --control-only
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m research.tests.check_screening_replay data-local "$size"
done
```

The first command needs only standard Python and the restored database. It compares fingerprints of the original sampled rows, checks disjoint chemical systems across splits and verifies each archived test ID, label and system. The second also fits the character n-gram control on the matching training subset. The final command includes both checks and reruns the base and LoRA model on all 2,048 test cases. It needs the corresponding restored weights and the research Python dependencies. Use a CPU environment to compare against the recorded runs. No adapter parameters are fitted or replaced.

The replay prints average precision, ROC AUC, score drift and the overlap of the top 204 IDs. It preserves the original ordering for ties. An absolute score difference above 0.00001 or a changed top-204 selection causes a nonzero exit. A matching replay measures reproducibility of calculated-gap screening on this cohort. It does not establish experimental accuracy.

#### Trace a change in the screening list

Append `--report PATH` to a control or full replay to save a new JSON file. For example, run the smaller control locally with the restored database and the research Python environment.

```bash
python -m research.tests.check_screening_replay data-local 0.5B --control-only --report data-local/control-0.5B.json
```

Choose a fresh path for each run. A completed comparison writes the report before returning a failure for drift. The report includes the test file digest, processor and software versions. Full runs also include the base and adapter digests. Under each predictor, `records` preserves test order, material IDs, chemical systems, labels, scores, one-based ranks and changes in top-204 membership. Look for `entered` and `left` to see which materials switched places. The `changed_budgets` list covers every cutoff where membership differs. One replacement means one incoming and one outgoing record. The hit change is the replay count minus the archived count. Zero hit change can still mean different samples go to the laboratory.

In a [full replay on an Intel Xeon 6975P-C](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50601981902/job/156138833346) with PyTorch 2.16.0+cpu, both character controls reproduced all 2,048 scores exactly. Both neural models failed the strict replay check. The table counts qualifying calculations with a PBE gap of at least 0.5 eV.

| Predictor | Shared IDs out of 204 | Archived hits | Replay hits | Largest absolute score change |
| --- | ---: | ---: | ---: | ---: |
| 0.5B base | 165 | 11 | 13 | 0.3125 |
| 0.5B adapter | 201 | 94 | 93 | 0.5625 |
| 1.5B base | 150 | 20 | 19 | 0.25 |
| 1.5B adapter | 199 | 87 | 87 | 0.375 |

An [AMD EPYC 7763 check](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50603214249/job/156142632226) repeated the first 32 small-model prompts with the default oneDNN settings and two requested instruction limits. All three trials showed the same maximum score differences of 0.1875 for the base and 0.25 for the adapter. The full follow-up timed out. The cause remains unresolved. Use the archived scores to reproduce the published screening lists and keep fresh inference results separate.

### Title classification and retrieval bias

The Literature tab shares one reading list between search and the review of 720 archived Qwen adapter decisions. “Analyze full title” replays a paper with a second model running in the browser. Its 12 labels are Crossref retrieval categories. A paper may belong in several areas. Neither classifier reads the full article.

All 2,880 training titles precede 2021. Vocabulary, document frequency, TF-IDF normalization and multinomial logistic regression use only those titles. We selected regularization and temperature by validation log loss on the 384 titles from 2021–22, scoring with the same signed 8-bit weights as the browser. The full-title classifier matches 688 of 720 retrieval labels from 2023–26 and includes 719 in its top three. The adapter and its original linear control share a shorter input capped at 22 Qwen tokens. Treat all results on this reused test set as descriptive.

Removing every normalized word found in the 72 original search queries leaves 206 matches, counting two titles without usable features as misses. The mask is the union of all 147 query words across categories. A control retaining the same number of tokens in each title at random averages 580.67 matches across 128 draws. The intervention also removes real scientific vocabulary. It demonstrates dependence on the vocabulary, without isolating the cause. The browser test replays every masked and unmasked decision, checks scores and sums the term contributions against the difference between the two leading logits.

#### Replay the archived title scores

Run the following after restoring the medium checkpoint and installing the separate research dependencies. Only temporary frozen states are written. No training or download from a model host is necessary.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m research.tests.check_topic_replay data-local/base-medium
```

The check uses the first held-out DOI in each retrieval category for the three-loader comparison. It then evaluates all 720 test titles with their original prefix batches of 12 and scoring batches of six, retaining original neighbors of the same token length. It repeats the last four layers one title at a time. It reports score drift, changed first choices and top-three set differences separately. The command fails on a changed first choice or an absolute difference above 0.00001.

In the [first CPU run](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50596940128), both screening adapters matched their standard loaders. The compact title classifier agreed with all 12 archived first choices but differed by up to 0.03714 in probability. The [independent replay](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50598069013) on an AMD EPYC 9V74 with PyTorch 2.16.0+cpu reproduced every probability on the 12-title loader comparison and all 8,640 compact test scores. It matched 609 of 720 retrieval labels and placed 693 in its top three. The score discrepancy in the earlier run remains unexplained. Keep the original per-DOI file as the evaluation record and retain runtime information with fresh results.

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
| SECOM | [McCann and Johnston, UCI](https://doi.org/10.24432/C54305), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Original archive, windowed test predictions, labels, refit ranks and summary counts |
| Optical constants | [RefractiveIndex.INFO database](https://github.com/polyanskiy/refractiveindex.info-database/tree/e6d15e364f70de1cad8a96a20f75689f2fba8b21), CC0 | Interpolated Green, Malitson, Luke, Al-Kuhaili, Siefke and Dodge data on a common wavelength grid |
| SKY130 | [Google LLC, SkyWater Technology Foundry and CoolCAD Electronics LLC](https://github.com/google/skywater-pdk-sky130-raw-data/tree/1f7214f2f81a0629303947a07e1ec00a28ae8a33), Apache 2.0 | Unaltered MDM files, authors and license in the ZIP. Derived spectra, comparison tables and predictions in the atlas |
| SEM | [E. Le Boulbar, University of Bath, 2017](https://doi.org/10.15125/BATH-00363), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Original BMPs, line annotations and recomputed comparisons against the reported table |
| opXRD | [Hollarek and Friederich](https://doi.org/10.5281/zenodo.15298026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Selected and transformed patterns, simulated references and derived rankings |
| GF180MCU | [Attribution, changes and methods](gf180/README.md), [Apache 2.0](gf180/LICENSE) | Signed reference sweeps, ngspice results and comparative statistics |
| SMU traces | [Spitzlsperger Technologies GmbH, blueberrye.io](https://github.com/blueberrye-io/diode-iv-measurements/tree/eb3630f1bc57d71ea3b39652beac6ad36ab29a6e), CC BY 4.0 for data | Finite terminal readings, JSON conversion and new fits |
| Publications | [Crossref REST metadata](https://www.crossref.org/documentation/retrieve-metadata/rest-api/), [metadata terms](https://www.crossref.org/documentation/retrieve-metadata/metadata-license-information/) | Deduplicated bibliographic fields, topic tags and title-only search. No abstracts or paper texts |
| Base models | [Qwen2.5 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [Apache 2.0](models/LICENSE) | Task-specific LoRA deltas, local inference and evaluations |
| Scientific software | [CHGNet](https://doi.org/10.1038/s42256-023-00716-3), [ASE](https://ase-lib.org/), [GPAW LCAO](https://gpaw.readthedocs.io/documentation/lcao/lcao.html), [pymatgen](https://pymatgen.org/) | External runtime dependencies used to produce numerical results |

## External measurement pilot

Use `python -m research.sweep_transfer benchmark` to replay the blinded-layout comparison on the bundled measurements. The underlying archive was inspected during tool development. This benchmark is exploratory. It holds out dimensions within the archive and does not establish transfer to another lab.

For a prospective study, create a new local folder and place an UTF-8 `manifest.csv` inside it. Use these columns in order.

| Field | Required meaning |
| --- | --- |
| specimen | A distinct sample code for each pair |
| family | Non-sensitive device family code retained in aggregate results |
| layout | A stable width and length group across samples. Collapse equivalent decimal encodings and parallel multiplicities |
| instrument | Stable station code for each independent measurement chain |
| drain_file | Relative path to an IDVD measurement |
| gate_file | Relative path to the corresponding IDVG measurement |

Plan the files and layout codes before collecting results. Do not edit the manifest after freezing it. Store the protocol and printed checksum in a separately controlled record. The local file alone cannot attest when the experiment was registered.

```bash
python -m research.sweep_transfer plan /absolute/study protocol.json
python -m research.sweep_transfer evaluate /absolute/study protocol.json aggregate.json
```

Each invocation creates a fresh output. Script, parser, manifest and policy changes invalidate the original plan. Filenames must be unique and under the study folder. Byte-identical inputs are rejected across the cohort. The two readings must have a common voltage tuple. Responsibility for confirming that a pair actually belongs to the same transistor remains with the experimenter. The external summary omits trace values, paths, specimen names and instrument codes. Family labels, small cells and deterministic fingerprints can still be identifying. Review the file locally before sharing it. No service credentials or network access are needed.

Record each terminal assignment in the IC-CAP header. For an eligible output file, the zero-gate sweep must exist at exactly two body settings including zero, with identical drain samples and nonconstant auxiliary channels. Within a matched stratum, fit a zero-body regression for each training file. Median the two coefficients separately within a layout, then take coordinate-wise medians over other layouts. Require at least two training layouts. Withhold all records of the test geometry from model formation. The target at the nonzero body setting is the drain residual given simultaneous body and gate residuals. A circular displacement of both inputs by half a trace supplies the alignment control. Score first, then examine strata. Version 1.1 also checks the held-out device at zero body bias with frozen coefficients. A strictly positive gain passes. Record the fraction with an error ratio of at least two at the other bias separately for passed and flagged cases. Compute a circular dot product of the prediction and measured residual over all offsets. Count an unshifted maximum only if it exceeds every alternative by more than 1e-10 times the product of the Euclidean norms. These diagnostics are secondary. The exploratory cluster interval resamples layout groups with replacement 2,000 times without refitting and is omitted below ten layouts. It cannot account for undocumented shared lots or stations.

## Evidence-reading data and grading

### Verify the questions offline

After restoring the database and indexes, run the following from the repository root. The two programs stream the actual training, validation and test questions through their dataset readers. They need only the Python standard library. For a shorter run, add `--split test` to either command. Use a separate process for model inference.

```bash
python -m research.tests.check_individual_replay data-local/pbe/alexandria.sqlite data-local/atlas-index
python -m research.tests.check_contrast_replay data-local/pbe/alexandria.sqlite data-local/contrast-index
```

Each check verifies the database and the partition files, reconstructs each question, reads the printed values as decimals and grades an independently calculated answer. The individual check reads the hull threshold from the question. The paired check swaps records, converts units and handles withheld values. It also compares the entire test result and prompt order with the archived control. No model weights or API calls are needed.

Each split emits a SHA-256 digest over its ordered UTF-8 prompts, separated and terminated by zero bytes. For paired prompts the order within each trio follows the evaluation export. Both commands check the reconstructed results against the [six recorded prompt streams](evidence_replay.json). The standard release verifier checks the totals and consistency of that file without regenerating the questions.

| Partition | Individual questions | Paired questions | Errors from ignoring units in paired questions |
| --- | ---: | ---: | ---: |
| Training | 4,613,129 | 6,919,692 | 1,352,973 |
| Validation | 582,466 | 873,699 | 171,175 |
| Test | 582,319 | 873,477 | 170,616 |
| Total | 5,777,914 | 8,666,868 | 1,694,764 |

The decimal controls reproduced all 14,444,782 reference decisions, including the required source IDs. The two task families reuse the same PBE calculation archive. A successful replay validates the generated inputs and grading. It does not measure a trained model's ability to answer.

### Evaluate a model

The single-record benchmark exposes label frequency bias. A test model can copy a record ID while ignoring the properties entirely. Use the paired benchmark for checking reversals and missing evidence. Both are derived from the same 5,777,914 calculations. They do not supply independent experimental evidence.

Use the unpacked SQLite file at `$root/pbe/alexandria.sqlite`. Set `root` to an absolute working directory. Each preparation stage requires a fresh index folder, verifies the release hash and writes about 23 MB of integer offsets. The binary offsets can be regenerated from the database. No materialized prompt corpus is required.

```bash
bash research/reproduce.sh "$root" instructions
bash research/reproduce.sh "$root" contrast
python -m research.compare_units "$root/pbe/alexandria.sqlite" "$root/contrast-index" --limit 100 --export questions.jsonl
python -m research.compare_units "$root/pbe/alexandria.sqlite" "$root/contrast-index" --limit 100 --answers answers.jsonl
```

The first command prepares one fixed task per row by hashing shard and ordinal. The audit reconciles the entire offset sequence with an independent SQL pass. A separate loader in the second command pairs successive rows within each chemical split. It omits the two final unpaired rows. Two high bits of a hash of the identifiers set field priority. Move to the next field if a value is missing, nonfinite or tied. Lower bits vary the displayed units, ordering of the masked question and side of the withheld value. In each trio, one question uses the original record order, the next reverses it while retaining the units by position, and the last masks one value. Decimal arithmetic converts the displayed quantities. The trainer uses the original values for generating the labels.

The CLI defaults to validation. Limits count complete trios sampled at even strides. The example exports 300 JSONL prompts. Each line contains one prompt string. Supply a raw JSON object per line in exactly the exported order, for example `{"id":"agm000000001","decision":"unknown"}` with the appropriate first ID and response. Extra fields, duplicate keys, commentary and invented IDs cannot pass. The grader checks line counts and reports a digest of the ordered prompts. Compare it between runs. Use `--split test` only for a frozen evaluation. The export contains related prompts together, so send each in a fresh session. Do not infer the answer from another response in the group. Keep any public development examples separate from blind claims.

For accelerator tuning, use `services/analysis/config/rlhf/atlas_sft.yaml`. Point the config at the prepared `contrast-index` and SQLite file, or set `root` above to the absolute path of the service's data directory. Use a locally cached checkpoint matching the pinned revision or change model_id to a local folder prepared by `python -m research.weights /absolute/model 1.5B`. From services/analysis, run `python -m app.ml.rlhf.train_sft --config config/rlhf/atlas_sft.yaml` in the dedicated research environment. The sample accelerator schedule uses 21,845 training pairs and 682 validation pairs with three questions per pair. It does not load the test split. For the single-record diagnostic use mode `individual` with `atlas-index`. These limits count records. The response-only trainer rejects a context that truncates any target token. Distributed execution, larger base models and full-corpus tuning require separate compute validation.
