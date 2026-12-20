# SPECTRA research archive

This branch combines the SPECTRA-Lab source, adapters and research results with the full SQLite index, both Qwen base checkpoints, the training splits and the standalone Studio. All parts are ordinary Git objects. No LFS credentials or external model host are needed to restore them.

## Phase study and original files

Open [SPECTRA-Phase-Study.html](studio/SPECTRA-Phase-Study.html) locally for the
55-block Studio. The [training rows and replay instructions](../research/phase_inputs/README.md)
reproduce its conflict analysis. The older SPECTRA-Studio.html remains
available from the pinned restore command. The latest build passed
[the archive and browser checks](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50674491337).

The [original files](../originals/README.md) include 5,113,332,490 bytes
of upstream data. Verify them independently of the runtime assets with
`python3 originals/restore.py` from the repository root.
The [manifest](../originals/sources.json) records each original URL and SHA-256.

| Group | Upstream files | Git parts | Bytes |
| --- | ---: | ---: | ---: |
| alexandria | 58 | 116 | 3,568,660,327 |
| diffraction | 2 | 37 | 1,425,514,966 |
| diode | 6 | 6 | 18,990 |
| gf180 | 9 | 9 | 20,190,248 |
| jarvis | 3 | 5 | 97,653,752 |
| optics | 6 | 6 | 60,530 |
| sem | 5 | 5 | 1,233,677 |
| Total | 89 | 184 | 5,113,332,490 |

For a smaller checkout with just the raw source data and research code,
use the [source archive branch](https://github.com/alovladi007/SPECTRA-Lab/tree/artifacts/polymorph-sources).
SECOM and SKY130 are bundled with the research code. Use
`python3 -m research.restore_benchmarks data-local` to recover the Matbench and
literature inputs. The [coverage notes](../research/README.md#archive-coverage-and-separate-downloads)
explain which metadata snapshots are available. See the
[source notes](../research/README.md#sources-and-redistribution) for the
scope of the processed tables and the credited authors.

## Restore from the complete checkout

Use Python 3.11 or newer with SQLite and LZMA support. Allow about 35 GB of free space for the clone, working files and restored copies. A file system that supports hard links is required. Keep the database read-only while the service runs.

```bash
git clone --depth 1 --single-branch --branch artifacts/semiconductor-discovery https://github.com/alovladi007/SPECTRA-Lab.git
cd SPECTRA-Lab
python -m research.restore_assets --plan
python -m research.restore_assets --offline
python -m research.restore_assets --check
python -m research.verify --db data-local/pbe/alexandria.sqlite
```

For a smaller download, clone only the `research/polymorph-atlas` branch with the same flags and run `python -m research.restore_assets`. That command can read directly from the pinned GitHub commit. Use an optional selection from the table to retrieve one group. A complete installation takes about 5.6 GB beyond the checkout.

| Selection | Output under `data-local/` | Purpose |
| --- | --- | --- |
| `database` | `pbe/alexandria.sqlite`, archive, source manifest and notes | 5,777,914 records from 58 PBE shards |
| `model` | `base-medium/` | Qwen2.5-1.5B-Instruct for screening and title routing |
| `small` | `base-small/` | Qwen2.5-0.5B-Instruct for the smaller screening adapter |
| `indexes` | `atlas-index/` and `contrast-index/` | Original row partitions for individual and paired supervision |
| `studio` | `SPECTRA-Studio.html` | Open in a modern browser for offline exploration |

The command checks each part and each assembled file against [the release manifest](../research/asset_manifest.json). A failed transfer can be resumed by repeating the command. It verifies saved partial data before resuming and refuses to overwrite an existing file with different contents. Run one restore per output directory at a time. Use `--output` to change the directory or `--source` to specify a separate artifact checkout.

The [research guide](../research/README.md) covers service configuration and the scientific scope of the index. The database contains SPECTRA’s complete indexed scalar projection. The original Alexandria structure archives are separately available under `originals/files/alexandria`. The SQLite file itself omits full electron densities and atomic geometries. The [Alexandria notice](alexandria/README.md) describes the transformation and CC BY 4.0 attribution. The two Qwen directories include their original Apache 2.0 licenses. The [trained adapters](../research/models) remain separate from the base checkpoints.

The training indexes contain little-endian row offsets for the distributed SQLite release. Keep the split manifests with them. The Studio embeds a compact atlas for browser use. Connect the analysis service to the restored SQLite file to query the complete database.

## Verification

The [checkpoint upload](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50427972620) verified both upstream revisions. The first [full restore job](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50428740800) validated all 5,777,914 SQLite rows, the original model digests and the training partitions before a subsequent browser test timed out. The [final Studio build and Chromium run](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50430332257) passed all six recovery tests and all fifteen Studio areas, including the SEM downloads.

## December 20 Studio update

The [research source](https://github.com/alovladi007/SPECTRA-Lab/commit/94214ba538fbb73ce9bcd75aada17545675d53e6) includes space-group filtering, ranked fixed-composition PBE comparisons, the simulated overlay study and its worst-case replay, coating sensitivity checks and the inspection and literature reviews. The wafer audit holds measurements out of every fit. The inspection study tracks records gained or lost as capacity changes. The composition study compares disjoint cohorts, and the authenticated dashboard carries the mounted index’s source metadata through exports. The portable Studio has 50 independently decoded data blocks. In **Models → Compare screening lists**, review all six archived rankings, change the budget and trace the selections back to each of 2,048 original test records. Changing tabs releases previously decoded data. Use the column arrows on narrow displays or focus a wide table and use the keyboard. The authenticated dashboard can also query the entire restored SQLite index. See the [research guide](../research/README.md) for data coverage, simulation assumptions and reproduction commands.

To keep an older standalone file while installing the new one, restore into a different output directory. The command refuses to overwrite a file with different contents.

```bash
python -m research.restore_assets studio --offline --output data-local/studio-2026-12-20
python -m research.tests.check_preview data-local/studio-2026-12-20/SPECTRA-Studio.html
```

The preview check requires Python and Node.js. The HTML itself runs locally without a server. The database, training partitions, original base weights and their upstream notices are unchanged.

The [Studio verification](https://github.com/alovladi007/SPECTRA-Lab/actions/runs/50609840598/job/156163470101) exercised all 15 areas in both the standalone and signed-in versions. The job matched the archived HTML against a clean build, passed 142 Python tests, and checked the 12,288 screening cutoffs. The same run checked 3,493,908 supported composition scores across 582,319 held-out calculations. All differences were within tolerance and no classifications changed at 0.5. The model using space groups abstained on two records. The separate Qwen screening replay showed CPU-dependent differences, documented below. The current build adds daily inspection limits and a warning when the full index cannot be confirmed. Its HTML SHA-256 is `fd440d1c5a3b95d2983a55b86d1865d033e1e1328c2fea122ab7a7e6169cc0b7`. The [research guide](../research/README.md) describes the full row checks, held-out screening cohorts and CPU replay commands. The original 58 scalar CSV projections and the composition training array can be reconstructed from the SQLite file.

The [evidence replay results](../research/evidence_replay.json) cover 5,777,914 individual and 8,666,868 paired questions generated from the indexed calculations. They contain fingerprints and control totals for all three splits. The two [evidence verification commands](../research/README.md#verify-the-questions-offline) stream these questions without writing millions of training examples to disk.

## Study checkpoints

The [study supplement](studies/README.md) saves 336 checkpoint files, two screening control reports and 27 earlier trial files in a [separate ZIP](studies/SPECTRA-Study-Checkpoints.zip). It is optional and independent of the 398 runtime parts. The supplement includes its own checksum list. [Verification instructions](studies/README.md#inspect-the-saved-work) cover the saved family, wafer and chronological inspection studies. See [the model replay notes](../research/README.md#trace-a-change-in-the-screening-list) for differences in neural predictions on different CPUs.

To check the ZIP directly in this checkout, run `python -m research.tests.check_study_archive --offline`. This reads the local ZIP without installing the studies. It checks all 366 member digests, compares the saved symmetry fit and both control rankings against the released files, and checks the composition family counts, 213 inspection fit intervals and all 648 wafer configurations.
