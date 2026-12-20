# SPECTRA study checkpoints

This supplement preserves the intermediate files from the [December 20 research build](https://github.com/alovladi007/SPECTRA-Lab/commit/709c6399d0c0b2b914613c2f2b1ed5c9353a332d). The main restore command installs the runtime assets separately. Studio does not load this ZIP or require any of the checkpoints.

## Inspect the saved work

The ZIP contains 336 study checkpoint files, two control reports, 27 earlier trial files, this guide and a checksum list. Use an empty directory for extraction. From the root of the complete archive checkout with Python 3.11 or later and GNU sha256sum, run the following commands.

```bash
(cd artifacts/studies && sha256sum -c SHA256SUMS)
mkdir -p data-local
mkdir data-local/study-replay
python -m zipfile -e artifacts/studies/SPECTRA-Study-Checkpoints.zip data-local/study-replay
(cd data-local/study-replay && sha256sum -c SHA256SUMS)
study=data-local/study-replay/checkpoints
python -m research.checkpoints --family-study "$study/family-study" --feedback "$study/feedback" --overlay "$study/overlay"
```

Run the steps in order, stopping at any error. The last command compares 5,777,914 composition records in aggregate, all 213 fit intervals and 648 simulated wafer configurations to the repository results. The wafer batches retain the summary statistics from the 4,096-seed study. To regenerate individual trials independently, supply two new empty directories to the [wafer replay driver](https://github.com/alovladi007/SPECTRA-Lab/blob/709c6399d0c0b2b914613c2f2b1ed5c9353a332d/research/tests/replay_wafer.mjs).

| Folder under `checkpoints/` | Files | Verification |
| --- | ---: | --- |
| family-study | 1 | Completed composition groups through Zr1, with the release code digest |
| feedback | 213 | Chronological ranks reconciled to the UCI row order for every fit interval |
| overlay | 24 | Each simulated wafer batch agrees with all 27 corresponding designs |
| refits | 4 | 512 draws per window. Repacking reproduced the released daily ranks and sensitivity JSON byte for byte |
| coating-grid | 40 | Grid and process files for 20 film pairs reproduced the released grid and process JSON |
| coating-repeats | 52 | Reassembled 83 comparisons covering 18,874,368 simulated spectra. The confirmation JSON matched exactly |
| symmetry | 2 | Training input fingerprint and uncompressed rank fit. The fit matches the released compressed model |

The `reports/` folder contains control-only replays for the 0.5B and 1.5B experiments. Both character n-gram controls reproduced every archived score and rank on the common 2,048-material cohort. Their input CSV fingerprints are in the reports. See [the CPU comparison](https://github.com/alovladi007/SPECTRA-Lab/blob/709c6399d0c0b2b914613c2f2b1ed5c9353a332d/research/README.md#trace-a-change-in-the-screening-list) for neural score differences across machines.

Keep `exploratory/` separate. It contains a 32-seed wafer pilot, one lower-resolution optical pair with 512 process samples and a family checkpoint from an earlier script revision. That checkpoint has the same final counts but a different script hash. Do not mix these files into the release directories. Reproduction stages can write output files, so use a separate worktree for new experiments.

## Data sources

The [research guide](https://github.com/alovladi007/SPECTRA-Lab/blob/709c6399d0c0b2b914613c2f2b1ed5c9353a332d/research/README.md) lists the study methods and original notices. The simulated wafer and optical studies are computational experiments. The composition studies and screening reports use the indexed PBE calculations, and SECOM checkpoints contain derived ranks and row identifiers.

| Source | Attribution | Use |
| --- | --- | --- |
| Alexandria PBE 2025.07.02 | [Cavignac et al.](https://doi.org/10.1088/2515-7639/ae6620), [release](https://alexandria.icams.rub.de/data/pbe/2025.07.02/), [terms](https://alexandria.icams.rub.de/about.html), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Scalar projections, index, joined rows, fitted weights, selected structures and derived geometries |
| SECOM | [McCann and Johnston, UCI](https://doi.org/10.24432/C54305), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Original archive, windowed test predictions, labels, refit ranks and summary counts |
| Optical constants | [RefractiveIndex.INFO database](https://github.com/polyanskiy/refractiveindex.info-database/tree/e6d15e364f70de1cad8a96a20f75689f2fba8b21), CC0 | Interpolated Green, Malitson, Luke, Al-Kuhaili, Siefke and Dodge data on a common wavelength grid |
