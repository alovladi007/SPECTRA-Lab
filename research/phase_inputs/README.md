# Phase study inputs

The near-direct screen uses the 50 meV/atom formation window and all element counts.
These are the exact SQL expansions consumed by [the trainer](../phase_triage.py).
Each CSV contains one row per calculation, with zero-based source shard and record
positions. See [the protocol and interpretation](../phase_risk.md) for units,
selection rules, exclusions and the held-out split.

| Selection | Settings and example | Source rows | Compositions | File |
| --- | --- | ---: | ---: | --- |
| All pass, at least two calculations | [agree.json](agree.json) | 24,304 | 9,991 | [phase-agree.csv](phase-agree.csv) |
| Mixed outcomes | [default.json](default.json) | 50,394 | 14,874 | [phase-evidence.csv](phase-evidence.csv) |

[model.json](model.json) preserves the default 196-review export with the leading
selection. [last-gates.json](last-gates.json) separates hull and electronic
failures across the eight transfer windows. Counts across windows include
repeated compositions. The published [model and held-out rankings](../../services/analysis/app/research/atlas/phase_triage.json)
remain the reference for replay. Floating-point refits can vary with CPU and BLAS.

From the repository root, use Python 3.12 and NumPy 2.3.5.

```sh
(cd research/phase_inputs && sha256sum -c SHA256SUMS)
p=research/phase_inputs
python -m research.replay_phase_risk "$p/agree.json"
python -m research.replay_phase_risk "$p/default.json"
python -m research.replay_phase_triage "$p/model.json"
work=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 python -m research.phase_triage "$p/phase-agree.csv" "$p/phase-evidence.csv" --output "$work/triage.json"
```

To regenerate the underlying rows, restore the [database](../README.md#restore-the-database-models-and-offline-studio)
and use the same shell.

```sh
db=data-local/pbe/alexandria.sqlite
python -m research.replay_phase_risk "$p/agree.json" --database "$db" --csv "$work/phase-agree.csv"
python -m research.replay_phase_risk "$p/default.json" --database "$db" --csv "$work/phase-evidence.csv"
cmp "$work/phase-agree.csv" "$p/phase-agree.csv"
cmp "$work/phase-evidence.csv" "$p/phase-evidence.csv"
python -m research.phase_transfer_rows "$db" > "$work/last-gates.json"
cmp "$work/last-gates.json" "$p/last-gates.json"
```

Adapted from the Alexandria Materials Database, PBE 2025.07.02,
[Cavignac et al.](https://doi.org/10.1088/2515-7639/ae6620),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
SPECTRA grouped scalar properties by reduced composition, screened the
calculations, trained a disagreement model and audited its predictions.
