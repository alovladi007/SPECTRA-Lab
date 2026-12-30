# Gap ranking beyond the development shard

## Frozen evaluation protocol

The question is whether a frozen score can prioritize unfamiliar chemical systems for a follow-up calculation. The positive label is an Alexandria PBE gap of at least 0.5 eV. The target is a computed property of a specific structure. Neither device suitability nor an experimental band gap follows from it.

**Population.** Begin with all 5,777,914 archived calculations. Exclude every chemical system appearing anywhere in shard 0, including systems present only in its validation and test data. Retain later records with a gap. Within each remaining system, take the record with the lowest SHA-256 rank of its native ID after prefixing it with `spectra-transfer-v1|`. This gives every system one vote even when thousands of structures share the same elements.

Use the original [system fold](screening_data.py) to keep calibration (fold 1) separate from testing (fold 0). Rank each partition by the same prefixed digest of the system. Reserve the first 2,048 calibration systems. The target is 8,192 test systems. For an interrupted CPU run the only fallback sizes are 4,096 or 2,048 test systems. Use the largest complete tier at the reporting cutoff, regardless of score. Do not use test labels for fitting.

**Comparators.** Score the original formula and space-group prompt with the verified Qwen2.5-0.5B-Instruct checkpoint alone and with its archived SPECTRA LoRA adapter. The adapter is never refitted on this cohort. Refit a character TF-IDF logistic control on the adapter's original training examples, using case-sensitive 1–4 character sequences. Fit three separate logistic probability calibrators and one standardized three-score logistic combination on the calibration partition alone. Preserve the raw ordering for each single model. Rank the combination by its fitted log odds.

**Endpoints.** Average precision is primary. The secondary decision is precision among the highest-ranked tenth of systems. Also report ROC area, Brier loss, reliability bins and review budgets of 1%, 2%, 5%, 10%, 20% and 50%. When the last group ties, report the expected yield under random selection within that group. Fractional yields represent expectations. Compare the four fixed rankings with 2,000 paired bootstrap resamples of held-out systems, using seed 914227 and percentile intervals. Report differences for adapter versus base, adapter versus character control and combined versus each of the adapter and control. Intervals condition on the chosen cohort definition, weights and calibration fit. They do not include training variability or guarantee transfer to another database. The base model's pretraining corpus may overlap materials literature.

## Reproduce

Use the [research environment](requirements.txt) and the [archive restoration procedure](README.md#restore-the-database-models-and-offline-studio). The input directory contains `pbe/alexandria.sqlite` and `base-small/`. No network access or hosted inference is needed after restoration.

```sh
HF_HUB_OFFLINE=1 python -m research.lm_transfer data-local data-local/transfer.csv --threads 2
python -m pytest -q -o addopts='' research/tests/test_lm_transfer.py
```

The scoring command verifies the database, checkpoint files, adapter and SHA-256 of the full shard 0 CSV projection. The [original split procedure](screening_data.py) reconstructs the training subset with seed 731. A score replay can differ slightly with numerical libraries, CPU instruction sets and thread counts.

The scorer writes batches of 16. Before resuming it checks each row against the frozen sample, verifies finite scores and requires a newline after the final row. Preserve the original file before recovering a partial write and resume from a copy ending at the last complete batch. At staging, `research.lm_transfer_report` automatically selects the largest complete tier. An optional `--test-count` must match that tier.

Data are derived from [Cavignac et al., Alexandria Materials Database](https://doi.org/10.1088/2515-7639/ae6620), PBE release 2025.07.02, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The selection, labels and scores are SPECTRA transformations. Refer to the [archived weight checks](weights.py), upstream [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and the license packaged with the exact checkpoint for model terms.

## Results on the complete tier

The character model is a strong first choice for this screen. It ranked
the 8,192 held-out systems more effectively than the adapted Qwen model.
Combining all three scores found five additional positives in a budget of
819. The paired intervals include zero for that comparison. This study
does not establish that running the two neural scores improves on the
character model alone.

Of 2,048 calibration systems, 274 met the gap threshold. Among the test
systems, 1,092 met it (13.33%). Always predicting the calibration fraction
gives a test Brier score of 0.1155. Lower Brier scores indicate better
probability estimates. Average precision measures ranking across thresholds.

| Ranking | Average precision (95% interval) | ROC area | Brier score | Expected hits in 819 | Precision in 819 |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | 0.1236 (0.1157–0.1329) | 0.4773 | 0.1155 | 75.69 | 9.24% |
| Qwen with SPECTRA LoRA | 0.6000 (0.5703–0.6315) | 0.9315 | 0.0704 | 513.04 | 62.64% |
| Character n-grams | 0.6626 (0.6320–0.6944) | 0.9429 | 0.0645 | 552 | 67.40% |
| Combined | 0.6672 (0.6366–0.6988) | 0.9446 | 0.0638 | 557 | 68.01% |

The original model and the adapter have ties at the review boundary.
The expected yields average over possible choices from these groups.
A realized list contains integer counts. The primary comparison uses
paired resampling to preserve the correlation between the rankings.

| First ranking minus second | Change in average precision, 95% interval | Change in precision at 10%, 95% interval |
| --- | --- | --- |
| Adapter minus base | +44.81 to +50.58 pp | +49.81 to +57.01 pp |
| Adapter minus character model | −8.65 to −3.69 pp | −7.69 to −1.68 pp |
| Combined minus adapter | +4.70 to +8.51 pp | +3.05 to +8.05 pp |
| Combined minus character model | −0.39 to +1.34 pp | −0.73 to +2.44 pp |

Here pp means percentage points. The calculation used the full planned
tier and 2,000 paired resamples. CPU scoring resumed twice from validated
batch boundaries. No training or cohort changes occurred between batches.
Independent experimental measurements remain necessary before inferring
physical band gaps.

### Inspect and replay

Open **Models → Gap ranking on new chemical systems**. Select a review
budget and inspect the reliability bins and paired differences.
The JSON export includes the source digests and the selected view. The
[compressed scores](models/transfer/scores.csv.gz) allow an offline
recalculation without loading either neural checkpoint.

```sh
# Verify the published scores and rebuild the metrics byte for byte.
python -m research.lm_transfer_report
# Also reconstruct the selected records from the full verified database.
python -m research.lm_transfer_report --database data-local/pbe/alexandria.sqlite
```

Only when publishing a regenerated run, stage a complete score file with
`python -m research.lm_transfer_report --database data-local/pbe/alexandria.sqlite --stage data-local/transfer.csv --test-count 8192`.
This writes the compressed rows and the Studio projection. Check the
results before updating the release hashes.
