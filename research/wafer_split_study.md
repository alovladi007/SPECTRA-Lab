# Selecting a wafer sampling strategy across overlapping splits

## Question

The [first experiment](wafer_confirmation.md) chose a design on a single reference split. This follow-up asks whether choosing one strategy by its average reference RMS across the five Studio splits reduces error on an independent later wafer. It compares this rule with making a separate choice on each split and with using D-optimal sampling throughout.

## Results with 36 fit marks

Differences are paired means ± one Monte Carlo standard error. Negative values favor the common strategy. The [complete results](wafer_split_study.csv) include all three budgets.

| Simulated field | Common plan RMS (nm) | Difference from per-split selection (nm) | Difference from D-optimal (nm) | Unanimous splits | Later repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smooth field | 0.43954 | +0.00010 ± 0.00024 | +0.00077 ± 0.00031 | 2.7% | 33.4% |
| Local excursion | 0.55446 | +0.00002 ± 0.00031 | -0.00311 ± 0.00047 | 2.1% | 35.4% |
| Edge noise | 0.99345 | -0.00144 ± 0.00061 | +0.00608 ± 0.00067 | 2.8% | 38.2% |
| Mark errors | 1.41840 | +0.00002 ± 0.00060 | +0.00148 ± 0.00088 | 2.9% | 34.8% |

At 36 marks the five splits chose the same plan on just 2.1% to 2.9% of reference wafers. For the smooth, local-excursion and mark-error fields, differences from selecting separately were smaller than one paired standard error. For the edge-noise field the common strategy reduced later RMS by 0.00144 nm relative to separate choices. A fixed D-optimal plan gave 0.00608 nm lower mean RMS than that common strategy. The common strategy performed better than D-optimal with a local excursion. The choice of comparator and simulated noise distribution both matter.

Use split comparisons to identify unstable rankings. Even after averaging across splits, the strategy with the lowest reference mean repeated on only 33.4% to 38.2% of later wafers at this budget. These exploratory summaries cover multiple scenarios and budgets without adjustment for multiple comparisons.

## Protocol

For each simulated field, use 1,024 new matched pairs of 300 mm wafers. The first reference seed is 930000. Advance by two per pair and use the next seed for the later wafer, ending at 932047. The same seeds generate all four scenarios. Keep the cubic vector Huber model, measurement grid, scenarios and strategy definitions from the first study.

Each pair is evaluated at 20, 36 and 60 fit marks with split seeds 413, 701391, 2026, 317 and 8197. Each split withholds 42 of 213 noisy sites. The union contains 138 distinct sites and the ten pairwise intersections range from 6 to 11 sites. The experiment performs 368,640 fits including both wafers.

For a fixed budget and reference wafer, calculate the arithmetic mean of the five held-out vector RMS values separately for each strategy. Select the lowest mean. Break exact ties in the order D-optimal, space filling and alternating. The Studio comparison table credits every minimum for its descriptive win counts. Here a single strategy must be selected. A majority vote and a minimum average need not agree.

On the later wafer, evaluate that strategy on each of the five original designs. The mark positions vary by split. Within each split, keep training and audit coordinates fixed across wafers. Refit using only the later training marks and then score the reserved measurements. Give the five scores equal weight. Compute both comparators on those same splits. No later score affects selection.

The independent sampling unit for uncertainty is a wafer pair. Average differences across splits **within each pair** first. Compute each Monte Carlo standard error as the sample standard deviation of those 1,024 paired values divided by 32. This accounts for reuse of the same wafer across splits. Scenarios and budgets share random draws. Repeated measurements of the same marks can be noisy, and these simulated wafers have no temporal correlation. Use real independent lots to evaluate a process.

## Reading the CSV

| Field | Definition |
| --- | --- |
| reference, refit | Mean reference and later RMS of the strategy chosen by average reference RMS |
| single | Mean later RMS from separately selecting the best reference plan on each split |
| information | Mean later RMS using D-optimal on every split |
| vsSingle, vsInformation | Selected strategy minus the corresponding comparator on the later wafer, in nm |
| truthVsSingle | Difference from per-split selection on the 208 noiseless offset sites, in nm |
| repeat | Fraction of pairs where the same strategy minimizes mean RMS across the five splits on both wafers |
| agreement | Mean fraction of individual reference splits selecting the common strategy |
| allAgree | Fraction of reference wafers with unanimous individual split winners |
| wins_* | Counts of the selected reference strategy across 1,024 pairs |
| *_se | Monte Carlo standard error of the corresponding estimate |

## Reproduce

Use Node.js 22.18+ from the repository root. The short test checks deterministic strategy selection and the standard error calculation on two new pairs, then validates all archived summaries. The full calculation writes to a separate temporary directory.

```bash
set -e
node research/tests/test_split_study.mjs
out=$(mktemp -d)
for scenario in 0 1 2 3; do
  node research/wafer_split_study.mjs "$scenario" 1024 > "$out/$scenario.csv"
done
awk 'FNR == 1 && NR != 1 {next} {print}' "$out"/[0123].csv > "$out/results.csv"
diff -u research/wafer_split_study.csv "$out/results.csv"
```
