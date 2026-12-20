# Does the best sampling plan repeat on the next wafer?

With 36 fit marks, the plan that won on the reference wafer won again on **32.7% to 33.7%** of the independently simulated later wafers across four scenarios. In the edge-noise scenario, picking the reference winner made its reference error look about 0.027 nm better than a prespecified D-optimal plan. On the later wafer the selected plan averaged 0.00869 nm **higher** error than D-optimal (paired Monte Carlo standard error 0.00076 nm). Choose the plan before collecting the confirmation wafers and report their errors separately.

## Results with 36 fit marks

Each row describes the strategy with the smallest reference RMS in each pair. The strategy stays fixed for the later wafer. Values are means of wafer-level root mean square (RMS) vector errors, in nm.

| Simulated field | Reference | Later, frozen coefficients | Later, refitted | Later, scored on noiseless grid¹ | Repeat win |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smooth field | 0.4242 | 1.9803 | 0.4396 | 0.1879 | 33.4% |
| Local excursion | 0.5430 | 2.0460 | 0.5625 | 0.4034 | 32.7% |
| Edge noise | 0.9398 | 2.1812 | 0.9734 | 0.4625 | 33.7% |
| Mark errors | 1.3607 | 2.4863 | 1.4072 | 0.2188 | 32.8% |

¹ All models fit noisy training marks. The noiseless grid is used only for scoring. In the mark-error scenario the reserved measurements can themselves contain errors. The large difference between 1.4072 and 0.2188 nm illustrates the effect of a noisy evaluation target.

The [48-row table](wafer_confirmation.csv) includes three prespecified designs, the reference winner and budgets of 20, 36 and 60 marks. In the 36-mark edge-noise case, 64.8% of D-optimal refits and 61.5% of refits with the selected plan fell within the illustrative 1 nm limit. A mean error under a limit does not guarantee that each wafer meets it.

## Protocol

- Use the existing [Studio generator](../apps/web/src/app/dashboard/research/waferStudy.ts). For pair index i from 0 through 4,095 the reference seed is 920000 + 2i and the later seed is one greater. Reuse the same 4,096 seed pairs across scenarios, designs and budgets. The four scenarios are matched counterfactuals.
- Each simulated 300 mm wafer has 213 noisy sites. Use spatial split seed 413 to reserve 42 sites across six sectors and keep the other 171 available for design. Use the same split on both wafers.
- Fit cubic vector Huber models with D-optimal (`information`), space filling (`coverage`) and alternating designs. Rank designs within budget on the 42 reserved reference sites, resolving exact ties in that order. The selected design reuses one of these fits. The experiment runs 294,912 fits in all.
- Evaluate the unchanged coefficients on the later wafer, then fit fresh coefficients on its same selected sites. Score both predictions against the same 42 reserved later observations. Separately score the refit on 208 noiseless offset sites. No later measurement participates in design selection.
- Report the average per-pair difference for each comparison. Each `_se` uses the sample standard deviation of the corresponding per-pair quantity divided by 64. The study uses one spatial split and independent field draws between wafers. Temporal correlation, tool drift and other split geometries may change the result. These simulations provide no measured fab evidence or process qualification.

## CSV fields

`reference`, `frozen`, `refit` and `truth` correspond to the four error columns above. `delta` is refit minus frozen. `gap` is refit minus reference. `relative` and `relativeTruth` subtract the corresponding D-optimal score at the same budget on the same later wafer. Negative values indicate lower error. `met` is the fraction of refit scores at or below 1 nm. Only the winner row reports `repeat`, the fraction of pairs with the same winner on both wafers, and counts of the three reference-winning strategies.

## Reproduce

Run from the repository root with Node.js 22.18 or later. The quick test independently scores eight pairs, checks the two-pair standard errors and verifies consistency of all archived rows. The full run below uses a fresh temporary folder.

```bash
set -e
node research/tests/test_wafer_study_confirmation.mjs
out=$(mktemp -d)
for scenario in 0 1 2 3; do
  node research/wafer_confirmation.mjs "$scenario" 4096 > "$out/$scenario.csv"
done
awk 'FNR == 1 && NR != 1 {next} {print}' "$out"/[0123].csv > "$out/results.csv"
diff -u research/wafer_confirmation.csv "$out/results.csv"
```

The checked-in CSV uses nine decimal places for noninteger estimates. The printed precision supports regression checks. Use the paired Monte Carlo errors to interpret effect sizes.
