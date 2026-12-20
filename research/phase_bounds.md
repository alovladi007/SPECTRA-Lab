# How much does an uncertain formation difference change a mixture?

## Protocol recorded before calculating bounds

Use the same 1,957 held-out compositions as the [anchor model](phase_risk.md).
Include all 5,504 rows from their verified 50 meV/atom expansions. Keep
the anchor, pass decisions and roster fixed. Previous window and mixture
studies establish nominal results. This study asks how far they could move
under bounded changes to the formation differences.

For each alternative with nominal difference d in meV/atom, allow any
difference in [max(0, d − b), d + b]. The anchor stays at zero. Treat all
choices inside that box as possible. These scenarios cannot reorder the
anchor below another calculation. The radius b is an assumed tolerance,
not a fitted error bar. Do not perturb hulls or gaps. Never mix functionals.

* Primary setting uses a 25 meV/atom inclusive window, radius 5 meV/atom
  and exponential scale 10 meV/atom. Report nominal and attainable lower
  and upper means of the normalized weight on failures. Also count how
  many compositions necessarily, possibly or never reach 25% failure weight.
  Assign equality to the upper decision. The threshold is a sensitivity
  diagnostic with no physical interpretation.
* Secondary comparisons use windows 5, 10, 25 and 50, radii 0, 1, 5, 10
  and 25, and equal weights or exponential scales 10, 25 and 50, all in
  meV/atom. Require window + radius ≤ 50 so omitted alternatives cannot
  enter. Report the number with any failing alternative under the same
  extrema. A composition with the anchor alone contributes zero.
* Normalize inside each composition, then average compositions equally.
  Give the anchor unit weight. An alternative has weight zero outside
  the window and either 1 or exp(−d/scale) inside. To maximize failure
  share, use the smallest allowed difference for failures and the largest
  for passes. Reverse these choices to minimize it. Each weight is
  nonincreasing in distance. Failure weight divided by total weight is
  nondecreasing in each failure weight and nonincreasing in each passing
  weight. The resulting bounds are attained simultaneously because choices
  are independent in this scenario.
* Verify nominal outcomes against the published witnesses and both SQL
  expansions. Check the extrema by enumerating every corner for small
  families. Sampling intervals and these deterministic bounds answer
  different questions. Neither supplies phase abundances.

Source credit goes to Alexandria Materials Database PBE 2025.07.02,
Cavignac et al., [doi:10.1088/2515-7639/ae6620](https://doi.org/10.1088/2515-7639/ae6620),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
SPECTRA grouped calculations and evaluated sensitivity of their weights.

## Results

Open **Phase sensitivity → Mixture bounds**. At 25 meV/atom, with a
10 meV/atom exponential scale and a ±5 meV/atom tolerance, mean failure
weight ranges from 7.15% to 14.20% across the fixed roster. Its nominal
value is 10.76%. This includes all 1,957 compositions, even if the anchor
is the only row remaining inside the chosen window. The
[eligible-cohort study](phase_transfer.md) uses a different denominator.

| Tolerance (meV/atom) | Mean weight range | Always ≥25% | Can cross 25% | Always below 25% |
|---:|---:|---:|---:|---:|
| 0 | 10.76–10.76% | 412 | 0 | 1,545 |
| 1 | 9.94–11.52% | 388 | 55 | 1,514 |
| 5 | 7.15–14.20% | 260 | 274 | 1,423 |
| 10 | 4.48–17.05% | 94 | 540 | 1,323 |
| 25 | 0–23.39% | 0 | 829 | 1,128 |

At the primary settings 621 compositions must contain a failure, 140
can gain or lose their last failure in the window, and 1,196 cannot
contain one. Compare that to the smaller count above the weight threshold.
A single failure need not carry much weight. In the same window and
tolerance, equal weights yield a nominal 17.13% with extrema 14.72–18.87%.

Search for **Cr1Cs1F4**. Its eight rows include four failures.
The share changes from 35.90% nominal to as little as 18.90% or as much
as 53.82%. **Bi1Cl3Hg1** has a wider attainable range, 26.45–62.55%, yet
remains above 25% throughout. A wide range need not change the decision.

## Rebuild and replay

Use the two verified 50 meV/atom [SQL expansions](phase_risk.md).
The build keeps all 3,547 alternatives for the held-out anchors in the
published model. It checks source hashes, unique IDs, screen decisions,
anchor identity, window membership, pass counts and witness correspondence.
The default CSV operation checks the shipped bytes. Add --write to regenerate.

```sh
python -m research.phase_bounds --csv agree.csv mixed.csv
python -m research.phase_bounds
node research/tests/test_phase_bounds.mjs
python -m unittest research.tests.test_phase_bounds
python -m research.phase_bounds SPECTRA-mixture-bounds.json
```

Every export contains controls, provenance, all per-composition bounds
and the selected family's raw formation and decision rows. The independent
replay compares the full result with a numerical tolerance of 1e-11.
The tests enumerate all corners for 1,927 families with at most eight
alternatives at the primary window and tolerance for exponential and equal
weights. They replay all 64 settings from the browser model in Python,
including the remaining larger families. Use Node 22.18 or later.
