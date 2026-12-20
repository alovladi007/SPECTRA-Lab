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
