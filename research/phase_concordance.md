# Does the gap ordering survive a change of source?

## Protocol recorded before scoring

Use the existing 4,646 one-to-one composition and space-group links from
[the crosswalk](catalog.py), the complete linked Alexandria families and
[geometry comparisons](verify_pairs.py). The multiplicities and original
screening studies are known. This is a retrospective comparison of computed
gap contrasts. It cannot validate the conflict classifier directly because
JARVIS does not supply its complete near-direct target in this crosswalk.

* **Primary** — Keep only links graded close. Within each reduced composition
  take the two linked space groups with the greatest separation in Alexandria
  fundamental PBE gap. Orient from lower to higher PBE gap. Break ties at
  each end by smaller space-group number. Require separation at least
  0.10 eV (inclusive, tolerance 1e-10 eV). No formation cutoff in the
  primary analysis. Exclude ties in PBE. Each composition contributes once.
* **Endpoint** — Score 1 if the JARVIS optB88-vdW gap rises, 0 if it falls
  and 0.5 for an exact tie. Report mean, all three counts and mean absolute
  error of the signed contrast relative to PBE. A fair random orientation
  has expected score 0.5. For a negative control flip whole element sets
  together under a symmetric null. Use 4,999 sign draws and a one-sided
  upper tail with one added to numerator and denominator.
* **Uncertainty** — Sort element sets lexically, resample entire sets with
  replacement 2,000 times and recompute composition-weighted scores. Report
  linearly interpolated 2.5 and 97.5 percentiles for optB88-vdW, mBJ and
  their paired score difference (mBJ minus optB88-vdW). Use xorshift32
  seed 8219 for resampling and 8221 for flips. Suppress intervals and
  randomization tails below ten element sets. Empty selections give no score.
* **Secondary** — Repeat with mBJ, close plus loose and all geometry grades.
  Test 0.05 and 0.50 eV PBE separations. Repeat with both endpoints within
  50, 100 or 200 meV/atom of the minimum across the entire Alexandria
  family, including unlinked calculations. Apply geometry and energy filters
  before choosing endpoints. Missing formation anywhere excludes the family
  under a finite cutoff. Use 1e-9 meV/atom upper tolerance. No use of JARVIS
  gap ordering to select the pair. These overlapping comparisons are exploratory.

The source crosswalk already conditions on JARVIS optB88-vdW and mBJ gaps
of at least 0.1 eV. It excludes ambiguous links and changed source records.
Results do not generalize automatically to metals or unmatched structures.
Selecting PBE extremes can exaggerate PBE contrasts. Shared geometry and
related calculation methods can induce agreement. No energies from separate
functionals enter a common minimum or physical mixture.

Sources include Alexandria PBE 2025.07.02, Cavignac et al.,
[doi:10.1088/2515-7639/ae6620](https://doi.org/10.1088/2515-7639/ae6620),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and
[NIST JARVIS-DFT](https://jarvis.nist.gov/), Figshare files
[38521619](https://ndownloader.figshare.com/files/38521619) and
[64391379](https://ndownloader.figshare.com/files/64391379).
SPECTRA linked calculations, checked structures and computed gap contrasts.

## Results for the pinned crosswalk

Open **Phase sensitivity → Gap ordering**. The initial view uses the
primary comparison. Every row in this table requires a PBE separation of
at least 0.10 eV. Scores give half credit for ties.

| Geometry | Window (meV/atom) | Compositions | Element sets | optB88-vdW | mBJ |
|---|---:|---:|---:|---:|---:|
| Close | All | 251 | 242 | 97.01% | 92.83% |
| Close | 50 | 122 | 120 | 96.72% | 86.89% |
| Close | 100 | 186 | 181 | 95.97% | 89.25% |
| Close | 200 | 222 | 216 | 96.62% | 90.09% |
| Close or loose | All | 288 | 278 | 96.01% | 91.67% |
| All | All | 322 | 307 | 93.94% | 89.13% |

Of 4,123 linked compositions, 3,729 have a single link. Only 394 have
multiple linked space groups before applying geometry or gap requirements.
The primary comparison contains 243 optB88-vdW agreements, seven reversals
and one tie. The score interval is 94.74–98.82%. No random orientation draw
reached the observed score, giving a corrected tail probability of 0.0002.
This control assumes independent sign symmetry across element sets under
the null. It does not model errors in the original electronic calculations.

mBJ preserves 233 orders and reverses 18 with no ties. Its score interval
is 89.49–95.92%. The paired difference is −4.18 percentage points
(−7.55 to −0.99). Mean absolute errors on the signed change are 0.129 eV
for optB88-vdW and 0.281 eV for mBJ. Neither comparison determines which
method is more accurate against measurement.

For example, choose **Cl1K1**. PBE rises by 0.2465 eV from space group
221 to 225, while optB88-vdW falls by 0.022 eV and mBJ falls by 0.107 eV.
The space-group 221 endpoint is 77.66 meV/atom above the family minimum,
so this comparison drops out of the 50 meV/atom window. Compare Alexandria
agm003157250 and agm003269520 with JARVIS JVASP-8586 and JVASP-1145.

## Reproduction

From the repository root run the following commands. The optional database
pass checks the pinned digest and all 24,796 Alexandria rows across the
4,123 represented families. The source crosswalk and geometry labels are
pinned derivatives. Rebuilding those requires the original inputs listed in
[the research guide](README.md) and the existing catalog and geometry scripts.

```sh
python -m research.phase_concordance --database "$db"
node research/tests/test_phase_concordance.mjs
python -m unittest research.tests.test_phase_concordance
python -m research.phase_concordance SPECTRA-gap-order.json
```

**Export gap comparison** includes every selected pair, the current
composition, geometry grades, source locations, both energies, family
minimum, controls and derived statistics. Zero in the window setting
means unrestricted. The browser selects endpoints in one pass. Python
independently enumerates all ordered pairs and compares every export field
with absolute numerical tolerance 1e-11. It checks three source SHA-256
digests and rejects edited results. A valid change of focus within the
cohort is allowed. The test uses Node 22.18 or later for native TypeScript
and covers all 36 settings.

Resampling uses the upper 32 bits of the product of each unsigned generator
word and the element-set count as a zero-based row index. Each bootstrap
draw contains as many sets as there are distinct sets. For the randomization
control a high bit of one retains the observed sign. A zero reverses it.
