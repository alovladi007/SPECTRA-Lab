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
