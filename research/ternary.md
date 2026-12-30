# Ternary decomposition

Open **Materials search → Ternary diagrams**. Choose a system and enter three
nonnegative atom amounts with a positive total. Percentages, counts and ratios
are equivalent. A zero amount selects the opposite binary edge. The keyboard
controls and composition table cover the same selections as the triangle.
Tapping near a vertex selects that exact composition. Other taps set approximate
percentages. Use the fields for precise ratios.

For example, 25 Cu, 30 In and 45 Se atoms give 10% Cu, 30% InSe and 60%
CuInSe₂ by atom, with a mixture formation energy of −0.39930 eV/atom.
The CuInSe₂ preset selects one phase at −0.41421 eV/atom. These quantities
refer to fractions of the total atoms. Formula-unit, mass and volume fractions
would require different conversions.

## Data and coverage

The eight closed systems use 3,662 distinct calculations at 708 reduced
compositions. The counts below include shared elements and binary edges in
each applicable diagram.

| System | Calculations | Compositions | Hull vertices | Lower facets |
| --- | ---: | ---: | ---: | ---: |
| Al-Ga-N | 389 | 73 | 7 | 5 |
| As-Ga-In | 591 | 108 | 5 | 3 |
| Cs-I-Pb | 416 | 93 | 11 | 11 |
| Cu-Ga-Se | 686 | 119 | 14 | 16 |
| Cu-In-Se | 908 | 136 | 10 | 11 |
| Ge-Sb-Te | 383 | 85 | 6 | 4 |
| Li-Nb-O | 347 | 87 | 14 | 17 |
| N-O-Si | 582 | 51 | 11 | 10 |

[Cavignac et al., Alexandria PBE](https://doi.org/10.1088/2515-7639/ae6620),
[2025.07.02 release](https://alexandria.icams.rub.de/data/pbe/2025.07.02/),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SPECTRA selected
and grouped records, calculated the envelopes and added interactive
decompositions. Retain the source and changes with redistributed results.

## Method and limits

The generator checks the pinned SQLite digest and scans the material table
once. Each system includes the three pure elements, all three binary pairs and
the ternary set. It rejects missing subsystems or formation energies. The
lowest energy at each reduced composition is sufficient because replacing a
higher-energy polymorph with that minimum preserves atom balance. Native IDs
break exact energy ties.

SciPy's Qhull wrapper constructs the convex hull of two independent atom
fractions and PBE formation energy per atom. The generator keeps downward
faces, checks that their projected areas sum to the whole triangle and
checks every minimum against every supporting plane. Facet and vertex
indices are sorted for repeatability.

At the selected composition the browser solves for barycentric phase
weights. It rejects weights outside [0, 1] by more than 10⁻¹⁰, clips small
roundoff at the boundaries and renormalizes. A result must reproduce every
element fraction and unit total within 10⁻¹⁰. Its weighted energy must agree
with the maximum of all supporting planes within 10⁻⁹ eV/atom. Ties on
coplanar faces can admit multiple equivalent mixtures.

These are numerical checks on a 0 K static-energy approximation. Finite
temperature, configurational entropy, strain, reaction barriers and missing
structures can change phase selection. A calculated mixture cannot establish
experimental stability or a growth recipe. The table reports distances
recomputed from the selected formation energies, which can differ from
Alexandria's separately reported distances.

**Export decomposition** saves the selected system, database and manifest
hashes, native IDs, all composition minima and multiplicities, reported and
recomputed distances, zero-based facet indices, input amounts, normalized
fractions, reconstructed composition, phase weights, energies and residuals.
The element order follows the system key. Energy units in JSON are eV/atom.

## Reproduce offline

Use the existing `data-local/pbe/alexandria.sqlite` index. The reference
build used NumPy 2.3.5 and SciPy 1.17.0. Run from the repository root with
Node and esbuild on PATH. Remove `--check` only to regenerate the atlas.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m research.ternary data-local --check
python -m unittest research.tests.test_ternary -v
python research/tests/test_ternary_browser.py "$CHROMIUM"
```

The tests rebuild all faces, compare the six shared binary diagrams, check
the browser model at every recorded minimum, edge midpoint and facet
centroid, and compare 40 results with direct constrained linear programs
over the minima. The Playwright check exercises the Materials tab offline
at 1240 and 360 pixels. Pass an existing Studio HTML file as its second
argument to test a packaged preview.
