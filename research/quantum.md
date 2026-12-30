# Quantum simulation and convergence

Open **Research studio → Quantum simulation**. The browser uses stored first-principles spectra and forces to recalculate densities of states, conduction-valley curvature, displacement sensitivity and harmonic heat capacity. The **Reference cells** view repeats the electronic study for cubic silicon carbide and diamond. The **Candidate checks** view separately audits the earlier GPAW and CHGNet studies. No measurements or files leave the browser.

## Silicon geometry and evidence

SPECTRA extracted [Alexandria PBE 2025.07.02](https://alexandria.icams.rub.de/data/pbe/2025.07.02/) record `agm003157600`, zero-based row 57,528 in shard 18. The original lattice, site positions and scalar gaps are retained in [the atlas](../services/analysis/app/research/atlas/quantum.json). The [archive manifest](alexandria.json) supplies the input hash. Adapted from [Cavignac et al.](https://doi.org/10.1088/2515-7639/ae6620) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The cell contains two silicon atoms at fractional coordinates (0, 0, 0) and (¼, ¼, ¼). We align the face-centered cubic primitive to the ASE convention at the recorded volume of 40.85717074 Å³. The conventional cubic length is 5.46734014 Å. The builder checks the lattice metric within 10⁻⁷ Å² and holds the geometry fixed.

## Electronic calculations

[GPAW](https://gpaw.readthedocs.io/tutorialsexercises/electronic/bandstructures/bandstructures.html) ran nonmagnetic PAW-PBE calculations on Γ-centered meshes with 0.01 eV Fermi broadening. The convergence series varies one numerical parameter per step. The reported energy is the extrapolated GPAW energy per atom. The SCF stopping criteria include 10⁻⁶ eV in energy change and 10⁻⁸ eV² in eigenstate residual per valence electron. Four valence electrons per atom put the energy stopping scale at 0.004 meV/atom. Substantially smaller shifts should be treated as numerical noise. The stopping criterion supplies no strict error bound for the gap. Twelve bands were requested, with the first eight included in the eigenstate convergence criterion and retained in full. Band energies are in eV. The browser computes all gaps from unbroadened levels, using the maximum of band 4 and the minimum of band 5 for the sampled fundamental gap. The direct gap minimizes their separation at the same k point.

| Mesh | Cutoff (eV) | Energy (eV/atom) | Sampled gap (eV) |
| --- | ---: | ---: | ---: |
| 4³ | 200 | −5.302038 | 0.730916 |
| 4³ | 300 | −5.305999 | 0.730707 |
| 4³ | 400 | −5.306623 | 0.730261 |
| 6³ | 400 | −5.387470 | 0.743666 |
| 8³ | 400 | −5.397378 | 0.645548 |

**The last mesh step of the original series fails the default convergence test.** The 6³ to 8³ changes are −9.91 meV/atom and −98.12 meV in gap. A 5 meV threshold would accept the last cutoff refinement at 4³ while missing this sampling error.

Two further calculations hold the 8³ density fixed at 400 eV. The [ASE fcc path](https://docs.ase-lib.org/ase/dft/kpoints.html) follows L–Γ–X–W–K–Γ at 121 points. Its gap is 0.604874 eV, with the lowest empty state on Γ–X and a minimum direct separation of 2.549923 eV. The separate 12³ integration mesh has 72 irreducible representatives and a 0.605044 eV gap. Their agreement tests sampling at one density. Neither establishes a converged density. The Alexandria reference gives 0.6488 and 2.5566 eV. This comparison is computational, with no experimental validation, spin–orbit coupling or quasiparticle correction.

The electronic DOS uses normalized k-point multiplicities, two spin states per level and Gaussian broadening. It integrates to 16 states per primitive cell over the eight retained bands. Only the DOS display is broadened. The conduction fit uses three, five or seven uniformly spaced points centered on the lowest sampled Γ–X energy. With wave number in Å⁻¹ and curvature in eV Å², the longitudinal mass in free-electron units is 7.61996422 divided by the second derivative. Three points exactly determine a quadratic. Wider windows expose sensitivity to nonparabolicity. At the original 8³ density the fitted masses are 0.9582, 0.9585 and 0.9590 electron masses. The five-point minimum is 83.86% of the Γ–X distance from Γ.

### Refinement protocol

Retain the original silicon study in full. Its compact JSON encoding with the two extension fields removed has SHA-256 `22930a3c971646a6e0b3fd453dbfeafa43ff0455d23f5e95c461e8804cfda222`. The extension keeps the original test for adjacent self-consistent runs. Both |ΔE| ≤ 5 meV/atom and |Δgap| ≤ 5 meV must hold. All steps remain visible, including failures. Changing the threshold in the browser leaves the energies and sampling unchanged.

1. Increase the Γ-centered mesh in steps of two through 24³ at 400 eV. After the 12³ to 14³ step passed and the next step failed, we added 26³ and 28³ to test how long apparent agreement lasts. This changes both the charge density and the k points used to identify band extrema.
2. At 12³ repeat with 300 and 500 eV cutoffs, reusing the identical 400 eV calculation. This checks basis sensitivity on one common integration grid. The 28³ calculation uses only the 400 eV cutoff.
3. For the 12³, 16³, 20³, 24³ and 28³ solutions, diagonalize at fixed density at the same 121 k points as the original 8³ study. Subtract each path’s valence maximum, then compare all 968 ordered energy levels to the preceding path. The resulting RMS and maximum absolute differences isolate density sensitivity at fixed sampling. This comparison treats bands by energy rank across degeneracies.
4. With the 28³ density, divide every original Γ–X interval into eight. A separate fixed-density calculation evaluates all 249 points. Nested subsets contain 32, 63, 125 and 249 samples. Each subset gives an independently refitted valley position and longitudinal mass at three window sizes. The gap column uses the smallest sampled separation of the conduction minimum and valence maximum on this segment. Fits estimate curvature only.

Use **Electronic bands → Self-consistent density** to compare the six stored densities. The original 8³ selection uses its separate 12³ fixed-density DOS mesh. The refined options integrate the corresponding self-consistent mesh directly. The band plot and DOS share the selected path’s valence reference.

### Silicon results

All ten added meshes used a 400 eV plane-wave cutoff. Each change compares with the preceding even mesh, starting from the original 8³ run. The table groups energy changes below the SCF stopping scale. The JSON retains each value at the reported precision.

| Mesh | Reduced k points | Gap (eV) | Absolute ΔE (meV/atom) | Δgap (meV) | Both within 5 |
| --- | ---: | ---: | ---: | ---: | --- |
| 10³ | 47 | 0.613345 | 1.572 | −32.2025 | No |
| 12³ | 72 | 0.605689 | 0.292 | −7.6563 | No |
| 14³ | 104 | 0.607296 | 0.060 | +1.6072 | Yes |
| 16³ | 145 | 0.612421 | 0.013 | +5.1246 | No |
| 18³ | 195 | 0.618799 | <0.004 | +6.3784 | No |
| 20³ | 256 | 0.613498 | <0.004 | −5.3008 | No |
| 22³ | 328 | 0.607826 | <0.004 | −5.6720 | No |
| 24³ | 413 | 0.605753 | <0.004 | −2.0736 | Yes |
| 26³ | 511 | 0.605850 | <0.004 | +0.0970 | Yes |
| 28³ | 624 | 0.607323 | <0.004 | +1.4736 | Yes |

**The last three mesh steps pass both thresholds.** The gap can oscillate as the closest point to the conduction minimum shifts between grids. The 28³ energy is −5.399319 eV/atom. At fixed 12³ sampling, raising the cutoff from 300 to 400 eV changes the energy by −0.6412 meV/atom and the gap by −0.4423 meV. Raising it again to 500 eV gives changes of −0.3447 meV/atom and −0.0528 meV. These comparisons test adjacent settings and cannot establish a global error bound.

Holding the path fixed separates charge-density effects from the movement of the nearest sampled k point. Between the 24³ and 28³ densities the matched path gap shifts by +0.0080 meV, with 0.00462 meV RMS and 0.0211 meV maximum shift over the 968 aligned levels. The 28³ density gives a path gap of 0.605593 eV and a minimum direct gap of 2.550643 eV. The uniform 28³ grid gives a 1.7303 meV larger gap at the same nominal density. All electronic levels in the archive are rounded to 10⁻⁷ eV.

The dense Γ–X sweep retained the original sampled minimum at 26/31 of the segment. The sampled gap therefore stays at 0.605593 eV for all four subsets. The five-point fit moves from 0.838575 to 0.839016 of the Γ–X distance. The associated longitudinal mass changes from 0.958455 to 0.958088 electron masses. The three-point fit on the closest samples gives 0.957448. These fits are sensitive to rounding at small spacings. A minimum elsewhere in the Brillouin zone remains possible.

### Cubic silicon carbide and diamond

The [structure library](structures.md#rebuild-and-verify) supplies two [JARVIS-DFT 3D v11](https://figshare.com/articles/dataset/jdft_3d-7-7-2018_json/6815699/11) geometries. Credit Kamal Choudhary, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SPECTRA pinned each selected row by SHA-256, translated the origin onto the first site and restored ideal cubic symmetry at the original volume. The builder checks the metric within 5 × 10⁻⁶ Å² and the relative fractional coordinates within 3 × 10⁻⁶. It retains both input and transformed coordinates. The two sites are Si and C in space group 216 for `JVASP-8158` and C and C in space group 227 for `JVASP-91`.

At 8³ the cutoff increases from 400 to 500 to 600 eV. At 600 eV the mesh increases to 12³ and 16³. Each final density supplies a 121-point L–Γ–X–W–K–Γ calculation and its own weighted 16³ DOS. These cells use the same nonmagnetic PAW-PBE settings and band counts as silicon. JARVIS reports OptB88vdW gaps. Functional, geometry, basis and sampling differences all affect a comparison to those values.

| Cell | Path gap (eV) | Minimum direct (eV) | 16³ gap (eV) | 12³ → 16³ Δgap (meV) | 12³ → 16³ ΔE (meV/atom) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cubic SiC | 1.369124 | 4.521377 | 1.369122 | +0.0247 | −0.0108 |
| Diamond | 4.123766 | 5.586434 | 4.126070 | −21.0348 | −0.0060 |

**Diamond fails the default mesh test.** The total energy barely changes while the sampled gap moves by more than 21 meV. The 500 to 600 eV cutoff step also exceeds the energy threshold at −5.659 meV/atom. Keep this spectrum as a sensitivity example. Cubic SiC passes both final comparisons, with no claim of experimental agreement.

**Follow-up at 700 eV.** A separate [matched diamond study](diamond.md)
repeats the calculation at denser sampling. At 24³ and 700 eV, the last
mesh and cutoff refinements each satisfy the two original 5 meV criteria.
The uniform grid gives a 4.1258954 eV gap and the matched path gives
4.1236023 eV. The eighth band at Γ still shifts by −5.3034 meV relative to
the valence maximum. The original Studio comparison and exported historical
series remain unchanged. The follow-up spectra, checks and commands are
available in the linked study.

## Vibrations and thermal response

A 2 × 2 × 2 primitive supercell contains 16 atoms. GPAW computed forces for two opposite pairs of displacements, ±0.01 and ±0.02 Å, at 300 eV on a 2³ Γ-centered electronic grid. The atlas retains each raw force vector and total force drift. [Phonopy](https://phonopy.github.io/phonopy/phonopy-module.html) uses drift-corrected forces, space-group symmetry and two symmetrization passes to construct harmonic force constants. Frequencies are signed, with negative values denoting imaginary modes. The step sensitivity compares ordered frequencies, so an eigenvector crossing can change the mode represented by a rank.

The vibrational DOS uses a separate 16³ half-shifted mesh. The shift avoids the Γ translations and permits time reversal but breaks some fcc point-group operations. Phonopy therefore uses 2,048 representatives with weight 2/4,096 each. The DOS integrates to six modes per cell. The harmonic heat capacity per mole of atoms uses the unbroadened q mesh and the Bose oscillator factor [x/(2 sinh(x/2))]² with x = hν/(kT), normalized by the two atoms per primitive cell. The interface withholds heat capacity if a mesh frequency is negative.

At 28.085 u the Γ optical triplet is 15.43335 THz for the 0.01 Å pair and 15.43297 THz for the 0.02 Å pair. The largest difference between matched frequency ranks anywhere on the path is 0.11216 THz. The smaller pair gives a mesh minimum of 0.27952 THz and a 300 K harmonic heat capacity of 19.901 J mol⁻¹ K⁻¹. Residual Γ translations below 10⁻⁶ THz remain in the raw export.

The separate q-mesh test holds the force constants and 28.085 u masses fixed for each displacement pair. Shifted 8³, 16³, 24³, 32³ and 48³ meshes give integration benchmarks at 5, 30, 100, 300 and 1200 K. The interactive controls use the 16³ mesh. Smaller minimum frequencies at higher sampling density matter most at low temperature. At 5 K the ±0.01 Å values increase from 0.004655 J mol⁻¹ K⁻¹ on 8³ to 0.005009 on 16³ and 0.005017 on 48³. At 300 K all five estimates agree to six decimals. These checks leave the force calculation and the real-space interaction range unchanged.

The acoustic speed estimate fits the three closest samples along Γ–L and Γ–X through the origin. For frequency in THz and angular wave number in Å⁻¹, the slope multiplied by 0.2π gives km/s. A second estimate from only the nearest point reports the finite-window sensitivity. These estimates retain the finite interaction range of the supercell.

Changing the mass rescales all frequencies by the square root of 28.085 u divided by the selected mass. The uniform-mass approximation omits isotope disorder. Finite supercell range, fixed geometry and neglected anharmonic terms limit thermal and stability conclusions.

## Reproduction

Run from the repository root. Routine tests require NumPy 2 and Node 22.6 or newer.

```sh
node --experimental-strip-types research/tests/test_quantum.mjs
python -m unittest research.tests.test_quantum
python -m research.quantum_replay /path/to/spectra-si-run.json
python -m research.quantum_replay /path/to/spectra-JVASP-8158-run.json
python -m research.tests.test_quantum_browser /path/to/studio.html --browser /path/to/chromium
```

The silicon browser export contains the full input atlas, all settings, the broadened curves and the derived values. The Python verifier compares the atlas to this checkout and independently integrates Gaussian states, fits the valleys with NumPy, checks energy changes and recomputes heat capacity. The local file picker also verifies every exported field before replacing any settings. The two pairs of columns in the silicon DOS CSV have separate axes. Each reference cell has its own JSON and two electronic CSV files. Reopen each JSON in the study that produced it. Original silicon exports remain readable and select the initial 8³ density. No external application is required to read or export a run.

For the full electronic and force calculation use a separate Python 3.12 environment with BLAS, LAPACK and Libxc. The release used Python 3.12.16, Libxc 7.1.2 and the versions in the atlas. The generator checks the SHA-256 of each uncompressed GPAW PAW setup, including files found through a local GPAW_SETUP_PATH override. Install the scientific stack, then run a fresh cache outside tracked files.

```sh
python -m pip install numpy==2.3.5 scipy==1.18.1 ase==3.27.0 gpaw==25.7.0 gpaw-data==1.2.1 phonopy==4.16.0 spglib==2.8.0 phonors==0.10.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
python -m research.quantum data-local/si-cache data-local/si-recomputed.json
```

Use `--baseline-only` to regenerate just the original silicon study through 8³ and its fixed-density samples. Use `--source data-local/inputs/alexandria_00018.json.bz2` to re-extract and verify the original shard. Otherwise the input comes from the checked-in geometry. Compare observables numerically across BLAS and compiler versions. Use a new cache after changing the method or dependencies.

For a shorter replay of both dispersions and all q-mesh benchmarks from the four saved force arrays, only ASE, Phonopy and NumPy are needed.

```sh
python -m research.quantum_replay --forces
```
