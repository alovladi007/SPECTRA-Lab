# Diamond mesh and cutoff sensitivity

This follow-up preserves both failures in the [released diamond study](quantum.md#cubic-silicon-carbide-and-diamond).
The original 500 → 600 eV step changed the energy by −5.659 meV/atom.
The 12³ → 16³ step changed the sampled gap by −21.035 meV.
Both exceed the original numerical criterion. Each comparison requires
an absolute energy change of at most 5 meV/atom **and** an absolute
uniform-mesh gap change of at most 5 meV.

## Controlled comparisons

The prespecified cutoff check adds 700 eV at 8³. The mesh check adds
20³ and 24³ at 600 eV. Keeping 24³ even if 20³ agrees with 16³ tests
whether successive mesh changes reverse sign. A separate fixed-density
check samples the same 121 points on L–Γ–X–W–K–Γ for each density.
The 16³ path comes from the frozen reference. A repeat 12³ calculation
supplies the earlier density without modifying the original checkpoints.

**Cutoff sweep at 8³.** Changes are relative to the preceding row.

| Cutoff (eV) | Total energy (eV/atom) | Uniform gap (eV) | ΔE (meV/atom) | Δgap (meV) | Within both limits |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 400 | −8.992131154 | 4.0545276 | — | — | Reference |
| 500 | −9.084193980 | 4.1226072 | −92.062827 | +68.0796 | No |
| 600 | −9.089852501 | 4.1259037 | −5.658521 | +3.2965 | No |
| 700 | −9.092566880 | 4.1257245 | −2.714378 | −0.1792 | Yes |

**Mesh sweep at 600 eV.** Only the last two refinements meet both limits.

| Mesh | Total energy (eV/atom) | Uniform gap (eV) | ΔE (meV/atom) | Δgap (meV) | Within both limits |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 8³ | −9.089852501 | 4.1259037 | — | — | Reference |
| 12³ | −9.090254707 | 4.1471050 | −0.402206 | +21.2013 | No |
| 16³ | −9.090260658 | 4.1260702 | −0.005950 | −21.0348 | No |
| 20³ | −9.090259699 | 4.1270659 | +0.000959 | +0.9957 | Yes |
| 24³ | −9.090260556 | 4.1260704 | −0.000858 | −0.9955 | Yes |

The sampled gap rises at 20³ then falls by almost the same amount at
24³. The irreducible conduction minimum moves between fractional
coordinates (0.375, 0.375, 0), (0.35, 0.35, 0) and (0.375, 0.375, 0).
Agreement between 16³ and 24³ alone would conceal that oscillation.

**Common 121-point path at 600 eV.** The independent 12³ rerun reproduced
the released self-consistent record exactly. For all four densities the
sampled path conduction minimum falls at point 50 (zero-based), 23/31 of
the distance from Γ to X.

| Density mesh | Path gap (eV) | Uniform minus path gap (meV) | Path Δgap (meV) | Largest aligned band shift (meV) |
| ---: | ---: | ---: | ---: | ---: |
| 12³ | 4.1237650 | +23.3400 | — | — |
| 16³ | 4.1237664 | +2.3038 | +0.0014 | 0.0018 |
| 20³ | 4.1237674 | +3.2985 | +0.0010 | 0.0014 |
| 24³ | 4.1237666 | +2.3038 | −0.0008 | 0.0011 |

The original 12³ → 16³ gap change shrinks to **+0.0014 meV** on identical
path points. This strongly implicates where the uniform meshes sample the
valley. The path is also discrete and can miss off-path extrema.

## Paired mesh and cutoff check

A second stage added 700 eV calculations at both dense meshes. This gives
two independent approaches to the same final setting. **Both final changes
meet the original gap and total-energy limits at 24³ and 700 eV.**

| Mesh | Cutoff (eV) | Total energy (eV/atom) | Uniform gap (eV) | Path gap (eV) |
| ---: | ---: | ---: | ---: | ---: |
| 20³ | 600 | −9.090259699 | 4.1270659 | 4.1237674 |
| 20³ | 700 | −9.092941115 | 4.1266690 | 4.1236032 |
| 24³ | 600 | −9.090260556 | 4.1260704 | 4.1237666 |
| 24³ | 700 | −9.092949318 | 4.1258954 | 4.1236023 |

| Change | ΔE (meV/atom) | Uniform Δgap (meV) | Path Δgap (meV) | Largest absolute aligned shift (meV) |
| --- | ---: | ---: | ---: | ---: |
| 600 → 700 eV at 20³ | −2.681416 | −0.3969 | −0.1642 | 5.3001 |
| 600 → 700 eV at 24³ | −2.688761 | −0.1750 | −0.1643 | 5.3034 |
| 20³ → 24³ at 600 eV | −0.000858 | −0.9955 | −0.0008 | 0.0011 |
| 20³ → 24³ at 700 eV | −0.008203 | −0.7736 | −0.0009 | 0.0036 |

The cutoff-induced uniform gap change differs by 0.2219 meV between meshes.
On the matched paths that difference is just −0.0001 meV, the reporting
increment of the stored eigenvalues. At 24³, the eighth band at Γ still
moves by **−5.3034 meV** relative to the valence maximum when increasing
the cutoff. Γ occurs twice on the path. The two-observable criterion does
not cover every eigenvalue. These local checks cannot establish an exact
Brillouin-zone gap, a general error bound or experimental agreement.

## Inputs and method

The primitive two-carbon geometry is [JARVIS-DFT 3D v11](https://figshare.com/articles/dataset/jdft_3d-7-7-2018_json/6815699/11)
record `JVASP-91`, credited to Kamal Choudhary under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
SPECTRA translated the origin and restored cubic symmetry at the source
volume. The record fingerprint, lattice, fractional positions and complete
path must match the released study. JARVIS reports an OptB88vdW calculation.
All energies and spectra compared here use SPECTRA's PAW-PBE calculations.

The script reuses `research.quantum_refine` with nonmagnetic GPAW 25.7.0,
Γ-centered meshes, 0.01 eV Fermi–Dirac broadening, 12 bands and convergence
on eight bands. The energy and eigenstate tolerances remain 10⁻⁶ and 10⁻⁸
in the original GPAW settings. The four occupied bands accommodate eight
valence electrons. The sampled gap subtracts the maximum fourth eigenvalue
from the minimum fifth eigenvalue. The minimum direct gap uses both
eigenvalues at each individual k point.

The path calculation restarts from the corresponding self-consistent
density with symmetry disabled. Each spectrum is aligned to its own
valence-band maximum before comparing all eight retained bands point by
point. Stored eigenvalues have seven decimal places in eV.

## Reproduce and inspect

The [spectra](diamond/spectra.json) contain the new calculations, 12³
control, setup fingerprints, cell and path. The [summary](diamond/summary.json)
combines them with the pinned diamond reference in the existing quantum
atlas. The `paired` section records all four comparisons. The largest
aligned shift uses a zero-based path index and one-based band number.
Replay and unit tests require NumPy and the local source tree.

```sh
python -m research.diamond_refine --check
python -m unittest research.tests.test_diamond_refine -v
```

For a new calculation use the [quantum environment](quantum.md) with the
same scientific package versions, Python 3.12.16 and Libxc 7.1.2. From the
repository root on Linux, choose one permitted CPU and a fresh cache.
The virtual-memory ceiling below is under 1 GB.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cpu=$(python -c 'import os; print(min(os.sched_getaffinity(0)))')
(
  ulimit -v 950000
  taskset -c "$cpu" python -m research.diamond_refine \
    --cache data-local/si-quantum/diamond-reproduction \
    --output data-local/diamond-report
)
python -m research.diamond_refine --check data-local/diamond-report
```

Reuse a cache only for the same settings and environment. The calculator
checks cached input and result fingerprints. The path restart also checks
the cell, positions, species and total energy. Compare numerical results
across builds since compilers and linear-algebra libraries may change
roundoff.
