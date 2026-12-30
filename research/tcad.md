# Silicon MOS capacitor

Open **MOS capacitor** in the research studio. Choose the bulk polarity, dopant density, oxide thickness, flat-band voltage and silicon mesh. Click a curve or use the gate slider to inspect one bias. The depth slider follows the nonuniform mesh from the oxide interface into the bulk. The local simulation works offline and uses no device or measurement service.

**Sweep CSV** saves 121 simulated points and their first-integral references. **Export MOS study** saves the inputs, constants, provenance, sweep, selected depth profile, convergence series and derivative checks in JSON. Both exports use SI electrical quantities per unit area. Densities labelled cm⁻³ and lengths labelled nm are explicit exceptions. In the display, 1 F/m² equals 1,000 fF/µm² and 1 C/m² equals 100 µC/cm².

## Physical scope

The model assumes an ideal metal gate, charge-free SiO₂ and uniformly doped silicon at 300 K. The independent flat-band input represents the work-function offset. All dopants are ionized. Carriers follow a slow change of bias in thermal equilibrium. The model omits traps, oxide leakage, contact resistance, dopant-dependent band-gap narrowing, Fermi–Dirac corrections, confinement and frequency effects. It provides a numerical benchmark for ideal equilibrium electrostatics. It has no calibration against measured devices.

| Quantity | Value used | Reference |
| --- | --- | --- |
| Elementary charge, Boltzmann constant, vacuum permittivity | 1.602176634 × 10⁻¹⁹ C, 1.380649 × 10⁻²³ J/K, 8.8541878188 × 10⁻¹² F/m | [NIST, 2022 CODATA](https://physics.nist.gov/cuu/pdf/all.pdf) |
| Relative permittivity of silicon and SiO₂ | 11.7 and 3.9 | [K. Banerjee, ECE 122A, lecture 11, slide 16](https://courses.ece.ucsb.edu/ECE122/122_F15Banerjee/Slides/Lecture%2011.pdf#page=16) |
| Intrinsic silicon concentration | 9.65 × 10⁹ cm⁻³ | [P. P. Altermatt et al., J. Appl. Phys. 93, 1598–1604 (2003)](https://doi.org/10.1063/1.1529297) |
| Effective densities of states for electrons and holes | 2.8 × 10¹⁹ and 1.04 × 10¹⁹ cm⁻³ | [H. Spieler, A Semiconductor Device Primer, part IX.2.a](https://web.mit.edu/22.09/ClassHandouts/LBL%20Detector%20Course%20Spieler/IX-2a-Diodes.pdf) |

The final pair only screens for possible degeneracy. Amber marks a chosen warning level of max(nₛ/Nc, pₛ/Nv) ≥ 0.10. The solver still returns its classical result. A small numerical error cannot establish physical validity in this regime.

## Equations and solver

Use positive depth into silicon and potentials relative to neutral bulk. Let σ equal +1 for p-type silicon and −1 for n-type. Neutrality gives p₀ − n₀ = σN and p₀n₀ = nᵢ². With thermal voltage Vₜ = kT/q, the Boltzmann populations are n = n₀ exp(u), p = p₀ exp(−u), where u = ψ/Vₜ. Charge density is q[(p − p₀) − (n − n₀)]. The strong inversion marker uses σψₛ = 2Vₜ ln[max(p₀,n₀)/nᵢ].

Define z = x/Lᴅ with Lᴅ² = εSi Vₜ/[q(p₀ + n₀)] in SI, P = p₀/(p₀ + n₀), B = 1 − P, Cₒₓ = εox/tox, β = Cₒₓ Lᴅ/εSi and g = (Vg − Vfb)/Vₜ. The normalized boundary-value problem is

$$
-u''(z) = P(e^{-u}-1)-B(e^u-1),\quad -u'(0)=\beta(g-u_s),\quad u(32)=0.
$$

The finite-volume grid places M + 1 nodes at xᵢ = a[exp(i ln(1 + 32Lᴅ/a)/M) − 1], with a = 0.5 nm. The first half cell retains the interfacial silicon charge. Each face contributes the difference in adjacent potentials divided by the spacing. Damped Newton steps use tridiagonal elimination and limit each update to 1.5 thermal volts. The maximum absolute dimensionless charge residual must fall below 10⁻⁸ and the maximum undamped change in u below 10⁻¹⁰. The solver reports failure after 80 steps.

The sweep starts at flat band and advances in both directions to ±1.5 V of gate offset in steps of 25 mV. Each branch reuses the last solution. The selected profile and four mesh checks start independently from zero. Gate charge is Qg = Cₒₓ(Vg − Vfb − ψₛ). The sum of Qg, integrated silicon charge and the signed back-contact charge must vanish. Differentiating the discrete system gives J du/dg = β e₀ and hence C = Cₒₓ(1 − duₛ/dg). The selected bias includes a separate derivative check using the gate charges at ±0.1 mV.

For the semi-infinite solution, integrate Poisson’s equation once using vanishing field and potential in the far bulk. The signed surface displacement in units of εSi Vₜ/Lᴅ is

$$
D(u)=\operatorname{sgn}(u)\sqrt{2[P(e^{-u}-1+u)+B(e^u-1-u)]}.
$$

Bisection solves uₛ + D(uₛ)/β = g. Then C = Cₒₓ D′/(β + D′), with D′(0) = 1. This reference is independent of the mesh and supplies no starting values to Newton iteration. See [H.-S. P. Wong, MOS basics, slides 2-11 through 2-14](https://dunham.ece.uw.edu/ee531/MOS_Basics.pdf) and [Purdue EE 606, exact-charge C–V theory](https://engineering.purdue.edu/~ee606/downloads/T6.PDF#page=5).

## Reproduce and verify

Run these commands at the repository root. The Python replay uses the standard library. The TypeScript tests use Node 22.18 or later. Browser checks require Playwright, a Chromium executable and the local Studio preview.

~~~sh
python -m research.tcad simulated-mos-300K.json
python -m unittest research.tests.test_tcad
node research/tests/test_tcad.mjs
python -m research.tests.test_tcad_browser /path/to/chromium /path/to/studio.html
~~~

The Python replay independently solves the full sweep, selected profile, mesh series and probe points in physical units. It eliminates from the bulk toward the gate, opposite to the browser’s direction. The comparison checks field names, discrete settings and numerical agreement, with explicit absolute tolerances for small flux differences. The tests also cover the linearized flat-band depth response, polarity reversal, mass action, finite-volume charge and derivative balance, endpoint settings, invalid inputs and changed exports.

With the default p-type 10¹⁶ cm⁻³ stack, 15 nm oxide, −0.15 V flat-band voltage and 384 cells, the largest absolute deviation from the semi-infinite result over 121 biases was 3.58 µV in surface potential and 9.69 × 10⁻⁶ of Cₒₓ in capacitance. The largest absolute charge imbalance was 4.45 × 10⁻¹⁴ C/m². At Vg = 0.850 V the surface potential error fell from 46.2 µV at 96 cells to 0.723 µV at 768 cells, consistent with second-order convergence.
