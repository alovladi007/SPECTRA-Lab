# Silicon MOS capacitor

Open **MOS capacitor** in the research studio. Choose the bulk polarity, dopant density, oxide thickness, flat-band voltage and silicon mesh. Click a curve or use the gate slider to inspect one bias. The depth slider follows the nonuniform mesh from the oxide interface into the bulk. The local simulation works offline and uses no device or measurement service.

**Sweep CSV** saves 121 simulated points and their first-integral references. **Export MOS study** saves the inputs, constants, provenance, sweep, selected depth profile, convergence series and derivative checks in JSON. Both exports use SI electrical quantities per unit area. Densities labelled cm⁻³ and lengths labelled nm are explicit exceptions. In the display, 1 F/m² equals 1,000 fF/µm² and 1 C/m² equals 100 µC/cm².

## Compare a local C–V table

Under **Compare measured C–V**, choose a CSV or paste it in acquisition order. Confirm that the table represents quasi-static operation at 300 K. The browser takes these conditions from your declaration. High-frequency or other-temperature measurements require a different model. No measurements are bundled. The comparison runs in memory without uploading the table or writing it to browser storage. **Clear measurements** removes it from the panel.

Use UTF-8 with a single unquoted header row, comma separators and one reading per line. A minimal header is `gate_V,cap_F_m2`. Use finite decimal numbers, optionally with a decimal point and a base-10 exponent. The limits are 512 KiB, 5,000 readings and 128 sweeps.

| Column | Accepted headers | Meaning |
| --- | --- | --- |
| First | `gate_V`, `gate_mV` | Gate bias relative to the substrate, in V or mV |
| Second, capacitance per area | `cap_F_m2`, `cap_fF_um2`, `cap_uF_cm2`, `cap_nF_cm2` | F/m², fF/µm², µF/cm² or nF/cm² |
| Second, total capacitance | `cap_F`, `cap_nF`, `cap_pF`, `cap_fF` | F, nF, pF or fF. Enter a positive active gate area in µm². Dividing pF by µm² gives F/m² |
| Optional third | `sweep` | Use `forward` for increasing voltage or `reverse` for decreasing voltage |

Each contiguous labeled run must be monotone, allowing repeats. Without labels the direction of the voltage steps determines the sweep. At a reversal the first turning-point reading belongs to the incoming sweep. Any repeats at the turn begin the return sweep. Use explicit labels to resolve ambiguous turns or noisy voltage steps. The panel never sorts the readings or joins separate sweeps.

The comparison interpolates the finite-volume capacitance linearly between adjacent simulated biases, spaced 25 mV apart. It uses the exact node value at a grid point. Out-of-range rows retain their input values with null estimates and residuals. The Boltzmann warning applies if either bracketing node reaches the threshold. Nonpositive readings are flagged and retained.

Residuals are input minus simulated capacitance per area. The plot and table show individual residuals in fF/µm². For each sweep, first average the residuals at each distinct in-range voltage. Give each voltage equal weight in the signed mean, mean absolute error, root mean square error and maximum absolute error. This avoids giving repeated readings extra weight. Repeats with opposite errors can cancel, so inspect the individual rows. A sweep without overlap has no error statistics.

**Export C–V comparison** creates a separate `spectra.mos-comparison.v1` JSON file containing the decoded CSV and local filename when applicable, conversion factors, declared conditions, all sweeps, interpolation brackets, row-level residuals, summary statistics and limitations. Treat this file as measurement data. Its `simulation` member is the original `spectra.mos-capacitor.v1` packet and can be extracted for independent replay. The comparison does not estimate uncertainties, fit parameters or validate a device.

### Verify a comparison independently

Run the following against the saved report and the original instrument
file. Supply the independently known gate area in µm² for total capacitance.
Omit the area for an already normalized input.

```sh
python -m research.tcad_compare comparison.json --csv original.csv --area-um2 10000
```

The verifier solves the electrostatics in Python, then reconstructs each
sweep and every residual from the checked simulation grid and CSV. It
checks the direction, repeated samples, out-of-range biases, interpolation
brackets, warning flags, units and statistics. It reads only paths you
supply. The filename embedded by the browser is metadata.

Omit both options to verify the internal arithmetic without an original
source. That mode cannot detect coordinated changes to the input table and
results. The file comparison is exact after UTF-8 decoding and removal of
an initial byte-order mark. Pasting into a browser can normalize line
endings. Save the original export and acquisition settings separately.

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

Run these commands at the repository root. The Python replay uses the standard library. The TypeScript tests use Node 22.18 or later. Browser checks require Playwright and a Chromium executable. The full study check uses the local Studio preview and the separate comparison check uses esbuild.

~~~sh
python -m research.tcad simulated-mos-300K.json
python -m unittest research.tests.test_tcad
node research/tests/test_tcad.mjs
node research/tests/test_tcad_compare.mjs
python -m research.tests.test_tcad_browser /path/to/chromium /path/to/studio.html
python -m research.tests.test_tcad_compare_browser /path/to/chromium /path/to/esbuild
~~~

The comparison checks use arithmetic controls and the model’s own simulated sweep. The browser check bundles the MOS component alone with esbuild and the installed web dependencies. It runs offline at desktop and phone widths, checks file and paste input, repeats, reversals, area conversion, range changes and the separate export, then replays the embedded simulation. These are software checks without experimental results.

The Python replay independently solves the full sweep, selected profile, mesh series and probe points in physical units. It eliminates from the bulk toward the gate, opposite to the browser’s direction. The comparison checks field names, discrete settings and numerical agreement, with explicit absolute tolerances for small flux differences. The tests also cover the linearized flat-band depth response, polarity reversal, mass action, finite-volume charge and derivative balance, endpoint settings, invalid inputs and changed exports.

With the default p-type 10¹⁶ cm⁻³ stack, 15 nm oxide, −0.15 V flat-band voltage and 384 cells, the largest absolute deviation from the semi-infinite result over 121 biases was 3.58 µV in surface potential and 9.69 × 10⁻⁶ of Cₒₓ in capacitance. The largest absolute charge imbalance was 4.45 × 10⁻¹⁴ C/m². At Vg = 0.850 V the surface potential error fell from 46.2 µV at 96 cells to 0.723 µV at 768 cells, consistent with second-order convergence.
