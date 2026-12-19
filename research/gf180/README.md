# GF180MCU cross-simulator benchmark

Copyright 2022 GlobalFoundries PDK Authors. The [source PDK](https://github.com/google/globalfoundries-pdk-libs-gf180mcu_fd_pr/tree/9f992d5a9186d1f7820c58f039c484ad35b2edea) is distributed under the accompanying Apache License 2.0. SPECTRA changed the representation of the public regression data, restored signs on PMOS sweeps and added two sets of simulation results. No affiliation or endorsement is implied.

The compressed CSV contains 331,218 comparisons at the typical corner for five transistor families. Voltages are signed with respect to the source. Positive current enters the drain. Columns identify devices, W/L in µm, temperature in °C, sweep type, three bias voltages and three drain currents in A. Source workbooks contain HSPICE footers. These are model regression references. They cannot substitute for independent probe-station or wafer data.

Each combination of geometry and temperature contributes five gate-voltage sweeps at low drain bias and six drain-voltage sweeps at zero body bias. Temperature order and junction geometry follow the pinned upstream regression script. The 3.3 V body bias label of 2.48 V is used literally. High relative errors at low current can reflect simulator settings and reference rounding.

To reproduce from the repository root with ngspice 44.2 installed, use a fresh directory. Downloads are pinned by SHA-256. The original PDK files stay intact. The runner disables global variation and mismatch in temporary copies and repeats the baseline for every point. A discrepancy fails the run. The other GMIN value is the only intended change in the paired comparison.

```bash
python -m research.foundry cache/gf180
python -m research.gmin cache/gf180
```

The scripts regenerate the analysis service's device atlas. To compare archived and newly computed CSV values, decompress before hashing. The gzip file header contains a timestamp. The simulator uses a relative tolerance of 1e−7, absolute current tolerance of 1e−20 A and voltage tolerance of 1e−10 V. Runs use the PDK's model temperatures. Simulators and versions may give different results.
