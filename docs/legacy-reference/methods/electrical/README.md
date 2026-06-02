# Legacy electrical method modules (damaged originals — Phase 4 reference)

These three files were the original, fuller electrical-characterization
implementations. They suffered markdown-paste damage (smart quotes / lost
indentation) and **do not compile**, so they are NOT imported or run by the
platform. They were superseded by minimal, clean, compiling rewrites:

| original (here, damaged)        | live replacement (compiles, in use)                         |
|---------------------------------|-------------------------------------------------------------|
| `bjt_analysis.py`               | `services/analysis/app/methods/electrical/bjt.py`           |
| `mosfet_analysis.py`            | `services/analysis/app/methods/electrical/mosfet.py`        |
| `cv_profiling.py`               | `services/analysis/app/methods/electrical/cv_profiling_lite.py` |

The live replacements cover the primary entry points
(`analyze_bjt_gummel`/`_output`, `analyze_mosfet_transfer`/`_output`,
`analyze_mos_cv`, `analyze_schottky_cv`) but the originals contain additional
algorithm content that the "lite" rewrites do not yet replicate, e.g.:

- `cv_profiling.py`: `extract_doping_profile`, `estimate_doping_from_cv`
- `mosfet_analysis.py`: `extract_threshold_voltage`, `extract_mobility_transfer`
- `bjt_analysis.py`: `calculate_gummel_quality`, `calculate_output_quality`

They are preserved here (out of the compile/lint path) as **reference for
Phase 4** (Missing characterization methods), when the full electrical method
suite is rewritten cleanly. Do not import them — mine them for the physics.
