# Daily SECOM replay

[Michael McCann and Adrian Johnston (2008), SECOM, UCI Machine Learning Repository](https://doi.org/10.24432/C54305) is distributed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The file `secom.zip` is the [unmodified archive](https://archive.ics.uci.edu/static/public/179/secom.zip). Its SHA-256 digest is `eea568baf3c2229096d7d294cf0b096b5502bd96d92c0b80a65b84714059be8e`.

SPECTRA sorted the original rows by test time, derived failure flags, fit the three estimators and resampled historical production dates. These derived rankings and aggregates are also available under CC BY 4.0. The original authors do not endorse this analysis.

The decompressed `daily-ranks.bin.gz` file contains one unsigned byte per rank, starting at 1. Read in window order, then date, method, refit number and finally position within the day's source ID list. The dimensions, source IDs and method order are in `services/analysis/app/research/atlas/secom_stability.json`. There are 512 resamples per window. An individual draw uses the same historical days for all three methods in that window.

Run `python -m research.verify` from the repository root to validate the release. See the [research guide](../README.md) for regeneration instructions.
