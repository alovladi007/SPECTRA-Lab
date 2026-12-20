# Original semiconductor study files

[Source URLs and original SHA-256 digests](sources.json) identify each input.
The generated inventory lists only verified downloads. Concatenate the listed
parts in order to recover the original bytes. No source content is transformed.
See the [study credits and terms](../research/README.md#sources-and-redistribution) and
[GF180MCU notice](../research/gf180/README.md). Retain these with the data.

* Alexandria PBE 2025.07.02, T. Cavignac et al., https://doi.org/10.1088/2515-7639/ae6620
* NIST JARVIS-DFT, https://jarvis.nist.gov/
* GF180MCU, Copyright 2022 GlobalFoundries PDK Authors, [Apache 2.0](../research/gf180/LICENSE)
* Diode measurements, Spitzlsperger Technologies GmbH, https://github.com/blueberrye-io/diode-iv-measurements
* RefractiveIndex.INFO optical constants, M. N. Polyanskiy and credited authors, CC0
* SEM images and table, E. Le Boulbar, University of Bath, https://doi.org/10.15125/BATH-00363
* XBandgap, Tawfik and Badawy, https://doi.org/10.5281/zenodo.20777921
* opXRD, Hollarek and Friederich, https://doi.org/10.5281/zenodo.15298026

The Alexandria, diode, SEM, XBandgap and opXRD data use
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The separate [SECOM archive](../research/secom/secom.zip) and
[SKY130 data](../services/analysis/app/research/atlas/sky130.zip) are part of the source checkout.

## Restore the data

Use Python 3.11 or later from the root of the checkout. The first command
checks every part, its order, its size and the original digest. The second
writes one group using a temporary file and a hard link. Omit the group
to extract all 89 files into a fresh location. Existing files are checked
and never replaced. Use a filesystem with hard link support.

```sh
python3 originals/restore.py
python3 originals/restore.py --group alexandria --output ../spectra-sources
```

The groups are `alexandria`, `jarvis`, `diffraction`, `optics`, `gf180`,
`diode` and `sem`. Restoring all groups requires 5,113,332,490 bytes beyond
the checkout. The 58 Alexandria inputs contain 5,777,914 calculations.
These files preserve upstream structure records as well as the fields used
in the SQLite release. The code branch also carries the archived query list,
timestamps where available, and hashes for bibliographic metadata in
[the Crossref manifest](../research/crossref.json).
