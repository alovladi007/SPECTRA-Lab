# Measured alloy microscopy

Open **STEM microscopy** to inspect six fields from two Al–Zn–Mg alloys recorded with high-angle annular dark-field scanning transmission electron microscopy (HAADF-STEM). Each tile opens a measured 400 × 400 pixel field. The file identifiers and aging conditions follow the deposited filenames. Figure numbers in the published paper can differ.

## Review a bright region

Choose **FIG2A**, then **Brightest patch**. The green square follows the brightest local patch to the extent permitted by the field edges. Turn off **Show bright patches** to inspect the grayscale pixels. Compare the repeats to the **Top left** quadrant using the table. Use arrow keys on the micrograph for single-pixel movement, Shift and an arrow for ten pixels, or click anywhere to recenter.

The default cutoff flags 11.82% of eligible patch centers across FIG2A. The two upper quadrants have no flagged centers, and each lower quadrant has more than 23%. The regular projected repeats remain visible inside the bright region. This is a good place to inspect the specimen or request compositional evidence. Contrast alone cannot establish chemistry, damage, strain, age effects or a cause of failure. Specimen thickness, scan distortion, drift and orientation can all matter. The images have different conditions and calibrations, and they do not constitute independent experimental replicates.

## Reproduce the measurements

The source is [Lervik et al., Zenodo 3988972, version 1.0](https://doi.org/10.5281/zenodo.3988972), associated with the [Acta Materialia article](https://doi.org/10.1016/j.actamat.2020.116574). The dataset, *Data for "Atomic structure of solute clusters in Al-Zn-Mg alloys"*, credits Adrian Lervik, Elisabeth Thronsen, Jesper Friis, Calin D. Marioara, Sigurd Wenner, Artenis Bendo, Kenji Matsuda, Randi Holmestad and Sigmund J. Andersen. The data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The portable atlas includes all six individual HAADF DM3 and DM4 images as center crops from the experimental archive. The simulation archive and uncorrected acquisition stack are excluded. The builder checks both calibrated axes in nanometers and preserves pixel locations without resampling. It maps the minimum and maximum of each crop linearly to 0 and 255, rounding to the nearest even integer on ties. Intensities cannot be compared as absolute detector counts between fields. Each record retains its source path, original dimensions, crop origin, intensity endpoints and SHA-256 digests for the source file and embedded pixels.

Run from the repository root. NumPy suffices for the offline audit and verification. The JSON download contains all 160,000 pixels, settings and results. Verification compares the source against the bundled atlas and independently recalculates all six regions with NumPy.

```sh
python -m research.microscopy audit
python -m research.microscopy verify spectra-stem-fig2a.json
node --experimental-strip-types research/tests/test_microscopy.mjs
python -m unittest research.tests.test_microscopy
```

The CSV contains regional measurements, units and attribution. The [OME-TIFF](https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html) contains the full 8-bit grayscale field and its physical pixel size in nm. A separate rectangular ROI preserves the current measurement window. None of the overlays modify the exported pixels. The Python tests check TIFF pixel round-trips when `tifffile` is installed. The browser exercise takes the Chromium executable and a Studio preview HTML path as arguments.

To rebuild the atlas from the original archive, use an isolated environment with NumPy and `ncempy==1.18`. The archive is 199,835,624 bytes, and the builder verifies its SHA-256 before reading any member. This step is optional for working offline.

```sh
curl -fL https://zenodo.org/api/records/3988972/files/TEM_images.zip/content -o TEM_images.zip
python -m research.microscopy build TEM_images.zip --output rebuilt.json --check-quantization
cmp rebuilt.json services/analysis/app/research/atlas/microscopy.json
```

## Method and observed sensitivity

The selected window is 200 × 200 pixels. Every region uses its own mean subtraction and separable Hann taper. Full fields are zero-padded to 512 × 512 and smaller windows to 256 × 256. An eight-neighbor peak search covers 3.5–6.3 cycles/nm, targeting the strong periodicity near 0.2 nm in these images. Opposite spots describe the same axis. A three-point parabolic fit to log power along each coordinate refines both frequencies. The strongest two directions separated by at least 45° define A and B. Local pairs follow the closest whole-field orientations. Each projected repeat is the reciprocal of the frequency magnitude. The displayed angles describe normals to the repeats, measured clockwise from the image horizontal, modulo 180°.

| File ID | Pitch (pm/px) | A (pm) | B (pm) | Acute angle | Bright centers |
| --- | ---: | ---: | ---: | ---: | ---: |
| FIG2A | 12.270 | 198.07 | 200.07 | 89.88° | 11.82% |
| FIG1C | 15.337 | 197.76 | 199.38 | 89.56° | 1.29% |
| SUP2A | 18.405 | 198.67 | 197.96 | 89.47° | 2.34% |
| FIG2C | 7.669 | 198.15 | 197.44 | 89.89° | 0.65% |
| SUP2D | 30.675 | 198.32 | 198.00 | 89.97° | 2.11% |
| FIG6C | 15.337 | 198.73 | 197.94 | 89.66° | 16.10% |

These whole-field results use a cutoff of 3. Patch side length is the closest odd pixel count to 0.5 nm. The robust score subtracts the median patch mean and divides by 1.4826 times its median absolute deviation. Only centers with complete patches are eligible. A region counts eligible centers inside it, even when the patch extends into an adjacent region. Overlapping patches are correlated. The table measures coverage of bright centers, and gives no count of individual defects.

The interface reports the share flagged when the cutoff moves by ±0.5, the range and sample standard deviation across four disjoint quadrants, and the effect of a user-assumed pitch tolerance on the selected periods. The archive provides no calibration error bound. The nominal unpadded bin spacing is the reciprocal of the physical window width. Zero-padding increases spectral sampling without improving that resolution. The reported spread excludes systematic errors and cannot serve as a confidence interval.

The optional quantization check compares the full field and four quadrants of every measured crop before and after rounding. Across these 60 paired directional periods, the largest absolute change was 0.00616 pm. At cutoff 3, at most 0.00694% of eligible center flags changed in a field. These numbers describe the effect of the portable encoding only.
