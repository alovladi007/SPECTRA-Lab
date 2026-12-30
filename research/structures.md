# Crystal structures

Open **Research studio → Crystal structures**. The same workbench runs in the authenticated dashboard and in the standalone Studio. Local imports stay in the browser. Export a structure study before opening another record or changing tabs. The study contains the coordinates and edits.

## Try the silicon vacancy

1. The opening structure is Alexandria `agm003157600`. The 2 × 2 × 2 supercell repeats the two-site primitive cell eight times. With the 3.5 Å cutoff, site 15 has four neighbors at approximately 2.36743 Å. The angle between any two is approximately 109.471°.
2. Drag to rotate, use the rotation and tilt sliders, or select an atom. **Neighbors** centers the local environment. Dashed lines connect translated images. Select any two contacts in the table controls to measure their angle.
3. Choose **Create vacancy** at site 15. Its marker remains available to measure from the empty position. Select site 16 to see three surviving contacts. Replace that Si with P and export the study. The occupied supercell now contains fourteen Si atoms and one P atom.
4. Use **Original cell** to return to the two-site input, then import the study JSON. Both changes and the angle selection return. **Clear all** restores the occupied supercell and enables resizing. Select a different library entry to compare structures such as GaN in space groups 186 and 216.

The workbench changes site occupancy at fixed atomic positions. It does not infer chemical bonds, charge states, formation energies, defect stability or synthesis feasibility. The gap and space group describe the original calculation only. The reported change density equals the number of edited sites divided by the supercell volume, converted from Å⁻³ to cm⁻³. For a slab this includes the vacuum spacing. For JARVIS 2D cells the on-screen areal density instead divides all edits across all copies along c by the area of the a–b face, using 10¹⁶ Å² per cm². Both values are in the JSON. These values describe the constructed geometry, which may differ from an equilibrium or measured dopant concentration.

## Geometry and indexing

Lattice vectors are rows in ångströms. Fractional coordinates are reduced modulo one. A site at fractional coordinate `f`, repeated in copy `u`, has supercell coordinate `(f + u) / repeats`, component by component. Copy order runs fastest over the input sites, then c, b and a. The screen and contact CSV number sites from one. The study JSON uses zero-based site and contact indices. Copy and image indices are integer translations in both formats.

Each contact is a particular site **and** a periodic image. For displacement `d = (fⱼ − fᵢ + n) A`, where the rows of A are the supercell vectors, let `bₖ` be the kth dual vector without 2π. Every image in a radius R satisfies `|fⱼₖ − fᵢₖ + nₖ| ≤ R ‖bₖ‖`. The search enumerates all integer images in these bounds and tests the Cartesian length with a 10⁻⁹ Å boundary tolerance. This includes skew cells and nonzero translations of the focus atom. The unshifted focus and all vacancies are excluded. Distances are sorted to 10⁻¹⁰ Å, with site and translation indices breaking ties. Calculations retain unrounded lengths.

The orthographic projection uses depth-ordered atoms and illustrative radii. Only the focus includes contacts to periodic copies. To keep dense cells legible the renderer shows up to 160 focus contacts and hides the other in-cell links if there are over 600. The angular selectors cover the first 250 contacts. The table and downloads retain all contacts. Calculations stop with a visible error if a selection exceeds 4,096 contacts or would require testing more than two million candidate images. A reduced lattice basis can lower the search cost.

## File interchange

- **POSCAR** accepts the VASP 5+ geometry subset with unique element symbols, positive integer counts, one positive scale, and Direct or Cartesian triples. The scale multiplies both the lattice and Cartesian positions. Remove velocities and selective-dynamics data before importing. The exporter groups occupied sites by element.
- **Raw JSON** requires exactly `lattice`, `species` and `coords`, where coordinates are fractional triples in species order. Use a right-handed cell with opposite faces more than 2 × 10⁻⁶ Å apart on every axis. Repeated vectors may be no longer than 1,000 Å. Coincident sites within 10⁻⁶ Å are rejected. Limits are 2 MiB per input, 512 sites including vacancies, four repeats per axis and 0.5–6 Å for contacts.
- **CIF** exports occupied sites in P1 with full fractional positions. This makes no symmetry assumption about the occupied cell.
- **Contacts CSV** records image translations, Cartesian displacement components and distances for the selected site.
- **Study JSON** stores the input cell with source attribution, settings, edits, occupied coordinates, angle and contact list. Loading a report reconstructs it and compares every field. For a mounted-only source, open that same external record first. Local reports include the SHA-256 of the original file and replay from the embedded input cell. Replaying a local report cannot independently authenticate the file or its recorded digest.

Use `python -m research.extract` as described in the [Studio guide](README.md#run-against-the-existing-services) to obtain an additional Alexandria POSCAR. For external structures, retain the source archive or local file with the exported study.

## Rebuild and verify

The portable library contains 94 geometries. Si comes from [Alexandria PBE 2025.07.02](https://doi.org/10.1088/2515-7639/ae6620), shard 18, ordinal 57,528. The 60 selected [JARVIS-DFT 3D v11](https://figshare.com/articles/dataset/jdft_3d-7-7-2018_json/6815699/11) records come from file 64391379, `jdft_3d-9-24-2025.json.zip`. The remaining cells use the existing `relax.json` archive of nine distinct Alexandria parents and 24 SPECTRA CHGNet calculations across twelve substitutions. Two runs stopped without convergence and show a warning. The selection illustrates structures and polymorphs and is unsuitable for prevalence estimates.

The source credits are Cavignac et al. for Alexandria and Kamal Choudhary for JARVIS-DFT, both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). SPECTRA selected source records, normalized coordinates and lattice orientation, and added the derived geometries and study results. Retain these credits with redistributed exports. Additional mounted sources have their own terms.

Run from the repository root. For regeneration, put verified copies of `bulk.zip` and `alexandria_00018.json.bz2` from the [originals archive](https://github.com/alovladi007/SPECTRA-Lab/tree/artifacts/polymorph-sources/originals) into the same input directory. The generator checks both digests. Source ordinals are zero-based.

```sh
python -m research.structure_samples data-local/inputs --output /tmp/structures.json
cmp /tmp/structures.json services/analysis/app/research/atlas/structures.json
node --experimental-strip-types research/tests/test_structure.mjs
python -m unittest research.tests.test_structure_samples
python -m research.tests.test_structure_browser /path/to/chromium SPECTRA-Studio.html
```

The Node test requires Node 22.18 or later and can also take a path to a downloaded local or portable study JSON. The Python test uses ASE to independently check all 94 cells and three additional cases, including edited and skewed geometries, and reopens POSCAR and CIF exports. That check is skipped if Node or ASE is unavailable. The browser check uses Playwright at desktop and mobile widths.

## Check mounted cells

After preparing the four structure databases, run the optional read-only audit.

```sh
node --experimental-strip-types research/tests/test_structure.mjs --mount data-local/materials
```

The audit compares source digests and row counts with the portable catalog, checks the compressed geometry records against their stored digests after inflation, and compares the 60 JARVIS samples with their mounted records. It then applies the browser geometry code to every structure, counting contacts from the first site at the default 3.5 Å radius. The output reports the number of loaded cells, contacts and any exclusions by source. This checks interoperability and internal consistency. It does not validate the physical predictions of a source calculation.

The following counts were reproduced on the four pinned mounts. Each contact belongs to one source calculation and one periodic image. Materials can occur in more than one source.

| Source | Structures checked | First-site contacts |
| --- | ---: | ---: |
| JARVIS 2D | 1,103 | 8,783 |
| JARVIS bulk | 93,902 | 1,034,738 |
| Materials Project 2020 | 126,335 | 1,406,621 |
| OQMD | 813,237 | 8,464,333 |
| **Total** | **1,034,577** | **10,914,475** |
