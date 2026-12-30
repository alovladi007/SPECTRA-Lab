# Compare semiconductor calculations

Open **Research studio → Materials search**. Search by integer formula, element, exact source identifier, space group, calculated gap in eV or reported energy above hull in eV/atom. Formula matching reduces the element counts by their greatest common divisor. Element order and repeated elements do not matter. Clear the formula to screen across compositions. A space group filter excludes records with missing symmetry. OQMD in this release has no space group field. Blank values denote missing results. A zero gap remains a numerical output of the calculation.

For a deployment that requires every source at startup, see the
[verified private configuration](../docs/deployment/RESEARCH_INDEXES.md).
The complete indexes are mounted read-only. A source whose content differs
from its pinned release is unavailable to queries.

## What the counts include

| Source | Input rows | Searchable | Portable scope |
| --- | ---: | ---: | --- |
| [Alexandria PBE](https://doi.org/10.1088/2515-7639/ae6620) | 5,777,914 | 5,777,914 | Selected compositions, 36 binary and 8 ternary envelopes |
| [JARVIS bulk](https://doi.org/10.6084/m9.figshare.6815699.v11) | 93,902 | 93,902 | Selected compositions and 60 cells |
| [JARVIS 2D](https://doi.org/10.6084/m9.figshare.6815705) | 1,103 | 1,103 | Selected compositions |
| [OQMD snapshot](https://doi.org/10.6084/m9.figshare.14206169.v1) | 817,642 | 813,237 | Selected compositions |
| [Materials Project 2020](https://doi.org/10.1063/1.4812323) | 126,335 | 126,335 | Archive metadata only |
| **Total** | **6,816,896** | **6,812,491** | **3,870 calculations across 54 formulas** |

Counts describe archived calculations. Sources overlap. Matching a composition and even a space group cannot establish that two calculations used the same crystal. Retain the calculation method, source release, and quantity definition when comparing predictions. Negative reported hull values are preserved but excluded by a maximum hull filter. The 2D cells include vacuum. Formation energies use the source's reference states and corrections.

The [JARVIS distribution](https://github.com/usnistgov/jarvis/blob/master/jarvis/db/figshare.py) provides the four additional snapshots. File identifiers, archive hashes, article identifiers and source counts appear in **Source coverage** and the exported results. The previous bulk snapshot used for drift studies is excluded to prevent double counting. OQMD had 4,156 repeated projected rows, 243 rows under 120 source identifiers with conflicting data, and six rows with unresolved species. Identical projected rows retain their earliest source ordinal. Conflicting identifiers are excluded entirely. No gap, space group or structure is imputed.

Credit Cavignac et al. for Alexandria, Kamal Choudhary for JARVIS-DFT and the Wolverton group for [OQMD](https://oqmd.org/). SPECTRA normalized sites, reduced compositions, indexed selected properties and derived the comparison sets under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain source credits and identify modifications with redistributed data. Review the source terms for the locally mounted [Materials Project](https://materialsproject.org/) snapshot. Its calculations and cells are excluded from the portable distribution.

## Rebuild

Use the repository root with the analysis service dependencies installed. The new shards occupy about 447 MiB plus the input archives. The Alexandria SQLite index is shared with Crystal screen.

```sh
python -m research.restore_assets database
python -m research.materials_lake --workers 2
python -m research.materials_catalog data-local --check
export SPECTRA_ALEXANDRIA_DB="$PWD/data-local/pbe/alexandria.sqlite"
export SPECTRA_MATERIALS_DIR="$PWD/data-local/materials"
```

Use repeated `--source bulk`, `--source 2d`, `--source oqmd` or `--source mp` options for partial installations. To rebuild without network access, place the digest-matching ZIPs under `data-local/inputs` named after their source keys and add `--offline`. Each archive is checked before extraction. The importer checks the SQLite integrity and row totals before publishing a new file. Use a fresh destination for rebuilding. The catalog check requires all five archives.

Restart the analysis service with the two paths above, or add `-f research/compose.materials.yml` to the [existing Compose launch](README.md) with `MATERIALS_HOST_DIR="$PWD/data-local/materials"`. Mount only trusted files, read-only. The authenticated API checks the exact Alexandria file digest and scans the four other projections in source order on the first request for each file identity. It compares the SHA-256 of the normalized rows, including scalar energies and expected structure digests, with the release catalog. It checks the decompressed coordinates against the expected digest when a cell opens. The first request can therefore take several seconds. Subsequent requests cache verification until the file identity or timestamps change. It assumes the index files are immutable. Replace them offline and restart after verification. A damaged mount is reported separately. The service never forwards an unrecognized source to a file path.

- `GET /api/v1/research/materials/mounts` reports the status of each archive.
- `POST /api/v1/research/materials/search` accepts one source per request, e.g. `{"source":"bulk","formula":"GaN","gap_min":0.5,"limit":40}`. The page limit is 200 and the maximum offset is 10,000. Narrow broad queries that exceed eight seconds.
- `GET /api/v1/research/materials/cell/bulk/JVASP-1174` returns the verified structure for [inspection and editing](structures.md). The Alexandria index stores scalar properties. Only cells with a separately bundled geometry can be opened directly from that source.

## Binary diagrams

The data include every reduced composition with a finite formation energy across 36 selected Alexandria binaries and their elemental endpoints. Each point represents the minimum energy for that composition, breaking exact ties by source ID. The lower convex envelope gives the minimum energy obtainable by combining the listed phases at a fixed atomic fraction. The lever rule gives fractions of atoms assigned to each phase. The implementation maintains one energy convention throughout each diagram. Export the diagram to retain the source IDs, composition minima, hull vertices and mixture.

The envelope excludes unlisted phases, temperature, pressure, configurational entropy and kinetics. It cannot establish experimental stability. The independent test enumerates all bracketing pairs at every point and on a 101-position grid.

```sh
python -m pytest research/tests/test_materials.py services/analysis/tests/unit/test_material_search.py
node research/tests/test_materials.mjs
python -m research.tests.check_materials_browser /path/to/chromium SPECTRA-Studio.html
```

## Ternary diagrams

Choose **Ternary diagrams** and select one of eight Alexandria PBE systems. Tap the triangle, select a composition in the table or enter three relative atom amounts. For Cu-In-Se, try 25 Cu, 30 In and 45 Se. The calculated mixture assigns 10% of the atoms to Cu, 30% to InSe and 60% to CuInSe₂.

**Export decomposition** saves the source records for each composition minimum, lower facets, phase weights and checks on atom balance and energy. The 0 K model omits temperature, disorder and kinetics. See the [ternary guide](ternary.md) for coverage, numerical tolerances and offline reproduction.

## External structures from OPTIMADE and AFLOW

Open **External structures**. Choose a formula such as GaN. Follow a query link and save the unmodified JSON response. The NOMAD query uses an exact reduced formula. The AFLOW query selects a chemical system, so a single page can include several ratios. Choose **Only matching formula** to filter the combined import. Selecting a formula returns to the indexed archives. **View cell** transfers the full cell to the crystal editor. The file-level audit records the file SHA-256, provider, per-record acceptance decision, property values and exclusions. Keep each original file so you can check its identity and terms or reopen the same structure.

- [OPTIMADE](https://www.optimade.org/specification/latest/) v1 structure responses must identify a provider, contain full ordered occupancies, three periodic axes, a complete lattice and Cartesian positions in ångströms. SPECTRA uses dual lattice vectors to obtain fractional coordinates and preserves site order when orienting the basis. It omits unsupported assemblies, partial occupancies and ambiguous geometries. [NOMAD calculations](https://nomad-lab.eu/optimade/app/calculations/v1/info) were tested with this path.
- [AFLOW AFLUX](https://aflow.org/documentation/) JSON arrays use relaxed cell parameters, fractional coordinates and ordered composition counts. SPECTRA reconstructs row vectors from the three lengths and α, β and γ in degrees. It retains the reported gap and formation enthalpy separately from the five release archives. Some AFLOW OPTIMADE responses omit lattice vectors. Use the native query to obtain the missing fields.
- All files are local to the open tab. A link sends only the chosen formula or element set to the specified public service. The importer does not follow URLs in data, request subsequent pages or forward private inputs. Provider metadata is self-reported, and the file digest verifies identity only. Check source terms and citations before sharing.

During verification, seven public responses contained 145 rows. 82 rows had complete periodic geometry, 36 lacked complete lattice vectors and 27 had nonperiodic axes. Several responses described overlapping calculations. These were integration checks and are excluded from archive counts. The results can change as providers update their catalogs.

```sh
node research/tests/test_federation.mjs data-local/optimade/*.json
python -m research.tests.check_external_structures /path/to/chromium SPECTRA-Studio.html data-local/optimade/aflow-gan.json data-local/optimade/nomad-gan.json
```
