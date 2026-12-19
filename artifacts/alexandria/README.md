# SPECTRA • Alexandria PBE index

This read-only SQLite data product contains 5,777,914 calculation records. To connect it to the SPECTRA analysis service, extract the archive, make the file readable by that service, and set SPECTRA_ALEXANDRIA_DB to the absolute path of alexandria.sqlite inside the service environment. Restart the service. In Docker mount the database file read-only. Keep it immutable for the lifetime of the service.

Use the material table for queries. One row represents a calculated crystal structure. The id column is Alexandria's material ID. Formula is the source display name, composition is the sorted reduced integer formula with unit counts included, system is a sorted hyphen-delimited list of elements, sg is space group number and sites counts atoms in the simulated cell. Gap and direct are the PBE fundamental and direct gaps in eV. Hull and formation are energies in eV/atom. Volume is in cubic angstroms per cell. Nulls indicate missing values. Shard and ordinal are zero-based positions in the original data. The source table and alexandria.json provide file names and SHA-256 values. Preserve numerical roundoff in the source, including two tiny negative hull entries.

Example query

    SELECT id, formula, gap, direct, hull, shard, ordinal
    FROM material
    WHERE gap BETWEEN 1 AND 2 AND hull BETWEEN 0 AND 0.05
      AND direct >= gap AND direct <= gap + 0.05
    ORDER BY gap, hull, direct, rowid LIMIT 25;

These are DFT computations. Calculated stability and gaps do not establish device performance or synthesizability.

## Attribution

Adapted from Alexandria Materials Database, PBE 3D release 2025.07.02. Th. Cavignac et al., AI-Driven expansion and application of the Alexandria database, Journal of Physics Materials 9, 025014 (2026). https://doi.org/10.1088/2515-7639/ae6620

Source https://alexandria.icams.rub.de/data/pbe/2025.07.02/
Terms https://alexandria.icams.rub.de/about.html
License https://creativecommons.org/licenses/by/4.0/

Changes by SPECTRA include projection to selected scalar properties, reduced composition and chemical system keys, conversion to SQLite and indexing. The open license permits reuse with attribution. No endorsement is implied.
