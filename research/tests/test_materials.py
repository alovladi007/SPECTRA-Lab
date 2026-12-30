"""Importer exclusions and full release accounting, independent of the mounted API."""

from contextlib import closing
import json
import sqlite3
import unittest

from research.materials_lake import populate, normalized_cell, project
from research.sources import ATLAS
from services.analysis.app.research.materials import Search, composition


class Materials(unittest.TestCase):
    def test_composition(self):
        for raw, key in (
            ("GaAs", "As1Ga1"),
            ("As2Ga2", "As1Ga1"),
            ("C11H22O11", "C1H2O1"),
            ("SiSiSi", "Si1"),
            ("CoO", "Co1O1"),
            ("CO", "C1O1"),
        ):
            self.assertEqual(composition(raw), key)
        for raw in ("", "Xx", "Fe0", "Ga(As)", "Si/Ge", "Na1.5", "nan", "001", "Al0001"):
            with self.assertRaises(ValueError):
                composition(raw)
        for invalid in (
            {"gap_min": True},
            {"gap_max": float("inf")},
            {"max_hull": -1},
            {"gap_min": 2, "gap_max": 1},
            {"element": "Xx"},
            {"formula": "C0"},
            {"space_group": True},
            {"offset": -1},
            {"limit": 0},
            {"where": "1=1"},
        ):
            with self.assertRaises(ValueError):
                Search(source="pbe", **invalid)

    def test_orientation(self):
        atoms = dict(
            coords=[[2.5, 1, 3]], lattice_mat=[[4, 0, 0], [1, 2, 0], [0, 0, 4]], cartesian=True
        )
        self.assertEqual(normalized_cell(atoms, ["Si"])["coords"], [[0.5, 0.5, 0.75]])
        atoms.update(
            coords=[[0.3, 0.9, 0.5]], cartesian=False, lattice_mat=[[0, 2, 0], [2, 0, 0], [0, 0, 4]]
        )
        result = normalized_cell(atoms, ["Si"])
        self.assertEqual(result["coords"], [[0.9, 0.3, 0.5]])
        self.assertEqual(result["lattice"][0], [2, 0, 0])
        atoms["cartesian"] = "False"
        with self.assertRaises(ValueError):
            normalized_cell(atoms, ["Si"])

    def test_duplicate_quarantine(self):
        def row(i, gap=0, symbol="Si "):
            return dict(
                atoms=dict(
                    lattice_mat=[[3, 0, 0], [0, 3, 0], [0, 0, 3]],
                    coords=[[0, 0, 0]],
                    elements=[symbol],
                    cartesian=False,
                ),
                _oqmd_entry_id=i,
                _oqmd_band_gap=gap,
                _oqmd_delta_e=0,
                _oqmd_stability=0,
            )

        sequence = [
            row(1),
            row(2),
            row(1),
            row(2),
            row(2, 1),
            row(2),
            row(3, symbol="(Ac,Dy)"),
            row(4, None),
        ]
        with closing(sqlite3.connect(":memory:")) as db:
            record = populate(db, "oqmd", sequence)
            self.assertEqual(record["rows"], 2)
            self.assertEqual(record["gaps"], 1)
            self.assertEqual(record["conflicts"], 1)
            self.assertEqual(
                record["excluded"], dict(duplicate=1, ambiguous_id=4, unresolved_species=1)
            )
            self.assertEqual(
                db.execute("SELECT ordinal FROM geometry ORDER BY ordinal").fetchall(), [(0,), (7,)]
            )
            self.assertEqual(
                db.execute("SELECT formula FROM material WHERE ordinal=0").fetchone(), ("Si",)
            )
        with self.assertRaises(ValueError):
            project("oqmd", row(1, True), 0)

    def test_portable_source_accounting(self):
        data = json.loads((ATLAS / "materials.json").read_bytes())
        self.assertEqual(set(data["sources"]), {"pbe", "bulk", "2d", "mp", "oqmd"})
        for meta in data["sources"].values():
            self.assertEqual(meta["rows"] + sum(meta["excluded"].values()), meta["raw"])
        ids = set()
        for row in data["rows"]:
            key = (row["source"], row["id"])
            self.assertNotIn(key, ids)
            ids.add(key)
            self.assertIn(row["composition"], data["formulas"])
            if row["source"] == "pbe":
                self.assertLess(row["ordinal"], data["sources"]["pbe"]["files"][row["shard"]][2])
            else:
                self.assertLess(row["ordinal"], data["sources"][row["source"]]["raw"])
        for name, points in data["systems"].items():
            a, b = name.split("-")
            self.assertEqual((points[0][0], points[-1][0]), (a + "1", b + "1"))
            self.assertEqual(len(set(p[0] for p in points)), len(points))
