"""Compare the browser geometry engine with an independent ASE calculation."""

import io
import json
import shutil
import subprocess
import unittest
from importlib.util import find_spec
from pathlib import Path

from research.structure_samples import JARVIS, jarvis_record

ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / "services/analysis/app/research/atlas"


class StructureSamples(unittest.TestCase):
    def test_catalog(self):
        rows = json.loads((ATLAS / "structures.json").read_bytes())
        self.assertEqual(rows[0]["id"], "agm003157600")
        self.assertEqual(rows[0]["ordinal"], 57528)
        self.assertEqual([r["id"] for r in rows[1:]], [f"JVASP-{n}" for n in JARVIS])
        self.assertEqual(len({r["ordinal"] for r in rows[1:]}), len(JARVIS))
        for row in rows:
            self.assertTrue(1 <= row["sg"] <= 230)
            self.assertEqual(len(row["cell"]["species"]), len(row["cell"]["coords"]))

    def test_source_axes_and_units(self):
        row = {
            "jid": "JVASP-1002",
            "formula": "Si",
            "spg_number": "227",
            "func": "OptB88vdW",
            "optb88vdw_bandgap": 0,
            "atoms": {
                "lattice_mat": [[0, 2, 0], [4, 0, 0], [0, 0, 4]],
                "elements": ["Si"],
                "cartesian": True,
                "coords": [[1, 1, 3]],
            },
        }
        result = jarvis_record(row, 0)
        self.assertEqual(result["gap"], 0)
        self.assertEqual(result["cell"]["lattice"], [[4, 0, 0], [0, 2, 0], [0, 0, 4]])
        self.assertEqual(result["cell"]["coords"], [[0.25, 0.5, 0.75]])
        row["atoms"].update(cartesian=False, coords=[[0.5, 0.25, 0.75]])
        self.assertEqual(jarvis_record(row, 0), result)
        row["atoms"]["lattice_mat"][1] = [0, 2, 0]
        with self.assertRaises(ValueError):
            jarvis_record(row, 0)

    @unittest.skipUnless(find_spec("ase") and shutil.which("node"), "Requires ASE and Node")
    def test_browser_against_ase(self):
        import numpy as np
        from ase import Atoms
        from ase.io import read
        from ase.neighborlist import neighbor_list

        runner = subprocess.run(
            ["node", "--experimental-strip-types", "research/tests/test_structure.mjs", "--emit"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        exports = [json.loads(line) for line in runner.stdout.splitlines()]
        self.assertEqual(len(exports), 97)
        for out in exports:
            data = out["data"]
            with self.subTest(material=data["source"]["id"], settings=data["settings"]):
                base = data["source"]["cell"]
                conf = data["settings"]
                atoms = Atoms(
                    base["species"],
                    scaled_positions=base["coords"],
                    cell=base["lattice"],
                    pbc=True,
                ).repeat(conf["repeats"])
                for edit in conf["edits"]:
                    atoms[edit["site"]].symbol = edit["to"] or "X"
                indices = np.flatnonzero(atoms.numbers)
                self.assertEqual(indices.tolist(), data["occupiedSites"])
                self.assertAlmostEqual(data["volume"], atoms.get_volume(), places=7)
                np.testing.assert_allclose(atoms.cell.lengths(), data["lengths"], atol=1e-9)
                np.testing.assert_allclose(atoms.cell.angles(), data["angles"], atol=1e-9)
                i, j, shifts, dist, vectors = neighbor_list(
                    "ijSdD", atoms, conf["cutoff"] + 1e-9, self_interaction=False
                )
                expected = {
                    (int(j[k]), *shifts[k]): (dist[k], vectors[k])
                    for k in np.flatnonzero((i == conf["focus"]) & (atoms.numbers[j] > 0))
                }
                self.assertEqual(len(data["neighbors"]), len(expected))
                for row in data["neighbors"]:
                    distance, vec = expected.pop((row["site"], *row["image"]))
                    self.assertEqual(row["element"], atoms[row["site"]].symbol)
                    self.assertAlmostEqual(distance, row["distance"], places=8)
                    np.testing.assert_allclose(vec, row["delta"], atol=1e-8)
                self.assertFalse(expected)
                occupied = atoms[indices]
                # A CIF reader may rotate the axes. The Gram matrix and
                # fractional coordinates must survive each interchange.
                for key, fmt in [("file", "vasp"), ("p1", "cif")]:
                    output = read(io.StringIO(out[key]), format=fmt)
                    np.testing.assert_allclose(
                        output.cell @ output.cell.T, occupied.cell @ occupied.cell.T, atol=1e-8
                    )
                    self.assertCountEqual(
                        output.get_chemical_symbols(), occupied.get_chemical_symbols()
                    )
                    target = occupied.get_scaled_positions()
                    for species, point in zip(output.symbols, output.get_scaled_positions()):
                        delta = target[occupied.symbols == species] - point
                        error = np.linalg.norm(delta - np.rint(delta), axis=1)
                        self.assertLess(error.min(), 1e-7)
