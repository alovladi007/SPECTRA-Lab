"""Validate the released silicon data without requiring GPAW or Phonopy."""

import gzip
import hashlib
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from research.quantum import (
    ATLAS,
    MASS,
    PAW_DIGESTS,
    MATERIAL,
    ORDINAL,
    SHARD,
    SOURCE,
    execute,
    original,
    fingerprint,
    SMALL,
)
from research.quantum_refine import MESHES, MATCHED, CUTOFFS, REFERENCES, REFERENCE_RUNS
from research.quantum_replay import replay


class SiliconAtlas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(ATLAS.read_bytes())

    def test_geometry_and_source(self):
        source = self.data["source"]
        self.assertEqual(source["sha256"], SOURCE["sha256"])
        self.assertEqual(source["material"], MATERIAL)
        self.assertEqual((source["shard"], source["ordinal"]), (SHARD, ORDINAL))
        with gzip.open(ATLAS.with_name("portable.json.gz")) as handle:
            records = [row for row in json.load(handle) if row[0] == MATERIAL]
        self.assertEqual(len(records), 1)
        row = records[0]
        self.assertEqual(row[1:4], ["Si", "Si", 227])
        self.assertEqual(row[4:6], [source["gap_eV"], source["direct_eV"]])
        self.assertEqual(row[8:10], [SHARD, ORDINAL])
        raw, aligned = np.array(source["lattice_A"]), np.array(self.data["lattice_A"])
        np.testing.assert_allclose(raw @ raw.T, aligned @ aligned.T, atol=1e-7, rtol=0)
        self.assertAlmostEqual(np.linalg.det(aligned), source["volume_A3"])
        self.assertEqual(source["coords"], [[0, 0, 0], [0.25] * 3])
        with self.assertRaises(ValueError):
            original(ATLAS)

    def test_path(self):
        path = self.data["path"]
        self.assertEqual([m["label"] for m in path["ticks"]], list("LΓXWKΓ"))
        self.assertEqual([m["index"] for m in path["ticks"]], [0, 27, 58, 73, 84, 120])
        basis = 2 * np.pi * np.linalg.inv(self.data["lattice_A"]).T
        points = np.asarray(path["fractional"])
        increments = np.linalg.norm(np.diff(points, axis=0) @ basis, axis=1)
        np.testing.assert_allclose(np.diff(path["distance_invA"]), increments, atol=1e-10)
        self.assertTrue((increments > 0).all())
        np.testing.assert_allclose(points[[27, 120]], 0, atol=1e-9)
        bands = self.data["electronic"]["bands"]
        np.testing.assert_allclose(bands["k"], points, atol=1e-9)
        np.testing.assert_allclose(bands["eV"][27], bands["eV"][-1], atol=1e-5)
        self.assertEqual(np.shape(bands["eV"]), (121, 8))

    def grid(self, raw, key, levels, n):
        points, weights = np.array(raw[key]), np.array(raw["weights"])
        self.assertEqual(points.shape, (len(weights), 3))
        self.assertEqual(np.shape(levels), (len(weights), n))
        self.assertTrue(np.isfinite(levels).all())
        self.assertTrue((np.diff(levels, axis=1) >= -1e-6).all())
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertTrue((weights > 0).all())
        multiplicities = weights * raw["mesh"] ** 3
        np.testing.assert_allclose(multiplicities, np.rint(multiplicities))
        self.assertEqual(len(np.unique(points, axis=0)), len(points))

    def test_electrons(self):
        work = self.data["electronic"]
        self.assertEqual(
            [(run["mesh"], run["cutoff_eV"]) for run in work["runs"]],
            [(4, 200), (4, 300), (4, 400), (6, 400), (8, 400)],
        )
        for mesh in [*work["runs"], work["dos"]]:
            self.grid(mesh, "k", mesh["eV"], 8)
            self.assertGreater(mesh["iterations"], 0)
            self.assertRegex(mesh["input_sha256"], r"^[a-f0-9]{64}$")
            energies = np.array(mesh["eV"])
            self.assertGreater(energies[:, 4].min() - energies[:, 3].max(), 0)
        self.assertEqual(work["dos"]["mesh"], 12)
        self.assertEqual(len(work["dos"]["weights"]), 72)
        np.testing.assert_allclose(work["dos"]["eV"][0], work["bands"]["eV"][27], atol=1e-5)

    def test_original_unchanged(self):
        original = {k: v for k, v in self.data.items() if k not in ("refinement", "references")}
        encoded = (json.dumps(original, separators=(",", ":")) + "\n").encode()
        self.assertEqual(
            hashlib.sha256(encoded).hexdigest(),
            "22930a3c971646a6e0b3fd453dbfeafa43ff0455d23f5e95c461e8804cfda222",
        )

    def scf(self, run, cell=None):
        self.grid(run, "k", run["eV"], 8)
        self.assertGreater(run["iterations"], 0)
        self.assertTrue(np.isfinite(run["energy_eV_atom"]))
        energies = np.array(run["eV"])
        self.assertGreater(energies[:, 4].min(), energies[:, 3].max())
        config = dict(mesh=run["mesh"], cutoff_eV=run["cutoff_eV"], **SMALL)
        for field, value in config.items():
            self.assertEqual(run[field], value)
        inputs = [(cell or self.data)["lattice_A"], config]
        if cell:
            inputs.extend([cell["source"]["cell"]["species"], cell["coords"]])
        self.assertEqual(
            fingerprint(dict(inputs=inputs, versions=self.data["versions"])), run["input_sha256"]
        )

    def matched(self, row, source, path):
        self.assertEqual(
            fingerprint(dict(inputs=[source, path], versions=self.data["versions"])),
            row["input_sha256"],
        )
        np.testing.assert_allclose(row["k"], path["fractional"], atol=1e-9, rtol=0)
        self.assertEqual(np.shape(row["eV"]), (len(path["fractional"]), 8))
        self.assertTrue(np.isfinite(row["eV"]).all())
        self.assertTrue((np.diff(row["eV"], axis=1) >= -1e-6).all())
        for tick in path["ticks"]:
            if tick["label"] == "Γ":
                index = np.argmin(np.linalg.norm(source["k"], axis=1))
                np.testing.assert_allclose(source["k"][index], 0, atol=1e-9)
                # The SCF spectrum uses the last update of the density,
                # the path has an independent fixed-density diagonalization.
                np.testing.assert_allclose(
                    row["eV"][tick["index"]], source["eV"][index], atol=1e-3, rtol=0
                )

    def test_refined_silicon(self):
        extra = self.data["refinement"]
        self.assertEqual(extra["runtime"]["paw_sha256"], PAW_DIGESTS)
        self.assertEqual(extra["runtime"]["libxc"], "7.1.2")
        self.assertEqual(tuple(run["mesh"] for run in extra["runs"]), MESHES)
        self.assertEqual(tuple(run["cutoff_eV"] for run in extra["cutoffs"]), CUTOFFS)
        self.assertEqual(tuple(item["mesh"] for item in extra["paths"]), MATCHED)
        self.assertEqual(MESHES, tuple(range(10, 29, 2)))
        self.assertEqual(MATCHED, (12, 16, 20, 24, 28))
        self.assertEqual(CUTOFFS, (300, 400, 500))
        for run in extra["runs"]:
            self.scf(run)
            self.assertEqual(run["cutoff_eV"], 400)
        for run in extra["cutoffs"]:
            self.scf(run)
            self.assertEqual(run["mesh"], 12)
        runs = {run["mesh"]: run for run in extra["runs"]}
        self.assertEqual(runs[12], extra["cutoffs"][1])
        for item in extra["paths"]:
            self.matched(item["bands"], runs[item["mesh"]], self.data["path"])
        valley = extra["valley"]
        self.assertEqual(valley["mesh"], 28)
        self.assertEqual(len(valley["bands"]["k"]), 249)
        self.matched(valley["bands"], runs[28], valley["path"])
        last = extra["paths"][-1]["bands"]
        np.testing.assert_allclose(valley["bands"]["k"][::8], last["k"][27:59], atol=1e-9)
        np.testing.assert_allclose(valley["bands"]["eV"][::8], last["eV"][27:59], atol=1e-4, rtol=0)

    def test_thermal_integration(self):
        profiles = self.data["refinement"]["thermal"]
        for profile, phonon in zip(profiles, self.data["phonons"], strict=True):
            self.assertEqual(profile["temperature_K"], [5, 30, 100, 300, 1200])
            self.assertEqual([row["mesh"] for row in profile["runs"]], [8, 16, 24, 32, 48])
            for row in profile["runs"]:
                self.assertEqual(2 * row["points"], row["mesh"] ** 3)
                self.assertGreater(row["minimum_THz"], 0)
                values = np.array(row["heat_J_molK"])
                self.assertTrue(np.all(np.diff(values) > 0))
                self.assertTrue((values < 3 * 8.31446261815324).all())
            # Compare the 16³ benchmark against the exported weighted frequencies.
            modes = np.asarray(phonon["dos"]["frequencies_THz"])
            for i, temp in enumerate(profile["temperature_K"]):
                z = 47.992430733662204 * modes / temp
                ratio = (z / np.expm1(-z)) ** 2 * np.exp(-z)
                expected = (
                    8.31446261815324
                    / 2
                    * np.average(ratio.sum(axis=1), weights=phonon["dos"]["weights"])
                )
                self.assertAlmostEqual(profile["runs"][1]["heat_J_molK"][i], expected, places=6)

    def test_links_to_crystal_library(self):
        ids = {row["id"] for row in json.loads(ATLAS.with_name("structures.json").read_bytes())}
        for row in json.loads(ATLAS.with_name("relax.json").read_bytes()):
            ids.update((row["parent"], row["formula"]))
        self.assertIn(self.data["source"]["material"], ids)
        for name in ("electronic", "boundary"):
            expected = set(json.loads(ATLAS.with_name(name + ".json").read_bytes()))
            self.assertFalse(expected - ids)

    def test_reference_cells(self):
        source = {
            row["id"]: row for row in json.loads(ATLAS.with_name("structures.json").read_bytes())
        }
        self.assertEqual(REFERENCES, ("JVASP-8158", "JVASP-91"))
        for name, cell in zip(REFERENCES, self.data["references"], strict=True):
            self.assertEqual(cell["source"], source[name])
            self.assertEqual(cell["source_sha256"], fingerprint(source[name]))
            self.assertEqual(cell["license"], "https://creativecommons.org/licenses/by/4.0/")
            raw = source[name]["cell"]
            basis, aligned = np.asarray(raw["lattice"]), np.asarray(cell["lattice_A"])
            np.testing.assert_allclose(basis @ basis.T, aligned @ aligned.T, atol=5e-6, rtol=0)
            self.assertAlmostEqual(np.linalg.det(basis), np.linalg.det(aligned))
            np.testing.assert_allclose(
                np.diff(raw["coords"], axis=0) % 1, cell["coords"][1:], atol=3e-6, rtol=0
            )
            self.assertEqual(
                tuple((row["mesh"], row["cutoff_eV"]) for row in cell["runs"]), REFERENCE_RUNS
            )
            for run in cell["runs"]:
                self.scf(run, cell)
            self.matched(cell["bands"], cell["runs"][-1], cell["path"])
            np.testing.assert_allclose(
                cell["path"]["fractional"], self.data["path"]["fractional"], atol=1e-9
            )
            basis_star = 2 * np.pi * np.linalg.inv(aligned).T
            steps = np.diff(cell["path"]["fractional"], axis=0) @ basis_star
            np.testing.assert_allclose(
                np.linalg.norm(steps, axis=1), np.diff(cell["path"]["distance_invA"]), atol=1e-9
            )

    def test_phonons(self):
        self.assertEqual([p["step_A"] for p in self.data["phonons"]], [0.01, 0.02])
        for row in self.data["phonons"]:
            self.assertEqual(row["mass_u"], MASS)
            self.assertEqual(row["supercell"], [2, 2, 2])
            modes = np.asarray(row["frequencies_THz"])
            self.assertEqual(modes.shape, (121, 6))
            self.assertTrue(np.isfinite(modes).all())
            np.testing.assert_allclose(modes[27], modes[-1], atol=1e-5)
            np.testing.assert_allclose(modes[27][:3], 0, atol=1e-4)
            np.testing.assert_allclose(modes[27][3:], modes[27][3], atol=1e-4)
            self.grid(row["dos"], "q", row["dos"]["frequencies_THz"], 6)
            vectors = np.array(row["displacements"])
            np.testing.assert_allclose(vectors[0], -vectors[1])
            self.assertAlmostEqual(np.linalg.norm(vectors[0, 1:]), row["step_A"])
            self.assertEqual(len(row["runs"]), 2)
            for run in row["runs"]:
                forces = np.asarray(run["forces_eV_A"])
                self.assertEqual(forces.shape, (16, 3))
                self.assertTrue(np.isfinite(forces).all())
                self.assertAlmostEqual(np.linalg.norm(forces.sum(axis=0)), run["net_force_eV_A"])
                self.assertGreater(np.linalg.norm(forces[0]), 0.01)
                self.assertRegex(run["input_sha256"], r"^[a-f0-9]{64}$")

    @patch("research.quantum.engine", return_value={"test": 1})
    def test_cache_fails_closed(self, _versions):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            first = execute(root, "run", {"cutoff": 1}, lambda: {"energy": -1})
            self.assertEqual(first, execute(root, "run", {"cutoff": 1}, self.fail))
            with self.assertRaises(ValueError):
                execute(root, "run", {"cutoff": 2}, self.fail)
            cache = root / "run.json"
            value = json.loads(cache.read_bytes())
            value["result"]["energy"] = 2
            cache.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                execute(root, "run", {"cutoff": 1}, self.fail)

    @unittest.skipUnless(shutil.which("node"), "Node is needed for the cross-language replay")
    def test_browser_packet_replay(self):
        node = shutil.which("node")
        raw = subprocess.check_output([node, "-p", "process.versions.node"]).decode()
        if tuple(int(n) for n in raw.split(".")[:2]) < (22, 6):
            self.skipTest("Node 22.6+ is needed for TypeScript stripping")
        results = subprocess.check_output(
            [node, "--experimental-strip-types", "research/tests/test_quantum.mjs", "--emit"],
            cwd=Path(__file__).resolve().parents[2],
        )
        basic, alternate, legacy, *references = json.loads(results)
        for packet in [basic, alternate, legacy, *references]:
            self.assertAlmostEqual(replay(packet)["states_per_cell"], 16)
        if references:
            self.assertEqual(len(references), 2)
            references[0]["result"]["meshEdge"]["gap_eV"] += 0.02
            with self.assertRaises(ValueError):
                replay(references[0])
            references[1]["cell"]["source"]["id"] = "XXX"
            with self.assertRaises(ValueError):
                replay(references[1])
            alternate["calculation"]["refinement"]["paired"][-1]["rmsShift_meV"] += 0.01
            with self.assertRaises(ValueError):
                replay(alternate)
        basic["calculation"]["electronic"]["perUnit"][2] += 0.01
        with self.assertRaises(ValueError):
            replay(basic)
        legacy["settings"]["displacement"] = True
        with self.assertRaises(ValueError):
            replay(legacy)


if __name__ == "__main__":
    unittest.main()
