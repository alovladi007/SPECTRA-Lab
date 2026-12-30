"""Verify the follow-up and retained failed comparisons without running GPAW."""

from copy import deepcopy
import json
import unittest

import numpy as np

from research.diamond_refine import RELEASE, analyze, baseline, change, verify
from research.quantum import fingerprint


class Diamond(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = json.loads((RELEASE / "spectra.json").read_bytes())
        cls.summary = verify()
        cls.original, cls.versions, _ = baseline()

    def test_pinned_cell_and_plan(self):
        self.assertEqual(self.packet["source"]["id"], "JVASP-91")
        self.assertEqual(self.packet["source"]["sg"], 227)
        self.assertEqual(self.packet["source"]["cell"]["species"], ["C", "C"])
        self.assertEqual(self.packet["coords"], [[0.0] * 3, [0.25] * 3])
        self.assertEqual(self.packet["versions"], self.versions)
        self.assertEqual(self.summary["reference_sha256"], fingerprint(self.original))
        self.assertEqual(self.summary["spectra_fingerprint"], fingerprint(self.packet))
        self.assertEqual(self.packet["lattice_A"], self.original["lattice_A"])
        self.assertEqual(self.packet["path"], self.original["path"])
        self.assertEqual(
            [(r["mesh"], r["cutoff_eV"]) for r in self.packet["runs"]],
            [(8, 700), (20, 600), (24, 600), (24, 700), (20, 700)],
        )
        # Freeze the original follow-up, including its 12³ control and matched bands.
        original_study = dict(
            self.packet, runs=self.packet["runs"][:3], paths=self.packet["paths"][:2]
        )
        self.assertEqual(
            fingerprint(original_study),
            "d5c19b78e0e6db3138c5201363ce37a721e366fb1cbb88332ed091a1de82ce7c",
        )
        rerun = self.packet["control"]["scf"]
        original = self.original["runs"][-2]
        self.assertEqual((rerun["mesh"], rerun["cutoff_eV"]), (12, 600))
        self.assertAlmostEqual(original["energy_eV_atom"], rerun["energy_eV_atom"], delta=1e-8)
        np.testing.assert_allclose(original["eV"], rerun["eV"], rtol=0, atol=1e-5)

    def test_uniform_edges_and_thresholds(self):
        states = self.summary["uniform"]
        self.assertEqual(self.summary["tolerance_meV"], 5)
        for raw, state in zip(self.original["runs"] + self.packet["runs"], states, strict=True):
            vbm = max(row[3] for row in raw["eV"])
            cbm = min(row[4] for row in raw["eV"])
            direct = min(row[4] - row[3] for row in raw["eV"])
            self.assertAlmostEqual(cbm - vbm, state["gap_eV"], places=7)
            self.assertAlmostEqual(direct, state["minimum_direct_eV"], places=7)
            self.assertEqual(state["points"], len(raw["k"]))
            self.assertEqual(
                sum(round(w * raw["mesh"] ** 3) for w in raw["weights"]), raw["mesh"] ** 3
            )
        cutoffs, meshes = self.summary["cutoff_at_8"], self.summary["mesh_at_600_eV"]
        self.assertEqual([r["end"] for r in cutoffs], [500, 600, 700])
        self.assertEqual([r["end"] for r in meshes], [12, 16, 20, 24])
        self.assertFalse(cutoffs[1]["within"])
        self.assertAlmostEqual(cutoffs[1]["delta_meV_atom"], -5.658521, places=6)
        self.assertFalse(meshes[1]["within"])
        self.assertAlmostEqual(meshes[1]["delta_gap_meV"], -21.0348, places=4)
        for step in cutoffs + meshes:
            self.assertEqual(
                step["within"], max(abs(step["delta_meV_atom"]), abs(step["delta_gap_meV"])) <= 5
            )
        with self.assertRaises(ValueError):
            change(states[0], states[-1])

    def test_fixed_path_replay(self):
        spectra = [self.packet["control"]["bands"], self.original["bands"]]
        lookup = {(p["mesh"], p["cutoff_eV"]): p["bands"] for p in self.packet["paths"]}
        spectra.extend(lookup[n, 600] for n in (20, 24))
        self.check_paths(spectra, self.summary["matched_paths_at_600_eV"], [12, 16, 20, 24])
        self.check_paths(
            [lookup[n, 700] for n in (20, 24)], self.summary["matched_paths_at_700_eV"], [20, 24]
        )

    def check_paths(self, spectra, matched, expected):
        self.assertEqual([p["mesh"] for p in matched], expected)
        previous = None
        for bands, report in zip(spectra, matched, strict=True):
            np.testing.assert_allclose(
                bands["k"], self.original["path"]["fractional"], atol=1e-9, rtol=0
            )
            e = np.asarray(bands["eV"])
            self.assertEqual(e.shape, (121, 8))
            relative = e - max(e[:, 3])
            self.assertAlmostEqual(report["gap_eV"], relative[:, 4].min(), places=7)
            self.assertEqual(report["cbm_index"], relative[:, 4].argmin())
            if previous is not None:
                shifts = (relative - previous) * 1000
                self.assertAlmostEqual(report["max_aligned_shift_meV"], abs(shifts).max(), places=4)
                self.assertAlmostEqual(
                    report["rms_aligned_shift_meV"],
                    np.linalg.norm(shifts) / np.sqrt(shifts.size),
                    places=5,
                )
            previous = relative

    def test_paired_refinements(self):
        paired = self.summary["paired"]
        runs = {(r["mesh"], r["cutoff_eV"]): r for r in self.packet["runs"]}
        paths = {(p["mesh"], p["cutoff_eV"]): p["bands"] for p in self.packet["paths"]}

        def gap(raw):
            return min(row[4] for row in raw["eV"]) - max(row[3] for row in raw["eV"])

        for name, a, b in [
            ("cutoff_at_20", (20, 600), (20, 700)),
            ("cutoff_at_24", (24, 600), (24, 700)),
            ("mesh_at_600_eV", (20, 600), (24, 600)),
            ("mesh_at_700_eV", (20, 700), (24, 700)),
        ]:
            step = paired[name]
            energy = 1000 * (runs[b]["energy_eV_atom"] - runs[a]["energy_eV_atom"])
            uniform = 1000 * (gap(runs[b]) - gap(runs[a]))
            path = 1000 * (gap(paths[b]) - gap(paths[a]))
            self.assertAlmostEqual(step["delta_meV_atom"], energy, places=8)
            self.assertAlmostEqual(step["delta_gap_meV"], uniform, places=7)
            self.assertAlmostEqual(step["delta_path_gap_meV"], path, places=7)
            self.assertEqual(step["within"], abs(energy) <= 5 and abs(uniform) <= 5)
            source, dest = paths[a]["eV"], paths[b]["eV"]
            dv = max(r[3] for r in dest) - max(r[3] for r in source)
            shifts = (np.array(dest) - np.array(source) - dv) * 1000
            peak = step["largest_aligned_shift"]
            i, j = peak["k_index"], peak["band_number"] - 1
            self.assertEqual(peak["k"], paths[b]["k"][i])
            self.assertAlmostEqual(peak["signed_meV"], shifts[i, j], places=6)
            self.assertAlmostEqual(abs(shifts).max(), abs(peak["signed_meV"]), places=6)
        peak = paired["cutoff_at_24"]["largest_aligned_shift"]
        self.assertEqual(peak["k"], [0, 0, 0])
        self.assertEqual(peak["band_number"], 8)
        self.assertGreater(abs(peak["signed_meV"]), 5)
        for field, value in paired["cutoff_change_at_24_minus_20"].items():
            reverse = paired["mesh_at_700_eV"][field] - paired["mesh_at_600_eV"][field]
            self.assertAlmostEqual(value, reverse, places=8)
        self.assertEqual(
            paired["both_steps_within_at_24_700"],
            paired["cutoff_at_24"]["within"] and paired["mesh_at_700_eV"]["within"],
        )

    def test_reject_incompatible_records(self):
        edited = deepcopy(self.packet)
        edited["runs"][0]["weights"][0] = 0
        with self.assertRaisesRegex(ValueError, "weights"):
            analyze(edited)
        edited = deepcopy(self.packet)
        edited["paths"][0]["bands"]["k"][1][0] += 0.01
        with self.assertRaisesRegex(ValueError, "identical"):
            analyze(edited)
        edited = deepcopy(self.packet)
        edited["paths"][2]["bands"] = edited["paths"][1]["bands"]  # 24³ with the wrong cutoff
        with self.assertRaisesRegex(ValueError, "identical"):
            analyze(edited)
        edited = deepcopy(self.packet)
        edited["runs"][0]["convergence"]["bands"] -= 1
        with self.assertRaisesRegex(ValueError, "settings"):
            analyze(edited)
        edited = deepcopy(self.packet)
        edited["control"]["scf"]["energy_eV_atom"] += 0.01
        with self.assertRaisesRegex(ValueError, "12³"):
            analyze(edited)
