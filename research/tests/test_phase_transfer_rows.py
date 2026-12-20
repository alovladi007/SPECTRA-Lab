"""Evidence export boundaries and an independent CSV consumer for the browser test."""

import csv
import hashlib
import math
import tempfile
import unittest
from itertools import groupby
from pathlib import Path

from research.phase_transfer_rows import HEADER, audit, eligible, failure_modes, publish, weights
from research.replay_phase_transfer import UNITS, reference, replay


def verify_csv(path, packet, summary):
    """Reduce the actual published rows, without the trainer or replay weighting code."""
    selected = replay(packet)
    study = packet["study"]
    keys, gains, fractions, ids = [], [], [], set()
    n_bad = 0
    assert hashlib.sha256(path.read_bytes()).hexdigest() == summary["sha256"]
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(HEADER)
        for key, family in groupby(reader, lambda row: row["composition"]):
            keys.append(key)
            rows = list(family)
            assert len(rows) >= 2 and rows[0]["anchor"] == rows[0]["pass"] == "1"
            assert all(r["anchor"] == "0" for r in rows[1:])
            actual = []
            for r in rows:
                assert r["id"] not in ids
                ids.add(r["id"])
                assert r["source_credit"] == study["credit"]
                assert r["model_sha256"] == study["modelHash"]
                assert r["database_sha256"] == study["database"]
                assert r["weight_method"] == study["methods"][selected["method"]]
                assert int(r["window_meV_atom"]) == selected["window"]
                assert r["cohort"] == selected["cohort"]
                e = float(r["formation_eV_atom"]) - float(rows[0]["formation_eV_atom"])
                assert 0 <= e * 1000 <= selected["window"] + 1e-9
                assert float(r["relative_meV_atom"]) == 1000 * e
                gap = float(r["gap_eV"])
                passed = (
                    0.5 <= gap <= 3
                    and 0 <= float(r["direct_eV"]) - gap <= 0.0500000001
                    and 0 <= float(r["hull_eV_atom"]) <= 0.05
                )
                assert int(r["pass"]) == passed
                w = float(r["normalized_weight"])
                assert float(r["failure_contribution"]) == w * (not passed)
                actual.append(w)
            assert abs(sum(actual) - 1) < 1e-11
            bad = int(any(r["pass"] == "0" for r in rows))
            n_bad += bad
            fractions.append(sum(float(r["failure_contribution"]) for r in rows))
            model = float(rows[0]["model_probability"])
            prior = float(rows[0]["space_group_probability"])
            gain = (bad - prior) ** 2 - (bad - model) ** 2
            assert all(int(r["conflict"]) == bad and float(r["brier_gain"]) == gain for r in rows)
            gains.append(gain)
    cell = next(c for c in study["cells"] if c["window"] == selected["window"])
    assert (
        hashlib.sha256("\n".join(keys).encode()).hexdigest() == cell[selected["cohort"]]["roster"]
    )
    assert n_bad == selected["conflicts"] and len(keys) == selected["n"]
    assert len(ids) == summary["rows"]
    assert abs(sum(gains) / len(keys) - selected["gain"][0]) < 1e-11
    assert abs(sum(fractions) / len(keys) - selected["failureWeight"][0]) < 1e-11


class Evidence(unittest.TestCase):
    def test_inclusion(self):
        a = dict(formation=-1, hit=1, sg=2)
        b = dict(formation=-0.975, hit=0, sg=2)
        c = dict(formation=-0.970, hit=None, sg=4)
        self.assertEqual(eligible([a, b, c], 25), [a, b])
        for family in ([a, a], [a, b, c], [a, b, dict(c, formation=None)], [dict(a, hit=0), b]):
            self.assertEqual(eligible(family, 50), [])
        self.assertEqual(weights([a, b, c], 1), [0.25, 0.25, 0.5])
        self.assertAlmostEqual(weights([a, b], 2)[1], 1 / (1 + math.exp(2.5)))

    def test_modes(self):
        anchor = dict(gap=1, direct=1, formation=0, hull=0, hit=1)
        electronic = dict(anchor, direct=1.1, formation=0.01, hit=0)
        hull = dict(anchor, hull=0.0501, formation=0.051, hit=0)
        families = {
            "a": [anchor, electronic],
            "b": [anchor, hull],
            "c": [anchor, electronic, hull],
            "d": [anchor, dict(anchor, formation=0.02)],
        }
        self.assertEqual(
            failure_modes(list(families), families),
            dict(passAll=1, electronicOnly=1, hullOnly=1, both=1, rowsBeyond50=2, beyondFailHull=2),
        )
        hull["hit"] = 1
        with self.assertRaisesRegex(ValueError, "decomposition"):
            failure_modes(["b"], families)

    def test_invalid_input(self):
        for packet in (None, [], {}, {"selection": []}):
            with self.assertRaises(ValueError):
                replay(packet)
        packet = dict(
            schema="spectra.phase-transfer.v1",
            study=reference(),
            units=UNITS,
            selection=dict(window=100, cohort="new", method=2),
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "evidence.csv"
            with self.assertRaisesRegex(ValueError, "database"):
                audit(Path(__file__), packet, path)
            self.assertFalse(path.exists())
            packet["study"]["credit"] = ""
            with self.assertRaisesRegex(ValueError, "Evidence"):
                audit(Path(d) / "absent", packet, path)
            self.assertFalse(path.exists())

    def test_atomic(self):
        def broken():
            yield ["partial"]
            raise ValueError("interrupted")

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "export.csv"
            with self.assertRaisesRegex(ValueError, "interrupted"):
                publish(path, broken())
            self.assertFalse(list(path.parent.iterdir()))
            publish(path, [["first"]])
            with self.assertRaises(FileExistsError):
                publish(path, [["second"]])
            self.assertTrue(path.read_bytes().endswith(b"first\n"))
            self.assertEqual(list(path.parent.iterdir()), [path])
