"""Exercise terminal report replay on real MDM files, including edits below one nA."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.replay_sky import ATLAS, SETTINGS, UNITS, analyze, measure, replay
from research.sky130 import parse


class TerminalReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        catalog = json.loads((ATLAS / "sky.json").read_bytes())
        example = catalog["examples"][0]
        row = catalog["pairs"][example["id"]]
        cls.files = example["files"]
        result = measure(cls.files)
        cls.report = dict(
            source=dict(revision=catalog["revision"], path=row["path"], sha256=row["hashes"]),
            selected=1,
            settings=SETTINGS,
            units=UNITS,
            **result,
            analysis=analyze(result["output"][1]),
        )
        cls.expected = (row["points"], row["crossings"])

    def test_released_source_and_corruption(self):
        self.assertEqual(replay(self.report), self.expected)
        for field in ("output", "transfer"):
            edited = deepcopy(self.report)
            edited[field][0]["IG"][0] += 1e-15
            with self.assertRaisesRegex(ValueError, "Source data"):
                replay(edited)
        for field, key, value in [
            ("intersections", 0, None),
            ("analysis", "rms", [0]),
            ("source", "revision", "other"),
            ("settings", "ridge", 0),
        ]:
            edited = deepcopy(self.report)
            edited[field][key] = value
            with self.assertRaises(ValueError):
                replay(edited)
        for i in (-1, True, len(self.report["output"])):
            with self.assertRaisesRegex(ValueError, "sweep number"):
                replay(self.report | dict(selected=i))

    def test_local_files_in_order(self):
        report = self.report | dict(source="Local IC-CAP files")
        hashes = self.report["source"]["sha256"]
        with TemporaryDirectory() as temp:
            paths = [Path(temp) / name for name in ("d.mdm", "g.mdm")]
            for path, content in zip(paths, self.files, strict=True):
                path.write_bytes(content.encode())
            with self.assertRaisesRegex(ValueError, "Re-export"):
                replay(report, *paths)
            report["fileSha256"] = hashes
            self.assertEqual(replay(report, *paths), self.expected)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                replay(report, *paths[::-1])
            paths[1].write_bytes(paths[1].read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                replay(report, *paths)

    def test_sampling_and_units(self):
        def mdm(values):
            return (
                "BEGIN_HEADER\nEND_HEADER\nBEGIN_DB\nICCAP_VAR VB 0\nICCAP_VAR VS 0\n"
                "ICCAP_VAR VG 0\n# VD ID IG\n" + "".join(f"{x} 0 0\n" for x in values) + "END_DB\n"
            )

        v = [i * 1e-10 for i in range(16)]
        self.assertEqual(len(parse(mdm(v[::-1]), "VD")), 1)
        v[5] = 3.5e-10
        with self.assertRaisesRegex(ValueError, "regular"):
            parse(mdm(v), "VD")
        with self.assertRaisesRegex(ValueError, "regular"):
            parse(mdm(list(range(15)) + [15.000001]), "VD")
        with self.assertRaisesRegex(ValueError, "range"):
            parse(mdm([i * 1e5 for i in range(16)]), "VD")
