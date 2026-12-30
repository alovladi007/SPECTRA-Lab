"""Offline cross-checks of the six measured STEM crops and Studio exports."""

import base64
import csv
import hashlib
import io
import json
import shutil
import subprocess
import unittest
import xml.etree.ElementTree as ET
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ATLAS = ROOT / "services/analysis/app/research/atlas/microscopy.json"


class PortableMeasurements(unittest.TestCase):
    def test_input_provenance(self):
        atlas = json.loads(ATLAS.read_bytes())
        self.assertEqual(atlas["source"]["doi"], "10.5281/zenodo.3988972")
        self.assertEqual(atlas["source"]["license"], "CC BY 4.0")
        self.assertEqual(len(atlas["images"]), 6)
        self.assertLess(ATLAS.stat().st_size, 1_500_000)
        for row in atlas["images"]:
            raw = base64.b64decode(row["pixels"], validate=True)
            self.assertEqual(len(raw), 160_000)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row["pixelsSha256"])
            self.assertEqual((min(raw), max(raw)), (0, 255))
            self.assertIn("_HAADF.dm", row["path"])
            self.assertNotIn("simulat", row["path"].lower())


@unittest.skipUnless(find_spec("numpy"), "Requires NumPy")
class Replay(unittest.TestCase):
    def test_limits_and_expected_result(self):
        from research.microscopy import load_atlas, replay, verify

        image = load_atlas()["images"][0]
        default = dict(x=100, y=100, threshold=3, tolerancePct=0)
        study = replay(image, default)
        whole = study["regions"][0]
        self.assertAlmostEqual(whole["a"]["nm"], 0.19806781907)
        self.assertAlmostEqual(whole["b"]["nm"], 0.20007376305)
        self.assertEqual(whole["contrast"]["flagged"], 15316)
        self.assertEqual(whole["contrast"]["tested"], 129600)
        self.assertEqual(study["patches"]["peakX"], 215)
        self.assertEqual(study["patches"]["peakY"], 326)
        self.assertEqual(verify(study), study)
        for key, v in (
            ("x", -1),
            ("y", 201),
            ("x", True),
            ("threshold", 3.35),
            ("tolerancePct", float("nan")),
        ):
            with self.assertRaises(ValueError):
                replay(image, {**default, key: v})
        for change in ({"pitchNm": 10}, {"sourceSha256": "wrong"}, {"pixels": image["pixels"][4:]}):
            with self.assertRaisesRegex(ValueError, "archived measurement"):
                verify({**study, "image": {**image, **change}})
        with self.assertRaisesRegex(ValueError, "source"):
            verify({**study, "source": {}})
        study["regions"][-1]["contrast"]["upper"] += 0.01
        with self.assertRaisesRegex(ValueError, "contrast.upper"):
            verify(study)

    @unittest.skipUnless(shutil.which("node"), "Requires Node 22.18 or newer")
    def test_browser_equations_and_exports(self):
        from research.microscopy import verify

        process = subprocess.run(
            ["node", "--experimental-strip-types", "research/tests/test_microscopy.mjs", "--emit"],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            check=True,
        )
        rows = process.stdout.splitlines()
        self.assertEqual(len(rows), 6)
        for line in rows:
            data = json.loads(line)
            study = verify(data["study"])
            source = study["image"]
            regions = list(csv.DictReader(io.StringIO(data["csv"])))
            self.assertEqual(len(regions), 6)
            for row, expected in zip(regions, study["regions"]):
                self.assertEqual(row["region"], expected["label"])
                self.assertEqual(row["authors"], study["source"]["authors"])
                self.assertEqual(row["dataset_doi"], study["source"]["doi"])
                self.assertEqual(row["dataset_title"], study["source"]["title"])
                self.assertEqual(row["license_url"], study["source"]["licenseUrl"])
                self.assertEqual(row["condition"], source["condition"])
                self.assertEqual(int(row["source_x_px"]), source["x"] + expected["x"])
                self.assertEqual(int(row["source_y_px"]), source["y"] + expected["y"])
                self.assertAlmostEqual(float(row["a_period_nm"]), expected["a"]["nm"])
                self.assertAlmostEqual(float(row["b_period_nm"]), expected["b"]["nm"])
                self.assertAlmostEqual(float(row["fraction"]), expected["contrast"]["fraction"])
            tiff = base64.b64decode(data["tiff"])
            start = tiff.index(b"<?xml")
            self.check_xml(ET.fromstring(tiff[start : tiff.index(b"\x00", start)]), study)
            if find_spec("tifffile"):
                import tifffile

                with tifffile.TiffFile(io.BytesIO(tiff)) as stack:
                    self.assertTrue(stack.is_ome)
                    self.assertEqual(stack.series[0].axes, "YX")
                    self.assertEqual(stack.asarray().shape, (400, 400))
                    self.assertEqual(stack.asarray().tobytes(), base64.b64decode(source["pixels"]))
                    self.check_xml(ET.fromstring(stack.ome_metadata), study)

    def check_xml(self, root, study):
        image = study["image"]
        info = root.find(".//{*}Pixels")
        self.assertEqual(info.attrib["Type"], "uint8")
        for axis in ("X", "Y"):
            self.assertEqual(info.attrib["Size" + axis], "400")
            self.assertEqual(info.attrib["PhysicalSize" + axis + "Unit"], "nm")
            self.assertEqual(float(info.attrib["PhysicalSize" + axis]), image["pitchNm"])
        description = root.find(".//{*}Description").text
        self.assertIn(study["source"]["authors"], description)
        self.assertIn(study["source"]["licenseUrl"], description)
        self.assertIn(image["condition"], description)
        self.assertIn(image["pixelsSha256"], description)
        roi = root.find(".//{*}Rectangle")
        self.assertEqual(int(roi.attrib["X"]), study["settings"]["x"])
        self.assertEqual(int(roi.attrib["Y"]), study["settings"]["y"])
        self.assertEqual((roi.attrib["Width"], roi.attrib["Height"]), ("200", "200"))


if __name__ == "__main__":
    unittest.main()
