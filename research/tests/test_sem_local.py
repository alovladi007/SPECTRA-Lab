"""Check original-file identity, decoded pixels, dimensions and manual scales."""

from base64 import b64decode
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None

from research.replay_sem import ATLAS, analyze, measure, replay


@unittest.skipIf(Image is None, "Install Pillow for local SEM inputs")
class LocalSEM(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "image"
        frame = json.loads((ATLAS / "sem.json").read_bytes())["images"][1]
        self.path.write_bytes(b64decode(frame["bmp"]))

    def sample(self, bottom=60, pixel=None):
        raw = self.path.read_bytes()
        with Image.open(BytesIO(raw)) as source:
            image = source.convert("RGBA")
        rgba = np.asarray(image).astype(float)
        signal = 0.2126 * rgba[:, :, 0] + 0.7152 * rgba[:, :, 1] + 0.0722 * rgba[:, :, 2]
        field, m = measure(signal, 0.5, True, bottom)
        tracks, model = analyze(field, m, 4, 16)
        return dict(
            input=dict(local="reference.bmp"),
            imageProof=dict(
                width=image.width,
                height=image.height,
                fileSha256=sha256(raw).hexdigest(),
                rgbaSha256=sha256(image.tobytes()).hexdigest(),
            ),
            calibration="manual",
            pixel_nm=pixel,
            units="pixels except pixel_nm",
            threshold=0.5,
            bright=True,
            block=4,
            endTrim=16,
            roi=dict(margin=10, bottom=bottom),
            measurement=m,
            tracks=tracks,
            model=model,
        )

    def test_supported_files(self):
        self.assertEqual(replay(self.sample(), self.path)[0], 6)
        with Image.open(self.path) as source:
            image = source.convert("RGB").crop((0, 0, 640, 420))
        for kind in ("PNG", "JPEG", "BMP"):
            with self.subTest(kind=kind):
                image.save(self.path, format=kind)
                count, blocks = replay(self.sample(0, 6.5), self.path)
                self.assertEqual(count, 6)
                self.assertGreater(blocks, 12)

    def test_inputs(self):
        original = self.sample()
        for key, value in [
            ("fileSha256", "a" * 64),
            ("rgbaSha256", "a" * 64),
            ("width", 100),
            ("height", 101),
        ]:
            report = deepcopy(original)
            report["imageProof"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay(report, self.path)
        for patch in [
            dict(imageProof=None),
            dict(imageProof=original["imageProof"] | {"dose": 60}),
            dict(input=dict(local="reference.bmp", dose=60)),
            dict(input=dict(local="")),
            dict(pixel_nm=-1),
            dict(pixel_nm=True),
            dict(calibration="nominal pitch"),
            dict(roi=dict(margin=10, bottom=-1)),
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                replay(original | patch, self.path)
        self.path.write_bytes(self.path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "Different original file"):
            replay(original, self.path)
