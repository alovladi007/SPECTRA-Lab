"""Exercise release checks independently of compression and the browser."""

import base64
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from research.tests import check_preview as preview
from research.preview import columns


class ReleaseInputs(TestCase):
    def test_sources_and_payloads(self):
        original = (preview.ATLAS / "population.json").read_bytes()
        index = (preview.ATLAS / "portable.json.gz").read_bytes()
        records = json.loads(gzip.decompress(index))[:2]
        sample = gzip.compress(json.dumps(records).encode(), mtime=0)
        with tempfile.TemporaryDirectory() as tmp:
            atlas = Path(tmp) / "atlas"
            atlas.mkdir()
            population = atlas / "population.json"
            population.write_bytes(original)
            (atlas / "portable.json.gz").write_bytes(sample)
            manifest = Path(tmp) / "release.json"
            prefix = "services/analysis/app/research/atlas/"
            hashes = {
                prefix + p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in atlas.iterdir()
            }
            manifest.write_text(json.dumps({"artifacts": hashes}))
            page = Path(tmp) / "page.html"

            def block(key, value):
                raw = json.dumps(value, separators=(",", ":")).encode("ascii")
                payload = base64.b64encode(gzip.compress(raw, mtime=0)).decode()
                return (
                    f'<script type="application/octet-stream" id="atlas-{key}">{payload}</script>'
                )

            data = block("population", json.loads(original))
            table = block("portable", columns(records))
            page.write_text(data + table)
            with patch.object(preview, "ATLAS", atlas), patch.object(preview, "RELEASE", manifest):
                preview.check(page, release=True)
                publication = Path(tmp) / "publication.json"
                public_page = page.read_bytes()
                receipt = dict(
                    bytes=len(public_page),
                    blocks=2,
                    compression="gzip",
                    sha256=hashlib.sha256(public_page).hexdigest(),
                )
                publication.write_text(json.dumps(receipt))
                with patch.object(preview, "PUBLICATION", publication):
                    preview.check(page, published=True)
                    page.write_bytes(public_page + b"<style>main{display:none}</style>")
                    preview.check(page, release=True)
                    with self.assertRaisesRegex(ValueError, "Published HTML"):
                        preview.check(page, published=True)
                    page.write_bytes(public_page)
                population.write_bytes(original + b" ")
                preview.check(page)
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    preview.check(page, release=True)
                population.unlink()
                page.write_text(table)
                with self.assertRaisesRegex(ValueError, "file set"):
                    preview.check(page, release=True)
                population.write_bytes(original)
                page.write_text(data + table + table)
                with self.assertRaisesRegex(ValueError, "repeated"):
                    preview.check(page, release=True)
                page.write_text(data + block("portable", columns(records[::-1])))
                with self.assertRaisesRegex(ValueError, "Changed block"):
                    preview.check(page, release=True)
