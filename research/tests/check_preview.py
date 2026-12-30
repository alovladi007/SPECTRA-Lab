"""Compare the packaged JSON of every offline block against the release.

Run with an HTML filename from the repository root. For compact builds the
vendored decoder also runs inside Node on every JSON block and we compare the
exact ASCII bytes, including uncommon characters encoded as JSON escapes.
"""

import argparse
import base64
import gzip
import hashlib
import json
import lzma
from pathlib import Path
import re
import subprocess

from research.preview import ATLAS, CODEC, columns

RELEASE = Path(__file__).resolve().parents[1] / "release.json"


def release_inputs(files):
    """Bind the set of embedded data sources to the published atlas."""
    artifacts = json.loads(RELEASE.read_bytes())["artifacts"]
    prefix = "services/analysis/app/research/atlas/"
    wanted = {
        key[len(prefix) :]: digest
        for key, digest in artifacts.items()
        if key.startswith(prefix) and key.endswith((".json", ".json.gz"))
    }
    difference = set(wanted).symmetric_difference(p.name for p in files)
    if difference or not wanted:
        raise ValueError(f"Release atlas file set differs: {sorted(difference)}")
    return wanted


PUBLICATION = RELEASE.with_name("studio_release.json")


def check(path, *, release=False, published=False):
    html = path.read_bytes()
    if published:
        # The atlas alone cannot detect stale UI code or changed styles.
        record = json.loads(PUBLICATION.read_bytes())
        if len(html) != record["bytes"] or hashlib.sha256(html).hexdigest() != record["sha256"]:
            raise ValueError("Published HTML size or SHA-256 differs")
        release = True
    blocks = re.findall(
        rb'<script type="application/octet-stream" id="atlas-([^"]+)">([^<]+)</script>', html
    )
    expected = {p.stem: p for p in ATLAS.glob("*.json")}
    expected["portable"] = ATLAS / "portable.json.gz"
    pinned = release_inputs(expected.values()) if release else None
    if len(blocks) != len(expected) or {k.decode() for k, _ in blocks} != set(expected):
        raise ValueError("Missing or repeated data block")
    compact = b"LZMA-JS 2.3.2" in html
    size, count = len(html), len(blocks)
    if published:
        if record["blocks"] != count or record["compression"] != ("lzma" if compact else "gzip"):
            raise ValueError("Published block count or compression differs")
        print("Matched the complete published HTML", record["sha256"])
    del html
    source_hashes = {}
    for key, encoded in blocks:
        filename = expected[key.decode()]
        source = filename.read_bytes()
        if pinned is not None and hashlib.sha256(source).hexdigest() != pinned[filename.name]:
            raise ValueError(f"Release SHA-256 differs for {filename.name}")
        value = (
            columns(json.loads(gzip.decompress(source)))
            if key == b"portable"
            else json.loads(source)
        )
        raw = json.dumps(value, allow_nan=False, separators=(",", ":")).encode("ascii")
        packed = base64.b64decode(encoded, validate=True)
        if compact:
            decoded = lzma.decompress(packed, format=lzma.FORMAT_ALONE)
        else:
            decoded = gzip.decompress(packed)
        if decoded != raw:
            raise ValueError(f"Changed block {key}")
        source_hashes[key.decode()] = hashlib.sha256(raw).hexdigest()
        del source, value, raw, packed, decoded
    if compact:
        # Keep only reference digests while Node decodes the large payloads.
        del blocks, encoded
        check_js = r"""
const fs=require('node:fs'), {LZMA}=require(process.argv[1])
const text=fs.readFileSync(process.argv[2],'utf8')
const hashes={}
function checkBlock(name,value) {
  const raw=LZMA.decompress(new Int8Array(Buffer.from(value,'base64')))
  JSON.parse(raw)
  hashes[name]=require('node:crypto').createHash('sha256').update(raw).digest('hex')
}
for (const [,name,value] of text.matchAll(/id="atlas-([^"]+)">([^<]+)</g)) {
  checkBlock(name,value)
  if (value.length>100000) global.gc()
}
console.log(JSON.stringify(hashes))
"""

        result = subprocess.run(
            [
                "node",
                # Keep the transient allocations of the vendored LZMA decoder
                # bounded while Python retains the reference digest table.
                "--max-old-space-size=215",
                "--max-semi-space-size=2",
                "--expose-gc",
                "-e",
                check_js,
                str((CODEC / "lzma-d.js").resolve()),
                str(path),
            ],
            capture_output=True,
            check=True,
        )
        hashes = json.loads(result.stdout)
        if hashes != source_hashes:
            changed = sorted(
                k for k in set(hashes) | set(source_hashes) if hashes.get(k) != source_hashes.get(k)
            )
            raise ValueError(f"Decoder mismatch {changed}")
    if pinned is not None:
        print("Matched", len(pinned), "source file hashes in research/release.json")
    print("Verified", count, "blocks,", size, "bytes,", "compact" if compact else "gzip")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument(
        "--release", action="store_true", help="Require the exact published source files"
    )
    p.add_argument(
        "--published", action="store_true", help="Also verify the complete distributed HTML file"
    )
    args = p.parse_args()
    check(args.file, release=args.release, published=args.published)
