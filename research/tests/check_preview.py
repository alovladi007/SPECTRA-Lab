"""Compare the packaged JSON of every offline block against the release.

Run with an HTML filename from the repository root. For compact builds the
vendored decoder also runs inside Node on every JSON block and we compare the
exact ASCII bytes, including uncommon characters encoded as JSON escapes.
"""

import argparse
import base64
import gzip
import json
import lzma
from pathlib import Path
import re
import subprocess

from research.preview import ATLAS, CODEC, columns


def check(path):
    html = path.read_bytes()
    blocks = re.findall(
        rb'<script type="application/octet-stream" id="atlas-([^"]+)">([^<]+)</script>', html
    )
    expected = {p.stem: p for p in ATLAS.glob("*.json")}
    expected["portable"] = ATLAS / "portable.json.gz"
    if len(blocks) != len(expected) or {k.decode() for k, _ in blocks} != set(expected):
        raise ValueError("Missing or repeated data block")
    compact = b"LZMA-JS 2.3.2" in html
    for key, encoded in blocks:
        source = expected[key.decode()].read_bytes()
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
    if compact:
        check_js = r"""
const fs=require('node:fs'), {LZMA}=require(process.argv[1])
const text=fs.readFileSync(process.argv[2],'utf8')
const hashes={}
for (const [,name,value] of text.matchAll(/id="atlas-([^"]+)">([^<]+)</g)) {
  const raw=LZMA.decompress(new Int8Array(Buffer.from(value,'base64')))
  JSON.parse(raw)
  hashes[name]=require('node:crypto').createHash('sha256').update(raw).digest('hex')
}
console.log(JSON.stringify(hashes))
"""
        import hashlib

        result = subprocess.run(
            ["node", "-e", check_js, str((CODEC / "lzma-d.js").resolve()), str(path)],
            capture_output=True,
            check=True,
        )
        hashes = json.loads(result.stdout)
        for key, encoded in blocks:
            decoded = lzma.decompress(base64.b64decode(encoded), format=lzma.FORMAT_ALONE)
            if hashes[key.decode()] != hashlib.sha256(decoded).hexdigest():
                raise ValueError(f"Decoder mismatch {key}")
    print("Verified", len(blocks), "blocks,", len(html), "bytes,", "compact" if compact else "gzip")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    check(p.parse_args().file)
