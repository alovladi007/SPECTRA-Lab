"""Audit the optional study ZIP against the frozen SPECTRA results without installing it."""

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

from research import checkpoints
from research.restore_assets import ROOT, checked_part, path_under, source

REVISION = "0aec15255eff8c3125b8c4ce77a7affc2a19aa0e"
ARCHIVE = "artifacts/studies/SPECTRA-Study-Checkpoints.zip"
SIZE = 2576295
SHA256 = "3058e5cf7649a8d3637b6f0f541bdc6275cc72c06ab87c97d1e3dcf6630c60cc"
MODELS = ROOT / "research" / "models"


def control(report, size):
    """Independently reconstruct the archived character ranking and all row identities."""
    data = (MODELS / size / "test.csv").read_bytes()
    if (
        report["test_sha256"] != hashlib.sha256(data).hexdigest()
        or report["size"] != size
        or report["failed_predictors"]
        or set(report["predictors"]) != {"ngram"}
    ):
        raise ValueError(f"Unexpected control run for {size}")
    result = report["predictors"]["ngram"]
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    ranks = sorted(range(len(rows)), key=lambda i: -float(rows[i]["ngram"]))
    if result["changed_budgets"] or len(rows) != 2048 or len(result["records"]) != len(rows):
        raise ValueError(f"Different shortlist for {size}")
    for rank, i in enumerate(ranks, 1):
        expected = rows[i]
        actual = result["records"][i]
        if not (
            actual["id"] == expected["id"]
            and actual["system"] == expected["system"]
            and actual["target"] == int(expected["target"])
            and actual["archived_rank"] == actual["replay_rank"] == rank
            and actual["archived_score"] == actual["replay_score"] == float(expected["ngram"])
            and actual["selection"] == "unchanged"
        ):
            raise ValueError(f"Different {size} control record at rank {rank}")


def check(fetch):
    payload = checked_part(fetch, ARCHIVE, SIZE, SHA256)
    with ZipFile(io.BytesIO(payload)) as z, tempfile.TemporaryDirectory() as tmp:
        sums = z.read("SHA256SUMS").decode().splitlines()
        entries = {name: sha for sha, name in (line.split("  ", 1) for line in sums)}
        if (
            len(entries) != len(sums)
            or len(z.namelist()) != len(entries) + 1
            or set(z.namelist()) != set(entries) | {"SHA256SUMS"}
        ):
            raise ValueError("Study inventory mismatch")
        for name, sha in entries.items():
            contents = z.read(name)
            if hashlib.sha256(contents).hexdigest() != sha:
                raise ValueError(f"Study checksum mismatch for {name}")
            if name.startswith(
                ("checkpoints/family-study/", "checkpoints/feedback/", "checkpoints/overlay/")
            ):
                target = path_under(Path(tmp), name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(contents)
        root = Path(tmp) / "checkpoints"
        for folder, verify, expected in [
            ("family-study", checkpoints.families, 5777914),
            ("feedback", checkpoints.feedback, 213),
            ("overlay", checkpoints.overlay, 648),
        ]:
            if verify(root / folder) != expected:
                raise ValueError(f"Incomplete checkpoints for {folder}")
            print(folder, expected)
        fit = gzip.decompress((MODELS / "symmetry/rank-fit.json.gz").read_bytes())
        if fit != z.read("checkpoints/symmetry/rank.json"):
            raise ValueError("Symmetry checkpoint differs from the released fit")
        for size in ("0.5B", "1.5B"):
            control(json.loads(z.read(f"reports/control-{size}.json")), size)
        print("Verified", len(entries), "checksums, symmetry weights and both 2,048-row controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    check(source(args.source.resolve(), REVISION, args.offline))
