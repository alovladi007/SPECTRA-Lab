"""Check the recovery inventory against independent consumers of the release."""

import json
import re

from research.alexandria import MANIFEST as SHARDS, digest
from research.restore_assets import MANIFEST
from research.weights import FILES, MODELS


def expected_paths():
    names = {"alexandria/SPECTRA-Alexandria-PBE.tar.xz", "studio/SPECTRA-Studio.html"}
    for size in MODELS:
        names.update(f"qwen-{size.lower()}/{name}" for name in FILES)
    for task in ("atlas-index", "contrast-index"):
        names.update(
            f"indexes/{task}/{file}"
            for file in ("train.u32", "validation.u32", "test.u32", "manifest.json")
        )
    return names


def check_file(name, size, sha):
    if (
        type(size) is not int
        or size <= 0
        or not isinstance(sha, str)
        or not re.fullmatch("[0-9a-f]{64}", sha)
    ):
        raise ValueError(f"Invalid size or digest for {name}")


def check_inventory(manifest, database_sha256):
    """A missing file would otherwise disappear from a manifest-driven audit."""
    revision = manifest.get("revision")
    if (
        manifest.get("version") != 1
        or not isinstance(revision, str)
        or not re.fullmatch("[0-9a-f]{40}", revision)
    ):
        raise ValueError("Unexpected archive version or Git revision")
    files = manifest["files"]
    names = {f["name"] for f in files}
    if names != expected_paths() or len(names) != len(files):
        raise ValueError(
            f"Incomplete or duplicate release inventory {sorted(names ^ expected_paths())}"
        )
    database = manifest["database"]
    if set(database) != {"alexandria.sqlite", "alexandria.json", "README.md", "SHA256SUMS"}:
        raise ValueError("Incomplete database inventory")
    for name, spec in database.items():
        length, sha = spec
        check_file(name, length, sha)
    if database["alexandria.sqlite"][1] != database_sha256:
        raise ValueError("SQLite digest differs from the research release")
    if database["alexandria.json"] != [SHARDS.stat().st_size, digest(SHARDS)]:
        raise ValueError("Database shard inventory differs from the research release")
    weights = {f"qwen-{size.lower()}/model.safetensors": sha for size, (_, sha) in MODELS.items()}
    for item in files:
        name = item["name"]
        check_file(name, item["size"], item["sha256"])
        if name in weights and weights[name] != item["sha256"]:
            raise ValueError(f"Wrong base checkpoint for {name}")
        if name.endswith(".u32") and item["size"] % 4:
            raise ValueError(f"Partial training index entry in {name}")
        parts = item["parts"]
        total = 0
        for i, (path, size, sha) in enumerate(parts):
            check_file(path, size, sha)
            expected = "artifacts/" + name
            if len(parts) > 1:
                expected += f".part{i:04d}"
            elif sha != item["sha256"]:
                raise ValueError(f"Single-part digest differs from {name}")
            if path != expected:
                raise ValueError(f"Expected {expected}, found {path}")
            total += size
        if total != item["size"]:
            raise ValueError(f"Part sizes disagree with {name}")


def check_release(database_sha256):
    check_inventory(json.loads(MANIFEST.read_bytes()), database_sha256)
