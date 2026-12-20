"""Recovery coverage must be independent of which files survived in the manifest."""

import json

import pytest

from research.asset_checks import check_inventory, expected_paths
from research.restore_assets import MANIFEST

DATABASE = json.loads(MANIFEST.with_name("release.json").read_bytes())["database_sha256"]


@pytest.fixture()
def manifest():
    return json.loads(MANIFEST.read_bytes())


def test_archive_contract(manifest):
    check_inventory(manifest, DATABASE)
    assert len(expected_paths()) == len(manifest["files"]) == 22
    for i in range(len(manifest["files"])):
        original = manifest["files"].pop(i)
        with pytest.raises(ValueError, match="inventory"):
            check_inventory(manifest, DATABASE)
        manifest["files"].insert(i, original)
    manifest["files"].append(manifest["files"][0])
    with pytest.raises(ValueError, match="duplicate"):
        check_inventory(manifest, DATABASE)


@pytest.mark.parametrize(
    "member", ["README.md", "alexandria.sqlite", "SHA256SUMS", "alexandria.json"]
)
def test_database_members(manifest, member):
    del manifest["database"][member]
    with pytest.raises(ValueError, match="database inventory"):
        check_inventory(manifest, DATABASE)


def test_database_and_shards_must_agree(manifest):
    with pytest.raises(ValueError, match="SQLite digest"):
        check_inventory(manifest, "0" * 64)
    manifest["database"]["alexandria.json"][0] += 1
    with pytest.raises(ValueError, match="shard inventory"):
        check_inventory(manifest, DATABASE)


def test_malformed_records(manifest):
    manifest["revision"] = "HEAD"
    with pytest.raises(ValueError, match="Git revision"):
        check_inventory(manifest, DATABASE)
    manifest["revision"] = "c" * 40
    model = next(f for f in manifest["files"] if f["name"].endswith(".safetensors"))
    model["parts"].reverse()
    with pytest.raises(ValueError, match="Expected artifacts"):
        check_inventory(manifest, DATABASE)
    model["parts"].reverse()
    model["size"] += 1
    with pytest.raises(ValueError, match="Part sizes"):
        check_inventory(manifest, DATABASE)
    model["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="base checkpoint"):
        check_inventory(manifest, DATABASE)


def test_partial_index_and_wrong_standalone_file(manifest):
    index = next(f for f in manifest["files"] if f["name"].endswith(".u32"))
    index["size"] -= 1
    index["parts"][0][1] -= 1
    with pytest.raises(ValueError, match="Partial training"):
        check_inventory(manifest, DATABASE)
    index["size"] += 1
    index["parts"][0][1] += 1
    studio = next(f for f in manifest["files"] if f["name"].startswith("studio/"))
    studio["parts"][0][2] = "e" * 64
    with pytest.raises(ValueError, match="Single-part digest"):
        check_inventory(manifest, DATABASE)
    studio["parts"][0][1] = True
    with pytest.raises(ValueError, match="Invalid size"):
        check_inventory(manifest, DATABASE)
