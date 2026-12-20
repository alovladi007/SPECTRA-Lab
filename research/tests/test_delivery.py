"""Keep the offline atlas, authenticated API and signed-in tab data in sync."""

import ast
import hashlib
import json
import re
from pathlib import Path

from research.sources import ATLAS

ROOT = Path(__file__).resolve().parents[2]


def test_every_tab_dataset_is_deliverable():
    # Use the declaration rather than importing a live FastAPI service or an ML runtime.
    router = ast.parse((ATLAS.parent / "router.py").read_text())
    dataset = next(
        node.value
        for node in router.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(name, ast.Name) and name.id == "Dataset" for name in node.targets
        )
    )
    assert isinstance(dataset, ast.Subscript)
    keys = ast.literal_eval(dataset.slice)
    assert len(keys) == len(set(keys))
    # Distinguish scalar projections from the separately delivered binary weights
    # and zipped source traces. Portable JSON is compressed in the checkout.
    files = {
        file.name.removesuffix(".gz").removesuffix(".json")
        for file in ATLAS.glob("*.json*")
        if file.name.endswith((".json", ".json.gz"))
    }
    studio = (ROOT / "apps/web/src/app/dashboard/research/Studio.tsx").read_text()
    required = re.findall(r"\bneed:\s*\[([^\]]*)\]", studio)
    assert required and len(required) == len(re.findall(r"\bneed:", studio))
    tabs = {key for group in required for key in ast.literal_eval("[" + group + "]")}
    assert set(keys) == files == tabs


def test_offline_blocks_are_covered_by_release():
    release = json.loads((ROOT / "research/release.json").read_bytes())
    for path in ATLAS.iterdir():
        if path.is_file() and path.name.endswith((".json", ".json.gz")):
            assert str(path.relative_to(ROOT)) in release["artifacts"]


def test_mounted_source_catalog_matches_release():
    sources = json.loads((ROOT / "research/alexandria.json").read_bytes())
    atlas = json.loads((ATLAS / "population.json").read_bytes())
    assert len(sources) == atlas["shards"]
    assert sum(r["rows"] for r in sources) == atlas["rows"]
    catalog = [[i, r["file"], r["sha256"], r["rows"]] for i, r in enumerate(sources)]
    expected = hashlib.sha256(json.dumps(catalog, separators=(",", ":")).encode()).hexdigest()
    assert f'SOURCE_CATALOG = "{expected}"' in (ATLAS.parent / "router.py").read_text()
