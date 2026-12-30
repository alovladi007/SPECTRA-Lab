"""Compare the complete portable sample against the authenticated source shards."""

import json
from collections import defaultdict
from research.sources import ATLAS


def check(client, root):
    sample = json.loads((ATLAS / "materials.json").read_bytes())
    endpoint = root + "/materials"
    sources = sample["sources"]
    assert client.get(endpoint + "/mounts").json() == dict.fromkeys(sources, "ready")
    expected = defaultdict(list)
    for row in sample["rows"]:
        expected[(row["source"], row["composition"])].append(row)
    checked = 0
    for key in sources:
        for formula, display in sample["formulas"].items():
            rows = []
            for offset in range(0, 10001, 200):
                query = dict(formula=display, source=key, limit=200, offset=offset)
                response = client.post(endpoint + "/search", json=query)
                assert response.status_code == 200, (query, response.text[:120])
                page = response.json()
                assert page["archive"] == sources[key]
                rows.extend(page["rows"])
                if not page["more"]:
                    break
            assert all(r["composition"] == formula and r["source"] == key for r in rows)
            if key != "mp":
                assert expected[key, formula] == rows
                checked += len(rows)
            if rows and key != "pbe":
                row = rows[0]
                cell = client.get(f"{endpoint}/cell/{key}/{row['id']}").json()
                assert len(cell["cell"]["species"]) == row["sites"]
                assert cell["cell_digest"] == row["cell_digest"]
                assert cell["ordinal"] == row["ordinal"]
    # An unbounded-composition energy filter must page without materializing
    # the entire PBE eligibility set or duplicating the boundary result.
    pages = []
    for offset in (0, 40):
        query = dict(source="pbe", gap_min=0.5, max_hull=0.1, limit=40, offset=offset)
        response = client.post(endpoint + "/search", json=query)
        assert response.status_code == 200, response.text[:160]
        result = response.json()
        assert result["more"] and len(result["rows"]) == 40
        pages.extend(result["rows"])
    assert all(r["gap"] >= 0.5 and 0 <= r["hull"] <= 0.1 for r in pages)
    assert [r["id"] for r in pages] == sorted({r["id"] for r in pages})
    assert checked == len(sample["rows"])
    print(f"Verified {checked} portable records across {len(sources)} mounted releases", flush=True)
