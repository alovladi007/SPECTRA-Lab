"""Verify the release and its offline inputs and record the installed file digests."""

import json

from research.restore_assets import MANIFEST, ROOT, checksum
from research.weights import MODELS

BASE = ROOT / "artifacts"


def main():
    manifest = json.loads(MANIFEST.read_bytes())
    files = manifest["files"]
    # A fresh run must use only the fixed upstream model lists and database record.
    files[:] = [r for r in files if r["name"].startswith(("alexandria/", "qwen-"))]
    for size in ("0.5B", "1.5B"):
        row = next(r for r in files if r["name"] == f"qwen-{size.lower()}/model.safetensors")
        if row["sha256"] != MODELS[size][1]:
            raise ValueError(f"Wrong pinned model: {size}")
    for group, expected in [("atlas-index", "6172defdfe0ea4dbe2a16f297e3bbc47d2042372b8c745ab119242294ebbb4e1"),
                            ("contrast-index", "91b57408b4a0f8d512d4fd6d8ba0dff2cae12cf9f754a64f0ee85e280efb6d57")]:
        folder = BASE / "indexes" / group
        record = json.loads((folder / "manifest.json").read_bytes())
        if record["database_sha256"] != manifest["database"]["alexandria.sqlite"][1]:
            raise ValueError("Mismatched source database")
        if checksum(folder / "test.u32") != expected:
            raise ValueError("Test split differs from the original")
        for part, meta in record["partitions"].items():
            if checksum(folder / (part + ".u32")) != meta["sha256"]:
                raise ValueError(part)
    for group in ["indexes", "studio"]:
        for path in sorted((BASE / group).rglob("*")):
            if path.is_file():
                name = path.relative_to(BASE).as_posix()
                size = path.stat().st_size
                sha = checksum(path)
                files.append(dict(name=name, size=size, sha256=sha,
                                  parts=[["artifacts/" + name, size, sha]]))
    if len(files) != 22:
        raise ValueError(f"Unexpected file count {len(files)}")
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Checked both model families, both training indexes and the offline studio")


if __name__ == "__main__":
    main()
