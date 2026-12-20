"""One-time import of pinned public files. Never extract or execute downloaded content."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

BRANCH = "artifacts/polymorph-sources"
ROOT = Path("originals")
CHUNK = 40_000_000


def git(*args):
    subprocess.run(["git", *args], check=True)


def download(name, record, folder):
    target = folder / record["sha256"]
    for attempt in range(3):
        try:
            subprocess.run(
                ["curl", "-fsSL", "--proto", "=https", "--connect-timeout", "30",
                 "--max-time", "900", "--output", target, record["url"]],
                check=True,
            )
            with target.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError("unexpected digest")
            return target
        except (subprocess.CalledProcessError, ValueError) as error:
            print(name, type(error).__name__, attempt + 1)
            target.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def publish(records):
    path = ROOT / "inventory.json"
    path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
    git("add", "--", str(path))
    git("commit", "-m", f"Preserve {len(records)} checksum-verified source files")
    git("push", "origin", "HEAD:refs/heads/" + BRANCH)


def main():
    if os.environ.get("GITHUB_REF") != "refs/heads/" + BRANCH:
        raise RuntimeError("Run only on the source archive branch")
    sources = json.loads((ROOT / "sources.json").read_bytes())
    inventory = ROOT / "inventory.json"
    records = json.loads(inventory.read_bytes()) if inventory.exists() else {}
    pending = 0
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        jobs = {}
        for name, spec in sources.items():
            if ".." in Path(name).parts or Path(name).is_absolute():
                raise ValueError(name)
            if name in records:
                if records[name]["sha256"] != spec["sha256"]:
                    raise ValueError(name)
                continue
            jobs[pool.submit(download, name, spec, Path(tmp))] = name
        for job in as_completed(jobs):
            name = jobs[job]
            if job.exception():
                print("FAILED", name)
                continue
            source = job.result()
            size = source.stat().st_size
            parts = []
            with source.open("rb") as stream:
                while data := stream.read(CHUNK):
                    suffix = f".part{len(parts):04d}" if size > CHUNK else ""
                    dest = ROOT / "files" / (name + suffix)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open("xb") as out:
                        out.write(data)
                    parts.append([str(dest), len(data), hashlib.sha256(data).hexdigest()])
                    git("add", "-f", "--", str(dest))
            source.unlink()
            records[name] = dict(size=size, sha256=sources[name]["sha256"], parts=parts)
            print("Verified", name, size)
            pending += size
            if pending >= 300_000_000:
                publish(records)
                pending = 0
    if pending:
        publish(records)
    missing = sorted(sources.keys() - records.keys())
    if missing:
        raise SystemExit("Missing " + ", ".join(missing))


if __name__ == "__main__":
    main()
