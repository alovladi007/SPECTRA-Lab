"""Recreate the immutable Git parts for both base checkpoints from pinned upstream bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import urlopen

from research.weights import FILES, MODELS, verify

CHUNK = 12_000_000


def archive(size, cache=None):
    rev, _ = MODELS[size]
    folder = f"qwen-{size.lower()}"
    out = Path("artifacts") / folder
    out.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/Qwen/Qwen2.5-{size}-Instruct/resolve/{rev}/"
    records = []
    checksums = []
    with tempfile.TemporaryDirectory() as tmp:
        source = cache or Path(tmp)
        if not cache:
            for name in FILES:
                for attempt in range(4):
                    try:
                        with urlopen(base + name, timeout=300) as remote, (source / name).open("wb") as dest:
                            shutil.copyfileobj(remote, dest, 1024 * 1024)
                        break
                    except OSError:
                        if attempt == 3:
                            raise
                        time.sleep(5 * (attempt + 1))
        verify(source, size)
        for name in FILES:
            path = source / name
            total = path.stat().st_size
            parts = []
            h = hashlib.sha256()
            with path.open("rb") as stream:
                while data := stream.read(CHUNK):
                    h.update(data)
                    target = out / (name + (f".part{len(parts):04d}" if total > CHUNK else ""))
                    sha = hashlib.sha256(data).hexdigest()
                    if target.exists():
                        if hashlib.sha256(target.read_bytes()).hexdigest() != sha:
                            raise ValueError(f"Conflicting part {target}")
                    else:
                        with target.open("xb") as handle:
                            handle.write(data)
                    parts.append([target.as_posix(), len(data), sha])
                    checksums.append(f"{sha}  {target.name}\n")
            records.append(dict(name=folder + "/" + name, size=total, sha256=h.hexdigest(), parts=parts))
    (out / "SHA256SUMS").write_text("".join(checksums))
    (out / "files.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Verified {size} {rev}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=list(MODELS))
    p.add_argument("--cache", type=Path, help="Existing complete base model directory")
    args = p.parse_args()
    archive(args.size, args.cache)
