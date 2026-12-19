"""Download a pinned base checkpoint to an offline training directory."""

import argparse
import shutil
import urllib.request
from pathlib import Path

from research.alexandria import digest

MODELS = {
    "0.5B": (
        "7ae557604adf67be50417f59c2c2f167def9a775",
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    ),
    "1.5B": (
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    ),
}
FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "LICENSE",
    "model.safetensors",
]


def verify(root, size):
    expected = {
        "config.json": {
            "0.5B": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
            "1.5B": "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670",
        }[size],
        "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
        "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
        "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
        "LICENSE": "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
        "model.safetensors": MODELS[size][1],
    }
    for name, sha in expected.items():
        if digest(root / name) != sha:
            raise ValueError("File mismatch: " + name)


def fetch(root, size):
    rev, expected = MODELS[size]
    root.mkdir(exist_ok=True, parents=True)
    base = f"https://huggingface.co/Qwen/Qwen2.5-{size}-Instruct/resolve/{rev}/"
    for name in FILES:
        path = root / name
        if not path.exists():
            tmp = root / (name + ".part")
            with urllib.request.urlopen(base + name, timeout=300) as r, tmp.open("wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(path)
        sha = digest(path)
        if name == "model.safetensors" and expected and sha != expected:
            raise ValueError("Base weight mismatch")
        print(name, sha, flush=True)
    verify(root, size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("size", choices=list(MODELS))
    args = p.parse_args()
    fetch(args.root, args.size)
