"""Local ranking of plain formula/space-group pairs with a SPECTRA adapter."""

import argparse
import json
import re
from pathlib import Path

import torch

from research.alexandria import digest
from research.composition import IDS
from research.gap_lm import Probe, prompt
from research.publish_models import HOME
from research.weights import MODELS, verify


def request(value):
    formula, _, sg = value.rpartition(":")
    parts = re.findall(r"([A-Z][a-z]?)([1-9][0-9]{0,3})?", formula)
    if (
        not 1 <= len(parts) <= 12
        or len({el for el, _ in parts}) != len(parts)
        or "".join(a + b for a, b in parts) != formula
        or not all(el in IDS for el, _ in parts)
        or not sg.isdecimal()
        or not 1 <= int(sg) <= 230
    ):
        raise ValueError("Expected a plain formula and space group, e.g. GaN:186")
    return prompt(formula, int(sg))


def load(root, size):
    folder = HOME / size
    report = json.loads((folder / "metrics.json").read_text())
    verify(root, size)
    for file, field in [
        ("adapter_model.safetensors", "adapter_sha256"),
        ("adapter_config.json", "config_sha256"),
    ]:
        if digest(folder / file) != report[field]:
            raise ValueError(f"Adapter mismatch: {file}")
    return Probe(root, folder)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("size", choices=list(MODELS))
    p.add_argument("samples", nargs="+")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    prompts = [request(v) for v in args.samples]
    model = load(args.base, args.size)
    scores = model.scores(prompts)
    print(
        json.dumps(
            dict(
                target="PBE gap >= 0.5 eV",
                units="uncalibrated yes minus no logits",
                adapter=args.size,
                results=[dict(query=v, score=s) for v, s in zip(args.samples, scores)],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
