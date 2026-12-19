"""Export the small, self-contained composition ensemble to browser arrays."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch

from research.composition import ATLAS, CrystalNet, ELEMENTS, WIDTH, encode, digest


def support(matrix):
    elements = np.zeros(len(ELEMENTS), dtype=np.int64)
    groups = np.zeros(231, dtype=np.int64)
    for start in range(0, len(matrix), 65536):
        rows = matrix[start : start + 65536]
        train = rows[rows[:, -3] >= 2]
        elements += np.bincount(train[:, :WIDTH].ravel(), minlength=len(ELEMENTS))
        groups += np.bincount(train[:, -4], minlength=231)
    elements[0] = 0
    return dict(element_rows=elements.tolist(), space_group_rows=groups.tolist())


def export(root):
    counts = support(np.load(root / "training.npy", mmap_mode="r"))
    report = json.loads((ATLAS / "crystal.json").read_text())
    heads = []
    examples = [("Si1", 227), ("Ga1N1", 186), ("Al2O3", 167), ("Sn1Te1", 225)]
    x = torch.zeros((len(examples), WIDTH * 2 + 4), dtype=torch.long)
    for i, (key, sg) in enumerate(examples):
        for j, (z, f) in enumerate(encode(key)):
            x[i, j] = z
            x[i, j + WIDTH] = f
        x[i, -4] = sg
    preds = []
    for seed in report["seeds"]:
        path = ATLAS / f"crystal-{seed}.npz"
        assert digest(path) == report["weights"][str(seed)]
        model = CrystalNet()
        with np.load(path, allow_pickle=False) as net:
            heads.append({k: v.astype(float).round(8).tolist() for k, v in net.items()})
            model.load_state_dict({k: torch.from_numpy(v) for k, v in net.items()})
        with torch.no_grad():
            preds.append(torch.sigmoid(model(x)).numpy())
    out = dict(
        **counts,
        elements=ELEMENTS,
        models=heads,
        examples=examples,
        expected=np.mean(preds, axis=0).tolist(),
    )
    (ATLAS / "ensemble.json").write_text(
        json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    export(p.parse_args().root)
