"""Multi-task Deep Sets ensemble over reduced compositions and space groups."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch import nn

from research.alexandria import MANIFEST, digest
from research.sources import ATLAS

ELEMENTS = (
    "_ H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr "
    "Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra "
    "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split()
IDS = {e: i for i, e in enumerate(ELEMENTS)}
TASKS = ["gap", "hull", "joint"]
WIDTH = 12


def encode(key):
    parts = re.findall(r"([A-Z][a-z]?)(\d+)", key)
    if not parts or len(parts) > WIDTH or "".join(a + b for a, b in parts) != key:
        raise ValueError(key)
    return [(IDS[a], int(b)) for a, b in parts]


def partition(system):
    return int(hashlib.sha256(system.encode()).hexdigest()[:8], 16) % 10


def make_arrays(root):
    files = json.loads(MANIFEST.read_text())
    database = root / "alexandria.sqlite"
    # Mixing sources can hide damaged or interrupted CSV imports. Use the
    # existing symmetry loader only for a database-only installation.
    if not any((root / f"{i:05}.csv").exists() for i in range(len(files))):
        if not database.is_file():
            raise FileNotFoundError(
                f"Expected the projected CSV files or alexandria.sqlite in {root}"
            )
        from research.blind import restore_array

        return restore_array(database, root)
    n = sum(m["rows"] for m in files)
    # Z, stoichiometry, space group, split, and two target flags.
    data = np.zeros((n, 2 * WIDTH + 4), dtype=np.int16)
    idx = 0
    for j, meta in enumerate(files):
        path = root / f"{j:05}.csv"
        if digest(path) != meta["projection"]:
            raise ValueError(f"Unexpected projection {path}")
        with path.open() as f:
            for row in csv.reader(f):
                if not row[6] or not row[8] or float(row[8]) < -0.0001:
                    continue
                for k, (z, v) in enumerate(encode(row[2])):
                    data[idx, k] = z
                    data[idx, k + WIDTH] = v
                data[idx, -4:] = [
                    int(row[4]),
                    partition(row[3]),
                    float(row[6]) >= 0.5,
                    float(row[8]) <= 0.05,
                ]
                idx += 1
        if j % 5 == 0:
            print("encoding", j, idx, flush=True)
    np.save(root / "training.npy", data[:idx])


class CrystalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.element = nn.Embedding(len(ELEMENTS), 32, padding_idx=0)
        self.sg = nn.Embedding(231, 16)
        self.readout = nn.Sequential(
            nn.Linear(80, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 3)
        )

    def forward(self, rows):
        weights = rows[:, WIDTH : 2 * WIDTH].float()
        v = self.element(rows[:, :WIDTH].long())
        mean = (v * weights.unsqueeze(2)).sum(1) / weights.sum(1, keepdim=True)
        presence = v.sum(1)
        return self.readout(torch.cat((mean, presence, self.sg(rows[:, -4].long())), 1))


def targets(x):
    y = x[:, -2:].float()
    return torch.cat([y, y.prod(1, keepdim=True)], 1)


@torch.no_grad()
def predict(net, data):
    return torch.cat([torch.sigmoid(net(batch)) for batch in data.split(4096)]).numpy()


def evaluate(labels, scores):
    report = {}
    for i, key in enumerate(TASKS):
        y = labels[:, i]
        p = scores[:, i]
        k = len(y) // 10
        report[key] = dict(
            prevalence=float(y.mean()),
            roc_auc=float(roc_auc_score(y, p)),
            ap=float(average_precision_score(y, p)),
            brier=float(brier_score_loss(y, p)),
            # Repeated compositions can tie across the cutoff. Preserve the
            # original test order just as the screening and strata reports do.
            precision_at_10pct=float(y[np.argsort(-p, kind="stable")[:k]].mean()),
        )
    return report


def train(root, seeds, epochs, *, blind=False, output=ATLAS):
    torch.set_num_threads(2)
    data = torch.from_numpy(np.load(root / "training.npy"))
    if blind:
        # Same network, seed and batches with one constant symmetry embedding.
        data[:, -4] = 0
    train_idx = torch.where(data[:, -3] >= 2)[0]
    valid = data[data[:, -3] == 1]
    test = data[data[:, -3] == 0]
    report = dict(
        n=len(data),
        train=len(train_idx),
        validation=len(valid),
        test=len(test),
        seeds=seeds,
        epochs=epochs,
        history=[],
    )
    print(report, flush=True)
    deltas = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = CrystalNet()
        opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.0001)
        criterion = nn.BCEWithLogitsLoss()
        best = float("inf")
        start = time.time()
        for epoch in range(epochs):
            model.train()
            if epoch == epochs - 1:
                opt.param_groups[0]["lr"] = 0.001
            for idx in train_idx[torch.randperm(len(train_idx))].split(4096):
                x = torch.index_select(data, 0, idx)
                opt.zero_grad()
                loss = criterion(model(x), targets(x))
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                val_loss = criterion(
                    torch.cat([model(b) for b in valid.split(4096)]), targets(valid)
                ).item()
            report["history"].append([seed, epoch + 1, val_loss])
            print(seed, epoch, val_loss, time.time() - start, flush=True)
            if val_loss < best:
                best = val_loss
                state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        model.load_state_dict(state)
        deltas.append(predict(model, test))
        np.savez_compressed(
            output / f"crystal-{seed}.npz", **{k: v.numpy() for k, v in state.items()}
        )
    report["metrics"] = evaluate(targets(test).numpy(), np.mean(deltas, axis=0))
    report["weights"] = {str(s): digest(output / f"crystal-{s}.npz") for s in seeds}
    (output / "crystal.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["metrics"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--cached", action="store_true")
    mode.add_argument(
        "--prepare-only", action="store_true", help="Build training.npy without fitting"
    )
    p.add_argument("--epochs", type=int, default=5)
    args = p.parse_args()
    if not args.cached:
        make_arrays(args.root)
    if not args.prepare_only:
        train(args.root, [17, 37, 73], args.epochs)
