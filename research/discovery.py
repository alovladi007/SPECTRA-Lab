"""Composition message passing and grouped uncertainty on verified Alexandria rows."""

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from research.alexandria import digest
from research.phase_triage import INPUTS, system_split
from research.sources import ATLAS

ROOT = Path(__file__).parent / "phase_inputs"
MODEL = ATLAS / "discovery.json"
SEEDS = (193, 587, 971)
EPOCHS = 160
BATCH = 256
WIDTH = 12
NODES = 24
READOUT = 16
DELTA = 0.15  # Huber transition in eV per atom
RIDGE = 0.1
CREDIT = (
    "Alexandria Materials Database, PBE 2025.07.02, Cavignac et al., "
    "https://doi.org/10.1088/2515-7639/ae6620, CC BY 4.0 "
    "(https://creativecommons.org/licenses/by/4.0/). "
    "SPECTRA grouped, screened and modeled the calculations."
)


@dataclass(frozen=True)
class Record:
    key: str
    system: str
    fold: int
    identifier: str
    formation: float
    shard: int
    ordinal: int
    size: int


def read_inputs(root=ROOT):
    """One equally weighted target per distinct composition, including tied minima."""
    result = []
    for label, filename in [("agree", "phase-agree.csv"), ("mixed", "phase-evidence.csv")]:
        path = root / filename
        if digest(path) != INPUTS[label]:
            raise ValueError(f"Unexpected SHA-256 for {filename}")
        with path.open(newline="") as stream:
            for key, group in groupby(csv.DictReader(stream), key=lambda row: row["composition"]):
                rows = list(group)
                anchor = min(rows, key=lambda r: (float(r["formation"]), r["id"]))
                system, fold = system_split(key)
                if system.split("-") != sorted(set(system.split("-"))):
                    raise ValueError(f"Noncanonical composition {key}")
                result.append(
                    Record(
                        key,
                        system,
                        fold,
                        anchor["id"],
                        float(anchor["formation"]),
                        int(anchor["shard"]),
                        int(anchor["ordinal"]),
                        len(rows),
                    )
                )
    if len(result) != len({row.key for row in result}):
        raise ValueError("Repeated composition")
    return sorted(result, key=lambda row: row.key)


def partitions(rows):
    buckets = np.array([row.fold for row in rows])
    return {
        "train": np.flatnonzero(buckets >= 3),
        "validation": np.flatnonzero(buckets == 2),
        "calibration": np.flatnonzero(buckets == 1),
        "test": np.flatnonzero(buckets == 0),
    }


def inputs(rows, train):
    # No statistics, categories, or physical labels from evaluation data enter learning.
    vocabulary = sorted({e for i in train for e in rows[i].system.split("-")})
    return (vocabulary, *encode(rows, vocabulary))


def encode(rows, vocabulary):
    index = {e: i for i, e in enumerate(vocabulary)}
    ids = np.zeros((len(rows), 7), dtype=int)
    weights = np.zeros_like(ids, dtype=float)
    for i, row in enumerate(rows):
        elements = row.system.split("-")
        if not set(elements) <= index.keys():
            raise ValueError(f"Element absent from fitting data in {row.key}")
        counts = np.array([int(n) for n in re.findall(r"[0-9]+", row.key)])
        ids[i, : len(elements)] = [index[e] for e in elements]
        weights[i, : len(elements)] = counts / counts.sum()
    fractions = np.zeros((len(rows), len(vocabulary)))
    at, pos = np.nonzero(weights)
    fractions[at, ids[at, pos]] = weights[at, pos]
    return ids, weights[..., None], fractions, np.array([r.formation for r in rows])


def initialize(rng, n_elements):
    def matrix(m, n):
        return rng.normal(scale=math.sqrt(2 / (m + n)), size=(m, n))

    return {
        "embedding": rng.normal(scale=0.18, size=(n_elements, WIDTH)),
        "node": matrix(2 * WIDTH + 1, NODES),
        "nodeBias": np.zeros(NODES),
        "readout": matrix(NODES, READOUT),
        "readoutBias": np.zeros(READOUT),
        "head": matrix(READOUT, 1).ravel(),
        "bias": np.zeros(1),
    }


def forward(params, ids, f, center, target=None):
    """Pass messages over all directed non-self edges between present elements.

    f has a singleton feature dimension. Padding nodes have f=0, so they cannot
    send a message, contribute to readout or affect learning.
    """
    element = params["embedding"][ids]
    weighted = f * element
    neighbors = weighted.sum(axis=1, keepdims=True) - weighted
    local = np.concatenate((element, neighbors, f), axis=2)
    nodes = np.tanh(local @ params["node"] + params["nodeBias"])
    pooled = (f * nodes).sum(axis=1)
    graph = np.tanh(pooled @ params["readout"] + params["readoutBias"])
    pred = graph @ params["head"] + params["bias"] + center
    if target is None:
        return pred

    # Differentiate the batch mean Huber loss through the same graph.
    residual = pred - target
    derivative = np.clip(residual, -DELTA, DELTA) / len(target)
    d_graph = derivative[:, None] * params["head"] * (1 - graph**2)
    d_pooled = d_graph @ params["readout"].T
    d_nodes = d_pooled[:, None, :] * f * (1 - nodes**2)
    d_local = d_nodes @ params["node"].T
    d_neighbors = d_local[:, :, WIDTH : 2 * WIDTH]
    d_element = d_local[:, :, :WIDTH] + f * (d_neighbors.sum(axis=1, keepdims=True) - d_neighbors)
    # Scatter node gradients back into a shared table of elemental embeddings.
    d_embedding = np.zeros_like(params["embedding"])
    np.add.at(d_embedding, ids.ravel(), d_element.reshape(-1, WIDTH))
    flat = d_nodes.reshape(-1, NODES)
    grads = {
        "head": graph.T @ derivative,
        "bias": np.array([derivative.sum()]),
        "readout": pooled.T @ d_graph,
        "readoutBias": d_graph.sum(axis=0),
        "node": local.reshape(-1, 2 * WIDTH + 1).T @ flat,
        "nodeBias": flat.sum(axis=0),
        "embedding": d_embedding,
    }
    loss = np.where(abs(residual) <= DELTA, 0.5 * residual**2, DELTA * (abs(residual) - DELTA / 2))
    return loss.mean(), grads


def fit(seed, size, ids, f, target, train, validation, center, epochs=EPOCHS):
    """Adam with cosine learning-rate decay. Select the lowest validation MAE."""
    rng = np.random.default_rng(seed)
    params = initialize(rng, size)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(w) for k, w in params.items()}
    best = math.inf
    step = 0
    for epoch in range(epochs):
        lr = 0.00035 + 0.009 * (1 + math.cos(math.pi * epoch / (epochs - 1))) / 2
        order = rng.permutation(train)
        for start in range(0, len(train), BATCH):
            step += 1
            batch = order[start : start + BATCH]
            _, grads = forward(params, ids[batch], f[batch], center, target[batch])
            for k, g in grads.items():
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g**2
                params[k] -= (
                    lr * m[k] / (1 - 0.9**step) / (np.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
                )
        check = forward(params, ids[validation], f[validation], center)
        mae = np.mean(abs(check - target[validation]))
        if mae < best:
            best = mae
            selected = {
                "seed": seed,
                "epoch": epoch + 1,
                "validationMAE": float(mae),
                "parameters": {k: p.tolist() for k, p in params.items()},
            }
        if (epoch + 1) % 20 == 0:
            print(f"seed={seed} epoch={epoch+1} validation={mae:.6f} best={best:.6f}", flush=True)
    if not math.isfinite(best):
        raise ValueError("Failed to fit")
    return selected


def train_networks(rows):
    idx = partitions(rows)
    train = idx["train"]
    vocab, ids, f, _, y = inputs(rows, train)
    center = y[train].mean()
    return [fit(seed, len(vocab), ids, f, y, train, idx["validation"], center) for seed in SEEDS]


def predict(models, ids, f, center):
    """Bound temporary activation storage even for external cohort checks."""
    return np.column_stack(
        [
            np.concatenate(
                [
                    forward(p, ids[i : i + 1024], f[i : i + 1024], center)
                    for i in range(0, len(ids), 1024)
                ]
            )
            for p in models
        ]
    )


def deserialize(networks, n_elements):
    if [net["seed"] for net in networks] != list(SEEDS):
        raise ValueError("Unexpected seeds")
    shapes = initialize(np.random.default_rng(0), n_elements)
    result = []
    for net in networks:
        if not 1 <= net["epoch"] <= EPOCHS or net["parameters"].keys() != shapes.keys():
            raise ValueError("Unexpected checkpoint")
        params = {k: np.array(v, dtype=float) for k, v in net["parameters"].items()}
        if any(p.shape != shapes[k].shape or not np.isfinite(p).all() for k, p in params.items()):
            raise ValueError("Unexpected parameter tensor")
        result.append(params)
    return result


def regression(x, target):
    xbar = x.mean(axis=0)
    features = x - xbar
    ybar = target.mean()
    weights = np.linalg.solve(
        features.T @ features + RIDGE * np.eye(features.shape[1]),
        features.T @ (target - ybar),
    )
    return dict(intercept=float(ybar - xbar @ weights), weights=weights.tolist())


def metrics(truth, prediction):
    error = prediction - truth
    return dict(
        mae=float(np.mean(abs(error))),
        rmse=float(np.sqrt(np.mean(error**2))),
        bias=float(np.mean(error)),
    )


def group_errors(errors, systems):
    out = {}
    for e, s in zip(errors, systems, strict=True):
        out[s] = max(out.get(s, 0), abs(float(e)))
    return np.array(list(out.values()))


def calibration(cal_error, cal_systems, test_error, test_systems):
    # Simultaneous criterion within a chemical system, even for repeated stoichiometries.
    scores = np.sort(group_errors(cal_error, cal_systems))
    observed = group_errors(test_error, test_systems)
    result = []
    for level in (80, 90, 95):
        rank = math.ceil((len(scores) + 1) * level / 100)
        if rank > len(scores):
            raise ValueError("Insufficient independent calibration units")
        radius = float(scores[rank - 1])
        result.append(
            dict(
                level=level,
                rank=rank,
                radius=radius,
                systems=int((observed <= radius).sum()),
                rows=int((abs(test_error) <= radius).sum()),
            )
        )
    return result


def gain_interval(baseline, graph, truth, systems):
    """Paired bootstrap of the MAE decrease, resampling whole test systems."""
    keys, index = np.unique(systems, return_inverse=True)
    counts = np.bincount(index)
    gains = np.bincount(index, weights=abs(baseline - truth) - abs(graph - truth))
    rng = np.random.default_rng(9181)
    samples = []
    for _ in range(2000):
        picked = rng.integers(len(keys), size=len(keys))
        samples.append(gains[picked].sum() / counts[picked].sum())
    return np.quantile(samples, [0.025, 0.975]).tolist()


def fingerprint(networks):
    packed = json.dumps(networks, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(packed.encode()).hexdigest()


def evaluate(rows, networks):
    indices = partitions(rows)
    train, val, cal, test = (indices[k] for k in ("train", "validation", "calibration", "test"))
    elements, ids, f, x, y = inputs(rows, train)
    center = float(y[train].mean())
    base = regression(x[train], y[train])
    linear = x[test] @ base["weights"] + base["intercept"]
    constant = float(np.median(y[train]))
    models = deserialize(networks, len(elements))
    members = predict(models, ids, f, center)
    for j, net in enumerate(networks):
        if abs(np.mean(abs(members[val, j] - y[val])) - net["validationMAE"]) > 1e-10:
            raise ValueError("Validation error does not match selected checkpoint")
    pred = members.mean(axis=1)
    test_systems = [rows[i].system for i in test]
    splits = {
        name: {
            "compositions": len(ix),
            "systems": len({rows[i].system for i in ix}),
            "calculations": sum(rows[i].size for i in ix),
        }
        for name, ix in indices.items()
    }
    if sum(v["systems"] for v in splits.values()) != len({r.system for r in rows}):
        raise ValueError("Chemical system leakage")
    support = []
    for i in range(len(elements)):
        values = x[train, i]
        observed = values[values > 0]
        support.append([len(observed), float(observed.min()), float(observed.max())])

    return {
        "schema": "spectra.discovery.v1",
        "target": "Minimum recorded PBE formation energy (eV/atom)",
        "credit": CREDIT,
        "inputs": INPUTS,
        "modelSHA256": fingerprint(networks),
        "splits": splits,
        "elements": elements,
        "support": support,
        "networks": networks,
        "center": center,
        "median": constant,
        "ridge": base,
        "metrics": {
            "median": metrics(y[test], constant),
            "ridge": metrics(y[test], linear),
            "graph": metrics(y[test], pred[test]),
        },
        "gainInterval": gain_interval(linear, pred[test], y[test], test_systems),
        "calibration": calibration(
            pred[cal] - y[cal],
            [rows[i].system for i in cal],
            pred[test] - y[test],
            test_systems,
        ),
        "test": [
            [r.key, r.identifier, r.formation, r.shard, r.ordinal, r.size, float(pred[i])]
            for i in test
            for r in [rows[i]]
        ],
    }


def verify(atlas, database=None):
    from research.replay_numeric import check, compare, read_json

    rebuilt = evaluate(read_inputs(), atlas["networks"])
    if database is not None:
        from research.discovery_shift import stress

        if "general" in atlas:
            from research.discovery_general import evaluate as broad_check, sample

            elements = rebuilt["elements"]
            rebuilt["general"] = broad_check(
                sample(database, elements), elements, atlas["general"]["network"]
            )
        rebuilt["transfer"] = stress(database, rebuilt)
    elif "transfer" in atlas or "general" in atlas:
        # Without SQLite, compare the additional study against the bundled release.
        published = read_json(MODEL.read_bytes())
        check(rebuilt["modelSHA256"] == published["modelSHA256"], "Unrecognized transfer model")
        rebuilt["transfer"] = published["transfer"]
        if "general" in published:
            rebuilt["general"] = published["general"]
            check(
                fingerprint([rebuilt["general"]["network"]]) == rebuilt["general"]["modelSHA256"],
                "Broad model digest mismatch",
            )
    compare("discovery", atlas, rebuilt)
    return rebuilt


def main():
    from research.replay_numeric import read_json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", action="store_true", help="Refit all three networks")
    p.add_argument("--general", action="store_true", help="Include a secondary, unscreened fit")
    p.add_argument("--atlas", type=Path, default=MODEL, help="Frozen release to validate")
    p.add_argument("--database", type=Path, help="Also recompute transfer against the PBE index")
    p.add_argument("--output", type=Path, help="Write the newly computed atlas")
    args = p.parse_args()
    if args.train and not args.output:
        p.error("Training requires --output")
    if args.general and (not args.train or not args.database):
        p.error("--general requires --train and --database")
    if args.train:
        rows = read_inputs()
        result = evaluate(rows, train_networks(rows))
        if args.database:
            from research.discovery_general import evaluate as broad_fit, sample
            from research.discovery_shift import stress

            if args.general:
                elements = result["elements"]
                result["general"] = broad_fit(sample(args.database, elements), elements)
            result["transfer"] = stress(args.database, result)
    else:
        result = verify(read_json(args.atlas.read_bytes()), args.database)
        if not args.database:
            print("Verified phase inputs, validation, calibration and test. Transfer not replayed.")
    if args.output:
        args.output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    print(result["modelSHA256"], result["splits"]["test"], result["metrics"])
    if args.database:
        print(result["transfer"])


if __name__ == "__main__":
    main()
