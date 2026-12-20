"""Compare both three-model composition predictors with the Studio on the full test fold."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from research.alexandria import digest
from research.blind import restore_array
from research.sources import ATLAS
from research.symmetry_rank import inputs

TOLERANCE = 1e-5


def held_out(root):
    data, network = inputs(root)
    counts = np.bincount(data[:, 25], minlength=10)
    sizes = dict(
        n=len(data), train=int(sum(counts[2:])), validation=int(counts[1]), test=int(counts[0])
    )
    reports = {
        "crystal": json.loads((ATLAS / "crystal.json").read_bytes()),
        "blind": json.loads((ATLAS / "blind.json").read_bytes())["metrics"],
    }
    for report in reports.values():
        if any(report[key] != size for key, size in sizes.items()):
            raise ValueError("Composition split mismatch")
    print(json.dumps(sizes), flush=True)
    return data[data[:, 25] == 0], network, reports


def support_masks(rows, network):
    elements = np.asarray(network["element_rows"])
    groups = np.asarray(network["space_group_rows"])
    z = rows[:, :12]
    known = ((z == 0) | (elements[z] > 0)).all(axis=1)
    return {"crystal": known & (groups[rows[:, 24]] > 0), "blind": known}


def export_prompts(rows, network, path):
    symbols = network["elements"]
    with path.open("w", encoding="ascii", newline="") as out:
        for row in rows:
            formula = "".join(
                symbols[z] + str(count) for z, count in zip(row[:12], row[12:24], strict=True) if z
            )
            out.write(f"{formula}\t{row[24]}\n")


def studio(rows, network, scratch):
    prompts = scratch / "prompts.tsv"
    scores = scratch / "scores.bin"
    export_prompts(rows, network, prompts)
    with scores.open("wb") as sink:
        subprocess.run(
            [
                "node",
                "--experimental-strip-types",
                Path(__file__).with_name("crystal_replay.mjs"),
                prompts,
            ],
            stdout=sink,
            check=True,
        )
    if scores.stat().st_size != 48 * len(rows):
        raise ValueError("Wrong number of Studio outputs")
    return np.fromfile(scores, dtype="<f8").reshape(len(rows), 2, 3)


def native(rows, name, report):
    import torch
    from research.composition import CrystalNet, predict

    scores = []
    batch = torch.from_numpy(rows.copy())
    if name == "blind":
        batch[:, 24] = 0
    for seed in report["seeds"]:
        path = ATLAS / f"{name}-{seed}.npz"
        if digest(path) != report["weights"][str(seed)]:
            raise ValueError(f"Unexpected weights for {name}-{seed}")
        model = CrystalNet()
        with np.load(path, allow_pickle=False) as f:
            model.load_state_dict({key: torch.from_numpy(value) for key, value in f.items()})
        scores.append(predict(model.eval(), batch))
    return np.mean(scores, axis=0)


def compare(actual, expected, mask):
    if not np.isfinite(expected).all() or not mask.any():
        raise ValueError("Invalid reference scores or no supported examples")
    if not np.isnan(actual[~mask]).all() or not np.isfinite(actual[mask]).all():
        raise ValueError("Studio coverage differs from training support")
    a, b = actual[mask], expected[mask]
    if a.min() < 0 or a.max() > 1:
        raise ValueError("Studio score outside [0,1]")
    error = np.abs(a - b)
    return dict(
        supported=int(mask.sum()),
        abstentions=int((~mask).sum()),
        scores=int(error.size),
        max_abs_by_task=error.max(axis=0).tolist(),
        errors_above_tolerance=int((error > TOLERANCE).sum()),
        changed_at_half=((a >= 0.5) != (b >= 0.5)).sum(axis=0).tolist(),
    )


def cutoff(scores, labels, published):
    """Diagnose exact cutoff ties without changing the original NumPy ranking."""
    k = len(scores) // 10
    if not k or scores.shape != labels.shape or scores.ndim != 1:
        raise ValueError("Expected at least ten aligned scores")
    if not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid cutoff data")
    # The training report used argsort with its default (unstable) tie order.
    selected = np.argsort(-scores)[:k]
    stable = np.argsort(-scores, kind="stable")[:k]
    threshold = scores[selected[-1]]
    above = scores > threshold
    equal = scores == threshold
    guaranteed = int(labels[above].sum())
    n = int(equal.sum())
    hits = int(labels[equal].sum())
    slots = k - int(above.sum())
    return dict(
        budget=k,
        threshold=float(threshold),
        group=n,
        positives=hits,
        slots=slots,
        fewest=guaranteed + max(0, slots - (n - hits)),
        most=guaranteed + min(hits, slots),
        mean=guaranteed + slots * hits / n,
        original_hits=round(published * k),
        replay_hits=int(labels[selected].sum()),
        stable_hits=int(labels[stable].sum()),
    )


def replay(source, prepared):
    with TemporaryDirectory() as folder:
        scratch = Path(folder)
        if not prepared:
            restore_array(source, scratch)
        rows, network, reports = held_out(source if prepared else scratch)
        masks = support_masks(rows, network)
        output = studio(rows, network, scratch)
    import torch
    from research.composition import evaluate, targets, TASKS

    torch.set_num_threads(2)
    y = targets(torch.from_numpy(rows)).numpy()
    failures = []
    for i, name in enumerate(("crystal", "blind")):
        report = reports[name]
        reference = native(rows, name, report)
        result = compare(output[:, i, :], reference, masks[name])
        summary = evaluate(y, reference)
        for column, task in enumerate(TASKS):
            published = report["metrics"][task]
            boundary = cutoff(reference[:, column], y[:, column], published["precision_at_10pct"])
            diffs = {key: value - published[key] for key, value in summary[task].items()}
            print(
                json.dumps(
                    dict(cutoff=name, task=task, **boundary, differences=diffs),
                    allow_nan=False,
                ),
                flush=True,
            )
        drift = {
            task: max(abs(value - report["metrics"][task][key]) for key, value in scores.items())
            for task, scores in summary.items()
        }
        print(
            json.dumps(dict(model=name, **result, metric_error=drift), allow_nan=False), flush=True
        )
        if result["errors_above_tolerance"] or max(drift.values()) > TOLERANCE:
            failures.append(name)
    if failures:
        raise AssertionError(f"Composition replay differs for {failures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Restored SQLite file, or a directory with --prepared"
    )
    parser.add_argument("--prepared", action="store_true", help="Verify and reuse training.npy")
    args = parser.parse_args()
    replay(args.source, args.prepared)
