"""Explore transfer sensitivity while retaining all original held-out geometries.

No target-bias drain reading enters the preflight or scale computation.
The original archive inclusion rules are unchanged, including flat-signal
exclusion. The controls were designed after inspection of this archive.
"""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from research.alexandria import digest
from research.sources import ATLAS
from research.sweep_transfer import benchmark, records, gain, POLICY

DRAWS = 2048
SEED = 95087


def candidates(group, held):
    by_layout = defaultdict(list)
    for _, layout, w, _, _ in group:
        if layout != held:
            by_layout[layout].append(w)
    return np.array([np.median(by_layout[k], axis=0) for k in sorted(by_layout)])


def preflight(reference, auxiliary, train, seed):
    """Inputs include only zero-body currents and second-sweep body and gate."""
    if auxiliary.ndim != 2 or auxiliary.shape[1] != 2 or reference.shape != (len(auxiliary), 3):
        raise ValueError("Wrong channel count")
    if len(train) < POLICY["minimum_distinct_training_layouts"]:
        raise ValueError("Insufficient other geometries")
    model = np.median(train, axis=0)
    refnorm = np.linalg.norm(reference[:, 0])
    predicted = auxiliary @ model
    if refnorm < 1e-9:
        return model, predicted, 0, None
    sample = np.random.default_rng(seed).integers(len(train), size=(DRAWS, len(train)))
    replicas = np.median(train[sample], axis=1)
    errors = reference[:, 0, None] - reference[:, 1:] @ replicas.T
    votes = int((np.linalg.norm(errors, axis=0) < refnorm).sum())
    return model, predicted, votes, float(np.linalg.norm(predicted) / refnorm)


def evaluate():
    base = ATLAS / "sky_transfer.json"
    primary = json.loads(base.read_bytes())
    original = {row["specimen"]: row for row in primary["records"]}
    groups, _, fingerprint = records(benchmark())
    if fingerprint != primary["source_fingerprint"]:
        raise ValueError("Changed source files")
    result = {}
    for group in groups.values():
        for specimen, layout, _, test, ref in group:
            train = candidates(group, layout)
            if len(train) < POLICY["minimum_distinct_training_layouts"]:
                continue
            row = original[specimen]
            weights, predicted, votes, amplitude = preflight(
                ref, test[:, 1:], train, [SEED, int(specimen)]
            )
            if not np.allclose(row["coefficients"], weights, rtol=1e-10, atol=1e-12):
                raise ValueError("Layout split differs")
            drain = test[:, 0]
            power = drain @ drain
            cross = float(2 * drain @ predicted / power)
            ratio = float(predicted @ predicted / power)
            delayed = float(2 * drain @ np.roll(predicted, len(drain) // 2) / power)
            change = (
                None
                if amplitude is None
                else float(np.linalg.norm(drain) / np.linalg.norm(ref[:, 0]))
            )
            if not np.allclose(
                [cross - ratio, delayed - ratio], [row["gain"], row["roll"]], rtol=1e-9, atol=1e-11
            ):
                raise ValueError("Raw benchmark mismatch")
            for limit in [0.25, 0.5, 1, 2]:
                scale = min(1, limit / amplitude) if amplitude else 1
                if not np.isclose(
                    gain(test, weights * scale),
                    scale * (cross - scale * ratio),
                    rtol=1e-9,
                    atol=1e-11,
                ):
                    raise ValueError("Scaled replay mismatch")
            result[specimen] = [votes, amplitude, cross, ratio, delayed, change]
    if set(result) != set(original):
        raise ValueError("Incomplete file coverage")
    return dict(
        base=digest(base),
        script=digest(Path(__file__)),
        seed=SEED,
        draws=DRAWS,
        records=result,
    )


if __name__ == "__main__":
    result = evaluate()
    (ATLAS / "sky_guard.json").write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    )
    print(len(result["records"]), "complete held-out files")
