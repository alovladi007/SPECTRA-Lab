"""Check prediction noise factors against a locked wafer plan with NumPy."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.replay_numeric import check, compare
from research.replay_wafer_plan import unique_fields, verify


def replay_geometry(plan, result):
    fingerprint, _, _ = verify(plan)
    p = json.loads(plan)["protocol"]

    def basis(rows):
        u, v = np.array([(r["x"], r["y"]) for r in rows]).T / p["radius"]
        return np.stack(
            [u ** (d - j) * v**j for d in range(p["order"] + 1) for j in range(d + 1)], axis=1
        )

    train = basis(p["training"])
    reserved = basis(p["reserved"])

    def factors(matrix):
        # Match the Studio geometry guard, then independently solve for the
        # minimum norm map from noisy fit observations to each prediction.
        r = np.linalg.qr(matrix, mode="r")
        if np.min(abs(np.diag(r))) <= abs(r[0, 0]) * 1e-7:
            return None
        weights, _, rank, _ = np.linalg.lstsq(matrix.T, reserved.T, rcond=None)
        check(rank == matrix.shape[1], "Singular fit")
        return np.linalg.norm(weights, axis=0)

    def summary(values):
        if values is None:
            return None
        return dict(pooled=float(np.sqrt(np.mean(values**2))), peak=float(np.max(values)))

    full = factors(train)
    check(full is not None, "Unstable reference geometry")
    sites = [
        dict(index=i, x=float(row["x"]), y=float(row["y"]), factor=float(full[i]))
        for i, row in enumerate(p["reserved"])
    ]
    omissions = []
    for i, row in enumerate(p["training"]):
        after = summary(factors(np.delete(train, i, axis=0)))
        omissions.append(dict(index=i, x=float(row["x"]), y=float(row["y"]), after=after))
    expected = dict(
        version=1,
        planSha256=fingerprint,
        model="equal-weight",
        full=summary(full),
        sites=sites,
        omissions=omissions,
    )
    compare("geometry", result, expected)
    return len(omissions), len(sites)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("geometry", type=Path)
    args = parser.parse_args()
    try:
        check(args.plan.stat().st_size <= 750000, "Plan exceeds 750 kB")
        check(args.geometry.stat().st_size <= 1000000, "Report exceeds 1 MB")
        values = json.loads(args.geometry.read_bytes(), object_pairs_hook=unique_fields)
        n, k = replay_geometry(args.plan.read_bytes(), values)
    except (KeyError, TypeError, ValueError, OSError, OverflowError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    print(f"Verified {n} single-mark omissions and {k} reserved positions")
