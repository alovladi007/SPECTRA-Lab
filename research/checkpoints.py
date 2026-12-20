"""Compare saved study checkpoints with the frozen release without publishing or fitting."""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from zipfile import ZipFile

from research.alexandria import digest
from research.family_checks import check_families
from research.feedback_checks import check_feedback
from research.overlay_checks import check_overlay
from research.secom_release import ROOT
from research.sources import ATLAS, verified


def frozen(name):
    path = ATLAS / (name + ".json")
    release = json.loads((ROOT.parent / "release.json").read_bytes())
    key = str(path.relative_to(ROOT.parents[1]))
    if digest(path) != release["artifacts"][key]:
        raise ValueError(f"Changed release file: {key}")
    return json.loads(path.read_bytes())


def compare(path, actual, expected):
    # Distinguish JSON flags from counts (Python treats False and 0 as equal).
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(
        expected, sort_keys=True, allow_nan=False
    ):
        raise ValueError(f"Checkpoint differs from release: {path}")


def families(cache):
    data = frozen("family_study")
    frozen("families")
    check_families()
    path = cache / "progress.json"
    saved = json.loads(path.read_bytes())
    state = saved["state"]
    cursor = state.pop("last")
    # SELECT MAX(composition) FROM material INDEXED BY family on the pinned release.
    if cursor != "Zr1":
        raise ValueError("Incomplete composition cursor")
    compare(path, state, {key: data.pop(key) for key in ("all", "linked")})
    compare(path, saved["identity"], data)
    return sum(group["records"] for group in state["all"])


def overlay(cache):
    data = frozen("overlay_study")
    check_overlay()
    batches = defaultdict(list)
    for row in data.pop("rows"):
        key = row["order"], int(row["robust"]), row["scenario"]
        batches[key].append(row)
    matched = 0
    missing = []
    for (order, robust, scenario), batch in batches.items():
        path = cache / f"trial-{order}-{robust}-{scenario}.json"
        if not path.exists():
            missing.append(path.name)
            continue
        compare(path, json.loads(path.read_bytes()), dict(signature=data, batch=batch))
        matched += len(batch)
    if missing:
        raise ValueError(f"{matched} matched configurations, missing {', '.join(missing)}")
    return matched


def feedback(cache):
    data = frozen("secom_feedback")
    frozen("secom")
    check_feedback()
    # Recreate the stable chronological order directly from the raw UCI timestamps.
    with ZipFile(verified(ROOT, "secom")) as archive:
        lines = archive.read("secom_labels.data").decode().splitlines()
    times = [datetime.strptime(s.split('"')[1], "%d/%m/%Y %H:%M:%S") for s in lines]
    cohorts = defaultdict(list)
    for i in sorted(range(len(times)), key=times.__getitem__):
        cohorts[times[i].date().isoformat()].append(i + 1)
    offsets = {}
    pos = 0
    for day, ids in cohorts.items():
        offsets[day] = pos
        pos += len(ids)
    groups = defaultdict(dict)
    for day, first, last, n, _, orders in data["runs"]:
        a = offsets[first]
        b = offsets[last] + len(cohorts[last])
        if b - a != n or day in groups[a, b]:
            raise ValueError("Invalid fit interval or repeated prediction date")
        groups[a, b][day] = orders
    meta = {k: v for k, v in data.items() if k not in ("runs", "profiles", "fits")}
    for (a, b), dates in groups.items():
        path = cache / f"run-{a}-{b}.json"
        test_ids = []
        ranks = [[] for _ in data["methods"]]
        for day in sorted(dates):
            test_ids.extend(cohorts[day])
            for column, order in zip(ranks, dates[day], strict=True):
                positions = {mid: i for i, mid in enumerate(order, 1)}
                column.extend(positions[mid] for mid in cohorts[day])
        identity = dict(meta, a=a, b=b, test_ids=test_ids)
        compare(path, json.loads(path.read_bytes()), dict(identity=identity, ranks=ranks))
    return len(groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family-study", type=Path)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--overlay", type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("Supply at least one checkpoint directory")
    errors = []
    for path, check, unit in [
        (args.family_study, families, "composition records"),
        (args.feedback, feedback, "training intervals"),
        (args.overlay, overlay, "wafer configurations"),
    ]:
        if path:
            try:
                print(f"Matched {check(path)} {unit}")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"{unit}: {exc}")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
