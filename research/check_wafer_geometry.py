"""Audit all equal-weight prediction factors in the 213-mark simulated reference."""

from collections import Counter
from itertools import product
import json
from pathlib import Path
import subprocess

from research.replay_fixed_audit import BUDGETS, STRATEGIES
from research.replay_numeric import check
from research.replay_wafer_geometry import replay_geometry

SEEDS = (413, 701391, 2026, 317, 8197)


def check_grid(lines):
    summary = {}
    missing = Counter()
    count = 0
    for line in lines:
        plan, report = json.loads(line)
        p = json.loads(plan)["protocol"]
        k = (p["order"], p["seed"], p["budget"], p["strategy"])
        check(k not in summary, "Repeated geometry")
        n, marks = replay_geometry(plan.encode(), report)
        check(marks == 42 and n == p["budget"], "Unexpected reference size")
        count += n
        base = report["full"]["pooled"]
        after = [r["after"] for r in report["omissions"]]
        check(all(r is None or r["pooled"] >= base - 1e-9 for r in after), "Omission reduced noise")
        missing[k[3]] += sum(r is None for r in after)
        worst = max((r["pooled"] if r else float("inf")) for r in after)
        summary[k] = (base, worst)
    check(
        set(summary) == set(product((1, 2, 3), SEEDS, BUDGETS, STRATEGIES)), "Incomplete plan grid"
    )
    print(f"Verified {len(summary)} simulated designs and {count:,} omissions")
    print("Omissions with insufficient spatial coverage", dict(missing))
    for metric, name in enumerate(("complete", "worst omission")):
        winners = Counter()
        for key in product((1, 2, 3), SEEDS, BUDGETS):
            data = {s: summary[key + (s,)][metric] for s in STRATEGIES}
            best = min(data.values())
            tied = [s for s in STRATEGIES if data[s] <= best + 1e-9]
            winners[tied[0] if len(tied) == 1 else "tie"] += 1
        print(name, dict(winners))
        for strategy in STRATEGIES:
            selected = [summary[(3, seed, 36, strategy)][metric] for seed in SEEDS]
            print(f"  cubic, 36 marks, {strategy} {min(selected):.6f} – {max(selected):.6f}")


if __name__ == "__main__":
    source = Path(__file__).with_name("tests") / "plan_geometries.mjs"
    with subprocess.Popen(["node", str(source)], stdout=subprocess.PIPE) as process:
        try:
            check_grid(process.stdout)
        except BaseException:
            process.terminate()
            raise
        check(process.wait() == 0, "Studio calculation failed")
