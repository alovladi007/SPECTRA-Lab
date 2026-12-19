"""Evaluate competing, element-balanced reaction energies using CHGNet alone.

These reaction margins address a finite set of alternate configurations.
An omitted phase can lower the decomposition reference even further.
"""

import argparse
import hashlib
import json
from pathlib import Path

from research.sources import ATLAS


def challenge(report, runs):
    for r in runs:
        if not r["consistent"]:
            continue
        name = r["formula"]
        target = report["reactions"][name]
        candidate = r["nominal"]["energy_eV"]
        for v in target["routes"]:
            phases = [(report["phases"][i]["relaxed"], w) for i, w in v["fractions"].items()]
            ref = sum(p["energy_eV"] * w for p, w in phases)
            fixed = sum((p["energy_eV"] + p["drop_eV"]) * w for p, w in phases)
            v["initial_margin_meV"] = 1000 * (candidate - fixed)
            v["margin_meV"] = 1000 * (candidate - ref)
            v["alternate_margin_meV"] = 1000 * (r["disturbed"]["energy_eV"] - ref)
            v["all_converged"] = all(
                p["converged"] and p["peak_force"] <= 0.05 and p["peak_stress_GPa"] <= 0.5
                for p, w in phases
            )
        ready = [v for v in target["routes"] if v["all_converged"]]
        target["largest_meV"] = max((v["margin_meV"] for v in ready), default=None)
        print(
            name,
            [(round(v["margin_meV"], 2), v["all_converged"]) for v in target["routes"]],
            flush=True,
        )
    return report


def run(root):
    import torch
    from chgnet.model.dynamics import CHGNetCalculator
    from chgnet.model.model import CHGNet
    from research.relax import relax

    torch.set_num_threads(1)
    calc = CHGNetCalculator(
        model=CHGNet.load(model_name="0.3.0", use_device="cpu", verbose=False),
        use_device="cpu",
        on_isolated_atoms="error",
    )
    report = json.loads((root / "competition.json").read_text())
    runs = json.loads((ATLAS / "relax.json").read_text())
    folder = root / "competition"
    for key, row in report["phases"].items():
        s = json.loads((folder / "selected" / f'{row["shard"]:05}.json').read_text())[key]
        element = s["species"][0]
        settings = dict(composition=row["composition"], substitution=[element, element])
        sha = hashlib.sha256(json.dumps([s, settings], sort_keys=True).encode()).hexdigest()
        path = folder / (key + "-" + sha[:20] + ".json")
        if not path.exists():
            result = relax(calc, s, settings, False)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False))
            tmp.replace(path)
        row["initial"] = s
        row["input_sha256"] = sha
        row["relaxed"] = json.loads(path.read_text())
        print(key, row["formula"], row["relaxed"]["steps"], row["relaxed"]["converged"], flush=True)
    out = challenge(report, runs)
    (ATLAS / "competition.json").write_text(
        json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
