"""Independently recompute the numerical reports from a Studio browser run."""

from base64 import b64decode
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from research import replay_fixed_audit, replay_overlay, replay_screen, replay_sem
from research import (
    replay_sem_calibration,
    replay_wafer_geometry,
    replay_wafer_plan,
    replay_wafer_splits,
)
from research.replay_numeric import check, read_json

# A missing or renamed download must not silently remove its verification.
EXPECTED = {
    "SPECTRA-screen.json": 6,
    "SPECTRA-screen-cohort.json": 2,
    "SPECTRA-screen-cohort.csv": 2,
    "SPECTRA-screen-sensitivity.json": 2,
    "SPECTRA-overlay.json": 6,
    "SPECTRA-fixed-wafer-audit.json": 2,
    "SPECTRA-wafer-splits.json": 1,
    "SPECTRA-wafer-plan.json": 2,
    "SPECTRA-wafer-geometry.json": 1,
    "SPECTRA-wafer-confirmation.json": 4,
    "SPECTRA-SEM.json": 5,
    "SPECTRA-SEM-sweep.json": 1,
    "SPECTRA-SEM-calibration.json": 1,
}


def replay(exports):
    counts = Counter(name for name, _ in exports if name in EXPECTED)
    check(counts == EXPECTED, f"Unexpected Studio report counts {counts}")
    plan = cohort = None
    local = 0
    with TemporaryDirectory() as folder:
        path = Path(folder)
        for name, raw in exports:
            if name not in EXPECTED:
                continue
            if name == "SPECTRA-screen-cohort.csv":
                check(cohort is not None, "Missing companion crystal JSON")
                table = path / "screen.csv"
                table.write_bytes(raw)
                replay_screen.check_table(cohort, table)
                cohort = None
                continue
            report = read_json(raw)
            if name.startswith("SPECTRA-screen"):
                replay_screen.replay(report)
                if name == "SPECTRA-screen-cohort.json":
                    check(cohort is None, "Missing companion crystal CSV")
                    cohort = report
            elif name == "SPECTRA-overlay.json":
                replay_overlay.verify(report)
            elif name == "SPECTRA-fixed-wafer-audit.json":
                replay_fixed_audit.verify(report)
            elif name == "SPECTRA-wafer-splits.json":
                replay_wafer_splits.replay(report)
            elif name == "SPECTRA-wafer-plan.json":
                replay_wafer_plan.verify(raw)
                plan = raw
            elif name == "SPECTRA-wafer-geometry.json":
                check(plan is not None, "Missing geometry reference")
                replay_wafer_geometry.replay_geometry(plan, report)
            elif name == "SPECTRA-wafer-confirmation.json":
                check(plan is not None, "Missing confirmation reference")
                replay_wafer_plan.verify(plan, confirmation=report)
            elif name == "SPECTRA-SEM-sweep.json":
                replay_sem.sweep(report)
            elif name == "SPECTRA-SEM-calibration.json":
                replay_sem_calibration.replay(report)
            elif name == "SPECTRA-SEM.json":
                image = None
                if "local" in report["input"]:
                    # The smoke workflow imports this exact Bath fixture.
                    # Never use a filename supplied by a report as a path.
                    frames = read_json((replay_sem.ATLAS / "sem.json").read_bytes())["images"]
                    image = path / "local.bmp"
                    image.write_bytes(b64decode(frames[1]["bmp"], validate=True))
                    local += 1
                replay_sem.replay(report, image)
            else:
                raise ValueError(f"No verifier for {name}")
    check(local == 1 and cohort is None, "Incomplete local image or crystal export")
    print(f"Replayed {sum(counts.values())} crystal, wafer and SEM downloads")
