"""Run the isolated SPECTRA service and Studio regression suites in sequence."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
SUITES = {
    "shared": ("services/shared/tests",),
    "process_control": (
        "services/process_control/tests/unit",
        "services/process_control/tests/integration",
    ),
    "lims": ("services/lims/tests",),
    "analysis": ("services/analysis/tests/unit", "services/analysis/app/tests/simulation"),
    "research": ("research/tests",),
}
ORDER = [*SUITES, "node", "web"]


def environment(name):
    env = os.environ.copy()
    for key in (
        "ALEMBIC_DATABASE_URL",
        "APP_DATABASE_URL",
        "SPECTRA_ALEXANDRIA_DB",
        "SPECTRA_MATERIALS_DIR",
        "SPECTRA_REQUIRED_MATERIALS",
        "PYTEST_ADDOPTS",
        "CELERY_BROKER_URL",
        "CELERY_RESULT_BACKEND",
    ):
        env.pop(key, None)
    paths = [ROOT, ROOT / "services/shared"]
    if name in ("process_control", "analysis", "lims"):
        paths.insert(0, ROOT / "services" / name)
    if name == "research":
        paths.insert(1, ROOT / "services/analysis")
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        DATABASE_URL="sqlite://",
        REDIS_URL="",
        SPECTRA_RATE_LIMIT_STORE="memory",
        SIMULATION_MODE="true",
        TESTING="true",
        ENVIRONMENT="test",
        NEXT_TELEMETRY_DISABLED="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    return env


def commands(name):
    if name in SUITES:
        if name == "research":
            yield [PYTHON, "-m", "research.verify"]
            yield [PYTHON, "-m", "research.diamond_refine", "--check"]
            yield [PYTHON, "-m", "research.lm_transfer_report"]
        # This is a functional check. Preserve the project's separate CI
        # coverage gates, which use different path and plugin settings.
        yield [PYTHON, "-m", "pytest", "-q", "--tb=short", "-o", "addopts=", *SUITES[name]]
    elif name == "node":
        scripts = sorted((ROOT / "research/tests").glob("test_*.mjs"))
        if not scripts:
            raise RuntimeError("No Studio JavaScript checks found")
        for script in scripts:
            yield ["node", str(script.relative_to(ROOT))]
    elif name == "web":
        yield ["node", "apps/web/scripts/test-proxy-fetch.mjs"]
        yield ["bash", "apps/web/scripts/check-tsc-baseline.sh"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=ORDER, help="Select one or more groups")
    parser.add_argument("--list", action="store_true", help="Print commands without running them")
    args = parser.parse_args()
    failed = []
    for name in ORDER:
        if args.only and name not in args.only:
            continue
        started = time.monotonic()
        count = 0
        for command in commands(name):
            print(name, *command, flush=True)
            if args.list:
                continue
            try:
                code = subprocess.run(command, cwd=ROOT, env=environment(name)).returncode
            except OSError as exc:
                print(f"Cannot start {command[0]} ({exc})", file=sys.stderr)
                code = 1
            if code:
                failed.append(name)
                break
            count += 1
        if not args.list:
            state = "FAILED" if name in failed else "passed"
            print(
                f"{name} {state} · {count} successful commands · {time.monotonic() - started:.1f} s",
                flush=True,
            )
    if failed:
        parser.exit(1, "Failed groups: " + ", ".join(failed) + "\n")


if __name__ == "__main__":
    main()
