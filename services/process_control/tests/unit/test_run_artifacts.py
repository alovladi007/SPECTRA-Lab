"""Unit tests for run artifact persistence (Phase 5.4b).

The write path (store_telemetry/artifact/logs) previously returned
file:///tmp/... URIs that resolve to nothing outside the worker. These
tests cover the local fallback (no object store configured) and the numpy
serialization; the real MinIO presigned-URL path is exercised by an
integration round-trip against the dev MinIO.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

_PC_ROOT = Path(__file__).resolve().parents[2]
for p in (str(_PC_ROOT), str(_PC_ROOT.parents[1])):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.tasks import run_artifacts as A  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _local_only(monkeypatch, tmp_path):
    """Force the local-filesystem fallback and isolate its roots."""
    monkeypatch.setattr(A, "_object_store", lambda: (None, False))
    monkeypatch.setattr(A, "TELEMETRY_STORAGE", str(tmp_path / "telemetry"))
    monkeypatch.setattr(A, "ARTIFACT_STORAGE", str(tmp_path / "artifacts"))
    monkeypatch.setattr(A, "LOGS_STORAGE", str(tmp_path / "logs"))


def _path_of(uri: str) -> Path:
    assert uri.startswith("file://"), uri
    return Path(uri[len("file://") :])


def test_store_telemetry_local_roundtrips():
    uri = A.store_telemetry("ion", "run-1", {"temp_c": [900, 905], "dose": 1e15})
    p = _path_of(uri)
    assert p.exists()
    assert json.loads(p.read_text())["dose"] == 1e15
    # namespaced by process + run in the key/basename
    assert "ion" in p.name and "run-1" in p.name


def test_store_artifact_serializes_numpy():
    art = A.store_artifact(
        "rtp", "run-2", "profile_2d", {"grid": np.arange(3), "peak": np.float64(7)}
    )
    assert art["type"] == "profile_2d"
    data = json.loads(_path_of(art["uri"]).read_text())
    assert data["grid"] == [0, 1, 2]  # ndarray -> list
    assert data["peak"] == 7.0


def test_store_logs_local():
    uri = A.store_logs("ion", "run-3", ["started", "step 1", "done"])
    text = _path_of(uri).read_text()
    assert text.splitlines() == ["started", "step 1", "done"]


def test_bare_ndarray_artifact():
    art = A.store_artifact("ion", "run-4", "raw", np.array([1.5, 2.5]))
    assert json.loads(_path_of(art["uri"]).read_text()) == [1.5, 2.5]
