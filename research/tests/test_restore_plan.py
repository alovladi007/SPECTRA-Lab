"""Verify planning is read-only and predicts the actual restore behavior."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from research import restore_assets as assets
from research import restore_plan
from research.tests.test_restore_assets import tiny


def setup_case(root):
    manifest = dict(tiny(root), revision="a" * 40, version=1)
    output = root / "fresh"
    source = assets.source(root, "unused", True)
    return manifest, output, source


def snapshot(root):
    return {p: p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


def test_empty_then_installed(tmp_path, monkeypatch):
    manifest, output, source = setup_case(tmp_path)
    before = snapshot(tmp_path)
    monkeypatch.setattr(restore_plan.shutil, "disk_usage", lambda _: SimpleNamespace(free=100))
    pending = restore_plan.plan(manifest, output)
    assert before == snapshot(tmp_path)
    assert pending["counts"] == {"extract": 1, "assemble": 2}
    total = sum(r["size"] for r in manifest["files"])
    assert pending["source_bytes"] == total
    assert pending["additional_bytes"] == total + len(b"tiny database")
    assert pending["source_parts"] == sum(len(r["parts"]) for r in manifest["files"])
    assert pending["space_shortfall_bytes"] == pending["additional_bytes"] - 100
    assets.restore(manifest, output, "all", source)
    assert (
        sum(f.stat().st_size for f in output.rglob("*") if f.is_file())
        == pending["additional_bytes"]
    )
    (output / "index.tar.xz").unlink()
    before = snapshot(tmp_path)
    done = restore_plan.plan(manifest, output)
    assert before == snapshot(tmp_path)
    assert done["installed"] and done["counts"] == {"verified": 2}
    assert done["additional_bytes"] == done["source_parts"] == done["space_shortfall_bytes"] == 0
    assets.restore(manifest, output, "all", None, check=True)


def test_archive_present_but_extraction_incomplete(tmp_path):
    manifest, output, source = setup_case(tmp_path)
    assets.assemble(manifest["files"][0], output / "index.tar.xz", source)
    info = restore_plan.plan(manifest, output, "database")
    assert not info["installed"]
    assert info["additional_bytes"] == len(b"tiny database")
    assert info["source_parts"] == info["source_bytes"] == 0
    assets.restore(manifest, output, "database", lambda *_: pytest.fail("Unexpected fetch"))
    assert restore_plan.plan(manifest, output, "database")["installed"]


@pytest.mark.parametrize(
    "data,good",
    [
        (bytes(range(100)), 64),
        (bytes(range(64)) + b"0" * 64 + bytes(range(128, 256)), 64),
        (bytes(range(256)) + b"extra", 256),
        (b"x" * 256, 0),
    ],
)
def test_resume_only_consecutive_verified_parts(tmp_path, data, good):
    manifest, output, source = setup_case(tmp_path)
    folder = output / "base-medium"
    folder.mkdir(parents=True)
    part = folder / "model.safetensors.spectra-partial"
    part.write_bytes(data)
    info = restore_plan.plan(manifest, output, "model")
    assert part.read_bytes() == data
    assert info["source_bytes"] == info["additional_bytes"] == 256 - good
    assert info["files"][0]["reusable_bytes"] == good
    assert not info["installed"]
    fetched = []

    def track(name, size):
        fetched.append(size)
        return source(name, size)

    assets.restore(manifest, output, "model", track)
    assert sum(fetched) == info["source_bytes"] and len(fetched) == info["source_parts"]
    assert (folder / "model.safetensors").read_bytes() == bytes(range(256))


@pytest.mark.parametrize("problem", ["changed", "symlink", "hardlink", "parent"])
def test_blocked_files_remain_untouched(tmp_path, problem):
    manifest, output, _ = setup_case(tmp_path)
    folder = output / "base-medium"
    part = folder / "model.safetensors.spectra-partial"
    sample = tmp_path / "sample"
    sample.write_bytes(b"mine")
    output.mkdir()
    if problem == "parent":
        folder.write_bytes(b"ordinary file")
    else:
        folder.mkdir()
        if problem == "changed":
            (folder / "model.safetensors").write_bytes(b"other model")
        elif problem == "symlink":
            part.symlink_to(sample)
        else:
            part.hardlink_to(sample)
    before = snapshot(tmp_path)
    info = restore_plan.plan(manifest, output, "model")
    assert snapshot(tmp_path) == before
    assert info["counts"] == {"blocked": 1}
    assert info["files"][0]["reason"]
    assert info["source_bytes"] is None and info["additional_bytes"] is None


def test_cli_no_source_access_and_reports_conflict(tmp_path, monkeypatch, capsys):
    manifest, output, _ = setup_case(tmp_path)
    path = tmp_path / "release.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(assets, "MANIFEST", path)
    monkeypatch.setattr(assets, "urlopen", lambda *_: pytest.fail("Unexpected download"))
    monkeypatch.setattr(assets.subprocess, "run", lambda *_: pytest.fail("Unexpected git lookup"))
    monkeypatch.setattr(sys, "argv", ["restore_assets", "model", "--plan", "--output", str(output)])
    assets.main()
    data = json.loads(capsys.readouterr().out)
    assert data["source_bytes"] == 256 and not output.exists()
    dest = output / "base-medium" / "model.safetensors"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"different")
    with pytest.raises(SystemExit) as exc:
        assets.main()
    captured = capsys.readouterr()
    assert exc.value.code == 1
    assert json.loads(captured.out)["counts"]["blocked"] == 1
    assert "--output" in captured.err and dest.read_bytes() == b"different"


def test_complete_archive_coverage(tmp_path):
    manifest = json.loads(assets.MANIFEST.read_bytes())
    data = restore_plan.plan(manifest, tmp_path)
    assert data["counts"] == {"assemble": 22, "extract": 4}
    assert data["source_parts"] == 398
    assert data["source_bytes"] == sum(row["size"] for row in manifest["files"])
    assert data["additional_bytes"] == data["source_bytes"] + sum(
        size for size, _ in manifest["database"].values()
    )
    assert {Path(row["path"]).parts[0] for row in data["files"]} == {
        "pbe",
        "base-medium",
        "base-small",
        "atlas-index",
        "contrast-index",
        "SPECTRA-Alexandria-PBE.tar.xz",
        "SPECTRA-Studio.html",
    }
