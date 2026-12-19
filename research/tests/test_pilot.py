"""Verification for a fixed, local two-sweep measurement protocol."""

import json
from zipfile import ZipFile

import numpy as np
import pytest

from research.sources import ATLAS
from research.sweep_transfer import (
    COLUMNS,
    evaluate,
    fit,
    gain,
    inputs,
    layout_id,
    local,
    plan,
    predict,
    write,
)


def setup_batch(root):
    # Real measurements of three different layouts, in one family.
    archive = json.loads((ATLAS / "sky.json").read_bytes())
    records = json.loads((ATLAS / "sky_transfer.json").read_bytes())["records"]
    files = {}
    for item in records:
        if item["family"] == "nfet_01v8":
            files.setdefault(item["layout"], archive["pairs"][int(item["specimen"])]["path"])
    rows = [",".join(COLUMNS)]
    with ZipFile(ATLAS / "sky130.zip") as z:
        for i, (geometry, path) in enumerate(list(files.items())[:3]):
            out = f"sample{i}_drain.mdm"
            inp = f"sample{i}_gate.mdm"
            (root / out).write_bytes(z.read(path))
            (root / inp).write_bytes(z.read(path.replace("IDVD", "IDVG")))
            rows.append(f"record{i},F1,{geometry},station-A,{out},{inp}")
    (root / "manifest.csv").write_text("\n".join(rows) + "\n")


def test_layout_aliases():
    assert (
        layout_id("dev_w0p420u_l0p150u_m11(x)")
        == layout_id("dev_w0p42u_l0p15u_m1(y)")
        == "0.42x0.15"
    )
    assert layout_id("d(110)") == "unreported"


def test_regression_sign_and_shift():
    v = np.arange(101)
    z = np.stack([0.4 * np.sin(v) + 0.8 * np.cos(2 * v), np.sin(v), np.cos(2 * v)], axis=1)
    w = fit(z)
    assert gain(z, w) > 0.99
    assert gain(z, w, 19) < gain(z, w)
    assert fit(np.zeros_like(z)) is None


def test_layout_does_not_train_itself():
    signal = np.arange(48).reshape(16, 3)
    group = {
        ("x",): [
            ("A", "first", np.array([99, 99]), signal, signal),
            ("B", "first", np.array([98, 97]), signal, signal),
            ("C", "second", np.array([1, 3]), signal, signal),
            ("D", "third", np.array([3, 5]), signal, signal),
        ]
    }
    result = predict(group, {})
    assert result[0]["coefficients"] == result[1]["coefficients"] == [2, 4]


def test_freeze_and_score(tmp_path):
    setup_batch(tmp_path)
    frozen = plan(tmp_path)
    report, private = evaluate(local(tmp_path, frozen))
    assert len(private) == 3 and report["overall"]["layouts"] == 3
    for marker in ("sample0", "record0", "station-A", str(tmp_path)):
        assert marker not in json.dumps(report)
    assert report["interval"] is None
    file = tmp_path / "out.json"
    write(file, report)
    with pytest.raises(FileExistsError):
        write(file, report)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(manifest.read_text().replace("station-A", "B"))
    with pytest.raises(ValueError, match="Protocol"):
        list(local(tmp_path, frozen))


def test_repeated_sources_are_rejected(tmp_path):
    setup_batch(tmp_path)
    (tmp_path / "sample1_drain.mdm").write_bytes((tmp_path / "sample0_drain.mdm").read_bytes())
    with pytest.raises(ValueError, match="Repeated"):
        evaluate(local(tmp_path, plan(tmp_path)))


@pytest.mark.parametrize("filename", ["../foo", "/tmp/unrelated", "sample1_gate.mdm"])
def test_invalid_paths(tmp_path, filename):
    setup_batch(tmp_path)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(manifest.read_text().replace("sample0_drain.mdm", filename))
    with pytest.raises(ValueError):
        inputs(tmp_path)


def test_alignment_and_warning():
    from research.sweep_transfer import strongest, screen, diagnostic

    rng = np.random.default_rng(101)
    w = np.array([-0.5, 1.25])
    for n in (31, 40):
        values = rng.normal(size=(n, 2))
        z = np.column_stack((values @ w, values))
        assert strongest(z, w)
        assert screen(z, w) == pytest.approx(1)
        assert screen(z, -w) == pytest.approx(-3)
        z[:, 0] = np.roll(z[:, 0], 3)
        assert not strongest(z, w)
        assert not strongest(np.ones_like(z), w)
        assert screen(np.zeros_like(z), w) is None
    cases = [
        dict(calibration=g, zero_peak=False, lags=30, gain=a)
        for g, a in [(1, -2), (0, 0.1), (-1, -1), (None, -1)]
    ]
    report = diagnostic(cases)
    assert report["all"]["n"] == 4 and report["passes"]["severe"] == 1
    assert report["flagged"]["n"] == 3 and report["flagged"]["improved"] == 1
    assert report["flagged"]["severe"] == 2 and report["all"]["worst_ratio"] == 3


def test_precheck_uses_only_first_sweep():
    rng = np.random.default_rng(29)
    heldout = rng.normal(size=(31, 3))
    signal = heldout.copy()

    def trial(after):
        group = {("F",): [(str(i), str(i), np.ones(2), after, signal) for i in range(3)]}
        return predict(group, {})[0]

    a = trial(heldout)
    b = trial(-heldout * [1, -1, -1])
    assert a["calibration"] == b["calibration"] and a["gain"] != b["gain"]
