"""Recover six measured HAADF-STEM crops or independently replay a Studio study."""

import argparse
import base64
import hashlib
import json
import math
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ATLAS = Path(__file__).resolve().parents[1] / "services/analysis/app/research/atlas/microscopy.json"
SIZE = 400
WINDOW = 200
SOURCE = {
    "title": 'Data for "Atomic structure of solute clusters in Al-Zn-Mg alloys"',
    "authors": "Adrian Lervik, Elisabeth Thronsen, Jesper Friis, Calin D. Marioara, "
    "Sigurd Wenner, Artenis Bendo, Kenji Matsuda, Randi Holmestad and Sigmund J. Andersen",
    "version": "Zenodo 1.0 (2020)",
    "doi": "10.5281/zenodo.3988972",
    "paper": "10.1016/j.actamat.2020.116574",
    "license": "CC BY 4.0",
    "licenseUrl": "https://creativecommons.org/licenses/by/4.0/",
    "archive": "https://zenodo.org/api/records/3988972/files/TEM_images.zip/content",
    "archiveSha256": "111485a75b9e1b6ac668b447798b384b53157c00d49500879e35b88369af0087",
    "changes": "Centered 400 × 400 pixel crops of measured HAADF-STEM images. "
    "Intensities rescaled linearly to 8 bits per crop. Pixel pitch from both DigitalMicrograph axes.",
}
# Names identify the files in this archive. Printed figure numbering can differ.
FILES = [
    ("fig2a", "Alloy 1 · 17 years of natural aging", "Main_text/Fig2a - Alloy1_17yearNA_HAADF.dm3"),
    ("fig1c", "Alloy 1 · 17 years of natural aging", "Main_text/Fig1c - Alloy1_17yearNA_HAADF.dm3"),
    (
        "sup2a",
        "Alloy 2 · 2 weeks of natural aging",
        "Supplementary_text/SupFig2a_Alloy2_2weeksNA_HAADF.dm3",
    ),
    ("fig2c", "Alloy 2 · 8 min of artificial aging", "Main_text/Fig2c_Alloy2_8minAA_HAADF.dm4"),
    (
        "sup2d",
        "Alloy 2 · 8 min of artificial aging",
        "Supplementary_text/SupFig2d_Alloy2_8minAA_HAADF.dm4",
    ),
    ("fig6c", "Alloy 2 · peak hardness", "Main_text/Fig6c_Alloy2_peakhardness_HAADF.dm3"),
]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode_crop(dm, key, condition, name, original_sha):
    a = dm["data"]
    pitch, other = map(float, dm["pixelSize"])
    if (
        list(dm["pixelUnit"]) != ["nm", "nm"]
        or not 0 < pitch == other
        or a.ndim != 2
        or min(a.shape) < SIZE
    ):
        raise ValueError("Expected a 2-D HAADF image with square pixels in nanometers")
    height, width = a.shape
    x = (width - SIZE) // 2
    y = (height - SIZE) // 2
    crop = a[y : y + SIZE, x : x + SIZE].astype(np.float64)
    low, high = float(crop.min()), float(crop.max())
    if not 0 < high - low < math.inf:
        raise ValueError("Invalid intensity range")
    pixels = np.rint((crop - low) * (255.0 / (high - low))).astype("uint8").tobytes()
    return {
        "id": key,
        "condition": condition,
        "path": name,
        "sourceSha256": original_sha,
        "width": width,
        "height": height,
        "pitchNm": pitch,
        "x": x,
        "y": y,
        "low": low,
        "high": high,
        "pixelsSha256": digest(pixels),
        "pixels": base64.b64encode(pixels).decode("ascii"),
    }


def recover(archive, check=False):
    with archive.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != SOURCE["archiveSha256"]:
        raise ValueError("Wrong input. Expected pinned TEM_images.zip from Zenodo 3988972")
    from ncempy.io.dm import fileDM

    images = []
    with ZipFile(archive) as z, tempfile.TemporaryDirectory() as directory:
        for key, condition, filename in FILES:
            name = "TEM_images/" + filename
            raw = z.read(name)
            path = Path(directory) / Path(name).name
            path.write_bytes(raw)
            with fileDM(path) as dm:
                data = dm.getDataset(0)
                image = encode_crop(data, key, condition, name, digest(raw))
                images.append(image)
                if check:
                    check_quantization(image, data["data"])
            path.unlink()
    return {"format": "spectra.haadf.v1", "source": SOURCE, "images": images}


def serialize(atlas):
    return (json.dumps(atlas, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def decode(image):
    raw = base64.b64decode(image["pixels"], validate=True)
    if len(raw) != SIZE * SIZE or digest(raw) != image["pixelsSha256"]:
        raise ValueError("Damaged microscopy pixels")
    return np.frombuffer(raw, np.uint8).reshape(SIZE, SIZE)


# Independent replay uses NumPy's two-dimensional FFT and array operations. Studio
# evaluates the same measurements with a radix-2 transform and summed-area table.
def diffraction(region, pitch, reference=None):
    extent = len(region)
    n = 512 if extent == SIZE else 256
    h = np.hanning(extent)
    power = abs(np.fft.fft2((region - region.mean()) * np.outer(h, h), s=(n, n))) ** 2
    span = n * pitch
    limit = math.ceil(6.3 * span)
    peaks = []

    def refine(left, center, right):
        a, b, c = np.log(np.maximum([left, center, right], 1e-30))
        return 0.5 * (a - c) / (a - 2 * b + c)

    for row in range(limit + 1):
        for col in range(-limit, limit + 1):
            if row == 0 and col <= 0 or not 3.5 <= math.hypot(col, row) / span <= 6.3:
                continue
            center = power[row, col]
            if any(
                center <= power[row + dy, col + dx]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if dy != 0 or dx != 0
            ):
                continue
            u = col + refine(power[row, col - 1], center, power[row, col + 1])
            v = row + refine(power[row - 1, col], center, power[row + 1, col])
            angle = math.degrees(math.atan2(v, u))
            if angle < -45:
                angle += 180
            elif angle >= 135:
                angle -= 180
            q = math.hypot(u, v) / span
            peaks.append((float(center), {"q": q, "nm": 1 / q, "angle": angle}))
    peaks.sort(key=lambda x: -x[0])
    if not peaks:
        raise ValueError("No resolved spots in the search window")
    a = peaks[0][1]

    # The two oppositely signed spots of a real-image transform are one axis.
    def separation(a, b):
        offset = abs(a["angle"] - b["angle"])
        return min(offset, 180 - offset)

    b = next((p for _, p in peaks if separation(a, p) >= 45), None)
    if b is None:
        raise ValueError("No second direction")
    if reference:
        if separation(a, reference["a"]) + separation(b, reference["b"]) > separation(
            a, reference["b"]
        ) + separation(b, reference["a"]):
            a, b = b, a
    return {"a": a, "b": b, "separation": separation(a, b), "resolution": 1 / (extent * pitch)}


def contrasts(pixels, pitch):
    radius = math.floor(0.25 / pitch)
    side = 2 * radius + 1
    # Sum integer intensities before scaling. All sums are exact.
    lines = np.lib.stride_tricks.sliding_window_view(pixels, side, axis=1).sum(
        axis=-1, dtype=np.float64
    )
    totals = np.lib.stride_tricks.sliding_window_view(lines, side, axis=0).sum(axis=-1)
    center = np.median(totals)
    sigma = np.median(abs(totals - center)) * 1.4826
    if sigma == 0:
        raise ValueError("Field has no measurable patch variation")
    z = (totals - center) / sigma
    peak = np.unravel_index(z.argmax(), z.shape)
    return z, {
        "radius": radius,
        "sideNm": side * pitch,
        "median": float(center / side**2),
        "sigma": float(sigma / side**2),
        "peakX": int(peak[1] + radius),
        "peakY": int(peak[0] + radius),
        "maximum": float(z[peak]),
    }


ATLAS_SHA = "3ad253bd30213b9b222963083a428feeb5091952f8b1b1e6b7d94edda75541a5"


def load_atlas():
    raw = ATLAS.read_bytes()
    if digest(raw) != ATLAS_SHA:
        raise ValueError("Unexpected portable microscopy atlas")
    return json.loads(raw)


def check_quantization(image, original):
    """Recompute periods and contrast on the archive intensities before rounding."""
    pitch = image["pitchNm"]
    portable = decode(image)
    x, y = image["x"], image["y"]
    measured = original[y : y + SIZE, x : x + SIZE].astype(np.float64)
    shifts = []
    for row, col, side in [(0, 0, SIZE)] + [
        (r, c, WINDOW) for r in (0, WINDOW) for c in (0, WINDOW)
    ]:
        region = np.s_[row : row + side, col : col + side]
        raw = diffraction(measured[region], pitch)
        quantized = diffraction(portable[region], pitch, raw)
        shifts.extend(abs(raw[axis]["nm"] - quantized[axis]["nm"]) * 1000 for axis in ("a", "b"))
    before = contrasts(measured, pitch)[0] >= 3
    after = contrasts(portable, pitch)[0] >= 3
    print(
        f"{image['id']} max period change {max(shifts):.5f} pm, "
        f"{100 * np.mean(before != after):.5f}% of eligible flags changed at cutoff 3"
    )


def replay(image, settings):
    if not isinstance(settings, dict) or set(settings) != {"x", "y", "threshold", "tolerancePct"}:
        raise ValueError("Expected window origin, score cutoff and pitch tolerance")
    for name, lower, upper, step in [
        ("x", 0, SIZE - WINDOW, 1),
        ("y", 0, SIZE - WINDOW, 1),
        ("threshold", 2, 5, 0.25),
        ("tolerancePct", 0, 5, 0.5),
    ]:
        v = settings[name]
        if type(v) not in (float, int) or not lower <= v <= upper or v % step:
            raise ValueError(f"Invalid value for {name}")
    x, y = int(settings["x"]), int(settings["y"])
    threshold = settings["threshold"]
    pitch = image["pitchNm"]
    pixels = decode(image)
    scores, patches = contrasts(pixels, pitch)
    radius = patches["radius"]
    field = diffraction(pixels, pitch)

    def region(label, x, y, size=WINDOW):
        s = scores[max(0, y - radius) : y + size - radius, max(0, x - radius) : x + size - radius]
        axes = (
            field if size == SIZE else diffraction(pixels[y : y + size, x : x + size], pitch, field)
        )
        return {
            "label": label,
            "x": x,
            "y": y,
            "size": size,
            **axes,
            "contrast": {
                "tested": s.size,
                "flagged": int(np.count_nonzero(s >= threshold)),
                "maximum": float(s.max()),
                "fraction": float((s >= threshold).mean()),
                "lower": float((s >= threshold + 0.5).mean()),
                "upper": float((s >= threshold - 0.5).mean()),
            },
        }

    regions = [
        region("Full field", 0, 0, SIZE),
        region("Top left", 0, 0),
        region("Top right", WINDOW, 0),
        region("Bottom left", 0, WINDOW),
        region("Bottom right", WINDOW, WINDOW),
        region("Selection", x, y),
    ]
    variation = {}
    for axis in ("a", "b"):
        periods = [r[axis]["nm"] for r in regions[1:5]]
        variation[axis] = {
            "minNm": min(periods),
            "maxNm": max(periods),
            "sdNm": float(np.std(periods, ddof=1)),
            "selectionScaleNm": regions[-1][axis]["nm"] * settings["tolerancePct"] / 100,
        }
    return {
        "format": "spectra.haadf.study.v1",
        "source": SOURCE,
        "image": image,
        "settings": settings,
        "patches": patches,
        "spatialVariation": variation,
        "regions": regions,
    }


def compare(expected, actual, path="study"):
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for name, value in expected.items():
            compare(value, actual[name], path + "." + name)
        return
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for index, (e, a) in enumerate(zip(expected, actual)):
            compare(e, a, f"{path}[{index}]")
        return
    if isinstance(expected, float) and type(actual) in (float, int):
        if math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-10):
            return
    elif type(expected) is type(actual) and expected == actual:
        return
    raise ValueError(f"Mismatch at {path}")


def verify(study):
    atlas = load_atlas()
    if not isinstance(study, dict) or not isinstance(study.get("image"), dict):
        raise ValueError("Missing image record")
    image = next((i for i in atlas["images"] if i["id"] == study["image"].get("id")), None)
    if not image or image != study["image"] or study.get("source") != atlas["source"]:
        raise ValueError("Image or source differs from the archived measurement")
    expected = replay(image, study.get("settings"))
    compare(expected, study)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("build", help="Regenerate from the verified original archive")
    build.add_argument("archive", type=Path)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--check-quantization", action="store_true")
    check = commands.add_parser(
        "verify", help="Check a JSON study against the local atlas using NumPy"
    )
    check.add_argument("study", type=Path)
    commands.add_parser("audit", help="Print full-field measurements for each deposited image")
    args = parser.parse_args()
    if args.action == "build":
        data = serialize(recover(args.archive, args.check_quantization))
        if digest(data) != ATLAS_SHA:
            raise ValueError("Reconstruction differs from the pinned crop bytes")
        args.output.write_bytes(data)
        print(digest(data), args.output)
    elif args.action == "verify":
        study = verify(json.loads(args.study.read_bytes()))
        print(
            study["image"]["id"],
            "verified the source, pixels, six regions and sensitivity calculations",
        )
    else:
        print("id,pitch_pm,repeat_a_pm,repeat_b_pm,angle_deg,bright_percent")
        for image in load_atlas()["images"]:
            result = replay(image, {"x": 100, "y": 100, "threshold": 3, "tolerancePct": 0})
            r = result["regions"][0]
            print(
                f"{image['id']},{image['pitchNm'] * 1000:.3f},{r['a']['nm'] * 1000:.2f},"
                f"{r['b']['nm'] * 1000:.2f},{r['separation']:.2f},{r['contrast']['fraction'] * 100:.2f}"
            )


if __name__ == "__main__":
    main()
