"""Recompute a Studio SEM report from a pinned Bath micrograph or a local source image."""

import argparse
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from research.replay_numeric import check, compare, numeric, read_json
from research.sem import MANIFEST, URL, profile, read_bytes, ticks
from research.sources import ATLAS

TRIMS = (0, 16, 40, 80, 128)
BLOCKS = (1, 2, 4, 8)


def sources():
    raw = (ATLAS / "sem.json").read_bytes()
    release = read_json(Path(__file__).with_name("release.json").read_bytes())
    expected_hash = release["artifacts"]["services/analysis/app/research/atlas/sem.json"]
    actual_hash = sha256(raw).hexdigest()
    check(actual_hash == expected_hash, "Different SEM release")
    atlas = read_json(raw)
    pins = list(read_json(MANIFEST.read_bytes()).items())
    frames = {}
    check(len(atlas["images"]) == 4 and len(pins) == 5, "Unexpected SEM release")
    for i, frame in enumerate(atlas["images"], 1):
        name, expected = pins[i - 1]
        data = b64decode(frame["bmp"], validate=True)
        check(sha256(data).hexdigest() == expected, "Bitmap digest mismatch")
        dose = 40 + 10 * i
        source = dict(url=f"{URL}{i}/{name}", dose=dose, sha256=expected)
        compare("source", {k: frame[k] for k in source}, source)
        image = read_bytes(data)
        marks = ticks(image)
        compare("scale ticks", frame["bar"], marks)
        frames[dose] = (source, image, 1000 / (marks[-1] - marks[0]))
    check(atlas["table_sha256"] == pins[-1][1], "Unexpected reference table")
    return frames, dict(atlas["curve"]), actual_hash


def measure(image, cut, bright, bottom=60):
    field = image[10 : len(image) - bottom, 10:-10].astype(float)
    if not bright:
        field = 255 - field
    vertical = bool(np.std(field.mean(0)) > np.std(field.mean(1)))
    if not vertical:
        field = field.T
    intensity = field.mean(0)
    lo, hi = np.percentile(intensity, [5, 95])
    check(hi - lo >= 8, "Insufficient contrast")
    edges = profile(intensity, cut)
    lines = np.array(edges["edges"])
    pitch = edges["pitch"]
    widths = lines[:, 1] - lines[:, 0]
    periods = np.diff(lines.mean(axis=1))
    check(
        3 <= len(lines) <= 100
        and pitch >= 6
        and np.all(widths >= 2)
        and np.all(widths <= 0.95 * pitch)
        and np.all(abs(periods - pitch) <= 0.25 * pitch),
        "Irregular grating",
    )
    return field, dict(
        vertical=vertical,
        level=edges["threshold"],
        profile=intensity.tolist(),
        edges=edges["edges"],
        meanWidth=edges["width"],
        pitch=pitch,
    )


def follow(field, m, block, trim):
    region = field[trim : len(field) - trim]
    total = len(region) // block
    rows = region[: total * block].reshape(total, block, -1).mean(1)
    targets = np.array(m["edges"])
    tracks = np.full((total, len(targets), 2), np.nan)
    level = m["level"]
    # A window around each target suffices. For each block, choose the
    # closest crossing of the correct polarity, with the leftmost tie first.
    radius = 0.2 * m["pitch"]
    for j, pair in enumerate(targets):
        for side, target in enumerate(pair):
            first = max(0, int(np.floor(target - radius)))
            last = min(rows.shape[1] - 1, int(np.ceil(target + radius)))
            left = rows[:, first:last]
            right = rows[:, first + 1 : last + 1]
            valid = (left > level) & (right <= level) if side else (left <= level) & (right > level)
            step = np.zeros_like(left)
            np.divide(level - left, right - left, where=valid, out=step)
            x = np.arange(first, last) + step
            distance = np.where(valid, abs(x - target), np.inf)
            chosen = np.argmin(distance, axis=1)
            good = distance.min(axis=1) < radius
            tracks[good, j, side] = x[np.arange(total), chosen][good]
    good = np.isfinite(tracks).all(axis=(1, 2)) & (tracks[:, :, 1] > tracks[:, :, 0]).all(axis=1)
    if good.sum() < max(12, 0.8 * total):
        return None
    positions = np.flatnonzero(good) * block + (block - 1) / 2
    return total, positions, tracks[good]


def detrend(positions, values):
    design = np.column_stack((np.ones(len(positions)), positions))
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def shift_test(center, observed):
    n, lines = center.shape
    state = 14791
    offsets = np.empty((499, lines), dtype=int)
    for k in range(offsets.size):
        state = (1664525 * state + 1013904223) % (1 << 32)
        offsets.flat[k] = (state * n) >> 32
    pooled = np.zeros((499, n))
    for j in range(lines):
        pooled += center[(np.arange(n)[None, :] + offsets[:, j, None]) % n, j] / lines
    scores = np.sqrt(np.mean(pooled**2, axis=1))
    return float(np.percentile(scores, 95)), float((1 + np.count_nonzero(scores >= observed)) / 500)


def analyze(field, m, block, trim):
    result = follow(field, m, block, trim)
    if result is None:
        return None, None
    total, t, tracked = result
    n = len(t)
    residual = detrend(t, tracked.reshape(n, -1)).reshape(tracked.shape)
    centers = residual.mean(axis=2)
    common = centers.mean(axis=1)
    spread = rms(common)
    null95, tail = shift_test(centers, spread) if n == total else (None, None)
    energy = rms(centers) ** 2
    scores = dict(
        block=block,
        tracked=tracked.tolist(),
        position=t.tolist(),
        total=total,
        common=common.tolist(),
        center=centers.T.tolist(),
        rawEdge3s=3 * rms(residual),
        width3s=3 * rms(residual[:, :, 1] - residual[:, :, 0]),
        removed3s=3 * rms(residual - common[:, None, None]),
        commonRms=spread,
        pooledFraction=spread**2 / energy if energy else 0.0,
        null95=null95,
        upperTail=tail,
    )
    q = detrend(t, (2 * (t - t[0]) / (t[-1] - t[0]) - 1) ** 2)
    weights = np.linalg.lstsq(q[:, None], centers, rcond=None)[0][0]
    pooled = float(weights.mean())
    curve = pooled * q
    other = (weights.sum() - weights) / (len(weights) - 1)
    corrected = centers - q[:, None] * other
    model = dict(
        fit=curve.tolist(),
        pooled=pooled,
        coefficients=weights.tolist(),
        fraction=rms(curve) ** 2 / spread**2 if spread else 0.0,
        withheld=1 - rms(corrected) ** 2 / energy if energy else 0.0,
        corrected=corrected.T.tolist(),
    )
    return scores, model


def local_image(data, path):
    check(path is not None, "Local images require --image and the original image file")
    check(set(data["input"]) == {"local"}, "Unexpected local source metadata")
    name = data["input"]["local"]
    check(type(name) is str and bool(name.strip()), "Invalid file name")
    proof = data.get("imageProof")
    check(isinstance(proof, dict), "Re-export the image with checksums in a secure context")
    check(set(proof) == {"width", "height", "fileSha256", "rgbaSha256"}, "Unexpected image proof")
    with path.open("rb") as stream:
        raw = stream.read(8 * 1024 * 1024 + 1)
    check(len(raw) <= 8 * 1024 * 1024, "Image exceeds 8 MiB")
    check(sha256(raw).hexdigest() == proof["fileSha256"], "Different original file")
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise ValueError("Install Pillow to check local SEM images") from exc
    try:
        with Image.open(BytesIO(raw), formats=("BMP", "JPEG", "PNG")) as image:
            w, h = image.size
            check(
                min(w, h) >= 100 and max(w, h) <= 4096 and w * h <= 2400000,
                "Invalid image dimensions",
            )
            check(getattr(image, "n_frames", 1) == 1, "Select a single-frame image")
            decoded = ImageOps.exif_transpose(image).convert("RGBA")
            rgba = np.asarray(decoded)
    except Image.DecompressionBombError as exc:
        raise ValueError("Image exceeds allowed dimensions") from exc
    compare("image width", proof["width"], decoded.width)
    compare("image height", proof["height"], decoded.height)
    check(np.all(rgba[:, :, 3] == 255), "Transparent pixels")
    check(
        sha256(rgba.tobytes()).hexdigest() == proof["rgbaSha256"],
        "Decoded pixels differ. Check color profiles, orientation and the image decoder.",
    )
    a = rgba[:, :, :3].astype(float)
    return 0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]


def replay(data, image_path=None):
    source = data["input"]
    check(isinstance(source, dict), "Missing source information")
    local = "local" in source
    fields = {
        "input",
        "pixel_nm",
        "calibration",
        "threshold",
        "block",
        "endTrim",
        "bright",
        "units",
        "roi",
        "measurement",
        "tracks",
        "model",
    }
    if local:
        fields.add("imageProof")
    # Some numerical fixtures predate the explanatory note.
    if "limits" in data:
        fields.add("limits")
        check(
            data["limits"]
            == "Intensity crossings with unresolved instrument blur. No automatic correction applied.",
            "Changed SEM measurement limits",
        )
    check(set(data) <= fields, "Unexpected SEM analysis fields")
    if local:
        image = local_image(data, image_path)
        bottom = data["roi"]["bottom"]
        check(type(bottom) is int and 0 <= bottom <= len(image) - 70, "Invalid bottom margin")
        check(data["calibration"] == "manual", "Expected manual calibration")
        pixel = data["pixel_nm"]
        check(pixel is None or (numeric(pixel) and 0 < pixel <= 1e6), "Invalid manual scale")
    else:
        check(image_path is None, "--image is only for local measurements")
        check("imageProof" not in data, "Unexpected local metadata")
        frames, _, _ = sources()
        check(source["dose"] in frames, "Unknown dose")
        source, image, scale = frames[source["dose"]]
        compare("input", data["input"], source)
        bottom = 60
    compare("roi", data["roi"], dict(margin=10, bottom=bottom))
    check(data["units"] == "pixels except pixel_nm", "Unexpected units")
    cut, bright, block, trim = (data[k] for k in ("threshold", "bright", "block", "endTrim"))
    check(
        numeric(cut) and 0.35 <= cut <= 0.65 and round(100 * cut) / 100 == cut,
        "Invalid threshold",
    )
    check(type(bright) is bool and type(block) is int and block in BLOCKS, "Invalid tracking")
    check(type(trim) is int and trim in TRIMS, "Invalid end trim")
    field, m = measure(image, cut, bright, bottom)
    check(2 * trim < len(field) - 12, "Invalid crop")
    compare("measurement", data["measurement"], m)
    if not local:
        check(data["calibration"] in ("scale ticks", "nominal pitch"), "Invalid calibration")
        pixel = scale if data["calibration"] == "scale ticks" else 400 / m["pitch"]
        compare("pixel scale", data["pixel_nm"], pixel)
    tracks, model = analyze(field, m, block, trim)
    compare("tracks", data["tracks"], tracks)
    compare("model", data["model"], model)
    return len(m["edges"]), 0 if tracks is None else len(tracks["tracked"])


def sweep(data):
    check(set(data) == {"sha256", "rows"}, "Unexpected SEM sweep fields")
    frames, curve, expected = sources()
    compare("SEM archive hash", data["sha256"], expected)
    check(len(data["rows"]) == len(frames) * 3 * len(BLOCKS), "Incomplete sweep")
    checked = trims = 0
    for dose, (_, image, scale) in frames.items():
        for cut in (0.35, 0.5, 0.65):
            field, m = measure(image, cut, True)
            for block in BLOCKS:
                score, model = analyze(field, m, block, 0)
                row = dict(
                    dose=dose,
                    cut=cut,
                    block=block,
                    lines=len(m["edges"]),
                    cd=m["meanWidth"] * scale,
                    pitch=m["pitch"] * scale,
                    cdNominal=m["meanWidth"] * 400 / m["pitch"],
                    reported=curve[dose],
                    n=0,
                )
                if score:
                    row.update(
                        n=len(score["tracked"]),
                        total=score["total"],
                        edge=score["rawEdge3s"] * scale,
                        width=score["width3s"] * scale,
                        pooledFraction=score["pooledFraction"],
                        common=score["commonRms"] * scale,
                        null95=None if score["null95"] is None else score["null95"] * scale,
                        tail=score["upperTail"],
                        removed=score["removed3s"] * scale,
                        fraction=model["fraction"],
                        withheld=model["withheld"],
                        bowNm=model["pooled"] * scale,
                        trims=[],
                    )
                    for trim in TRIMS:
                        s, c = (score, model) if trim == 0 else analyze(field, m, block, trim)
                        row["trims"].append(
                            None
                            if s is None
                            else dict(
                                trim=trim,
                                fraction=c["fraction"],
                                withheld=c["withheld"],
                                bowNm=c["pooled"] * scale,
                                tail=s["upperTail"],
                            )
                        )
                        trims += 1
                compare(f"dose {dose} threshold {cut} block {block}", data["rows"][checked], row)
                checked += 1
    return checked, trims


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "export",
        type=Path,
        nargs="?",
        default=ATLAS / "sem_audit.json",
        help="Analysis or sensitivity sweep. Defaults to the checked-in sweep.",
    )
    parser.add_argument(
        "--image", type=Path, help="Original local BMP, PNG or JPEG from the report"
    )
    args = parser.parse_args()
    try:
        report = read_json(args.export.read_bytes())
        check(isinstance(report, dict), "Expected a JSON object")
        if "input" in report:
            lines, blocks = replay(report, args.image)
            if args.image:
                print("Verified original file and RGBA pixels. Manual scale is a supplied input.")
            print(f"Verified {lines} complete lines and {blocks} retained blocks")
        else:
            check(args.image is None, "A sensitivity sweep uses only the archived images")
            count, trims = sweep(report)
            print(
                f"Verified {count} SEM settings and {trims} trim cases against four source bitmaps"
            )
    except (
        KeyError,
        ValueError,
        TypeError,
        OverflowError,
        IndexError,
        OSError,
        np.linalg.LinAlgError,
    ) as exc:
        parser.error(str(exc))
