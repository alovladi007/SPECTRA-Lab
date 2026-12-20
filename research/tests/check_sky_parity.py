"""Check every authenticated SKY130 pair and drain sweep against the original archive."""

from hashlib import sha256
import json
from pathlib import Path
from subprocess import PIPE, Popen
from zipfile import ZipFile

from research.replay_numeric import check, compare
from research.replay_screen import equal
from research.replay_sky import ATLAS, analyze, measure, release


def check_pairs(client, root):
    pairs = release()
    response = client.get(root + "/atlas/sky")
    response.raise_for_status()
    atlas = response.json()
    check(
        equal(atlas, json.loads((ATLAS / "sky.json").read_bytes())), "Changed authenticated catalog"
    )
    examples = {v["id"]: v["files"] for v in atlas["examples"]}
    check(len(examples) == 6, "Unexpected portable sample")
    for bad in (-1, len(pairs)):
        check(client.get(root + f"/sky130/{bad}").status_code == 404, "Invalid ID accepted")
    with (
        ZipFile(ATLAS / "sky130.zip") as z,
        Popen(
            ["node", str(Path(__file__).with_name("sky_observations.mjs"))],
            stdin=PIPE,
            stdout=PIPE,
            text=True,
        ) as js,
    ):
        sweeps = points = matched = predicted = 0
        try:
            for index, (path, hashes) in enumerate(pairs.items()):
                raw = [z.read(path), z.read(path.replace("IDVD", "IDVG"))]
                check([sha256(x).hexdigest() for x in raw] == hashes, f"Source mismatch at {index}")
                files = [x.decode("ascii") for x in raw]
                reply = client.get(root + f"/sky130/{index}")
                reply.raise_for_status()
                check(equal(reply.json(), dict(id=index, files=files)), f"API mismatch at {index}")
                if index in examples:
                    check(files == examples[index], f"Portable mismatch at {index}")
                js.stdin.write(json.dumps(files) + "\n")
                js.stdin.flush()
                observed = json.loads(js.stdout.readline())
                expected = measure(files)
                check(equal(observed["measured"], expected), f"Bias/currents mismatch at {index}")
                points += expected["points"]
                matched += len(expected["intersections"])
                for i, (block, model) in enumerate(
                    zip(expected["output"], observed["analyses"], strict=True)
                ):
                    compare(f"pair {index}, sweep {i}", model, analyze(block))
                    sweeps += 1
                    predicted += model["prediction"] is not None
        finally:
            js.stdin.close()
        check(js.wait(timeout=15) == 0, "Failed to read Studio measurements")
    check(points == atlas["counts"]["points"], "Total point count")
    check(matched == sum(r["n"] for r in atlas["bands"]), "Total intersections")
    check((sweeps, predicted) == (6096, 5976), "Unexpected sweep counts")
    print(
        f"Matched {len(pairs)} authenticated pairs, {points:,} bias points, {matched:,} intersections, "
        f"{sweeps:,} drain sweeps, {predicted:,} held-out predictions"
    )
