"""Paired source comparisons, reverse ordering and withheld-value challenges.

Only the question order, choice of units and explicit masking are generated.
All reported numerical values are from the fixed release.
"""

import argparse
from collections import Counter
from contextlib import closing, ExitStack
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import tempfile

from .atlas_pairs import (
    AtlasPairs,
    DATABASE_SHA256,
    RELEASE,
    RID,
    SPLITS,
    db,
    sha,
    split,
)

PROPS = {
    4: ("fundamental gap", ""),
    5: ("direct gap", ""),
    6: ("energy above hull", "/atom"),
    9: ("formation energy", "/atom"),
}
VERSION = 2


def property_index(a, b):
    # Rotate field priority by provenance, moving past ties and missing values.
    k = hashlib.blake2s((a[0] + "/" + b[0]).encode(), digest_size=1).digest()[0] >> 6
    order = (4, 5, 6, 9)
    for i in range(4):
        j = order[(k + i) % 4]
        u, v = a[j], b[j]
        if u is not None and v is not None and u != v and math.isfinite(u) and math.isfinite(v):
            return j
    return None


def value(x, milli):
    number = Decimal(str(x))
    if milli:
        number *= 1000
    return format(number, "f")


def comparison(a, b, view):
    """Swap records, keeping the units in their original positions. Hide one value in view 2."""
    if view not in (0, 1, 2) or split(a[2]) != split(b[2]) or a[0] == b[0]:
        raise ValueError("Invalid pair")
    j = property_index(a, b)
    if j is None:
        raise ValueError("No unequal values to compare")
    name, suffix = PROPS[j]
    rand = hashlib.blake2s((a[0] + "/" + b[0]).encode(), digest_size=1).digest()[0]
    if view == 1 or (view == 2 and rand & 2):
        a, b = b, a
    fields = []
    refs = []
    for k, row in enumerate([a, b]):
        milli = bool((rand & 1) ^ k)
        masked = view == 2 and k == ((rand >> 2) & 1)
        fields.append(
            dict(
                id=row[0],
                formula=row[1],
                value=None if masked else value(row[j], milli),
                unit=("meV" if milli else "eV") + suffix,
            )
        )
        refs.append(dict(id=row[0], shard=row[7], ordinal=row[8]))
    label = "unknown" if view == 2 else ("yes" if a[j] > b[j] else "no")
    prompt = (
        f"{RELEASE}. Is the first record’s {name} strictly greater than the second’s? "
        'Convert units first. Return JSON with "id" copied from the first record and "decision" '
        'set to "yes", "no" or "unknown" if a required value is null.\n'
        + json.dumps(fields, separators=(",", ":"))
    )
    return dict(
        prompt=prompt,
        response=json.dumps({"id": a[0], "decision": label}, separators=(",", ":")),
        source=refs,
        task=name,
        view=view,
        split=split(a[2]),
    )


def build(database, target, *, expected=DATABASE_SHA256):
    if target.exists():
        raise FileExistsError("Choose a fresh contrast directory")
    if sha(database) != expected:
        raise ValueError("Wrong database release")
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = {}
    counts = {s: Counter() for s in SPLITS}
    omitted = Counter()
    samples = {}
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        folder = Path(temp)
        paths = {s: folder / (s + ".u32") for s in SPLITS}
        with closing(db(database)) as conn, ExitStack() as stack:
            streams = {s: stack.enter_context(p.open("wb")) for s, p in paths.items()}
            rows = conn.execute(
                "SELECT id,formula,system,sg,gap,direct,hull,shard,ordinal,formation,rowid FROM material ORDER BY rowid"
            )
            for b in rows:
                s = split(b[2])
                if s not in pending:
                    pending[s] = b
                    continue
                a = pending.pop(s)
                j = property_index(a, b)
                if j is None or a[0] == b[0]:
                    omitted[s] += 2
                    continue
                name = PROPS[j][0]
                if (s, name) not in samples:
                    samples[s, name] = [comparison(a, b, view) for view in range(3)]
                counts[s][name] += 1
                streams[s].write(RID.pack(a[-1]) + RID.pack(b[-1]))
        partitions = {}
        for s, path in paths.items():
            groups = sum(counts[s].values())
            if groups == 0:
                raise ValueError("No comparisons")
            partitions[s] = dict(
                n=groups * 2,
                groups=groups,
                examples=groups * 3,
                properties=dict(counts[s]),
                excluded=omitted[s] + int(s in pending),
                sha256=sha(path),
            )
        manifest = dict(
            format=VERSION,
            release=RELEASE,
            database_sha256=expected,
            partitions=partitions,
            examples=[samples[k] for k in sorted(samples)],
        )
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        folder.rename(target)
    return manifest


class Contrasts(AtlasPairs):
    """Limit counts pairs. Each included pair generates all three supervised items."""

    version = VERSION

    def __init__(self, database, index, category, *, limit=None, **kwargs):
        super().__init__(database, index, category, **kwargs)
        if self.n % 2:
            raise ValueError("Odd number of references")
        self.groups = self.n // 2 if limit is None else int(limit)
        if not 0 < self.groups <= self.n // 2:
            raise ValueError("Invalid pair limit")

    def __len__(self):
        return 3 * self.groups

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        group, view = divmod(int(index), 3)
        start = (group * (self.n // 2) // self.groups) * 2
        return comparison(self.read_row(start), self.read_row(start + 1), view)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    print(build(args.database, args.index)["partitions"])
