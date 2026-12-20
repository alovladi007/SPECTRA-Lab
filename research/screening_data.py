"""Recreate the PBE screening splits from an import CSV or the archived SQLite index."""

import csv
import hashlib
import random

from research.alexandria import digest
from research.pbe_projections import first_shard

SEED = 731


def fold(system):
    return int(hashlib.sha256(system.encode()).hexdigest()[:8], 16) % 10


def prompt(formula, sg):
    return f"{formula} space group {sg}. PBE gap >= 0.5 eV? Answer yes or no:"


def split_and_digest(root, n, holdout):
    pools = [[], [], [], []]

    def add(row):
        # CSV stores missing values as empty strings. SQLite stores them as
        # NULL and returns genuine zero gaps as numeric zero.
        if row[6] is None or row[6] == "":
            return
        group = fold(row[3])
        x = (row[0], prompt(row[1], row[4]), int(float(row[6]) >= 0.5), row[3])
        bucket = 0 if group == 0 else 1 if group == 1 else 2 + x[2]
        pools[bucket].append(x)

    source = root / "00000.csv"
    if source.exists():
        with source.open(newline="", encoding="utf-8") as stream:
            for row in csv.reader(stream):
                add(row)
        data_sha = digest(source)
    else:
        database = root / "alexandria.sqlite"
        if not database.is_file():
            raise FileNotFoundError(f"Expected 00000.csv or alexandria.sqlite in {root}")
        data_sha = first_shard(database, add)
    rng = random.Random(SEED)
    test, valid, negative, positive = pools
    train = rng.sample(negative, n // 2) + rng.sample(positive, n // 2)
    rng.shuffle(train)
    return (train, rng.sample(valid, holdout), rng.sample(test, holdout)), data_sha


def dataset(root, n, holdout):
    """Keep the original three-way split API for existing callers."""
    return split_and_digest(root, n, holdout)[0]
