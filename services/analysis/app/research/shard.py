"""Canonical content checks independent of SQLite version, page layout and compression."""

import hashlib
import json
import sqlite3
from pathlib import Path


def record_digest(db: sqlite3.Connection) -> str:
    # The digest covers every scalar, the source position and the expected
    # decompressed structure digest. Actual structure bytes are checked on read.
    h = hashlib.sha256()
    encoder = json.JSONEncoder(allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    for row in db.execute(
        "SELECT id,formula,composition,system,sg,sites,gap,hull,formation,method,ordinal,"
        "cell_digest FROM material ORDER BY ordinal"
    ):
        h.update(encoder.encode(tuple(row)).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def database_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
