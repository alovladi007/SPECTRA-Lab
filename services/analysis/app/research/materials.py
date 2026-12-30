"""Read-only queries over independent public calculation archives.

Mounts are operator-selected. Identifiers and search strings never choose file paths.
"""

from __future__ import annotations

from contextlib import closing
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
from threading import Lock
from typing import Literal
import zlib

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .shard import database_digest, record_digest

router = APIRouter(prefix="/materials")
Source = Literal["pbe", "bulk", "2d", "mp", "oqmd"]
KEYS = ("pbe", "bulk", "2d", "mp", "oqmd")
ATLAS = Path(__file__).with_name("atlas")
COLUMNS = "id,formula,composition,system,sg,sites,gap,hull,formation,ordinal"
ELEMENTS = frozenset(
    """
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se
Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy
Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf
Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
""".split()
)


def composition(formula: str) -> str:
    pairs = re.findall(r"([A-Z][a-z]?)([1-9][0-9]{0,3})?", formula)
    if not pairs or "".join(a + b for a, b in pairs) != formula:
        raise ValueError("Use a plain integer formula such as GaAs or SiO2")
    counts = {}
    for symbol, count in pairs:
        if symbol not in ELEMENTS:
            raise ValueError("Unknown element")
        counts[symbol] = counts.get(symbol, 0) + int(count or 1)
    factor = math.gcd(*counts.values())
    return "".join(f"{element}{counts[element] // factor}" for element in sorted(counts))


class Search(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    source: Source
    formula: str | None = Field(default=None, min_length=1, max_length=80)
    identifier: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,48}$")
    element: str | None = Field(default=None, pattern=r"^[A-Z][a-z]?$")
    space_group: int | None = Field(default=None, ge=1, le=230)
    gap_min: float | None = Field(default=None, ge=0, le=100)
    gap_max: float | None = Field(default=None, ge=0, le=100)
    max_hull: float | None = Field(default=None, ge=0, le=100)
    limit: int = Field(default=40, ge=1, le=200)
    offset: int = Field(default=0, ge=0, le=10000)

    @model_validator(mode="after")
    def validate_filters(self):
        if self.formula:
            composition(self.formula)
        if self.element and self.element not in ELEMENTS:
            raise ValueError("Unknown element")
        if self.gap_min is not None and self.gap_max is not None and self.gap_min > self.gap_max:
            raise ValueError("Gap bounds are reversed")
        return self


@lru_cache(maxsize=1)
def catalog():
    return json.loads((ATLAS / "materials.json").read_bytes())["sources"]


def connect(path, limit=8):
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True, timeout=1)
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA query_only=ON")
    stop = time.monotonic() + limit
    db.set_progress_handler(lambda: int(time.monotonic() > stop), 10000)
    return db


def location(key):
    if key == "pbe":
        path = os.getenv("SPECTRA_ALEXANDRIA_DB")
        return Path(path) if path else None
    base = os.getenv("SPECTRA_MATERIALS_DIR")
    if not base or key not in KEYS:
        return None
    path = Path(base) / (key + ".sqlite")
    return path if path.exists() else None


@lru_cache(maxsize=10)
def validate(key, path, stamp):
    expected = catalog()[key]
    if key == "pbe":
        from .router import check_mount

        if database_digest(path) != expected["database_sha256"]:
            raise ValueError("Unexpected Alexandria database content")
        check_mount(path, stamp)
        with closing(connect(path)) as db:
            db.execute(selection(key) + " LIMIT 0")
        return
    with closing(connect(path, limit=240)) as db:
        rows = db.execute("SELECT data FROM manifest LIMIT 2").fetchall()
        manifest = {k: v for k, v in expected.items() if k != "records_sha256"}
        if len(rows) != 1 or json.loads(rows[0][0]) != manifest:
            raise ValueError("Unexpected release metadata")
        db.execute(f"SELECT {COLUMNS},cell_digest,method FROM material LIMIT 0")
        db.execute("SELECT ordinal,cell FROM geometry LIMIT 0")
        for table in ("material", "geometry"):
            if db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] != expected["rows"]:
                raise ValueError("Incomplete index")
        if record_digest(db) != expected["records_sha256"]:
            raise ValueError("Altered material projection")


# Avoid simultaneous first requests repeating the same complete scan.
_VERIFICATION_LOCKS = {key: Lock() for key in KEYS}


def verified_path(key):
    try:
        path = location(key)
        if path is None:
            return None
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing file or symbolic link")
        path = path.resolve()
        st = path.stat()
        with _VERIFICATION_LOCKS[key]:
            validate(key, path, (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns))
        return path
    except (sqlite3.Error, OSError, ValueError, TypeError, KeyError) as exc:
        raise HTTPException(503, "Material index unavailable or inconsistent") from exc


def preflight() -> tuple[str, ...]:
    """Warm the verification cache for explicitly required immutable sources.

    The embedded Studio and installations with only selected indexes stay
    available by default. An operator can require one or several archives.
    """
    raw = os.environ.get("SPECTRA_REQUIRED_MATERIALS")
    if raw is None:
        return ()
    sources = tuple(item.strip() for item in raw.split(","))
    if any(k not in KEYS for k in sources) or len(sources) != len(set(sources)):
        raise RuntimeError(
            "SPECTRA_REQUIRED_MATERIALS expects unique names from " + ", ".join(KEYS)
        )
    for key in sources:
        try:
            path = verified_path(key)
        except HTTPException as exc:
            raise RuntimeError(f"Invalid required materials index: {key}") from exc
        if path is None:
            raise RuntimeError(f"Missing required materials index: {key}")
    return sources


@router.get("/mounts")
def mounts():
    result = {}
    for key in KEYS:
        try:
            result[key] = "ready" if verified_path(key) else "absent"
        except HTTPException:
            result[key] = "invalid"
    return result


def fetch(key, sql, values):
    path = verified_path(key)
    if path is None:
        raise HTTPException(503, "Requested material source is not mounted")
    try:
        with closing(connect(path)) as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute(sql, values)]
    except sqlite3.Error as exc:
        raise HTTPException(503, "Index unavailable or query too broad") from exc


def selection(key):
    fields = (
        "shard,'PBE' AS method,NULL AS cell_digest"
        if key == "pbe"
        else "NULL AS shard,method,cell_digest"
    )
    return f"SELECT {COLUMNS},{fields} FROM material"


def validate_row(row, key):
    if (
        not isinstance(row["id"], str)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", row["id"])
        or type(row["ordinal"]) is not int
        or row["ordinal"] < 0
        or type(row["sites"]) is not int
        or row["sites"] < 1
        or (row["sg"] is not None and (type(row["sg"]) is not int or not 1 <= row["sg"] <= 230))
        or not all(
            row[k] is None or (type(row[k]) in (int, float) and math.isfinite(row[k]))
            for k in ("gap", "hull", "formation")
        )
    ):
        raise HTTPException(503, "Invalid record in material index")
    if key == "pbe":
        files = catalog()[key]["files"]
        if (
            type(row["shard"]) is not int
            or not 0 <= row["shard"] < len(files)
            or row["ordinal"] >= files[row["shard"]][2]
        ):
            raise HTTPException(503, "Invalid Alexandria source position")
    elif (
        row["ordinal"] >= catalog()[key]["raw"]
        or not isinstance(row["cell_digest"], str)
        or not re.fullmatch("[0-9a-f]{64}", row["cell_digest"])
    ):
        raise HTTPException(503, "Invalid structure provenance")
    return {**row, "source": key}


@router.post("/search")
def search(body: Search):
    terms, params = [], []
    for expression, value in [
        ("id=?", body.identifier),
        ("composition=?", composition(body.formula) if body.formula else None),
        ("sg=?", body.space_group),
        ("gap>=?", body.gap_min),
        ("gap<=?", body.gap_max),
        ("hull<=?", body.max_hull),
        ("instr('-'||system||'-','-'||?||'-')>0", body.element),
    ]:
        if value is not None:
            terms.append(expression)
            params.append(value)
    if body.max_hull is not None:
        terms.append("hull>=0")
    sql = selection(body.source)
    if body.source == "pbe" and not body.formula and not body.identifier:
        # The frozen database's statistics favor scanning the energy index and
        # sorting millions of IDs even for page 1. Stream in primary-key order
        # and stop after limit+1 matches. Only this exact release is accepted.
        sql += " INDEXED BY sqlite_autoindex_material_1"
    if terms:
        sql += " WHERE " + " AND ".join(terms)
    # Native source identifiers settle ties. Compare formation energies only
    # within an exact formula and a single release.
    if body.formula:
        sql += " ORDER BY formation IS NULL, formation, id"
    else:
        sql += " ORDER BY id"
    result = fetch(body.source, sql + " LIMIT ? OFFSET ?", (*params, body.limit + 1, body.offset))
    rows = [validate_row(r, body.source) for r in result]
    return dict(
        rows=rows[: body.limit],
        more=len(rows) > body.limit,
        query=body.model_dump(),
        archive=catalog()[body.source],
    )


@router.get("/cell/{source}/{identifier}")
def cell(source: Source, identifier: str):
    if source == "pbe":
        raise HTTPException(404, "Only scalar projections are stored in the Alexandria index")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", identifier):
        raise HTTPException(422, "Invalid material identifier")
    rows = fetch(source, selection(source) + " WHERE id=?", (identifier,))
    if not rows:
        raise HTTPException(404, "Unknown material")
    row = validate_row(rows[0], source)
    blob = fetch(source, "SELECT cell FROM geometry WHERE ordinal=?", (row["ordinal"],))
    try:
        if len(blob) != 1:
            raise ValueError("Missing geometry")
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(blob[0]["cell"], 1 << 20)
        if (
            not decompressor.eof
            or decompressor.unused_data
            or hashlib.sha256(raw).hexdigest() != row["cell_digest"]
        ):
            raise ValueError("Geometry mismatch")
        value = json.loads(raw)
        if (
            len(value["coords"]) != row["sites"]
            or len(value["species"]) != row["sites"]
            or composition("".join(value["species"])) != row["composition"]
        ):
            raise ValueError("Species or site count mismatch")
    except (ValueError, TypeError, KeyError, zlib.error) as exc:
        raise HTTPException(503, "Unavailable or inconsistent structure") from exc
    meta = catalog()[source]
    return dict(
        id=identifier,
        formula=row["formula"],
        sg=row["sg"],
        method=row["method"],
        gap=row["gap"],
        cell=value,
        ordinal=row["ordinal"],
        source=meta["label"],
        credit=f"{meta['label']} via NIST JARVIS, doi:{meta['doi']}. "
        f"Archive SHA-256 {meta['sha256']}. Fractional coordinates derived by SPECTRA.",
        cell_digest=row["cell_digest"],
    )
