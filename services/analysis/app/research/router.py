"""Read-only SPECTRA workbench. No instruments, job launchers or outbound requests."""

from __future__ import annotations

import gzip
import json
import hashlib
import math
import zipfile
import os
import re
import sqlite3
import time
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from services.shared.db.deps import get_current_user
from .materials import router as materials_router

ATLAS = Path(__file__).with_name("atlas")
router = APIRouter(
    prefix="/api/v1/research",
    tags=["Semiconductor research"],
    dependencies=[Depends(get_current_user)],
)

router.include_router(materials_router)

Dataset = Literal[
    "lm_transfer",
    "materials",
    "ternary",
    "structures",
    "discovery",
    "quantum",
    "microscopy",
    "phase_risk",
    "phase_triage",
    "phase_transfer",
    "phase_calibration",
    "phase_alternatives",
    "optics",
    "family_study",
    "families",
    "overlay_study",
    "film_grid",
    "film_process",
    "film_confirmation",
    "audit",
    "hulls",
    "layers",
    "secom",
    "secom_feedback",
    "secom_stability",
    "population",
    "portable",
    "links",
    "crystal",
    "gap",
    "screening",
    "ensemble",
    "symmetry",
    "transfer",
    "blind",
    "reported",
    "powder",
    "powder_validation",
    "measured",
    "sem",
    "sem_audit",
    "sky",
    "sky_transfer",
    "sky_guard",
    "strata",
    "geometry",
    "proposals",
    "relax",
    "modes",
    "boundary",
    "electronic",
    "trajectory",
    "publications",
    "latent",
    "topics",
    "title_router",
    "instructions",
    "contrast",
    "devices",
    "junction",
    "competition",
    "evidence",
]


def database():
    location = os.getenv("SPECTRA_ALEXANDRIA_DB")
    if not location:
        return None
    path = Path(location)
    if not path.is_file():
        raise HTTPException(503, "Configured Alexandria database is missing")
    return path.resolve()


def connect_index(path: Path):
    return sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", timeout=1, uri=True)


# SHA-256 of the ordered [shard, file, sha256, rows] tuples from the released
# research/alexandria.json. The analysis image only ships the atlas.
SOURCE_CATALOG = "e8392c39112265040798c016bbb401baa242277240ce8cf58f54faba5bd2180f"


@lru_cache(maxsize=1)
def check_mount(path: Path, _stamp: tuple[int, ...]):
    """Check release coverage once for each immutable file identity."""
    expected = json.loads(payload("population"))
    try:
        with closing(connect_index(path)) as db:
            db.execute(
                "SELECT id,formula,composition,system,sg,gap,direct,hull,formation,shard,ordinal "
                "FROM material LIMIT 0"
            )
            sources = db.execute(
                "SELECT shard,file,sha256,rows FROM source ORDER BY shard LIMIT ?",
                (expected["shards"] + 1,),
            ).fetchall()
            encoded = json.dumps(sources, separators=(",", ":")).encode()
            if (
                len(sources) != expected["shards"]
                or hashlib.sha256(encoded).hexdigest() != SOURCE_CATALOG
                or db.execute("SELECT count(*) FROM material").fetchone()[0] != expected["rows"]
            ):
                raise HTTPException(503, "Mounted index does not match the Alexandria release")
    except (sqlite3.Error, TypeError) as exc:
        raise HTTPException(503, "Unreadable Alexandria index or incompatible schema") from exc


@router.get("/status")
def status():
    path = database()
    if path is None:
        return {"full_index": False}
    try:
        stat = path.stat()
    except OSError as exc:
        raise HTTPException(503, "Configured Alexandria database is unavailable") from exc
    check_mount(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns))
    return {"full_index": True}


@lru_cache(maxsize=10)
def payload(key: Dataset):
    try:
        if key == "portable":
            return gzip.decompress((ATLAS / "portable.json.gz").read_bytes())
        return (ATLAS / f"{key}.json").read_bytes()
    except FileNotFoundError as exc:
        raise HTTPException(503, "This research artifact is unavailable") from exc


@router.get("/atlas/{key}")
def atlas(key: Dataset):
    return Response(
        payload(key),
        media_type="application/json",
        headers={"Cache-Control": "private, max-age=300"},
    )


@lru_cache(maxsize=1)
def sky_pairs():
    return json.loads(payload("sky"))["pairs"]


@router.get("/sky130/{pair_id}")
def sky130(pair_id: int):
    pairs = sky_pairs()
    if not 0 <= pair_id < len(pairs):
        raise HTTPException(404, "Unknown SKY130 measurement pair")
    row = pairs[pair_id]
    try:
        with zipfile.ZipFile(ATLAS / "sky130.zip") as archive:
            name = row["path"]
            raw = [archive.read(n) for n in [name, name.replace("IDVD", "IDVG")]]
        if [hashlib.sha256(b).hexdigest() for b in raw] != row["hashes"]:
            raise ValueError("Mismatched pair")
        return {"id": pair_id, "files": [b.decode("ascii") for b in raw]}
    except (OSError, zipfile.BadZipFile, KeyError, ValueError) as exc:
        raise HTTPException(503, "Unavailable or inconsistent SKY130 archive") from exc


class Screen(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    gap_min: float = Field(default=1.0, ge=0.0, le=30.0)
    gap_max: float = Field(default=2.0, ge=0.0, le=30.0)
    max_hull: float = Field(default=0.05, ge=0.0, le=20.0)
    direct_margin: float = Field(default=0.05, ge=0.0, le=30.0)
    element: str | None = Field(default=None, pattern=r"^[A-Z][a-z]?$")
    space_group: int | None = Field(default=None, ge=1, le=230)
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0, le=10000)

    @field_validator(
        "gap_min",
        "gap_max",
        "max_hull",
        "direct_margin",
        "space_group",
        "limit",
        "offset",
        mode="before",
    )
    @classmethod
    def reject_boolean(cls, value):
        # Pydantic would otherwise turn JSON true into 1 eV or space group 1.
        if isinstance(value, bool):
            raise ValueError("Use a numeric screen setting")
        return value

    @model_validator(mode="after")
    def bounds(self):
        if self.gap_max < self.gap_min:
            raise ValueError("Gap bounds are reversed")
        return self


def query(sql, params):
    path = database()
    if not path:
        raise HTTPException(503, "The full Alexandria index is not mounted")
    try:
        with closing(connect_index(path)) as db:
            deadline = time.monotonic() + 5
            db.set_progress_handler(lambda: int(time.monotonic() > deadline), 10000)
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(sql, params)]
    except sqlite3.Error as exc:
        raise HTTPException(
            503, "Index unavailable or query too broad. Narrow the search."
        ) from exc


def sourced_rows(sql, params):
    """Keep the mounted index's own shard provenance on each exported calculation."""
    rows = query(sql, params)
    positions = set()
    identifiers = set()
    for row in rows:
        total = row.pop("source_count")
        if (
            not isinstance(row["file"], str)
            or not row["file"]
            or not isinstance(row["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", row["sha256"])
            or type(row["shard"]) is not int
            or row["shard"] < 0
            or type(total) is not int
            or type(row["ordinal"]) is not int
            or not 0 <= row["ordinal"] < total
        ):
            raise HTTPException(503, "Incomplete Alexandria source metadata")
        location = row["shard"], row["ordinal"]
        if (
            not isinstance(row["id"], str)
            or not row["id"]
            or row["id"] in identifiers
            or location in positions
        ):
            raise HTTPException(503, "Ambiguous Alexandria calculation or source position")
        identifiers.add(row["id"])
        positions.add(location)
        # Missing values in the original release are legitimate. Non-numeric
        # or infinite data must not reach JSON serialization or a Studio fit.
        for field in ("gap", "direct", "hull", "formation", "volume"):
            v = row.get(field)
            if v is not None and (type(v) not in (float, int) or not math.isfinite(v)):
                raise HTTPException(503, "Invalid Alexandria numeric value")
    return rows


@router.post("/screen")
def screen(body: Screen):
    """Return a page of PBE calculations under explicit physical bounds."""
    sql = """SELECT m.id,formula,composition,system,sg,gap,direct,hull,formation,m.shard,ordinal,
                  s.file,s.sha256,s.rows AS source_count
           FROM material m LEFT JOIN source s ON s.shard=m.shard
           WHERE gap BETWEEN ? AND ? AND hull BETWEEN 0 AND ?
           AND direct >= gap AND direct <= gap + ? + 1e-10"""
    args = [body.gap_min, body.gap_max, body.max_hull, body.direct_margin]
    if body.element:
        sql += " AND instr('-'||system||'-','-'||?||'-')>0"
        args.append(body.element)
    if body.space_group:
        sql += " AND sg=?"
        args.append(body.space_group)
    sql += " ORDER BY gap,hull,direct,m.rowid LIMIT ? OFFSET ?"
    rows = sourced_rows(sql, (*args, body.limit + 1, body.offset))
    return {"rows": rows[: body.limit], "more": len(rows) > body.limit, "query": body.model_dump()}


@router.get("/record/{material_id}")
def record(material_id: str):
    if len(material_id) > 40:
        raise HTTPException(422, "Invalid identifier")
    matches = sourced_rows(
        """SELECT m.*,s.file,s.sha256,s.rows AS source_count FROM material m LEFT JOIN source s
                    ON m.shard=s.shard WHERE id=?""",
        (material_id,),
    )
    if not matches:
        raise HTTPException(404, "Unknown Alexandria ID")
    return matches[0]


@router.get("/record/{material_id}/family")
def family(material_id: str):
    """Retrieve every calculation of the same reduced composition, across space groups."""
    if len(material_id) > 40:
        raise HTTPException(422, "Invalid identifier")
    rows = sourced_rows(
        """SELECT m.id,composition,sg,gap,direct,hull,formation,m.shard,ordinal,
                  s.file,s.sha256,s.rows AS source_count
           FROM material m LEFT JOIN source s ON s.shard=m.shard
           WHERE composition=(SELECT composition FROM material WHERE id=?)
           ORDER BY formation IS NULL,formation,id LIMIT 4097""",
        (material_id,),
    )
    if not rows:
        raise HTTPException(404, "No composition for that Alexandria ID")
    if len(rows) > 4096:
        raise HTTPException(413, "Too many calculations for a complete comparison")
    return {"composition": rows[0]["composition"], "rows": rows}
