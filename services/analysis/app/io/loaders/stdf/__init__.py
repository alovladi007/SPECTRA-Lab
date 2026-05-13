"""STDF V4 (Standard Test Data Format) parser + writer.

STDF is the binary format every modern ATE (Automatic Test Equipment)
emits — Teradyne J750/UltraFLEX, Advantest V93000, Cohu DiamondX, etc.
Every fab reliability engineer reads STDF files: yield by lot, bin
distributions, parametric Cpk, Weibull/Arrhenius fits to wafer-level
reliability test data. Without STDF ingestion, the platform can't
touch production data.

This module provides:

  - `STDFReader(path)` — open + stream records from a .stdf file
  - `parse_records(bytes)` — same generator over in-memory bytes
  - Record dataclasses: FAR, MIR, PIR, PRR, PTR + `UnknownRecord`
    for record types the parser doesn't yet handle (consumer can
    log / skip / re-parse with a fuller library)
  - `write_records(records)` — minimal encoder for test fixtures
    (and as a sanity-check that the parser is correct: write →
    parse should be a fixed point)

Records supported in this PR
----------------------------
- FAR (File Attributes) — file header, byte order
- MIR (Master Information) — lot / tester / job metadata
- PIR (Part Information) — DUT start
- PRR (Part Results) — DUT end with bin + pass/fail + X/Y wafer coords
- PTR (Parametric Test) — single-value parametric measurements with
  optional limits + units

Together this set computes:
  - Yield by lot / wafer / bin
  - Pass/fail rates
  - Parametric distributions (Cpk, histograms)
  - Wafer maps from X/Y coords

The full STDF V4 spec has ~20 record types — the long tail (PCR, HBR,
SBR, PMR, WCR, MRR, ATR, TSR, MPR, FTR, ...) is parseable as `UnknownRecord`
so files with mixed sets don't fail to read; explicit support extends
naturally as use cases need them.

What's NOT in this PR
---------------------
- Gzipped .stdf.gz files (common; trivial follow-up — wrap the
  file open in gzip.open())
- BCD-encoded datetimes (deprecated)
- Vector arrays (kxTYPE) — needed for MPR/FTR records
- Network-streaming source (e.g. STDF over TCP from a live tester)
"""

from .parser import STDFParseError, STDFReader, parse_records
from .records import (
    FAR,
    MIR,
    PIR,
    PRR,
    PTR,
    RecordHeader,
    UnknownRecord,
)
from .summary import (
    ParametricSummary,
    WaferMap,
    WaferMapEntry,
    YieldSummary,
    build_wafer_map,
    compute_parametric_summary,
    compute_yield_summary,
)
from .writer import write_records

__all__ = [
    "FAR",
    "MIR",
    "PIR",
    "PRR",
    "PTR",
    "ParametricSummary",
    "RecordHeader",
    "STDFParseError",
    "STDFReader",
    "UnknownRecord",
    "WaferMap",
    "WaferMapEntry",
    "YieldSummary",
    "build_wafer_map",
    "compute_parametric_summary",
    "compute_yield_summary",
    "parse_records",
    "write_records",
]
