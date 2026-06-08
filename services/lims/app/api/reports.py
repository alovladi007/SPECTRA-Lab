"""On-demand LIMS report generation.

Synchronous report engine: the caller picks a report type, output format, and an
optional date range; the endpoint reads the caller's org-scoped data from the
existing tables and streams back a real PDF (reportlab) or CSV file. There is no
job queue and nothing is persisted — the report IS the live data at request time,
so there are no fabricated "pending/generating/failed" states.

Report types (all org-scoped):
  - sample_inventory : the Sample table (filtered by created_at).
  - chain_of_custody : CustodyEvent joined to the sample name (filtered by created_at).
  - compliance       : the Signature ledger joined to signer + entry (filtered by signed_at).
"""

import csv
import io
from datetime import datetime, time, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from services.shared.db.deps import get_current_user, get_db
from services.shared.db.models import CustodyEvent, Sample, Signature, User

router = APIRouter(prefix="/api/reports", tags=["reports"])


# --------------------------------------------------------------------------- #
# Report catalog                                                              #
# --------------------------------------------------------------------------- #

# key -> (label, description, the model field the date range filters on)
REPORT_TYPES = {
    "sample_inventory": {
        "label": "Sample Inventory",
        "description": "All samples registered in your organization, with material, lot, barcode and location.",
        "date_field": "created_at",
    },
    "chain_of_custody": {
        "label": "Chain of Custody",
        "description": "Every recorded sample custody transfer (from/to, location, note, timestamp).",
        "date_field": "created_at",
    },
    "compliance": {
        "label": "Compliance (E-Signatures)",
        "description": "The 21 CFR Part 11 e-signature ledger: signed entries, signers, method and time.",
        "date_field": "signed_at",
    },
}

SUPPORTED_FORMATS = ("pdf", "csv")


class ReportType(BaseModel):
    key: str
    label: str
    description: str
    formats: List[str]


class GenerateReportRequest(BaseModel):
    report_type: str
    format: str = "pdf"
    date_from: Optional[str] = None  # YYYY-MM-DD (inclusive, start of day)
    date_to: Optional[str] = None  # YYYY-MM-DD (inclusive, end of day)


@router.get("/types", response_model=List[ReportType])
def list_report_types(current_user: User = Depends(get_current_user)):
    """List the report types this service can generate."""
    return [
        ReportType(
            key=key,
            label=meta["label"],
            description=meta["description"],
            formats=list(SUPPORTED_FORMATS),
        )
        for key, meta in REPORT_TYPES.items()
    ]


# --------------------------------------------------------------------------- #
# Date helpers                                                                #
# --------------------------------------------------------------------------- #


def _parse_date(value: Optional[str], end_of_day: bool) -> Optional[datetime]:
    """Parse a YYYY-MM-DD string into a tz-aware UTC datetime, or None."""
    if not value:
        return None
    try:
        d = datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid date '{value}', expected YYYY-MM-DD")
    t = time.max if end_of_day else time.min
    return datetime.combine(d, t, tzinfo=timezone.utc)


# --------------------------------------------------------------------------- #
# Row builders — each returns (columns, rows) of real org-scoped data         #
# --------------------------------------------------------------------------- #


def _rows_sample_inventory(db, org_id, dt_from, dt_to):
    q = db.query(Sample).filter(Sample.organization_id == org_id)
    if dt_from:
        q = q.filter(Sample.created_at >= dt_from)
    if dt_to:
        q = q.filter(Sample.created_at <= dt_to)
    samples = q.order_by(Sample.created_at.desc()).all()
    columns = ["Name", "Material Type", "Lot Code", "Barcode", "Location", "Created"]
    rows = [
        [
            s.name or "",
            s.material_type or "",
            s.lot_code or "",
            s.barcode or "",
            s.location or "",
            s.created_at.isoformat() if s.created_at else "",
        ]
        for s in samples
    ]
    return columns, rows


def _rows_chain_of_custody(db, org_id, dt_from, dt_to):
    q = db.query(CustodyEvent).filter(CustodyEvent.organization_id == org_id)
    if dt_from:
        q = q.filter(CustodyEvent.created_at >= dt_from)
    if dt_to:
        q = q.filter(CustodyEvent.created_at <= dt_to)
    events = q.order_by(CustodyEvent.created_at.desc()).all()
    columns = ["Sample", "From", "To", "Location", "Note", "Timestamp"]
    rows = [
        [
            (e.sample.name if e.sample else str(e.sample_id)),
            e.from_user or "",
            e.to_user or "",
            e.location or "",
            e.note or "",
            e.created_at.isoformat() if e.created_at else "",
        ]
        for e in events
    ]
    return columns, rows


def _rows_compliance(db, org_id, dt_from, dt_to):
    q = db.query(Signature).filter(Signature.organization_id == org_id)
    if dt_from:
        q = q.filter(Signature.signed_at >= dt_from)
    if dt_to:
        q = q.filter(Signature.signed_at <= dt_to)
    sigs = q.order_by(Signature.signed_at.desc()).all()
    columns = ["Entry", "Signer", "Method", "Signed At"]
    rows = [
        [
            (s.entry.title if s.entry else str(s.entry_id)),
            (s.signer.name if s.signer else str(s.signer_id)),
            s.method or "",
            s.signed_at.isoformat() if s.signed_at else "",
        ]
        for s in sigs
    ]
    return columns, rows


_ROW_BUILDERS = {
    "sample_inventory": _rows_sample_inventory,
    "chain_of_custody": _rows_chain_of_custody,
    "compliance": _rows_compliance,
}


# --------------------------------------------------------------------------- #
# Renderers                                                                   #
# --------------------------------------------------------------------------- #


def _render_csv(columns, rows) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(columns)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _render_pdf(title, subtitle, columns, rows) -> bytes:
    # Imported lazily so the module loads even if reportlab is absent; the
    # endpoint surfaces a clean 503 instead of a hard import error.
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=landscape(letter),
        leftMargin=0.5 * inch,
        rightMargin=0.5 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=title,
    )
    styles = getSampleStyleSheet()
    story = [
        Paragraph(title, styles["Title"]),
        Paragraph(subtitle, styles["Normal"]),
        Spacer(1, 0.25 * inch),
    ]

    if not rows:
        story.append(Paragraph("No records match the selected criteria.", styles["Italic"]))
    else:
        # Truncate long cells so the table stays on the page.
        def _clip(v):
            v = str(v)
            return v if len(v) <= 48 else v[:45] + "…"

        table_data = [columns] + [[_clip(c) for c in row] for row in rows]
        table = Table(table_data, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0e7490")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#f1f5f9")],
                    ),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        story.append(table)

    doc.build(story)
    return buf.getvalue()


@router.post("/generate")
def generate_report(
    body: GenerateReportRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Generate and stream a report file built from the caller's org-scoped data."""
    report_type = body.report_type
    fmt = (body.format or "pdf").lower()

    if report_type not in REPORT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unknown report_type '{report_type}'")
    if fmt not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{fmt}', expected one of {SUPPORTED_FORMATS}",
        )

    dt_from = _parse_date(body.date_from, end_of_day=False)
    dt_to = _parse_date(body.date_to, end_of_day=True)

    columns, rows = _ROW_BUILDERS[report_type](db, current_user.organization_id, dt_from, dt_to)

    meta = REPORT_TYPES[report_type]
    generated_at = datetime.now(timezone.utc)
    stamp = generated_at.strftime("%Y%m%d")
    filename = f"{report_type}_{stamp}.{fmt}"

    if fmt == "csv":
        content = _render_csv(columns, rows)
        media_type = "text/csv"
    else:
        rng = ""
        if body.date_from or body.date_to:
            rng = f" | Range: {body.date_from or 'start'} – {body.date_to or 'now'}"
        subtitle = (
            f"Generated {generated_at.strftime('%Y-%m-%d %H:%M UTC')} | "
            f"{len(rows)} record(s){rng}"
        )
        try:
            content = _render_pdf(meta["label"], subtitle, columns, rows)
        except ImportError:
            raise HTTPException(
                status_code=503, detail="PDF rendering unavailable (reportlab not installed)"
            )
        media_type = "application/pdf"

    return StreamingResponse(
        io.BytesIO(content),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
