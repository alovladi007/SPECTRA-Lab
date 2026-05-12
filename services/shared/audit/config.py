"""Audit-logging configuration — which tables get audited.

For compliance work (21 CFR Part 11, IATF 16949) we want row-level
audit on tables that hold operator decisions, recipe state, and
regulated records. We do NOT want per-row audit on high-frequency
telemetry / SPC-point tables — those produce millions of writes per
day and would drown out the audit log without adding compliance
value. Telemetry has its own retention story (see Phase 6.2 retention
sweep + the upcoming TimescaleDB move).

The list below is the closed set of tables we deliberately exclude.
Everything else is audited by default. New tables get auto-audited
unless explicitly added here, which is the right default for
compliance — opt-out, not opt-in.
"""

from __future__ import annotations

EXCLUDED_TABLES: frozenset[str] = frozenset(
    {
        # Never audit the audit log itself (would recurse infinitely
        # without the listener's recursion guard — but the listener
        # also checks this set as a belt-and-braces measure).
        "audit_logs",
        # High-frequency telemetry. Real-time tool sensor data;
        # per-row audit would multiply DB write load 2× with no
        # compliance value.
        "cvd_telemetry",
        "diffusion_telemetry",
        "oxidation_telemetry",
        "implant_telemetry",
        "rtp_telemetry",
        # SPC measurement points — also high-frequency. The control
        # *limits* and *alerts* on the parent series ARE audited
        # (they're decisions, not raw measurements); only the raw
        # points are excluded.
        "cvd_spc_points",
        "diffusion_spc_points",
        # Implant dose profiles — per-wafer scan trace, similar shape
        # to telemetry.
        "implant_dose_profiles",
        # RTP thermal profiles — same.
        "rtp_profiles",
    }
)
