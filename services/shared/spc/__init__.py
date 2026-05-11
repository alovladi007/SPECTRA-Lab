"""Shared SPC (Statistical Process Control) primitives.

This module provides the foundational SPC engine used by PVD/CMP analytics.
Other SPC implementations exist in services/analysis (control/, methods/spc/,
routers/spc.py) and services/process_control/app/spc/. Consolidation of those
into this module is planned in Session 2.2 of docs/BUILD_PLAN.md.
"""

from services.shared.spc.engine import SPCEngine, SPCLimits, SPCViolation

__all__ = ["SPCEngine", "SPCLimits", "SPCViolation"]
