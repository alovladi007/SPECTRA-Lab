"""Pytest bootstrap for process_control soak tests.

Same sys.path bootstrap as ../integration/conftest.py: process_control
uses `from app.X` imports, so services/process_control must be on
sys.path before any test module imports. This used to be a hardcoded
absolute path inside each soak test file, which broke the moment the
repo moved.
"""

import sys
from pathlib import Path

_PC_ROOT = Path(__file__).resolve().parents[2]  # services/process_control/
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))
