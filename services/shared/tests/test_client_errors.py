"""Test the /api/v1/client-errors sink (Session 7.2).

Direct handler tests — we avoid spinning up a full ASGI app because
this dev env has a fastapi/starlette version mismatch that breaks
middleware. The container's pinned deps work fine; this lets the test
run anywhere.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_REPO = Path(__file__).resolve().parents[3]
_ANALYSIS = _REPO / "services" / "analysis"
for path in (_REPO, _ANALYSIS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


@pytest.fixture
def handler():
    from app.routers.client_errors import submit_client_error  # type: ignore[import-not-found]

    return submit_client_error


@pytest.fixture
def report_class():
    from app.routers.client_errors import ClientErrorReport  # type: ignore[import-not-found]

    return ClientErrorReport


def _request(host: str = "1.2.3.4"):
    """Minimal duck-typed Request — only the .client attribute is read."""
    req = MagicMock()
    req.client.host = host
    return req


@pytest.mark.asyncio
async def test_minimal_report_logs_warning(handler, report_class, caplog):
    caplog.set_level(logging.WARNING, logger="app.routers.client_errors")
    report = report_class(message="boom", source="ErrorBoundary")
    response = await handler(report, _request())

    assert response.status_code == 204
    records = [r for r in caplog.records if r.name == "app.routers.client_errors"]
    assert len(records) == 1
    assert records[0].getMessage() == "client_error"
    payload = records[0].__dict__["client_error"]
    assert payload["message"] == "boom"
    assert payload["source"] == "ErrorBoundary"
    assert payload["client_ip"] == "1.2.3.4"


@pytest.mark.asyncio
async def test_camelcase_aliases_round_trip(report_class):
    report = report_class.model_validate(
        {
            "message": "fetch failed",
            "componentStack": "  in Foo\n  in Bar",
            "userAgent": "Mozilla/5.0 ...",
            "url": "https://app.example.com/dashboard",
            "source": "queryClient:Network request failed",
            "timestamp": "2026-05-11T13:00:00.000Z",
        }
    )
    assert report.component_stack == "  in Foo\n  in Bar"
    assert report.user_agent == "Mozilla/5.0 ..."
    assert report.url == "https://app.example.com/dashboard"


@pytest.mark.asyncio
async def test_extra_fields_tolerated(report_class):
    # Future frontend may add fields; the schema must not reject them.
    report = report_class.model_validate(
        {"message": "boom", "future_field": "v", "nested": {"a": 1}}
    )
    assert report.message == "boom"


@pytest.mark.asyncio
async def test_missing_message_rejected(report_class):
    with pytest.raises(Exception):  # pydantic.ValidationError varies by version
        report_class.model_validate({"source": "x"})


@pytest.mark.asyncio
async def test_optional_fields_default_to_none(handler, report_class, caplog):
    caplog.set_level(logging.WARNING, logger="app.routers.client_errors")
    report = report_class(message="boom")
    await handler(report, _request())

    records = [r for r in caplog.records if r.name == "app.routers.client_errors"]
    payload = records[0].__dict__["client_error"]
    assert payload["source"] == "unknown"
    assert payload["url"] is None
    assert "stack" not in payload  # only present when supplied
    assert "component_stack" not in payload


@pytest.mark.asyncio
async def test_handler_tolerates_no_client(handler, report_class):
    """request.client is None when called via an in-process test client."""
    req = MagicMock()
    req.client = None
    report = report_class(message="boom")
    response = await handler(report, req)
    assert response.status_code == 204
