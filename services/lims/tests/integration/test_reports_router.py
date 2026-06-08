"""Integration tests for the LIMS on-demand report generator (/api/reports).

The report engine (services/lims/app/api/reports.py) reads the caller's
org-scoped data and streams back a real PDF (reportlab) or CSV file. These
tests stand up the LIMS app against the in-memory SQLite session (shared
conftest fixtures), authenticate as a real DB user, and exercise:

  - the report catalog (/api/reports/types)
  - CSV generation actually containing the org's live data
  - PDF generation producing a valid %PDF document
  - org-scoped honest-empty output (header row, no fabricated rows)
  - input validation (unknown type / unsupported format / bad date)
  - auth enforcement

reportlab is pinned in the root requirements.txt, so the PDF path is
exercised for real in CI (no 503 fallback expected).
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


class TestReportTypes:
    def test_list_report_types(self, lims_client, auth_header, engineer_token):
        """The catalog advertises the three report types, each in PDF + CSV."""
        resp = lims_client.get("/api/reports/types", headers=auth_header(engineer_token))
        assert resp.status_code == 200, resp.text
        types = resp.json()
        keys = {t["key"] for t in types}
        assert keys == {"sample_inventory", "chain_of_custody", "compliance"}
        for t in types:
            assert set(t["formats"]) == {"pdf", "csv"}
            assert t["label"] and t["description"]

    def test_types_requires_auth(self, lims_client):
        """The catalog endpoint is authenticated."""
        resp = lims_client.get("/api/reports/types")
        assert resp.status_code == 401


class TestGenerateReport:
    def _make_sample(self, lims_client, auth_header, token, name="Wafer-RPT-1"):
        resp = lims_client.post(
            "/api/samples/",
            json={"name": name, "material_type": "Si", "lot_code": "LOT-RPT"},
            headers=auth_header(token),
        )
        assert resp.status_code == 201, resp.text
        return resp.json()

    def test_sample_inventory_csv_contains_live_data(
        self, lims_client, auth_header, engineer_token
    ):
        """A CSV sample-inventory report contains the row we just created."""
        self._make_sample(lims_client, auth_header, engineer_token, name="Wafer-CSV-1")
        resp = lims_client.post(
            "/api/reports/generate",
            json={"report_type": "sample_inventory", "format": "csv"},
            headers=auth_header(engineer_token),
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("text/csv")
        assert "attachment" in resp.headers.get("content-disposition", "")
        assert "sample_inventory_" in resp.headers.get("content-disposition", "")
        body = resp.text
        # Header row + the live sample we created.
        assert "Name,Material Type,Lot Code,Barcode,Location,Created" in body
        assert "Wafer-CSV-1" in body

    def test_sample_inventory_pdf_is_valid_pdf(self, lims_client, auth_header, engineer_token):
        """A PDF sample-inventory report is a real (non-empty) PDF document."""
        self._make_sample(lims_client, auth_header, engineer_token, name="Wafer-PDF-1")
        resp = lims_client.post(
            "/api/reports/generate",
            json={"report_type": "sample_inventory", "format": "pdf"},
            headers=auth_header(engineer_token),
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"] == "application/pdf"
        assert resp.content[:5] == b"%PDF-"
        assert len(resp.content) > 500  # a real document, not a stub

    def test_compliance_csv_is_org_scoped_and_honest_empty(
        self, lims_client, auth_header, engineer_token
    ):
        """A fresh org has no signatures: the report is a header row, not fakes."""
        resp = lims_client.post(
            "/api/reports/generate",
            json={"report_type": "compliance", "format": "csv"},
            headers=auth_header(engineer_token),
        )
        assert resp.status_code == 200, resp.text
        lines = [ln for ln in resp.text.splitlines() if ln.strip()]
        assert lines[0] == "Entry,Signer,Method,Signed At"
        # No fabricated data rows.
        assert len(lines) == 1

    def test_chain_of_custody_pdf(self, lims_client, auth_header, engineer_token):
        """Custody report renders even with no events (valid empty-state PDF)."""
        resp = lims_client.post(
            "/api/reports/generate",
            json={"report_type": "chain_of_custody", "format": "pdf"},
            headers=auth_header(engineer_token),
        )
        assert resp.status_code == 200, resp.text
        assert resp.content[:5] == b"%PDF-"


class TestReportValidation:
    def test_unknown_report_type_400(self, lims_client, auth_header, engineer_token):
        resp = lims_client.post(
            "/api/reports/generate",
            json={"report_type": "does_not_exist", "format": "csv"},
            headers=auth_header(engineer_token),
        )
        assert resp.status_code == 400

    def test_unsupported_format_400(self, lims_client, auth_header, engineer_token):
        resp = lims_client.post(
            "/api/reports/generate",
            json={"report_type": "compliance", "format": "xml"},
            headers=auth_header(engineer_token),
        )
        assert resp.status_code == 400

    def test_invalid_date_400(self, lims_client, auth_header, engineer_token):
        resp = lims_client.post(
            "/api/reports/generate",
            json={"report_type": "compliance", "format": "csv", "date_from": "2024-13-99"},
            headers=auth_header(engineer_token),
        )
        assert resp.status_code == 400

    def test_generate_requires_auth(self, lims_client):
        resp = lims_client.post(
            "/api/reports/generate",
            json={"report_type": "compliance", "format": "csv"},
        )
        assert resp.status_code == 401


class TestReportOrgIsolation:
    def test_other_org_samples_excluded(
        self, lims_client, auth_header, engineer_token, org2_engineer
    ):
        """A report for org1 must not contain org2's samples.

        org2_engineer registers a sample in org2; an org1 report must not see it.
        """
        from services.shared.auth.jwt import create_token_pair

        # Create a sample as org1's engineer.
        lims_client.post(
            "/api/samples/",
            json={"name": "Org1-Only-Sample"},
            headers=auth_header(engineer_token),
        )
        # Create a sample as org2's engineer.
        org2_token = create_token_pair(
            user_id=str(org2_engineer.id),
            org_id=str(org2_engineer.organization_id),
            role=org2_engineer.role.value,
            email=org2_engineer.email,
        )
        lims_client.post(
            "/api/samples/",
            json={"name": "Org2-Secret-Sample"},
            headers=auth_header(org2_token),
        )

        resp = lims_client.post(
            "/api/reports/generate",
            json={"report_type": "sample_inventory", "format": "csv"},
            headers=auth_header(engineer_token),
        )
        assert resp.status_code == 200, resp.text
        body = resp.text
        assert "Org1-Only-Sample" in body
        assert "Org2-Secret-Sample" not in body
