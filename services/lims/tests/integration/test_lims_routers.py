"""Integration tests for LIMS resource routers.

These tests validate the four routers wired in Session 2.1:
    /api/samples, /api/recipes, /api/sops, /api/eln

Each test stands up the LIMS FastAPI app against an in-memory SQLite
session (via the shared conftest fixtures), authenticates as a real DB
user with a JWT token, and exercises the happy-path of one endpoint.

The fixtures used here come from services/shared/tests/conftest.py:
    - db_session, org1, org2
    - engineer_user, engineer_token
    - pi_user, pi_token, admin_user, admin_token, viewer_user, viewer_token

The PG-specific column types (JSONB, UUID, ARRAY) are wrapped by the
JSONBCompat / UUIDCompat / ArrayCompat TypeDecorators in
services/shared/db/types.py (Session 2.1b), so SQLite can host the
schema for in-memory tests.

All 10 tests are expected to pass after Session 2.1c, which reconciled
the routers with the shared DB model schema (the routers were authored
against a planned schema; the models are the source of truth).
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


# ----------------------------------------------------------------------------
# Samples
# ----------------------------------------------------------------------------


class TestSamplesRouter:
    """Happy paths and key edge cases for /api/samples."""

    def test_create_and_list_sample(self, lims_client, auth_header, engineer_user, engineer_token):
        """An engineer can create a sample and see it in the list."""
        response = lims_client.post(
            "/api/samples/",
            json={
                "name": "Wafer-001",
                "material_type": "Si",
                "lot_code": "LOT-A",
                "barcode": "BC-001",
                "location": "Shelf-A",
            },
            headers=auth_header(engineer_token),
        )
        assert response.status_code == 201, response.text
        sample = response.json()
        assert sample["name"] == "Wafer-001"
        assert sample["organization_id"] == str(engineer_user.organization_id)
        assert sample["is_deleted"] is False

        # Listing returns the new sample
        list_response = lims_client.get("/api/samples/", headers=auth_header(engineer_token))
        assert list_response.status_code == 200
        ids = [s["id"] for s in list_response.json()]
        assert sample["id"] in ids

    def test_unauthenticated_request_rejected(self, lims_client):
        """Listing samples without a Bearer token returns 401."""
        response = lims_client.get("/api/samples/")
        assert response.status_code == 401


# ----------------------------------------------------------------------------
# Recipes (incl. approval workflow)
# ----------------------------------------------------------------------------


class TestRecipesRouter:
    """Happy paths for /api/recipes and the approval workflow."""

    def test_create_recipe_starts_in_draft(self, lims_client, auth_header, engineer_token):
        """A fresh recipe is created with status=draft.

        Method name and arbitrary measurement parameters are stored
        inside the JSON `params` blob — there's no top-level method
        column on the model.
        """
        response = lims_client.post(
            "/api/recipes/",
            json={
                "name": "CVD-Si3N4-Std",
                "version": "1.0",
                "params": {
                    "method": "PECVD",
                    "description": "Standard nitride deposition",
                    "temp_C": 300,
                    "pressure_torr": 1.0,
                },
            },
            headers=auth_header(engineer_token),
        )
        assert response.status_code == 201, response.text
        recipe = response.json()
        assert recipe["status"] == "draft"
        assert recipe["params"]["method"] == "PECVD"

    def test_approval_workflow_engineer_then_pi(
        self, lims_client, auth_header, engineer_token, pi_token
    ):
        """Engineer creates -> requests approval -> PI approves.

        The recipe stays in DRAFT while approval is pending; an open
        RecipeApproval row (state=PENDING) carries the "awaiting
        approval" semantics. Approval flips both: the approval row to
        APPROVED, and the recipe's own status to APPROVED.
        """
        create_resp = lims_client.post(
            "/api/recipes/",
            json={
                "name": "Etch-A",
                "version": "1.0",
                "params": {"method": "RIE", "power_W": 200},
            },
            headers=auth_header(engineer_token),
        )
        recipe_id = create_resp.json()["id"]

        # Engineer opens a pending approval row.
        req_resp = lims_client.post(
            f"/api/recipes/{recipe_id}/request-approval",
            headers=auth_header(engineer_token),
        )
        assert req_resp.status_code == 201, req_resp.text
        assert req_resp.json()["state"] == "pending"

        # Recipe is still in DRAFT until a PI/admin acts on the approval.
        get_after_request = lims_client.get(
            f"/api/recipes/{recipe_id}", headers=auth_header(engineer_token)
        )
        assert get_after_request.json()["status"] == "draft"

        # PI approves.
        approve_resp = lims_client.post(
            f"/api/recipes/{recipe_id}/approve",
            json={"comment": "LGTM"},
            headers=auth_header(pi_token),
        )
        assert approve_resp.status_code == 201, approve_resp.text
        approval = approve_resp.json()
        assert approval["state"] == "approved"
        assert approval["comment"] == "LGTM"

        # Recipe flips to APPROVED.
        get_resp = lims_client.get(f"/api/recipes/{recipe_id}", headers=auth_header(engineer_token))
        assert get_resp.json()["status"] == "approved"

    def test_engineer_cannot_approve(self, lims_client, auth_header, engineer_token):
        """Engineers can request approval but cannot perform it themselves."""
        create_resp = lims_client.post(
            "/api/recipes/",
            json={"name": "X", "version": "1.0", "params": {}},
            headers=auth_header(engineer_token),
        )
        recipe_id = create_resp.json()["id"]

        lims_client.post(
            f"/api/recipes/{recipe_id}/request-approval",
            headers=auth_header(engineer_token),
        )

        # Engineer attempts to approve their own recipe — 403.
        approve_resp = lims_client.post(
            f"/api/recipes/{recipe_id}/approve",
            json={"comment": "self-approve attempt"},
            headers=auth_header(engineer_token),
        )
        assert approve_resp.status_code == 403


# ----------------------------------------------------------------------------
# SOPs
# ----------------------------------------------------------------------------


class TestSopsRouter:
    """Happy paths for /api/sops."""

    def test_create_and_get_sop(self, lims_client, auth_header, engineer_token, engineer_user):
        """An engineer can create an SOP and retrieve it by ID."""
        create_resp = lims_client.post(
            "/api/sops/",
            json={
                "number": "SOP-CVD-001",
                "title": "Standard CVD Operating Procedure",
                "version": "2.0",
                "body_md_uri": "s3://sops/cvd-001-v2.md",
                "hazard_level": "medium",
            },
            headers=auth_header(engineer_token),
        )
        assert create_resp.status_code == 201, create_resp.text
        sop = create_resp.json()
        assert sop["number"] == "SOP-CVD-001"
        assert sop["organization_id"] == str(engineer_user.organization_id)

        get_resp = lims_client.get(f"/api/sops/{sop['id']}", headers=auth_header(engineer_token))
        assert get_resp.status_code == 200
        assert get_resp.json()["version"] == "2.0"


# ----------------------------------------------------------------------------
# ELN
# ----------------------------------------------------------------------------


class TestElnRouter:
    """Happy paths for /api/eln (electronic lab notebook)."""

    def test_create_and_sign_entry(self, lims_client, auth_header, engineer_token):
        """Author creates an ELN entry with linked entities, then signs it.

        `linked_entities` is a free-form JSON dict. Convention is to
        organize it as {"runs": [...], "samples": [...], "tags": [...]}
        but the schema doesn't enforce structure.
        """
        create_resp = lims_client.post(
            "/api/eln/",
            json={
                "title": "Run #42 observations",
                "body_markdown": "# Notes\n\nWafer 7 showed 12% yield drop.",
                "linked_entities": {"tags": ["yield", "investigation"]},
            },
            headers=auth_header(engineer_token),
        )
        assert create_resp.status_code == 201, create_resp.text
        entry = create_resp.json()
        assert entry["title"] == "Run #42 observations"
        assert entry["signed"] is False
        assert entry["linked_entities"]["tags"] == ["yield", "investigation"]

        # Sign it (default method=password; signature_blob_uri auto-set
        # to the body's content hash if not provided).
        sign_resp = lims_client.post(
            f"/api/eln/{entry['id']}/sign",
            json={"method": "password"},
            headers=auth_header(engineer_token),
        )
        assert sign_resp.status_code == 201, sign_resp.text
        signature = sign_resp.json()
        assert signature["entry_id"] == entry["id"]
        assert signature["method"] == "password"
        assert signature["signature_blob_uri"].startswith("sha256:")

        # Entry now reads as signed.
        get_resp = lims_client.get(f"/api/eln/{entry['id']}", headers=auth_header(engineer_token))
        body = get_resp.json()
        assert body["signed"] is True
        assert body["signed_at"] is not None

    def test_double_sign_rejected(self, lims_client, auth_header, engineer_token):
        """Signing an already-signed entry returns 400."""
        create_resp = lims_client.post(
            "/api/eln/",
            json={"title": "x", "body_markdown": "y"},
            headers=auth_header(engineer_token),
        )
        entry_id = create_resp.json()["id"]
        lims_client.post(
            f"/api/eln/{entry_id}/sign",
            json={"method": "password"},
            headers=auth_header(engineer_token),
        )
        second = lims_client.post(
            f"/api/eln/{entry_id}/sign",
            json={"method": "password"},
            headers=auth_header(engineer_token),
        )
        assert second.status_code == 400

    def test_viewer_cannot_sign_entry(self, lims_client, auth_header, engineer_token, viewer_token):
        """A VIEWER must never e-sign: signing is engineer/pi/admin only (403)."""
        create_resp = lims_client.post(
            "/api/eln/",
            json={"title": "RBAC probe", "body_markdown": "viewer must not sign this"},
            headers=auth_header(engineer_token),
        )
        assert create_resp.status_code == 201, create_resp.text
        entry_id = create_resp.json()["id"]

        sign_resp = lims_client.post(
            f"/api/eln/{entry_id}/sign",
            json={"method": "password"},
            headers=auth_header(viewer_token),
        )
        assert sign_resp.status_code == 403, sign_resp.text

        # The entry remains unsigned (viewers keep read access).
        get_resp = lims_client.get(f"/api/eln/{entry_id}", headers=auth_header(viewer_token))
        assert get_resp.status_code == 200, get_resp.text
        assert get_resp.json()["signed"] is False

    def test_viewer_cannot_create_entry(self, lims_client, auth_header, viewer_token):
        """ELN authorship is engineer+ as well — a viewer POST is 403."""
        resp = lims_client.post(
            "/api/eln/",
            json={"title": "nope", "body_markdown": "viewer-authored"},
            headers=auth_header(viewer_token),
        )
        assert resp.status_code == 403, resp.text


# ----------------------------------------------------------------------------
# Cross-cutting: health and auth scaffolding
# ----------------------------------------------------------------------------


def test_health_endpoint_unauthenticated(lims_client):
    """/health is unauthenticated and returns service identity."""
    response = lims_client.get("/health")
    assert response.status_code == 200
    assert response.json()["service"] == "lims"


def test_root_lists_wired_endpoints(lims_client):
    """Root endpoint advertises all four resource routers."""
    response = lims_client.get("/")
    assert response.status_code == 200
    body = response.json()
    endpoints = body["endpoints"]
    assert any(p == "/api/samples" for p in endpoints)
    assert any(p == "/api/recipes" for p in endpoints)
    assert any(p == "/api/sops" for p in endpoints)
    assert any(p == "/api/eln" for p in endpoints)
