"""Integration tests for the LIMS user-directory and e-signature ledger
endpoints (/api/users, /api/signatures).

Both read-only, org-scoped endpoints shipped in #95 (replacing mock UI for the
System → Users & Roles and LIMS → E-Signatures pages) with no automated tests.
These stand up the LIMS app against the in-memory SQLite session (shared
conftest fixtures) and exercise:

  - /api/users   : lists the caller's org directory, org-scoped, auth-gated
  - /api/signatures : lists the 21 CFR Part 11 ledger with the signer name and
    signed entry title joined in; honest-empty before any signing; org-scoped
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


def _sign_an_entry(lims_client, auth_header, token, title="Signed Entry"):
    """Create an ELN entry and sign it; return (entry, signature) JSON."""
    create = lims_client.post(
        "/api/eln/",
        json={"title": title, "body_markdown": "# body\n\ncontent"},
        headers=auth_header(token),
    )
    assert create.status_code == 201, create.text
    entry = create.json()
    sign = lims_client.post(
        f"/api/eln/{entry['id']}/sign",
        json={"method": "password"},
        headers=auth_header(token),
    )
    assert sign.status_code == 201, sign.text
    return entry, sign.json()


class TestUsersDirectory:
    def test_list_users_includes_org_members(
        self, lims_client, auth_header, engineer_token, engineer_user, admin_user
    ):
        """The directory returns the caller's org users with role + email."""
        resp = lims_client.get("/api/users/", headers=auth_header(engineer_token))
        assert resp.status_code == 200, resp.text
        users = resp.json()
        emails = {u["email"] for u in users}
        assert engineer_user.email in emails
        assert admin_user.email in emails
        # Shape check on the caller's own record.
        me = next(u for u in users if u["email"] == engineer_user.email)
        assert me["role"] == engineer_user.role.value
        assert me["organization_id"] == str(engineer_user.organization_id)
        assert "is_active" in me and "created_at" in me

    def test_list_users_requires_auth(self, lims_client):
        resp = lims_client.get("/api/users/")
        assert resp.status_code == 401

    def test_users_are_org_scoped(
        self, lims_client, auth_header, engineer_token, engineer_user, org2_engineer
    ):
        """The directory never leaks another org's users."""
        resp = lims_client.get("/api/users/", headers=auth_header(engineer_token))
        assert resp.status_code == 200, resp.text
        org_ids = {u["organization_id"] for u in resp.json()}
        assert org_ids == {str(engineer_user.organization_id)}
        emails = {u["email"] for u in resp.json()}
        assert org2_engineer.email not in emails


class TestSignaturesLedger:
    def test_list_empty_before_signing(self, lims_client, auth_header, engineer_token):
        """A fresh org has signed nothing: an honest empty ledger."""
        resp = lims_client.get("/api/signatures/", headers=auth_header(engineer_token))
        assert resp.status_code == 200, resp.text
        assert resp.json() == []

    def test_list_requires_auth(self, lims_client):
        resp = lims_client.get("/api/signatures/")
        assert resp.status_code == 401

    def test_signature_appears_with_joined_names(
        self, lims_client, auth_header, engineer_token, engineer_user
    ):
        """After signing, the ledger shows the entry title + signer name joined."""
        entry, signature = _sign_an_entry(
            lims_client, auth_header, engineer_token, title="Anneal QA"
        )
        resp = lims_client.get("/api/signatures/", headers=auth_header(engineer_token))
        assert resp.status_code == 200, resp.text
        ledger = resp.json()
        assert len(ledger) == 1
        row = ledger[0]
        assert row["entry_id"] == entry["id"]
        assert row["entry_title"] == "Anneal QA"
        assert row["signer_name"] == engineer_user.name
        assert row["method"] == "password"
        assert row["signed_at"]

    def test_signatures_are_org_scoped(
        self, lims_client, auth_header, engineer_token, org2_engineer
    ):
        """org1 must not see org2's signatures."""
        from services.shared.auth.jwt import create_token_pair

        org2_token = create_token_pair(
            user_id=str(org2_engineer.id),
            org_id=str(org2_engineer.organization_id),
            role=org2_engineer.role.value,
            email=org2_engineer.email,
        )
        # org2 signs an entry...
        _sign_an_entry(lims_client, auth_header, org2_token, title="Org2 Secret")
        # ...org1's ledger stays empty.
        resp = lims_client.get("/api/signatures/", headers=auth_header(engineer_token))
        assert resp.status_code == 200, resp.text
        assert resp.json() == []
