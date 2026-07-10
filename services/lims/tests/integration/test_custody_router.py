"""Integration tests for the LIMS chain-of-custody endpoints (/api/custody).

The custody router (services/lims/app/api/custody.py) records and lists sample
custody transfers, org-scoped over the existing CustodyEvent model. These tests
stand up the LIMS app against the in-memory SQLite session (shared conftest
fixtures), authenticate as a real DB user, and exercise:

  - list: honest-empty, most-recent-first, sample_id filter, org isolation
  - create: 201 with the sample name joined in, optional fields, 404 for a
    sample outside the caller's org
  - auth enforcement on both verbs

The feature shipped in #101 with no automated coverage; this closes that gap.
"""

from __future__ import annotations

import uuid

import pytest

pytestmark = pytest.mark.integration


def _make_sample(lims_client, auth_header, token, name="Wafer-COC-1"):
    resp = lims_client.post(
        "/api/samples/",
        json={"name": name, "material_type": "Si", "lot_code": "LOT-COC"},
        headers=auth_header(token),
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


def _record(lims_client, auth_header, token, sample_id, **kwargs):
    body = {"sample_id": sample_id, "to_user": kwargs.pop("to_user", "Dr. Receiver")}
    body.update(kwargs)
    return lims_client.post("/api/custody/", json=body, headers=auth_header(token))


class TestCustodyList:
    def test_list_empty_returns_empty_array(self, lims_client, auth_header, engineer_token):
        """A fresh org has no custody events: an honest empty list, not fakes."""
        resp = lims_client.get("/api/custody/", headers=auth_header(engineer_token))
        assert resp.status_code == 200, resp.text
        assert resp.json() == []

    def test_list_requires_auth(self, lims_client):
        resp = lims_client.get("/api/custody/")
        assert resp.status_code == 401

    def test_list_ordered_by_created_at_desc(self, lims_client, auth_header, engineer_token):
        """The endpoint returns events sorted newest-first (created_at desc).

        We assert the ordering *contract* (created_at non-increasing) rather than
        a specific row order: SQLite's CURRENT_TIMESTAMP has 1-second resolution,
        so rapid inserts can share a timestamp and the tiebreak is unspecified.
        """
        sample = _make_sample(lims_client, auth_header, engineer_token)
        for who in ("First", "Second", "Third"):
            assert (
                _record(
                    lims_client, auth_header, engineer_token, sample["id"], to_user=who
                ).status_code
                == 201
            )
        resp = lims_client.get("/api/custody/", headers=auth_header(engineer_token))
        assert resp.status_code == 200, resp.text
        events = resp.json()
        assert len(events) == 3
        times = [e["created_at"] for e in events]
        assert times == sorted(times, reverse=True)
        assert {e["to_user"] for e in events} == {"First", "Second", "Third"}


class TestCustodyCreate:
    def test_create_returns_201_with_sample_name(self, lims_client, auth_header, engineer_token):
        """Create echoes the transfer and resolves the joined sample name."""
        sample = _make_sample(lims_client, auth_header, engineer_token, name="Wafer-Create-1")
        resp = _record(
            lims_client,
            auth_header,
            engineer_token,
            sample["id"],
            to_user="Dr. Chen",
            from_user="Dr. Smith",
            location="Bay-3",
            note="handed off for anneal",
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["sample_id"] == sample["id"]
        assert body["sample_name"] == "Wafer-Create-1"
        assert body["to_user"] == "Dr. Chen"
        assert body["from_user"] == "Dr. Smith"
        assert body["location"] == "Bay-3"
        assert body["note"] == "handed off for anneal"
        assert body["id"] and body["created_at"]

    def test_create_then_list_reflects_event(self, lims_client, auth_header, engineer_token):
        sample = _make_sample(lims_client, auth_header, engineer_token)
        _record(lims_client, auth_header, engineer_token, sample["id"], to_user="Custodian-A")
        resp = lims_client.get("/api/custody/", headers=auth_header(engineer_token))
        events = resp.json()
        assert len(events) == 1
        assert events[0]["to_user"] == "Custodian-A"
        assert events[0]["sample_name"] == sample["name"]

    def test_create_optional_fields_default_null(self, lims_client, auth_header, engineer_token):
        """from_user/location/note are optional and come back as null when omitted."""
        sample = _make_sample(lims_client, auth_header, engineer_token)
        resp = _record(lims_client, auth_header, engineer_token, sample["id"], to_user="Solo")
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["from_user"] is None
        assert body["location"] is None
        assert body["note"] is None

    def test_create_unknown_sample_returns_404(self, lims_client, auth_header, engineer_token):
        """A sample id that doesn't exist in the org is a 404, not a silent insert."""
        resp = _record(lims_client, auth_header, engineer_token, str(uuid.uuid4()))
        assert resp.status_code == 404, resp.text

    def test_create_requires_auth(self, lims_client):
        resp = lims_client.post(
            "/api/custody/", json={"sample_id": str(uuid.uuid4()), "to_user": "X"}
        )
        assert resp.status_code == 401

    def test_viewer_cannot_create_custody_event(
        self, lims_client, auth_header, engineer_token, viewer_token
    ):
        """A VIEWER is authenticated but must not record custody transfers (403)."""
        sample = _make_sample(lims_client, auth_header, engineer_token, name="Wafer-RBAC-1")
        resp = _record(lims_client, auth_header, viewer_token, sample["id"], to_user="Dr. Nope")
        assert resp.status_code == 403, resp.text
        # And nothing was recorded.
        listing = lims_client.get("/api/custody/", headers=auth_header(engineer_token))
        assert listing.status_code == 200
        assert listing.json() == []

    def test_viewer_can_still_list(self, lims_client, auth_header, viewer_token):
        """Reads stay role-free: a viewer can list custody events."""
        resp = lims_client.get("/api/custody/", headers=auth_header(viewer_token))
        assert resp.status_code == 200, resp.text


class TestCustodySampleFilter:
    def test_sample_id_filter(self, lims_client, auth_header, engineer_token):
        """?sample_id=… returns only that sample's events."""
        s1 = _make_sample(lims_client, auth_header, engineer_token, name="Filter-S1")
        s2 = _make_sample(lims_client, auth_header, engineer_token, name="Filter-S2")
        _record(lims_client, auth_header, engineer_token, s1["id"], to_user="A1")
        _record(lims_client, auth_header, engineer_token, s2["id"], to_user="B1")
        _record(lims_client, auth_header, engineer_token, s1["id"], to_user="A2")

        resp = lims_client.get(
            f"/api/custody/?sample_id={s1['id']}", headers=auth_header(engineer_token)
        )
        assert resp.status_code == 200, resp.text
        events = resp.json()
        assert {e["to_user"] for e in events} == {"A1", "A2"}
        assert all(e["sample_id"] == s1["id"] for e in events)


class TestCustodyOrgIsolation:
    def test_other_org_sample_rejected(
        self, lims_client, auth_header, engineer_token, org2_engineer
    ):
        """Recording custody for another org's sample is a 404 (not visible)."""
        from services.shared.auth.jwt import create_token_pair

        org2_token = create_token_pair(
            user_id=str(org2_engineer.id),
            org_id=str(org2_engineer.organization_id),
            role=org2_engineer.role.value,
            email=org2_engineer.email,
        )
        org2_sample = _make_sample(lims_client, auth_header, org2_token, name="Org2-Sample")
        # org1's engineer must not be able to attach custody to org2's sample.
        resp = _record(lims_client, auth_header, engineer_token, org2_sample["id"])
        assert resp.status_code == 404, resp.text

    def test_list_is_org_scoped(self, lims_client, auth_header, engineer_token, org2_engineer):
        """org1 must not see org2's custody events."""
        from services.shared.auth.jwt import create_token_pair

        org2_token = create_token_pair(
            user_id=str(org2_engineer.id),
            org_id=str(org2_engineer.organization_id),
            role=org2_engineer.role.value,
            email=org2_engineer.email,
        )
        org2_sample = _make_sample(lims_client, auth_header, org2_token, name="Org2-COC")
        _record(lims_client, auth_header, org2_token, org2_sample["id"], to_user="Org2-Only")

        resp = lims_client.get("/api/custody/", headers=auth_header(engineer_token))
        assert resp.status_code == 200, resp.text
        assert resp.json() == []  # org1 sees none of org2's events
