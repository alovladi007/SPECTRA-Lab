"""Integration tests for the SPC + VM endpoints in
services/process_control/app/api/endpoints.py (Session 2.2).

These endpoints use the shared auth/db dependencies, so the fixtures
re-exported from services/shared/tests/conftest.py work directly.
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration


# ============================================================================
# SPC
# ============================================================================


class TestSPCRoutes:
    """Happy paths for /api/v1/spc/*."""

    def test_create_and_list_series(
        self, pc_client, shared_auth_header, shared_engineer_token, engineer_user
    ):
        create = pc_client.post(
            "/api/v1/spc/series",
            json={
                "name": "RTP zone-1 spike temp",
                "path": "process_control/rtp/zone1_temp",
                "entity_type": "instrument",
                "metric": "peak_temp_C",
                "chart_type": "I-MR",
                "subgroup_size": 1,
            },
            headers=shared_auth_header(shared_engineer_token),
        )
        assert create.status_code == 201, create.text
        body = create.json()
        assert body["name"] == "RTP zone-1 spike temp"
        assert body["chart_type"] == "I-MR"
        assert body["organization_id"] == str(engineer_user.organization_id)

        listed = pc_client.get(
            "/api/v1/spc/series",
            headers=shared_auth_header(shared_engineer_token),
        )
        assert listed.status_code == 200
        items = listed.json()
        assert any(s["id"] == body["id"] for s in items)

    def test_get_series_404_when_missing(
        self, pc_client, shared_auth_header, shared_engineer_token
    ):
        resp = pc_client.get(
            "/api/v1/spc/series/00000000-0000-0000-0000-000000000000",
            headers=shared_auth_header(shared_engineer_token),
        )
        assert resp.status_code == 404

    def test_add_point_without_control_limits_persists_no_violations(
        self, pc_client, shared_auth_header, shared_engineer_token
    ):
        """A series with no ctrl_lcl/ucl set can still ingest points.

        SPC rule eval is best-effort and silent when limits aren't
        configured — points still persist with empty violations.
        """
        create = pc_client.post(
            "/api/v1/spc/series",
            json={
                "name": "limits-not-set",
                "path": "p/m/v",
                "entity_type": "run",
                "metric": "value",
            },
            headers=shared_auth_header(shared_engineer_token),
        )
        series_id = create.json()["id"]

        for value in [1.0, 1.05, 0.95, 1.02, 0.98]:
            resp = pc_client.post(
                f"/api/v1/spc/series/{series_id}/points",
                json={"value": value},
                headers=shared_auth_header(shared_engineer_token),
            )
            assert resp.status_code == 201, resp.text
            payload = resp.json()
            assert payload["point"]["value"] == value
            assert payload["new_alerts"] == []

    def test_add_point_raises_alert_when_outside_control_limits(
        self, pc_client, shared_auth_header, shared_engineer_token, db_session
    ):
        """A series with control limits set should produce an alert when
        a value falls outside them (Western Electric rule 1).
        """
        create = pc_client.post(
            "/api/v1/spc/series",
            json={
                "name": "with-limits",
                "path": "p/m/v",
                "entity_type": "run",
                "metric": "value",
            },
            headers=shared_auth_header(shared_engineer_token),
        )
        series_id = create.json()["id"]

        # Set control limits directly on the row. Tight limits make the
        # next out-of-range value trigger.
        from services.shared.db.models import SPCSeries
        from uuid import UUID

        row = db_session.query(SPCSeries).filter(SPCSeries.id == UUID(series_id)).first()
        row.ctrl_lcl = 0.9
        row.ctrl_ucl = 1.1
        db_session.commit()

        # Establish a small in-control history (engine needs >=1 point).
        for v in [1.0, 0.98, 1.02]:
            r = pc_client.post(
                f"/api/v1/spc/series/{series_id}/points",
                json={"value": v},
                headers=shared_auth_header(shared_engineer_token),
            )
            assert r.status_code == 201

        # 5.0 is far outside [0.9, 1.1] — Rule 1 fires.
        out = pc_client.post(
            f"/api/v1/spc/series/{series_id}/points",
            json={"value": 5.0},
            headers=shared_auth_header(shared_engineer_token),
        )
        assert out.status_code == 201, out.text
        payload = out.json()
        assert payload["point"]["value"] == 5.0
        assert len(payload["new_alerts"]) >= 1
        alert = payload["new_alerts"][0]
        assert alert["severity"] in ("critical", "warning")
        # SPCEngine names rules "Rule 1" through "Rule 4".
        assert alert["rule"].startswith("Rule")

    def test_acknowledge_alert(
        self, pc_client, shared_auth_header, shared_engineer_token, db_session
    ):
        # Create a series + a point that triggers an alert; then ack the alert.
        create = pc_client.post(
            "/api/v1/spc/series",
            json={
                "name": "ack-target",
                "path": "p/m/v",
                "entity_type": "run",
                "metric": "value",
            },
            headers=shared_auth_header(shared_engineer_token),
        )
        series_id = create.json()["id"]

        from services.shared.db.models import SPCSeries
        from uuid import UUID

        row = db_session.query(SPCSeries).filter(SPCSeries.id == UUID(series_id)).first()
        row.ctrl_lcl = 0.0
        row.ctrl_ucl = 1.0
        db_session.commit()

        # Seed history then trigger.
        pc_client.post(
            f"/api/v1/spc/series/{series_id}/points",
            json={"value": 0.5},
            headers=shared_auth_header(shared_engineer_token),
        )
        trig = pc_client.post(
            f"/api/v1/spc/series/{series_id}/points",
            json={"value": 99.0},
            headers=shared_auth_header(shared_engineer_token),
        )
        alerts = trig.json()["new_alerts"]
        assert alerts, "expected alert from out-of-bound point"
        alert_id = alerts[0]["id"]

        ack = pc_client.post(
            f"/api/v1/spc/alerts/{alert_id}/acknowledge?notes=investigated",
            headers=shared_auth_header(shared_engineer_token),
        )
        assert ack.status_code == 200, ack.text
        body = ack.json()
        assert body["acknowledged"] is True
        assert body["acknowledged_at"] is not None

    def test_unauthenticated_request_rejected(self, pc_client):
        """No bearer token → 401."""
        resp = pc_client.get("/api/v1/spc/series")
        assert resp.status_code == 401


# ============================================================================
# VM
# ============================================================================


class TestVMRoutes:
    """Happy paths for /api/v1/vm/*."""

    def test_create_and_list_feature_set(
        self, pc_client, shared_auth_header, shared_engineer_token, engineer_user
    ):
        create = pc_client.post(
            "/api/v1/vm/feature-sets",
            json={
                "name": "ion-implant-feature-set-v1",
                "features": {
                    "beam_current_ma_mean": {"window": 60, "stat": "mean"},
                    "pressure_mtorr_p99": {"window": 60, "stat": "p99"},
                },
                "target_metrics": {"sheet_resistance_ohm_sq": "regression"},
            },
            headers=shared_auth_header(shared_engineer_token),
        )
        assert create.status_code == 201, create.text
        fs = create.json()
        assert fs["name"] == "ion-implant-feature-set-v1"
        assert fs["organization_id"] == str(engineer_user.organization_id)
        assert fs["active"] is True

        listed = pc_client.get(
            "/api/v1/vm/feature-sets",
            headers=shared_auth_header(shared_engineer_token),
        )
        assert listed.status_code == 200
        assert any(item["id"] == fs["id"] for item in listed.json())

    def test_predict_returns_409_when_model_not_deployed(
        self, pc_client, shared_auth_header, shared_engineer_token, db_session, engineer_user
    ):
        """Predict on an undeployed model returns 409."""
        from services.shared.db.models import VMFeatureSet, VMModel

        fs = VMFeatureSet(
            organization_id=engineer_user.organization_id,
            name="undeployed-fs",
            features={"a": "b"},
            target_metrics={"y": "regression"},
        )
        db_session.add(fs)
        db_session.commit()
        db_session.refresh(fs)

        model = VMModel(
            organization_id=engineer_user.organization_id,
            feature_set_id=fs.id,
            name="not-deployed",
            version="v0.1",
            model_type="xgboost",
            deployed=False,
        )
        db_session.add(model)
        db_session.commit()
        db_session.refresh(model)

        resp = pc_client.post(
            f"/api/v1/vm/models/{model.id}/predict",
            json={"telemetry": {"beam_current_ma_mean": 5.0}},
            headers=shared_auth_header(shared_engineer_token),
        )
        assert resp.status_code == 409, resp.text
        assert "not deployed" in resp.json()["detail"].lower()

    def _make_deployed_model(self, db_session, engineer_user, model_type, version="v1.0"):
        from services.shared.db.models import VMFeatureSet, VMModel

        fs = VMFeatureSet(
            organization_id=engineer_user.organization_id,
            name=f"fs-{model_type}",
            features={"a": "b"},
            target_metrics={"y": "regression"},
        )
        db_session.add(fs)
        db_session.commit()
        db_session.refresh(fs)

        model = VMModel(
            organization_id=engineer_user.organization_id,
            feature_set_id=fs.id,
            name=f"model-{model_type}",
            version=version,
            model_type=model_type,
            deployed=True,
        )
        db_session.add(model)
        db_session.commit()
        db_session.refresh(model)
        return model

    def test_deploy_then_predict_generic_model_type_is_honest(
        self, pc_client, shared_auth_header, shared_engineer_token, db_session, engineer_user
    ):
        """A generic ML model_type (xgboost) has no physics engine and no
        artifact loader yet — the endpoint says so honestly (empty predictions
        + a clear note), rather than fabricating numbers."""
        model = self._make_deployed_model(db_session, engineer_user, "xgboost")
        predict = pc_client.post(
            f"/api/v1/vm/models/{model.id}/predict",
            json={"telemetry": {"a": 1}},
            headers=shared_auth_header(shared_engineer_token),
        )
        assert predict.status_code == 200, predict.text
        body = predict.json()
        assert body["model_id"] == str(model.id)
        assert body["predictions"] == {}
        assert "no virtual-metrology inference engine" in (body.get("note") or "").lower()

    def test_predict_rtp_model_returns_real_physics_predictions(
        self, pc_client, shared_auth_header, shared_engineer_token, db_session, engineer_user
    ):
        """An RTP model runs the real RTP VM physics engine and returns shaped
        predictions (not an empty dict)."""
        model = self._make_deployed_model(db_session, engineer_user, "rtp")
        telemetry = {
            "peak_temp_C": 1050.0,
            "total_dwell_time_s": 30.0,
            "ramp_rate_up_C_per_s": 75.0,
            "ramp_rate_down_C_per_s": 50.0,
            "num_segments": 3,
            "gas_type": "N2",
            "gas_flow_sccm": 5000.0,
            "chamber_pressure_torr": 760.0,
            # Measured/derived values the activation + diffusion physics use,
            # plus the preceding implant so there's dopant to activate.
            "actual_peak_temp_C": 1048.0,
            "actual_dwell_time_s": 30.0,
            "thermal_budget": 4.0,
            "initial_dose_cm2": 1e15,
            "initial_energy_keV": 40.0,
            "ion_species": "boron",
        }
        predict = pc_client.post(
            f"/api/v1/vm/models/{model.id}/predict",
            json={"telemetry": telemetry},
            headers=shared_auth_header(shared_engineer_token),
        )
        assert predict.status_code == 200, predict.text
        body = predict.json()
        preds = body["predictions"]
        assert preds, "expected non-empty predictions from the RTP VM engine"
        assert "predicted_activation_fraction" in preds
        assert "predicted_diffusion_depth_nm" in preds
        # A 1048 °C anneal of a real implant must give a non-trivial activation,
        # in (0, 1] — proof the physics actually ran (not an empty/zero stub).
        assert 0.0 < preds["predicted_activation_fraction"] <= 1.0
        assert preds["predicted_diffusion_depth_nm"] > 0.0
        assert "Phase 6" not in (body.get("note") or "")

    def test_predict_missing_required_telemetry_returns_422(
        self, pc_client, shared_auth_header, shared_engineer_token, db_session, engineer_user
    ):
        """An RTP model with incomplete telemetry gets a 422 naming the missing
        fields — not a silent fabricated prediction."""
        model = self._make_deployed_model(db_session, engineer_user, "rtp")
        predict = pc_client.post(
            f"/api/v1/vm/models/{model.id}/predict",
            json={"telemetry": {"peak_temp_C": 1050.0}},  # missing the rest
            headers=shared_auth_header(shared_engineer_token),
        )
        assert predict.status_code == 422, predict.text
        assert "missing required telemetry" in predict.json()["detail"].lower()
