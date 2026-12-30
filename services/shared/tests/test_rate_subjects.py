"""The authenticated database principal owns each protected route's quota."""

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from slowapi.errors import RateLimitExceeded

from services.shared.db.deps import get_current_user, get_current_user_optional, get_db
from services.shared.middleware.rate_limit import (
    _key_func,
    build_limiter,
    rate_limit_exception_handler,
)


def test_per_account_limits_share_a_proxy_but_not_each_others_quota(
    monkeypatch, db_session, engineer_token, viewer_token, engineer_user
):
    monkeypatch.setenv("SPECTRA_RATE_LIMIT_STORE", "memory")
    limiter = build_limiter()
    api = FastAPI()
    api.dependency_overrides[get_db] = lambda: db_session
    api.state.limiter = limiter
    api.add_exception_handler(RateLimitExceeded, rate_limit_exception_handler)

    @api.get("/protected")
    @limiter.limit("1/minute")
    async def protected(request: Request, user=Depends(get_current_user)):
        return JSONResponse({"key": _key_func(request)})

    @api.get("/optional")
    def optional(request: Request, user=Depends(get_current_user_optional)):
        return {"key": _key_func(request)}

    with TestClient(api) as client:

        def read(token, path="/protected"):
            return client.get(path, headers={"Authorization": "Bearer " + token["access_token"]})

        expected = "user:" + str(engineer_user.id)
        assert read(engineer_token).json() == {"key": expected}
        assert read(engineer_token).status_code == 429
        assert read(viewer_token).status_code == 200
        assert read(engineer_token, "/optional").json() == {"key": expected}
        assert client.get("/optional").json()["key"].startswith("ip:")


def test_bad_storage_settings_do_not_fall_back_or_log_urls(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "invalid://unusable")
    for choice in ("redis", "other", ""):
        monkeypatch.setenv("SPECTRA_RATE_LIMIT_STORE", choice)
        with pytest.raises(RuntimeError) as caught:
            build_limiter()
        assert "unusable" not in str(caught.value)
