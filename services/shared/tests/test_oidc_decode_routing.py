"""decode_token routing with OIDC enabled (Phase 6.6).

The old all-or-nothing routing sent EVERY token to JWKS validation when
OIDC was on — including the platform's own HS256 pair minted by
/auth/callback, which has no `kid` and therefore failed instantly. These
tests pin the header-based routing: platform tokens keep working with
OIDC enabled; kid-bearing tokens go to the JWKS path.
"""

import pytest
from jose import JWTError

from services.shared.auth import jwt as jwt_mod


def _platform_token():
    return jwt_mod.create_access_token(
        {"sub": "u1", "org": "o1", "role": "engineer", "email": "t@x.y"}
    )


def test_platform_hs256_token_decodes_with_oidc_enabled(monkeypatch):
    monkeypatch.setattr(jwt_mod, "OIDC_ENABLED", True)
    payload = jwt_mod.decode_token(_platform_token())
    assert payload["sub"] == "u1"
    assert payload["role"] == "engineer"


def test_kid_bearing_token_routes_to_jwks_path(monkeypatch):
    monkeypatch.setattr(jwt_mod, "OIDC_ENABLED", True)
    calls = {}

    def fake_oidc_decode(token, access_token=None):
        calls["routed"] = True
        return {"sub": "idp"}

    monkeypatch.setattr(jwt_mod, "decode_oidc_token", fake_oidc_decode)
    # Any RS256-shaped token with a kid header (signature never checked —
    # the fake intercepts after routing).
    from jose import jwt as jose_jwt

    token = jose_jwt.encode({"sub": "x"}, "k", algorithm="HS256", headers={"kid": "abc"})
    payload = jwt_mod.decode_token(token)
    assert calls.get("routed") is True
    assert payload == {"sub": "idp"}


def test_garbage_token_still_rejected(monkeypatch):
    monkeypatch.setattr(jwt_mod, "OIDC_ENABLED", True)
    with pytest.raises(JWTError):
        jwt_mod.decode_token("not-a-jwt")
