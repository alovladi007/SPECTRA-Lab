"""Token revocation — a jti blacklist shared by all three services.

Every self-issued JWT now carries a ``jti`` (unique token id, see jwt.py).
Revoking a token = storing its jti until the token's own ``exp``; validation
rejects any token whose jti is present. This is what makes logout and refresh
rotation real: before, a leaked refresh token stayed usable for its full
7-day window and a stolen access token could not be killed at all.

Backend selection:
- ``REDIS_URL`` set and reachable → Redis (multi-process/multi-replica safe;
  entries auto-expire via SETEX so the blacklist never grows unbounded).
- otherwise → an in-process dict with the same TTL semantics (dev/tests).

Failure stance: revocation *checks* FAIL OPEN with a loud error log. Access
tokens live only 15 minutes, so a Redis blip costs at most a short exposure
window; failing closed would make Redis a hard availability dependency of
every authenticated request in the platform. Revocation *writes* also log
errors rather than raising (a logout must never 500 because Redis hiccuped).
"""

from __future__ import annotations

import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

_PREFIX = "spectra:revoked-jti:"


class _MemoryStore:
    """Single-process fallback with the same TTL behavior as Redis SETEX."""

    def __init__(self) -> None:
        self._jtis: dict[str, float] = {}
        self._lock = threading.Lock()

    def revoke(self, jti: str, exp_ts: float) -> None:
        now = time.time()
        with self._lock:
            self._jtis[jti] = exp_ts
            # Opportunistic sweep so the dict tracks only live revocations.
            expired = [k for k, v in self._jtis.items() if v < now]
            for k in expired:
                del self._jtis[k]

    def is_revoked(self, jti: str) -> bool:
        with self._lock:
            exp = self._jtis.get(jti)
            if exp is None:
                return False
            if exp < time.time():
                del self._jtis[jti]
                return False
            return True


class _RedisStore:
    def __init__(self, url: str) -> None:
        import redis  # already a platform dependency

        self._client = redis.Redis.from_url(url, socket_timeout=1.0, socket_connect_timeout=1.0)
        self._client.ping()  # fail fast at construction so we can fall back

    def revoke(self, jti: str, exp_ts: float) -> None:
        ttl = max(1, int(exp_ts - time.time()))
        self._client.setex(_PREFIX + jti, ttl, "1")

    def is_revoked(self, jti: str) -> bool:
        return bool(self._client.exists(_PREFIX + jti))


_store: object | None = None
_store_lock = threading.Lock()


def _get_store():
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                url = os.getenv("REDIS_URL")
                if url:
                    try:
                        _store = _RedisStore(url)
                        logger.info("Token revocation store: redis (%s)", url.split("@")[-1])
                    except Exception as exc:  # noqa: BLE001 - fall back, loudly
                        logger.warning(
                            "Redis unavailable for the revocation store (%s); "
                            "using the in-process fallback — revocations will NOT "
                            "be shared across processes.",
                            exc,
                        )
                        _store = _MemoryStore()
                else:
                    logger.info("Token revocation store: in-memory (REDIS_URL unset)")
                    _store = _MemoryStore()
    return _store


def revoke_jti(jti: str | None, exp_ts: float | None) -> None:
    """Blacklist a token id until its own expiry. No-op on missing jti."""
    if not jti or not exp_ts:
        return
    try:
        _get_store().revoke(jti, float(exp_ts))
    except Exception as exc:  # noqa: BLE001 - a logout must never 500 on Redis
        logger.error("revoke_jti(%s) failed: %s", jti, exc)


def is_jti_revoked(jti: str | None) -> bool:
    """True if the token id has been revoked. FAILS OPEN on store errors."""
    if not jti:
        return False
    try:
        return _get_store().is_revoked(jti)
    except Exception as exc:  # noqa: BLE001 - documented fail-open stance
        logger.error(
            "Revocation check failed (%s) — FAILING OPEN (access tokens are "
            "15-minute; investigate Redis).",
            exc,
        )
        return False


def reset_store_for_tests() -> None:
    """Drop the cached backend so tests can swap REDIS_URL / isolate state."""
    global _store
    with _store_lock:
        _store = None
