"""Account lockout — failed-login throttling keyed by email.

Complements the per-IP rate limit on /api/auth/login: the rate limiter
slows one client down, but a distributed guesser (or one rotating IPs)
could still grind at a single account. After LOCKOUT_THRESHOLD failed
attempts within LOCKOUT_WINDOW_S, further logins for that email are
refused for the remainder of the window — even with the correct
password.

Enumeration stance: the lockout keys on the SUBMITTED email whether or
not an account exists, so a locked ghost address behaves exactly like a
locked real one — the 423 does not reveal account existence.

Backend selection mirrors auth/revocation.py: Redis when REDIS_URL is
reachable (shared across replicas; entries expire via TTL), else an
in-process fallback (dev/tests). Failure stance also mirrors it:
lockout CHECKS fail open with a loud log (Redis must not become a hard
availability dependency of login), and WRITES never raise.

Tunables (env):
    LOCKOUT_THRESHOLD   failed attempts before locking (default 5)
    LOCKOUT_WINDOW_S    rolling window / lock duration  (default 900)
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time

logger = logging.getLogger(__name__)

_PREFIX = "spectra:login-failures:"


def _threshold() -> int:
    return int(os.getenv("LOCKOUT_THRESHOLD", "5"))


def _window_s() -> int:
    return int(os.getenv("LOCKOUT_WINDOW_S", "900"))


def _key(email: str) -> str:
    # Hash: emails are PII and Redis keys show up in logs/monitoring.
    return _PREFIX + hashlib.sha256(email.strip().lower().encode()).hexdigest()


class _MemoryStore:
    """Single-process fallback with Redis INCR+EXPIRE semantics."""

    def __init__(self) -> None:
        self._counts: dict[str, tuple[int, float]] = {}  # key -> (count, reset_ts)
        self._lock = threading.Lock()

    def incr(self, key: str, window_s: int) -> int:
        now = time.time()
        with self._lock:
            count, reset_ts = self._counts.get(key, (0, now + window_s))
            if reset_ts < now:
                count, reset_ts = 0, now + window_s
            count += 1
            self._counts[key] = (count, reset_ts)
            # Opportunistic sweep.
            for k in [k for k, (_, ts) in self._counts.items() if ts < now]:
                del self._counts[k]
            return count

    def get(self, key: str) -> int:
        now = time.time()
        with self._lock:
            count, reset_ts = self._counts.get(key, (0, 0.0))
            if reset_ts < now:
                self._counts.pop(key, None)
                return 0
            return count

    def clear(self, key: str) -> None:
        with self._lock:
            self._counts.pop(key, None)


class _RedisStore:
    def __init__(self, url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(url, socket_timeout=1.0, socket_connect_timeout=1.0)
        self._client.ping()

    def incr(self, key: str, window_s: int) -> int:
        pipe = self._client.pipeline()
        pipe.incr(key)
        # Refresh the TTL on every failure: the lock lasts window_s past
        # the LAST attempt, so hammering a locked account keeps it locked.
        pipe.expire(key, window_s)
        count, _ = pipe.execute()
        return int(count)

    def get(self, key: str) -> int:
        val = self._client.get(key)
        return int(val) if val else 0

    def clear(self, key: str) -> None:
        self._client.delete(key)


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
                        logger.info("Login lockout store: redis (%s)", url.split("@")[-1])
                    except Exception as exc:  # noqa: BLE001 - fall back, loudly
                        logger.warning(
                            "Redis unavailable for the lockout store (%s); using "
                            "the in-process fallback — lockout will NOT be shared "
                            "across processes.",
                            exc,
                        )
                        _store = _MemoryStore()
                else:
                    logger.info("Login lockout store: in-memory (REDIS_URL unset)")
                    _store = _MemoryStore()
    return _store


def record_failed_login(email: str) -> None:
    """Count one failed attempt against this email. Never raises."""
    try:
        _get_store().incr(_key(email), _window_s())
    except Exception as exc:  # noqa: BLE001 - login must never 500 on Redis
        logger.error("record_failed_login failed: %s", exc)


def clear_failed_logins(email: str) -> None:
    """Successful login resets the counter. Never raises."""
    try:
        _get_store().clear(_key(email))
    except Exception as exc:  # noqa: BLE001
        logger.error("clear_failed_logins failed: %s", exc)


def is_locked_out(email: str) -> bool:
    """True when the email has exhausted its attempts. FAILS OPEN."""
    try:
        return _get_store().get(_key(email)) >= _threshold()
    except Exception as exc:  # noqa: BLE001 - documented fail-open stance
        logger.error("Lockout check failed (%s) — FAILING OPEN.", exc)
        return False


def reset_store_for_tests() -> None:
    """Drop the cached backend AND its persisted counters.

    With the Redis backend (CI sets REDIS_URL), dropping the client
    object alone leaves the counters in Redis — tests then bleed into
    each other and lock shared fixture emails. Deleting the prefixed
    keys makes the reset real for both backends.
    """
    global _store
    with _store_lock:
        if _store is not None:
            client = getattr(_store, "_client", None)
            if client is not None:
                try:
                    for key in client.scan_iter(_PREFIX + "*"):
                        client.delete(key)
                except Exception:  # noqa: BLE001 - reset must never fail a test run
                    pass
        _store = None
