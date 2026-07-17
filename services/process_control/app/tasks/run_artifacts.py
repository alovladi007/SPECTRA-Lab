"""Run artifact persistence for ion/rtp Celery tasks (Phase 5.4b).

ion_tasks.py and rtp_tasks.py both wrote telemetry / artifacts / logs to
``file:///tmp/spectra/*`` — links that resolve to nothing outside the worker
container (and vanish on restart), so every returned URI was a dead pointer
in production. This module centralizes persistence:

- object storage enabled (MINIO/AWS env) → upload to the platform bucket and
  return a presigned ``https://…`` URL that actually resolves;
- otherwise → the existing local-filesystem fallback (dev without MinIO),
  keeping the ``file://`` behavior so nothing breaks in a bare checkout.

Keys are namespaced ``process-control/{kind}/{process}/{run_id}/…`` so ion
and rtp artifacts don't collide and are easy to lifecycle-expire.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, List

import numpy as np

logger = logging.getLogger(__name__)

# Local fallback roots (used only when object storage is not configured).
TELEMETRY_STORAGE = os.getenv("TELEMETRY_STORAGE", "/tmp/spectra/telemetry")
ARTIFACT_STORAGE = os.getenv("ARTIFACT_STORAGE", "/tmp/spectra/artifacts")
LOGS_STORAGE = os.getenv("LOGS_STORAGE", "/tmp/spectra/logs")

_PRESIGN_TTL = 7 * 24 * 3600  # 7 days


def _to_jsonable(data: Any) -> Any:
    if isinstance(data, np.ndarray):
        return data.tolist()
    if isinstance(data, dict):
        return {k: _to_jsonable(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [_to_jsonable(v) for v in data]
    return data


def _object_store():
    """Return (store, enabled). Import lazily so a bare worker without the
    storage extras still loads this module."""
    try:
        from services.shared.storage import get_object_store, is_enabled

        if is_enabled():
            return get_object_store(), True
    except Exception as exc:  # noqa: BLE001 — fall back to local, loudly
        logger.warning("Object storage unavailable (%s); using local fallback", exc)
    return None, False


def _upload_or_local(key: str, payload: bytes, content_type: str, local_root: str) -> str:
    store, enabled = _object_store()
    if enabled and store is not None:
        try:
            store.ensure_bucket()
            store.upload_bytes(payload, key, content_type=content_type)
            return store.presigned_url(key, expiry_seconds=_PRESIGN_TTL)
        except Exception as exc:  # noqa: BLE001 — never lose the run over a storage blip
            logger.error("Upload of %s failed (%s); falling back to local", key, exc)
    os.makedirs(local_root, exist_ok=True)
    local_path = os.path.join(local_root, os.path.basename(key))
    with open(local_path, "wb") as fh:
        fh.write(payload)
    return f"file://{local_path}"


def store_telemetry(process: str, run_id: str, telemetry: Dict[str, Any]) -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    key = f"process-control/telemetry/{process}/{run_id}/{process}_{run_id}_{ts}.json"
    payload = json.dumps(_to_jsonable(telemetry), indent=2).encode()
    return _upload_or_local(key, payload, "application/json", TELEMETRY_STORAGE)


def store_artifact(process: str, run_id: str, artifact_type: str, data: Any) -> Dict[str, str]:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    key = f"process-control/artifacts/{process}/{run_id}/{artifact_type}_{ts}.json"
    payload = json.dumps(_to_jsonable(data), indent=2).encode()
    uri = _upload_or_local(key, payload, "application/json", ARTIFACT_STORAGE)
    return {"type": artifact_type, "uri": uri, "created_at": datetime.utcnow().isoformat()}


def store_logs(process: str, run_id: str, logs: List[str]) -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    key = f"process-control/logs/{process}/{run_id}/{process}_{run_id}_{ts}.log"
    payload = "\n".join(logs).encode()
    return _upload_or_local(key, payload, "text/plain", LOGS_STORAGE)
