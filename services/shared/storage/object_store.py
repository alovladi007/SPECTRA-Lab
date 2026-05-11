"""S3-compatible object storage client.

Phase 6 / Session 6.1. The dev stack runs MinIO; staging/prod can point
the same env vars at AWS S3 or GCS-S3-compat. Callers should never import
boto3 directly — go through ``get_object_store()``.

Env vars (read by ``ObjectStoreConfig.from_env``):

    OBJECT_STORE_ENDPOINT   e.g. ``http://minio:9000`` (omit on real AWS)
    OBJECT_STORE_BUCKET     bucket name; falls back to ``MINIO_BUCKET``
    OBJECT_STORE_REGION     defaults to ``us-east-1``
    AWS_ACCESS_KEY_ID       falls back to ``MINIO_ROOT_USER``
    AWS_SECRET_ACCESS_KEY   falls back to ``MINIO_ROOT_PASSWORD``
    OBJECT_STORE_ENABLED    ``true``/``false``; auto-true when bucket+creds set

The ``is_enabled()`` shortcut lets call-sites no-op gracefully when the
stack is running without MinIO (unit tests, native dev without ``mc``).
"""

from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Optional

logger = logging.getLogger(__name__)


class ObjectStoreError(RuntimeError):
    """Raised when an S3 operation fails or the store is disabled."""


@dataclass(frozen=True)
class ObjectStoreConfig:
    bucket: str
    endpoint_url: Optional[str]
    region: str
    access_key: Optional[str]
    secret_key: Optional[str]
    use_path_style: bool

    @classmethod
    def from_env(cls) -> "ObjectStoreConfig":
        # No default bucket: an unset bucket means "not configured" so
        # ``is_enabled()`` returns False. Callers that genuinely want a
        # default should set ``OBJECT_STORE_BUCKET`` (or ``MINIO_BUCKET``)
        # — which docker-compose and .env.example both do.
        bucket = os.getenv("OBJECT_STORE_BUCKET") or os.getenv("MINIO_BUCKET") or ""
        endpoint = os.getenv("OBJECT_STORE_ENDPOINT") or os.getenv("MINIO_ENDPOINT")
        region = os.getenv("OBJECT_STORE_REGION", "us-east-1")
        access_key = os.getenv("AWS_ACCESS_KEY_ID") or os.getenv("MINIO_ROOT_USER")
        secret_key = os.getenv("AWS_SECRET_ACCESS_KEY") or os.getenv("MINIO_ROOT_PASSWORD")
        # Path-style addressing is required by MinIO; harmless on AWS.
        use_path_style = endpoint is not None
        return cls(
            bucket=bucket,
            endpoint_url=endpoint,
            region=region,
            access_key=access_key,
            secret_key=secret_key,
            use_path_style=use_path_style,
        )

    def is_configured(self) -> bool:
        """Returns True only when we have what we need to talk to a backend.

        Real AWS deployments don't set ``access_key``/``secret_key`` (they
        rely on the instance role), so on AWS the rule is just "no
        endpoint override and a bucket". For MinIO we require explicit
        credentials.
        """
        if not self.bucket:
            return False
        if self.endpoint_url:
            return bool(self.access_key and self.secret_key)
        return True


def is_enabled() -> bool:
    """Returns True when ``OBJECT_STORE_ENABLED`` is true *and* we look configured."""
    raw = os.getenv("OBJECT_STORE_ENABLED")
    cfg = ObjectStoreConfig.from_env()
    if raw is None:
        return cfg.is_configured()
    return raw.strip().lower() in {"1", "true", "yes", "on"} and cfg.is_configured()


class ObjectStore:
    """Thin wrapper around boto3's S3 client.

    All methods raise :class:`ObjectStoreError` on failure. Callers that
    want soft-fail semantics should ``try`` around the call and fall back
    to local storage. No method ever returns None for a successful upload.
    """

    def __init__(self, config: Optional[ObjectStoreConfig] = None):
        self.config = config or ObjectStoreConfig.from_env()
        self._client = None

    @property
    def bucket(self) -> str:
        return self.config.bucket

    def _build_client(self):
        try:
            import boto3
            from botocore.client import Config
        except ImportError as exc:
            raise ObjectStoreError(
                "boto3 is required for object storage; install services requirements"
            ) from exc

        client_kwargs = {
            "region_name": self.config.region,
            "config": Config(
                signature_version="s3v4",
                s3={"addressing_style": "path" if self.config.use_path_style else "auto"},
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        }
        if self.config.endpoint_url:
            client_kwargs["endpoint_url"] = self.config.endpoint_url
        if self.config.access_key and self.config.secret_key:
            client_kwargs["aws_access_key_id"] = self.config.access_key
            client_kwargs["aws_secret_access_key"] = self.config.secret_key

        return boto3.client("s3", **client_kwargs)

    def client(self):
        if self._client is None:
            self._client = self._build_client()
        return self._client

    def ensure_bucket(self) -> None:
        """Idempotent ``HeadBucket`` → create. Safe to call on every startup."""
        from botocore.exceptions import ClientError

        client = self.client()
        try:
            client.head_bucket(Bucket=self.bucket)
            return
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code not in {"404", "NoSuchBucket", "NotFound"}:
                raise ObjectStoreError(f"head_bucket failed: {exc}") from exc

        try:
            client.create_bucket(Bucket=self.bucket)
            logger.info("object_store: created bucket %s", self.bucket)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"BucketAlreadyOwnedByYou", "BucketAlreadyExists"}:
                return
            raise ObjectStoreError(f"create_bucket failed: {exc}") from exc

    def upload_file(
        self, local_path: str | Path, key: str, content_type: Optional[str] = None
    ) -> str:
        """Uploads ``local_path`` to ``key``. Returns the key on success."""
        from botocore.exceptions import BotoCoreError, ClientError

        extra = {"ContentType": content_type} if content_type else None
        try:
            self.client().upload_file(str(local_path), self.bucket, key, ExtraArgs=extra)
        except (BotoCoreError, ClientError) as exc:
            raise ObjectStoreError(f"upload_file({key}) failed: {exc}") from exc
        return key

    def upload_bytes(self, data: bytes, key: str, content_type: Optional[str] = None) -> str:
        """Uploads in-memory bytes to ``key``. Returns the key."""
        from botocore.exceptions import BotoCoreError, ClientError

        kwargs = {"Bucket": self.bucket, "Key": key, "Body": data}
        if content_type:
            kwargs["ContentType"] = content_type
        try:
            self.client().put_object(**kwargs)
        except (BotoCoreError, ClientError) as exc:
            raise ObjectStoreError(f"put_object({key}) failed: {exc}") from exc
        return key

    def upload_fileobj(self, stream: BinaryIO, key: str, content_type: Optional[str] = None) -> str:
        from botocore.exceptions import BotoCoreError, ClientError

        extra = {"ContentType": content_type} if content_type else None
        try:
            self.client().upload_fileobj(stream, self.bucket, key, ExtraArgs=extra)
        except (BotoCoreError, ClientError) as exc:
            raise ObjectStoreError(f"upload_fileobj({key}) failed: {exc}") from exc
        return key

    def download_file(self, key: str, local_path: str | Path) -> Path:
        from botocore.exceptions import BotoCoreError, ClientError

        path = Path(local_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.client().download_file(self.bucket, key, str(path))
        except (BotoCoreError, ClientError) as exc:
            raise ObjectStoreError(f"download_file({key}) failed: {exc}") from exc
        return path

    def download_bytes(self, key: str) -> bytes:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            response = self.client().get_object(Bucket=self.bucket, Key=key)
            return response["Body"].read()
        except (BotoCoreError, ClientError) as exc:
            raise ObjectStoreError(f"get_object({key}) failed: {exc}") from exc

    def delete_object(self, key: str) -> None:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            self.client().delete_object(Bucket=self.bucket, Key=key)
        except (BotoCoreError, ClientError) as exc:
            raise ObjectStoreError(f"delete_object({key}) failed: {exc}") from exc

    def object_exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client().head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise ObjectStoreError(f"head_object({key}) failed: {exc}") from exc

    def presigned_url(
        self, key: str, expiry_seconds: int = 3600, method: str = "get_object"
    ) -> str:
        """Returns a presigned URL valid for ``expiry_seconds`` (default 1h)."""
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            return self.client().generate_presigned_url(
                ClientMethod=method,
                Params={"Bucket": self.bucket, "Key": key},
                ExpiresIn=expiry_seconds,
            )
        except (BotoCoreError, ClientError) as exc:
            raise ObjectStoreError(f"presigned_url({key}) failed: {exc}") from exc


@lru_cache(maxsize=1)
def get_object_store() -> ObjectStore:
    """Process-wide singleton. Cleared by tests via ``get_object_store.cache_clear()``."""
    return ObjectStore()
