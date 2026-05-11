"""Unit tests for services/shared/storage/object_store.py (Session 6.1).

Uses moto's mock_aws to fake S3 in-process — no network, no Docker. The
real boto3 client is exercised end-to-end (signing, addressing, error
codes), which is the only safe way to catch surprises across boto3
versions.

If moto isn't installed (dev env without test extras), the whole module
is skipped so production checkouts aren't blocked.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

moto = pytest.importorskip("moto")
from moto import mock_aws  # noqa: E402

from services.shared.storage import (  # noqa: E402
    ObjectStore,
    ObjectStoreConfig,
    ObjectStoreError,
    get_object_store,
    is_enabled,
)


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch):
    """Each test gets a clean env + a fresh singleton."""
    for key in (
        "OBJECT_STORE_ENDPOINT",
        "OBJECT_STORE_BUCKET",
        "OBJECT_STORE_REGION",
        "OBJECT_STORE_ENABLED",
        "MINIO_ENDPOINT",
        "MINIO_BUCKET",
        "MINIO_ROOT_USER",
        "MINIO_ROOT_PASSWORD",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    get_object_store.cache_clear()
    yield
    get_object_store.cache_clear()


def _config() -> ObjectStoreConfig:
    """Fake-AWS config: no endpoint override, default region."""
    return ObjectStoreConfig(
        bucket="spectra-lab-test",
        endpoint_url=None,
        region="us-east-1",
        access_key="test-access-key",
        secret_key="test-secret-key",
        use_path_style=False,
    )


@mock_aws
def test_ensure_bucket_is_idempotent():
    store = ObjectStore(_config())
    store.ensure_bucket()
    store.ensure_bucket()  # second call must not raise
    assert store.bucket == "spectra-lab-test"


@mock_aws
def test_upload_and_download_bytes_roundtrip():
    store = ObjectStore(_config())
    store.ensure_bucket()

    payload = b"hello, spectra"
    key = store.upload_bytes(
        payload, "exports/test/hello.bin", content_type="application/octet-stream"
    )
    assert key == "exports/test/hello.bin"
    assert store.object_exists(key) is True
    assert store.download_bytes(key) == payload


@mock_aws
def test_upload_file_and_download_file_roundtrip(tmp_path: Path):
    store = ObjectStore(_config())
    store.ensure_bucket()

    src = tmp_path / "in.csv"
    src.write_text("a,b,c\n1,2,3\n", encoding="utf-8")

    store.upload_file(src, "exports/cvd/x/y.csv", content_type="text/csv")

    dst = tmp_path / "subdir" / "out.csv"
    returned = store.download_file("exports/cvd/x/y.csv", dst)
    assert returned == dst
    assert dst.read_text(encoding="utf-8") == "a,b,c\n1,2,3\n"


@mock_aws
def test_object_exists_false_for_missing_key():
    store = ObjectStore(_config())
    store.ensure_bucket()
    assert store.object_exists("does/not/exist.txt") is False


@mock_aws
def test_presigned_url_is_well_formed():
    store = ObjectStore(_config())
    store.ensure_bucket()
    store.upload_bytes(b"x", "k.bin")
    url = store.presigned_url("k.bin", expiry_seconds=60)
    assert url.startswith("http")
    assert "spectra-lab-test" in url
    assert "X-Amz-Signature" in url
    assert "X-Amz-Expires=60" in url


@mock_aws
def test_delete_object_removes_it():
    store = ObjectStore(_config())
    store.ensure_bucket()
    store.upload_bytes(b"x", "k.bin")
    assert store.object_exists("k.bin")
    store.delete_object("k.bin")
    assert not store.object_exists("k.bin")


@mock_aws
def test_download_missing_key_raises_object_store_error(tmp_path: Path):
    store = ObjectStore(_config())
    store.ensure_bucket()
    with pytest.raises(ObjectStoreError):
        store.download_file("nope.bin", tmp_path / "out.bin")


def test_is_enabled_returns_false_without_bucket(monkeypatch):
    monkeypatch.delenv("MINIO_BUCKET", raising=False)
    monkeypatch.delenv("OBJECT_STORE_BUCKET", raising=False)
    monkeypatch.delenv("OBJECT_STORE_ENABLED", raising=False)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.setenv("OBJECT_STORE_ENDPOINT", "http://minio:9000")
    # No bucket *and* an endpoint with no creds → not configured.
    monkeypatch.setenv("OBJECT_STORE_BUCKET", "")
    assert is_enabled() is False


def test_is_enabled_explicit_disable_overrides_config(monkeypatch):
    monkeypatch.setenv("OBJECT_STORE_ENABLED", "false")
    monkeypatch.setenv("OBJECT_STORE_BUCKET", "spectra-lab")
    assert is_enabled() is False


def test_config_use_path_style_when_endpoint_set(monkeypatch):
    monkeypatch.setenv("OBJECT_STORE_ENDPOINT", "http://minio:9000")
    monkeypatch.setenv("OBJECT_STORE_BUCKET", "spectra-lab")
    cfg = ObjectStoreConfig.from_env()
    assert cfg.use_path_style is True
    assert cfg.endpoint_url == "http://minio:9000"


def test_config_no_endpoint_means_aws_default(monkeypatch):
    monkeypatch.delenv("OBJECT_STORE_ENDPOINT", raising=False)
    monkeypatch.delenv("MINIO_ENDPOINT", raising=False)
    monkeypatch.setenv("OBJECT_STORE_BUCKET", "spectra-lab")
    cfg = ObjectStoreConfig.from_env()
    assert cfg.use_path_style is False
    assert cfg.endpoint_url is None
