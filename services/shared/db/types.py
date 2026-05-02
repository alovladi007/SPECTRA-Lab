"""Shared SQLAlchemy column types.

Provides cross-dialect type wrappers so models can be authored once and
work against both PostgreSQL (production) and SQLite (in-memory tests).

The motivating case is JSONB: the platform's models use it heavily for
flexible metadata fields (Organization.settings, Sample.extra_metadata,
Run.parameters, telemetry blobs, ML feature stores, etc.). On PostgreSQL
JSONB is a first-class type with indexing and operator support; on
SQLite there's no equivalent, but plain JSON (TEXT-backed) is enough
for tests since they don't exercise PG-specific operators.

Usage:
    from services.shared.db.types import JSONBCompat
    settings = Column(JSONBCompat, server_default='{}')

Authored in Session 2.1b to unblock the test fixture in
services/shared/tests/conftest.py — Base.metadata.create_all against
SQLite was failing on `column 'settings': can't render element of type
JSONB`.
"""

from __future__ import annotations

import uuid

from sqlalchemy import CHAR, JSON
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.types import TypeDecorator


class JSONBCompat(TypeDecorator):
    """JSONB on PostgreSQL, JSON on every other dialect.

    Uses sqlalchemy's `load_dialect_impl` to swap the underlying column
    type per dialect at DDL/compile time. Application-level semantics
    are unchanged: read/write Python dicts and lists.

    Caveats — PostgreSQL-specific JSONB features (the @>, ?, ?| operators,
    GIN indexing, jsonb_path_ops, etc.) are not portable. If a query uses
    them, it will only run against the Postgres backend. The test
    backend (SQLite) supports basic key access via JSON1 if needed, but
    most tests only need to round-trip dicts/lists, which works.
    """

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(JSONB())
        return dialect.type_descriptor(JSON())


class UUIDCompat(TypeDecorator):
    """PostgreSQL UUID on PG, CHAR(36) on every other dialect.

    Postgres has a native UUID type with binary storage; SQLite has no
    UUID type, so we serialize as a 36-character lowercase string with
    hyphens (the canonical UUID format). Python-side, values stay as
    `uuid.UUID` instances on read and accept either UUID or str on write.

    The `as_uuid` constructor kwarg is accepted for compatibility with
    the PostgreSQL UUID() signature (so existing column definitions like
    `Column(UUID(as_uuid=True))` keep working when the import is
    swapped) but is effectively ignored — this type always returns
    Python `uuid.UUID` instances on read.
    """

    impl = CHAR
    cache_ok = True

    def __init__(self, as_uuid: bool = True, **kwargs):
        # as_uuid is always honored (we always return uuid.UUID); kept
        # in the signature so callers can pass it without breakage.
        self.as_uuid = as_uuid
        super().__init__(**kwargs)

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(UUID(as_uuid=True))
        return dialect.type_descriptor(CHAR(36))

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql":
            return value
        if isinstance(value, uuid.UUID):
            return str(value)
        return str(uuid.UUID(value))

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        if isinstance(value, uuid.UUID):
            return value
        return uuid.UUID(value)


class ArrayCompat(TypeDecorator):
    """PostgreSQL ARRAY(item_type) on PG, JSON on every other dialect.

    Postgres has native typed arrays with operators; SQLite has none.
    On non-PG dialects we serialize as JSON, which round-trips Python
    lists transparently. The element type hint (e.g., ARRAY(Float),
    ARRAY(Text), ARRAY(UUID(as_uuid=True))) is preserved on PG and
    ignored on SQLite — element-level type checking falls to the
    application.

    Usage matches sqlalchemy.dialects.postgresql.ARRAY:
        Column(ArrayCompat(Float))
        Column(ArrayCompat(UUIDCompat(as_uuid=True)))
    """

    impl = JSON
    cache_ok = True

    def __init__(self, item_type, **kwargs):
        self.item_type = item_type
        super().__init__(**kwargs)

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(ARRAY(self.item_type))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if dialect.name == "postgresql":
            return value
        # Non-PG: serialize uuid.UUID elements to strings for JSON storage
        return [str(v) if isinstance(v, uuid.UUID) else v for v in value]
