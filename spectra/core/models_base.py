"""
SPECTRA Core Base Models
Shared declarative base and common model mixins
"""
from datetime import datetime
from sqlalchemy import Column, Integer, DateTime, String
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()


class TimestampMixin:
    """Mixin to add created_at and updated_at timestamps to models"""
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class AuditMixin(TimestampMixin):
    """Mixin to add audit fields including user tracking"""
    created_by = Column(String(100), nullable=True)
    updated_by = Column(String(100), nullable=True)
