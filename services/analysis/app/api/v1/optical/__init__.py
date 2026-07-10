"""Optical-spectroscopy API (UV-Vis-NIR, FTIR, Raman)."""

from .routers import health_router, router

__all__ = ["router", "health_router"]
