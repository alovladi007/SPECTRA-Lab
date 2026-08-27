"""LIMS API routes."""

from .account import router as account_router
from .auth import router as auth_router
from .samples import router as samples_router
from .recipes import router as recipes_router
from .sops import router as sops_router
from .eln import router as eln_router
from .users import router as users_router
from .signatures import router as signatures_router
from .custody import router as custody_router
from .reports import router as reports_router
from .search import router as search_router
from .notifications import router as notifications_router

__all__ = [
    "auth_router",
    "samples_router",
    "recipes_router",
    "sops_router",
    "eln_router",
    "users_router",
    "signatures_router",
    "custody_router",
    "reports_router",
    "search_router",
    "notifications_router",
]
