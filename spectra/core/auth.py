"""Authentication and RBAC for SPECTRA core modules.

Provides JWT-based authentication and role-based access control.
"""

import os
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
from enum import Enum as PyEnum

from fastapi import Depends, HTTPException, status, Header
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from pydantic import BaseModel, Field


# ============================================================================
# Configuration
# ============================================================================

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "dev-secret-key-change-in-production")
JWT_ALGORITHM = "HS256"
JWT_EXPIRATION_HOURS = 24


# ============================================================================
# Enums
# ============================================================================

class Role(str, PyEnum):
    """User roles with hierarchical permissions."""
    ADMIN = "admin"
    ENGINEER = "engineer"
    OPERATOR = "operator"
    VIEWER = "viewer"


class Permission(str, PyEnum):
    """Fine-grained permissions."""
    # PVD
    PVD_CREATE_RUN = "pvd:create_run"
    PVD_VIEW_RUN = "pvd:view_run"
    PVD_MANAGE_SPC = "pvd:manage_spc"

    # CMP
    CMP_CREATE_RUN = "cmp:create_run"
    CMP_VIEW_RUN = "cmp:view_run"
    CMP_MANAGE_SPC = "cmp:manage_spc"

    # SPC & Analytics
    SPC_VIEW_CHARTS = "spc:view_charts"
    SPC_CONFIGURE = "spc:configure"


# ============================================================================
# Role-Permission Mapping
# ============================================================================

ROLE_PERMISSIONS: Dict[Role, List[Permission]] = {
    Role.ADMIN: [
        Permission.PVD_CREATE_RUN,
        Permission.PVD_VIEW_RUN,
        Permission.PVD_MANAGE_SPC,
        Permission.CMP_CREATE_RUN,
        Permission.CMP_VIEW_RUN,
        Permission.CMP_MANAGE_SPC,
        Permission.SPC_VIEW_CHARTS,
        Permission.SPC_CONFIGURE,
    ],
    Role.ENGINEER: [
        Permission.PVD_CREATE_RUN,
        Permission.PVD_VIEW_RUN,
        Permission.PVD_MANAGE_SPC,
        Permission.CMP_CREATE_RUN,
        Permission.CMP_VIEW_RUN,
        Permission.CMP_MANAGE_SPC,
        Permission.SPC_VIEW_CHARTS,
        Permission.SPC_CONFIGURE,
    ],
    Role.OPERATOR: [
        Permission.PVD_CREATE_RUN,
        Permission.PVD_VIEW_RUN,
        Permission.CMP_CREATE_RUN,
        Permission.CMP_VIEW_RUN,
        Permission.SPC_VIEW_CHARTS,
    ],
    Role.VIEWER: [
        Permission.PVD_VIEW_RUN,
        Permission.CMP_VIEW_RUN,
        Permission.SPC_VIEW_CHARTS,
    ],
}


# ============================================================================
# Data Models
# ============================================================================

class User(BaseModel):
    """Authenticated user information."""
    user_id: str
    email: str
    org_id: str
    role: Role
    permissions: List[Permission] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TokenData(BaseModel):
    """JWT token payload."""
    user_id: str
    email: str
    org_id: str
    role: str
    exp: Optional[int] = None


# ============================================================================
# JWT Token Utilities
# ============================================================================

def create_access_token(
    user_id: str,
    email: str,
    org_id: str,
    role: Role,
    expires_delta: Optional[timedelta] = None
) -> str:
    """Create a JWT access token."""
    if expires_delta is None:
        expires_delta = timedelta(hours=JWT_EXPIRATION_HOURS)

    expire = datetime.utcnow() + expires_delta
    role_value = role.value if isinstance(role, Role) else role

    to_encode = {
        "user_id": user_id,
        "email": email,
        "org_id": org_id,
        "role": role_value,
        "exp": expire,
    }

    encoded_jwt = jwt.encode(to_encode, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)
    return encoded_jwt


def decode_token(token: str) -> TokenData:
    """Decode and validate JWT token."""
    try:
        payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])

        user_id: str = payload.get("user_id")
        email: str = payload.get("email")
        org_id: str = payload.get("org_id")
        role: str = payload.get("role")

        if user_id is None or email is None or org_id is None or role is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token payload",
                headers={"WWW-Authenticate": "Bearer"},
            )

        return TokenData(
            user_id=user_id,
            email=email,
            org_id=org_id,
            role=role,
            exp=payload.get("exp")
        )

    except JWTError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Could not validate credentials: {str(e)}",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ============================================================================
# FastAPI Security Dependencies
# ============================================================================

security = HTTPBearer()


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> User:
    """Get current authenticated user from JWT token."""
    token = credentials.credentials
    token_data = decode_token(token)

    role = Role(token_data.role)
    permissions = ROLE_PERMISSIONS.get(role, [])

    return User(
        user_id=token_data.user_id,
        email=token_data.email,
        org_id=token_data.org_id,
        role=role,
        permissions=permissions,
    )


async def get_optional_user(
    authorization: Optional[str] = Header(None)
) -> Optional[User]:
    """Get current user if authenticated, None otherwise."""
    if not authorization:
        return None

    if not authorization.startswith("Bearer "):
        return None

    token = authorization[7:]

    try:
        token_data = decode_token(token)
        role = Role(token_data.role)
        permissions = ROLE_PERMISSIONS.get(role, [])

        return User(
            user_id=token_data.user_id,
            email=token_data.email,
            org_id=token_data.org_id,
            role=role,
            permissions=permissions,
        )
    except HTTPException:
        return None


# ============================================================================
# Permission Checking
# ============================================================================

def require_permission(permission: Permission):
    """Dependency factory for permission-based access control."""
    async def permission_checker(user: User = Depends(get_current_user)) -> User:
        if permission not in user.permissions:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission denied. Required permission: {permission.value}",
            )
        return user

    return permission_checker


def require_role(min_role: Role):
    """Dependency factory for role-based access control."""
    role_hierarchy = {
        Role.ADMIN: 4,
        Role.ENGINEER: 3,
        Role.OPERATOR: 2,
        Role.VIEWER: 1,
    }

    async def role_checker(user: User = Depends(get_current_user)) -> User:
        if role_hierarchy.get(user.role, 0) < role_hierarchy.get(min_role, 0):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient role. Required: {min_role.value} or higher",
            )
        return user

    return role_checker


# ============================================================================
# Organization Access Control
# ============================================================================

def require_org_access(resource_org_id: str, user: User) -> None:
    """Check if user has access to a resource in a specific organization."""
    if user.org_id != resource_org_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied. Resource belongs to a different organization.",
        )


# ============================================================================
# Development Utilities
# ============================================================================

class DevAuth:
    """Development-only authentication bypass."""

    @staticmethod
    def create_dev_user(
        user_id: str = "dev-user-1",
        email: str = "dev@example.com",
        org_id: str = "org-1",
        role: Role = Role.ADMIN
    ) -> User:
        """Create a dev user with specified role."""
        return User(
            user_id=user_id,
            email=email,
            org_id=org_id,
            role=role,
            permissions=ROLE_PERMISSIONS.get(role, []),
        )

    @staticmethod
    def create_dev_token(
        user_id: str = "dev-user-1",
        email: str = "dev@example.com",
        org_id: str = "org-1",
        role: Role = Role.ADMIN
    ) -> str:
        """Create a development JWT token."""
        return create_access_token(user_id, email, org_id, role)


__all__ = [
    "Role",
    "Permission",
    "User",
    "TokenData",
    "ROLE_PERMISSIONS",
    "create_access_token",
    "decode_token",
    "get_current_user",
    "get_optional_user",
    "require_permission",
    "require_role",
    "require_org_access",
    "DevAuth",
]
