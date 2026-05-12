"""
Request Logging and Audit Trail Middleware
Comprehensive logging of all API requests for debugging and compliance
"""

import time
import logging
from datetime import datetime
from typing import Callable, Optional, Dict, Any
from uuid import UUID, uuid4

import numpy as np
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import Message
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)


# ============================================================================
# Request Logging Middleware
# ============================================================================


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Middleware to log all HTTP requests and responses.

    Features:
    - Request/response logging
    - Performance timing
    - User identification
    - Error tracking
    - Request body capture (optional)
    - Response body capture (optional)
    """

    def __init__(
        self,
        app,
        log_request_body: bool = False,
        log_response_body: bool = False,
        exclude_paths: Optional[list] = None,
        max_body_size: int = 10000,
    ):
        """
        Initialize request logging middleware.

        Args:
            app: FastAPI application
            log_request_body: Whether to log request bodies
            log_response_body: Whether to log response bodies
            exclude_paths: List of paths to exclude from logging
            max_body_size: Maximum body size to log (bytes)
        """
        super().__init__(app)
        self.log_request_body = log_request_body
        self.log_response_body = log_response_body
        self.exclude_paths = exclude_paths or ["/health", "/metrics", "/docs", "/openapi.json"]
        self.max_body_size = max_body_size

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process and log HTTP request"""

        # Skip excluded paths
        if any(request.url.path.startswith(path) for path in self.exclude_paths):
            return await call_next(request)

        # Generate request ID
        request_id = str(uuid4())
        request.state.request_id = request_id

        # Capture request start time
        start_time = time.time()

        # Extract user information if available
        user_id = None
        user_email = None
        org_id = None

        if hasattr(request.state, "user"):
            user = request.state.user
            user_id = str(user.id) if hasattr(user, "id") else None
            user_email = user.email if hasattr(user, "email") else None
            org_id = str(user.organization_id) if hasattr(user, "organization_id") else None

        # Capture request body if enabled
        request_body = None
        if self.log_request_body and request.method in ["POST", "PUT", "PATCH"]:
            try:
                body_bytes = await request.body()
                if len(body_bytes) <= self.max_body_size:
                    request_body = body_bytes.decode("utf-8")
                else:
                    request_body = f"<body too large: {len(body_bytes)} bytes>"

                # Restore body for downstream processing
                async def receive() -> Message:
                    return {"type": "http.request", "body": body_bytes}

                request._receive = receive
            except Exception as e:
                logger.warning(f"Failed to capture request body: {e}")
                request_body = "<error capturing body>"

        # Log request
        logger.info(
            f"Request started: {request.method} {request.url.path} "
            f"[ID: {request_id}] "
            f"[User: {user_email or 'anonymous'}] "
            f"[IP: {request.client.host if request.client else 'unknown'}]"
        )

        # Process request
        try:
            response = await call_next(request)
        except Exception as e:
            # Log error
            duration_ms = (time.time() - start_time) * 1000

            logger.error(
                f"Request failed: {request.method} {request.url.path} "
                f"[ID: {request_id}] "
                f"[Duration: {duration_ms:.2f}ms] "
                f"[Error: {str(e)}]"
            )

            # Create audit trail entry for error
            await self._create_audit_entry(
                request=request,
                request_id=request_id,
                status_code=500,
                duration_ms=duration_ms,
                user_id=user_id,
                org_id=org_id,
                request_body=request_body,
                response_body=None,
                error=str(e),
            )

            raise

        # Calculate duration
        duration_ms = (time.time() - start_time) * 1000

        # Capture response body if enabled
        response_body = None
        if self.log_response_body and response.status_code < 400:
            # Note: Capturing response body is complex with streaming responses
            # This is a simplified version for JSON responses
            try:
                if hasattr(response, "body"):
                    body_bytes = response.body
                    if len(body_bytes) <= self.max_body_size:
                        response_body = body_bytes.decode("utf-8")
                    else:
                        response_body = f"<body too large: {len(body_bytes)} bytes>"
            except Exception as e:
                logger.warning(f"Failed to capture response body: {e}")
                response_body = "<error capturing body>"

        # Log response
        log_level = logging.INFO if response.status_code < 400 else logging.WARNING

        logger.log(
            log_level,
            f"Request completed: {request.method} {request.url.path} "
            f"[ID: {request_id}] "
            f"[Status: {response.status_code}] "
            f"[Duration: {duration_ms:.2f}ms] "
            f"[User: {user_email or 'anonymous'}]",
        )

        # Create audit trail entry
        await self._create_audit_entry(
            request=request,
            request_id=request_id,
            status_code=response.status_code,
            duration_ms=duration_ms,
            user_id=user_id,
            org_id=org_id,
            request_body=request_body,
            response_body=response_body,
        )

        # Add request ID to response headers
        response.headers["X-Request-ID"] = request_id

        return response

    async def _create_audit_entry(
        self,
        request: Request,
        request_id: str,
        status_code: int,
        duration_ms: float,
        user_id: Optional[str] = None,
        org_id: Optional[str] = None,
        request_body: Optional[str] = None,
        response_body: Optional[str] = None,
        error: Optional[str] = None,
    ):
        """
        Create audit trail database entry.

        Args:
            request: FastAPI request object
            request_id: Unique request ID
            status_code: HTTP status code
            duration_ms: Request duration in milliseconds
            user_id: User ID if authenticated
            org_id: Organization ID if authenticated
            request_body: Request body (if captured)
            response_body: Response body (if captured)
            error: Error message (if failed)
        """
        try:
            # Import here to avoid circular dependencies
            from services.shared.db.models import AuditLog
            from services.shared.db.base import SessionLocal

            # Extract query parameters
            query_params = dict(request.query_params) if request.query_params else None

            # Extract request headers (filtered)
            headers = dict(request.headers)
            # Remove sensitive headers
            headers.pop("authorization", None)
            headers.pop("cookie", None)

            # Create audit log entry
            db = SessionLocal()
            try:
                audit_entry = AuditLog(
                    id=UUID(request_id),
                    organization_id=UUID(org_id) if org_id else None,
                    user_id=UUID(user_id) if user_id else None,
                    action=f"{request.method} {request.url.path}",
                    resource_type="api_request",
                    resource_id=None,
                    method=request.method,
                    path=str(request.url.path),
                    query_params=query_params,
                    request_body=request_body,
                    response_body=response_body,
                    status_code=status_code,
                    duration_ms=duration_ms,
                    ip_address=request.client.host if request.client else None,
                    user_agent=headers.get("user-agent"),
                    error_message=error,
                    headers=headers,
                    timestamp=datetime.utcnow(),
                )

                db.add(audit_entry)
                db.commit()

            except Exception as e:
                logger.error(f"Failed to create audit log entry: {e}")
                db.rollback()
            finally:
                db.close()

        except Exception as e:
            # Don't fail the request if audit logging fails
            logger.error(f"Audit logging error: {e}")


# ============================================================================
# Performance Monitoring Middleware
# ============================================================================


class PerformanceMonitoringMiddleware(BaseHTTPMiddleware):
    """
    Middleware for monitoring API performance metrics.

    Tracks:
    - Request counts
    - Response times (percentiles)
    - Error rates
    - Slow endpoint detection
    """

    def __init__(
        self,
        app,
        slow_request_threshold_ms: float = 1000.0,
    ):
        """
        Initialize performance monitoring middleware.

        Args:
            app: FastAPI application
            slow_request_threshold_ms: Threshold for slow request warnings
        """
        super().__init__(app)
        self.slow_request_threshold_ms = slow_request_threshold_ms
        self.request_stats: Dict[str, list] = {}

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Monitor request performance"""

        start_time = time.time()

        # Process request
        response = await call_next(request)

        # Calculate duration
        duration_ms = (time.time() - start_time) * 1000

        # Track stats by endpoint
        endpoint_key = f"{request.method} {request.url.path}"

        if endpoint_key not in self.request_stats:
            self.request_stats[endpoint_key] = []

        self.request_stats[endpoint_key].append(
            {
                "duration_ms": duration_ms,
                "status_code": response.status_code,
                "timestamp": datetime.utcnow(),
            }
        )

        # Warn on slow requests
        if duration_ms > self.slow_request_threshold_ms:
            logger.warning(
                f"Slow request detected: {endpoint_key} took {duration_ms:.2f}ms "
                f"(threshold: {self.slow_request_threshold_ms}ms)"
            )

        # Add performance headers
        response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"

        return response

    def get_stats(self, endpoint: Optional[str] = None) -> Dict[str, Any]:
        """
        Get performance statistics.

        Args:
            endpoint: Specific endpoint to get stats for (None for all)

        Returns:
            Dictionary with performance metrics
        """
        if endpoint:
            if endpoint not in self.request_stats:
                return {"error": "No data for endpoint"}

            data = self.request_stats[endpoint]
        else:
            # Aggregate all endpoints
            data = []
            for endpoint_data in self.request_stats.values():
                data.extend(endpoint_data)

        if not data:
            return {"error": "No data available"}

        durations = [d["duration_ms"] for d in data]

        return {
            "total_requests": len(data),
            "mean_duration_ms": np.mean(durations),
            "median_duration_ms": np.median(durations),
            "p95_duration_ms": np.percentile(durations, 95),
            "p99_duration_ms": np.percentile(durations, 99),
            "min_duration_ms": np.min(durations),
            "max_duration_ms": np.max(durations),
            "error_count": sum(1 for d in data if d["status_code"] >= 400),
            "error_rate": sum(1 for d in data if d["status_code"] >= 400) / len(data),
        }


# ============================================================================
# User Action Tracking
# ============================================================================


class UserActionTracker:
    """
    Track specific user actions for compliance and analytics.

    Actions tracked:
    - Recipe creation/modification
    - Run execution
    - Data export
    - Configuration changes
    - User management
    """

    @staticmethod
    async def track_action(
        db: Session,
        user_id: UUID,
        org_id: UUID,
        action: str,
        resource_type: str,
        resource_id: Optional[UUID] = None,
        details: Optional[Dict[str, Any]] = None,
        ip_address: Optional[str] = None,
    ) -> UUID:
        """
        Track a user action.

        Args:
            db: Database session
            user_id: User performing action
            org_id: Organization ID
            action: Action description
            resource_type: Type of resource affected
            resource_id: ID of resource affected
            details: Additional details (JSON)
            ip_address: User IP address

        Returns:
            Audit entry ID
        """
        try:
            from services.shared.db.models import AuditLog

            audit_entry = AuditLog(
                id=uuid4(),
                organization_id=org_id,
                user_id=user_id,
                action=action,
                resource_type=resource_type,
                resource_id=resource_id,
                details=details,
                ip_address=ip_address,
                timestamp=datetime.utcnow(),
            )

            db.add(audit_entry)
            db.commit()
            db.refresh(audit_entry)

            logger.info(
                f"User action tracked: {action} "
                f"[User: {user_id}] "
                f"[Resource: {resource_type}:{resource_id}]"
            )

            return audit_entry.id

        except Exception as e:
            logger.error(f"Failed to track user action: {e}")
            db.rollback()
            raise


# ============================================================================
# Audit Log Query Utilities
# ============================================================================


class AuditLogQuery:
    """Helper class for querying audit logs"""

    @staticmethod
    def get_user_actions(
        db: Session,
        user_id: UUID,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: int = 100,
    ) -> list:
        """Get audit log entries for a user"""
        from services.shared.db.models import AuditLog

        query = db.query(AuditLog).filter(AuditLog.user_id == user_id)

        if start_date:
            query = query.filter(AuditLog.timestamp >= start_date)

        if end_date:
            query = query.filter(AuditLog.timestamp <= end_date)

        return query.order_by(AuditLog.timestamp.desc()).limit(limit).all()

    @staticmethod
    def get_resource_history(
        db: Session,
        resource_type: str,
        resource_id: UUID,
        limit: int = 50,
    ) -> list:
        """Get audit log entries for a specific resource"""
        from services.shared.db.models import AuditLog

        return (
            db.query(AuditLog)
            .filter(
                AuditLog.resource_type == resource_type,
                AuditLog.resource_id == resource_id,
            )
            .order_by(AuditLog.timestamp.desc())
            .limit(limit)
            .all()
        )

    @staticmethod
    def get_failed_requests(
        db: Session,
        org_id: UUID,
        hours: int = 24,
        limit: int = 100,
    ) -> list:
        """Get failed API requests in the last N hours"""
        from services.shared.db.models import AuditLog
        from datetime import timedelta

        cutoff_time = datetime.utcnow() - timedelta(hours=hours)

        return (
            db.query(AuditLog)
            .filter(
                AuditLog.organization_id == org_id,
                AuditLog.status_code >= 400,
                AuditLog.timestamp >= cutoff_time,
            )
            .order_by(AuditLog.timestamp.desc())
            .limit(limit)
            .all()
        )
