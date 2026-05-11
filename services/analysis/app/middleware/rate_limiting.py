"""
Rate Limiting Middleware
Token bucket and sliding window rate limiting for API protection
"""

import time
import logging
from typing import Callable, Optional, Dict, Tuple
from datetime import datetime, timedelta
from collections import defaultdict, deque

from fastapi import Request, Response, HTTPException, status
from starlette.middleware.base import BaseHTTPMiddleware
import redis
from redis import Redis

logger = logging.getLogger(__name__)


# ============================================================================
# In-Memory Token Bucket Rate Limiter
# ============================================================================


class TokenBucket:
    """
    Token bucket algorithm for rate limiting.

    Allows bursts up to bucket capacity, then enforces steady rate.
    """

    def __init__(
        self,
        capacity: int,
        refill_rate: float,
        refill_interval: float = 1.0,
    ):
        """
        Initialize token bucket.

        Args:
            capacity: Maximum tokens in bucket
            refill_rate: Tokens added per refill interval
            refill_interval: Seconds between refills
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.refill_interval = refill_interval

        self.tokens = capacity
        self.last_refill = time.time()

    def consume(self, tokens: int = 1) -> bool:
        """
        Attempt to consume tokens.

        Args:
            tokens: Number of tokens to consume

        Returns:
            True if tokens were consumed, False if insufficient
        """
        # Refill tokens based on time elapsed
        now = time.time()
        time_elapsed = now - self.last_refill

        if time_elapsed >= self.refill_interval:
            intervals = time_elapsed / self.refill_interval
            tokens_to_add = intervals * self.refill_rate
            self.tokens = min(self.capacity, self.tokens + tokens_to_add)
            self.last_refill = now

        # Consume tokens if available
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True

        return False

    def get_wait_time(self, tokens: int = 1) -> float:
        """
        Get time to wait until tokens are available.

        Args:
            tokens: Number of tokens needed

        Returns:
            Seconds to wait (0 if tokens available now)
        """
        if self.tokens >= tokens:
            return 0.0

        tokens_needed = tokens - self.tokens
        intervals_needed = tokens_needed / self.refill_rate

        return intervals_needed * self.refill_interval


# ============================================================================
# Sliding Window Rate Limiter
# ============================================================================


class SlidingWindowRateLimiter:
    """
    Sliding window rate limiter using timestamps.

    More accurate than fixed windows, prevents boundary issues.
    """

    def __init__(self, max_requests: int, window_seconds: int):
        """
        Initialize sliding window rate limiter.

        Args:
            max_requests: Maximum requests in window
            window_seconds: Time window in seconds
        """
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests: Dict[str, deque] = defaultdict(deque)

    def is_allowed(self, key: str) -> Tuple[bool, Optional[float]]:
        """
        Check if request is allowed.

        Args:
            key: Unique identifier (IP, user ID, etc.)

        Returns:
            Tuple of (allowed, retry_after_seconds)
        """
        now = time.time()
        window_start = now - self.window_seconds

        # Clean old requests
        request_queue = self.requests[key]
        while request_queue and request_queue[0] < window_start:
            request_queue.popleft()

        # Check if under limit
        if len(request_queue) < self.max_requests:
            request_queue.append(now)
            return True, None

        # Calculate retry time
        oldest_request = request_queue[0]
        retry_after = oldest_request + self.window_seconds - now

        return False, max(0, retry_after)

    def cleanup(self):
        """Remove expired entries to free memory"""
        now = time.time()
        window_start = now - self.window_seconds

        keys_to_remove = []

        for key, request_queue in self.requests.items():
            # Clean old requests
            while request_queue and request_queue[0] < window_start:
                request_queue.popleft()

            # Remove empty queues
            if not request_queue:
                keys_to_remove.append(key)

        for key in keys_to_remove:
            del self.requests[key]


# ============================================================================
# Redis-Based Distributed Rate Limiter
# ============================================================================


class RedisRateLimiter:
    """
    Redis-based rate limiter for distributed systems.

    Uses Redis for shared state across multiple API instances.
    """

    def __init__(
        self,
        redis_client: Redis,
        max_requests: int,
        window_seconds: int,
        key_prefix: str = "ratelimit",
    ):
        """
        Initialize Redis rate limiter.

        Args:
            redis_client: Redis client instance
            max_requests: Maximum requests in window
            window_seconds: Time window in seconds
            key_prefix: Prefix for Redis keys
        """
        self.redis = redis_client
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.key_prefix = key_prefix

    def is_allowed(self, identifier: str) -> Tuple[bool, Optional[float]]:
        """
        Check if request is allowed using Redis.

        Args:
            identifier: Unique identifier (IP, user ID, etc.)

        Returns:
            Tuple of (allowed, retry_after_seconds)
        """
        key = f"{self.key_prefix}:{identifier}"
        now = time.time()
        window_start = now - self.window_seconds

        try:
            # Use Redis transaction
            pipe = self.redis.pipeline()

            # Remove old entries
            pipe.zremrangebyscore(key, 0, window_start)

            # Count requests in window
            pipe.zcard(key)

            # Add current request
            pipe.zadd(key, {str(now): now})

            # Set expiry
            pipe.expire(key, self.window_seconds + 1)

            results = pipe.execute()

            # Check count (after cleanup, before adding new)
            count = results[1]

            if count < self.max_requests:
                return True, None

            # Get oldest request in window
            oldest = self.redis.zrange(key, 0, 0, withscores=True)
            if oldest:
                oldest_timestamp = oldest[0][1]
                retry_after = oldest_timestamp + self.window_seconds - now
                return False, max(0, retry_after)

            return False, self.window_seconds

        except redis.RedisError as e:
            logger.error(f"Redis rate limiting error: {e}")
            # Fail open - allow request if Redis is down
            return True, None


# ============================================================================
# Rate Limiting Middleware
# ============================================================================


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware for rate limiting API requests.

    Supports:
    - Per-IP rate limiting
    - Per-user rate limiting
    - Per-endpoint rate limiting
    - Tiered limits by user role
    - Burst allowance with token bucket
    """

    def __init__(
        self,
        app,
        default_limit: int = 100,
        window_seconds: int = 60,
        redis_url: Optional[str] = None,
        enable_burst: bool = True,
        burst_capacity: int = 20,
        exclude_paths: Optional[list] = None,
        user_tier_limits: Optional[Dict[str, int]] = None,
    ):
        """
        Initialize rate limiting middleware.

        Args:
            app: FastAPI application
            default_limit: Default requests per window
            window_seconds: Time window in seconds
            redis_url: Redis URL for distributed limiting (optional)
            enable_burst: Enable burst allowance
            burst_capacity: Burst bucket capacity
            exclude_paths: Paths to exclude from rate limiting
            user_tier_limits: Custom limits by user role
        """
        super().__init__(app)
        self.default_limit = default_limit
        self.window_seconds = window_seconds
        self.enable_burst = enable_burst
        self.burst_capacity = burst_capacity
        self.exclude_paths = exclude_paths or ["/health", "/metrics", "/docs", "/openapi.json"]
        self.user_tier_limits = user_tier_limits or {
            "admin": 1000,
            "pi": 500,
            "engineer": 200,
            "technician": 100,
            "viewer": 50,
        }

        # Initialize rate limiter
        if redis_url:
            try:
                self.redis = Redis.from_url(redis_url, decode_responses=False)
                self.limiter = RedisRateLimiter(
                    redis_client=self.redis,
                    max_requests=default_limit,
                    window_seconds=window_seconds,
                )
                self.distributed = True
                logger.info("Using distributed Redis rate limiter")
            except Exception as e:
                logger.error(f"Failed to connect to Redis: {e}. Using in-memory limiter.")
                self.limiter = SlidingWindowRateLimiter(default_limit, window_seconds)
                self.distributed = False
        else:
            self.limiter = SlidingWindowRateLimiter(default_limit, window_seconds)
            self.distributed = False
            logger.info("Using in-memory rate limiter")

        # Token bucket for burst handling
        if enable_burst:
            self.burst_buckets: Dict[str, TokenBucket] = {}

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Apply rate limiting to request"""

        # Skip excluded paths
        if any(request.url.path.startswith(path) for path in self.exclude_paths):
            return await call_next(request)

        # Identify the requester
        identifier = self._get_identifier(request)

        # Get rate limit for this user
        limit = self._get_limit(request)

        # Check burst allowance first (if enabled)
        if self.enable_burst:
            if identifier not in self.burst_buckets:
                self.burst_buckets[identifier] = TokenBucket(
                    capacity=self.burst_capacity,
                    refill_rate=self.burst_capacity / 60.0,  # Refill over 1 minute
                )

            if self.burst_buckets[identifier].consume(1):
                # Burst token available - allow immediately
                response = await call_next(request)
                self._add_rate_limit_headers(response, limit, limit, 0)
                return response

        # Check sliding window limit
        if not self.distributed:
            # Update limit for in-memory limiter
            self.limiter.max_requests = limit

        allowed, retry_after = self.limiter.is_allowed(identifier)

        if not allowed:
            # Rate limit exceeded
            logger.warning(
                f"Rate limit exceeded: {identifier} "
                f"[Path: {request.url.path}] "
                f"[Retry after: {retry_after:.1f}s]"
            )

            # Return 429 Too Many Requests
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Retry after {int(retry_after) + 1} seconds.",
                headers={
                    "Retry-After": str(int(retry_after) + 1),
                    "X-RateLimit-Limit": str(limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(int(time.time() + retry_after)),
                },
            )

        # Process request
        response = await call_next(request)

        # Add rate limit headers
        remaining = self._get_remaining(identifier, limit)
        reset_time = int(time.time() + self.window_seconds)

        self._add_rate_limit_headers(response, limit, remaining, reset_time)

        return response

    def _get_identifier(self, request: Request) -> str:
        """
        Get unique identifier for rate limiting.

        Priority:
        1. Authenticated user ID
        2. API key
        3. IP address
        """
        # Try to get user ID
        if hasattr(request.state, "user") and request.state.user:
            return f"user:{request.state.user.id}"

        # Try to get API key
        api_key = request.headers.get("X-API-Key")
        if api_key:
            return f"apikey:{api_key}"

        # Fall back to IP address
        if request.client:
            return f"ip:{request.client.host}"

        return "unknown"

    def _get_limit(self, request: Request) -> int:
        """
        Get rate limit for request based on user role.

        Args:
            request: FastAPI request

        Returns:
            Rate limit (requests per window)
        """
        # Check if user is authenticated
        if hasattr(request.state, "user") and request.state.user:
            user = request.state.user
            role = user.role if hasattr(user, "role") else "viewer"
            return self.user_tier_limits.get(role, self.default_limit)

        # Unauthenticated requests get default/lowest limit
        return min(self.default_limit, self.user_tier_limits.get("viewer", 50))

    def _get_remaining(self, identifier: str, limit: int) -> int:
        """
        Get remaining requests in current window.

        Args:
            identifier: Request identifier
            limit: Rate limit

        Returns:
            Remaining requests
        """
        if self.distributed:
            # For Redis, we need to query current count
            try:
                key = f"{self.limiter.key_prefix}:{identifier}"
                now = time.time()
                window_start = now - self.window_seconds
                count = self.redis.zcount(key, window_start, now)
                return max(0, limit - count)
            except Exception as e:
                logger.error(f"Error getting remaining count: {e}")
                return 0
        else:
            # For in-memory, check queue length
            if identifier in self.limiter.requests:
                count = len(self.limiter.requests[identifier])
                return max(0, limit - count)
            return limit

    def _add_rate_limit_headers(
        self,
        response: Response,
        limit: int,
        remaining: int,
        reset_time: int,
    ):
        """
        Add rate limit headers to response.

        Args:
            response: Response object
            limit: Rate limit
            remaining: Remaining requests
            reset_time: Unix timestamp when limit resets
        """
        response.headers["X-RateLimit-Limit"] = str(limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(reset_time)


# ============================================================================
# Endpoint-Specific Rate Limiting Decorator
# ============================================================================


def rate_limit(
    max_requests: int,
    window_seconds: int = 60,
    key_func: Optional[Callable] = None,
):
    """
    Decorator for endpoint-specific rate limiting.

    Args:
        max_requests: Maximum requests in window
        window_seconds: Time window in seconds
        key_func: Function to extract rate limit key from request

    Example:
        @app.get("/expensive-operation")
        @rate_limit(max_requests=10, window_seconds=60)
        async def expensive_op():
            return {"status": "ok"}
    """
    limiter = SlidingWindowRateLimiter(max_requests, window_seconds)

    def decorator(func):
        async def wrapper(request: Request, *args, **kwargs):
            # Get identifier
            if key_func:
                identifier = key_func(request)
            elif hasattr(request.state, "user"):
                identifier = f"user:{request.state.user.id}"
            elif request.client:
                identifier = f"ip:{request.client.host}"
            else:
                identifier = "unknown"

            # Check limit
            allowed, retry_after = limiter.is_allowed(identifier)

            if not allowed:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Rate limit exceeded for this endpoint. Retry after {int(retry_after) + 1} seconds.",
                    headers={"Retry-After": str(int(retry_after) + 1)},
                )

            return await func(request, *args, **kwargs)

        return wrapper

    return decorator
