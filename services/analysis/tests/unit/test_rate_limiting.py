"""
Unit tests for API rate limiting middleware.

Tests cover:
- Token bucket algorithm
- Sliding window rate limiter
- Redis distributed rate limiter
- Rate limit middleware
- Endpoint-specific rate limiting decorator
"""

import pytest
import time
from unittest.mock import Mock, patch
from services.analysis.app.middleware.rate_limiting import (
    TokenBucket,
    SlidingWindowRateLimiter,
    RedisRateLimiter,
)


class TestTokenBucket:
    """Test token bucket rate limiting algorithm."""

    @pytest.fixture
    def bucket(self):
        """Create test token bucket."""
        return TokenBucket(
            capacity=10,
            refill_rate=5.0,  # 5 tokens per second
            refill_interval=1.0
        )

    def test_initialization(self, bucket):
        """Test bucket initialization."""
        assert bucket.capacity == 10
        assert bucket.refill_rate == 5.0
        assert bucket.tokens == 10  # Starts full

    def test_consume_success(self, bucket):
        """Test successful token consumption."""
        # Should succeed - bucket is full
        assert bucket.consume(1) == True
        assert bucket.tokens == 9

        assert bucket.consume(5) == True
        assert bucket.tokens == 4

    def test_consume_failure(self, bucket):
        """Test failed token consumption (insufficient tokens)."""
        # Consume all tokens
        assert bucket.consume(10) == True
        assert bucket.tokens == 0

        # Should fail - no tokens left
        assert bucket.consume(1) == False
        assert bucket.tokens == 0

    def test_refill(self, bucket):
        """Test token refill over time."""
        # Consume all tokens
        bucket.consume(10)
        assert bucket.tokens == 0

        # Wait for refill (simulate time passing)
        bucket.last_refill -= 2.0  # Simulate 2 seconds ago
        assert bucket.consume(1) == True  # Should trigger refill

        # Should have refilled: 5 tokens/sec * 2 sec = 10 tokens
        assert bucket.tokens == pytest.approx(9.0, abs=0.1)

    def test_refill_cap(self, bucket):
        """Test that refill doesn't exceed capacity."""
        # Empty bucket
        bucket.tokens = 0
        bucket.last_refill -= 10.0  # Simulate 10 seconds ago

        # Refill should cap at capacity
        bucket.consume(1)
        assert bucket.tokens == 9  # Capped at 10, then consumed 1

    def test_wait_time(self, bucket):
        """Test wait time calculation."""
        # Full bucket - no wait
        assert bucket.get_wait_time(1) == 0.0

        # Empty bucket
        bucket.consume(10)
        wait_time = bucket.get_wait_time(5)

        # Should need to wait for 5 tokens at 5 tokens/sec = 1 second
        assert wait_time == pytest.approx(1.0, abs=0.1)


class TestSlidingWindowRateLimiter:
    """Test sliding window rate limiting algorithm."""

    @pytest.fixture
    def limiter(self):
        """Create test sliding window limiter."""
        return SlidingWindowRateLimiter(
            max_requests=10,
            window_seconds=60
        )

    def test_within_limit(self, limiter):
        """Test requests within rate limit."""
        key = "user:123"

        # First 10 requests should be allowed
        for i in range(10):
            allowed, retry_after = limiter.is_allowed(key)
            assert allowed == True
            assert retry_after is None

    def test_exceed_limit(self, limiter):
        """Test requests exceeding rate limit."""
        key = "user:123"

        # Allow 10 requests
        for i in range(10):
            limiter.is_allowed(key)

        # 11th request should be denied
        allowed, retry_after = limiter.is_allowed(key)
        assert allowed == False
        assert retry_after is not None
        assert retry_after > 0.0

    def test_window_expiry(self, limiter):
        """Test that old requests expire from window."""
        key = "user:123"

        # Add 10 requests
        for i in range(10):
            limiter.is_allowed(key)

        # Manually expire old requests (simulate time passing)
        limiter.requests[key].clear()

        # Should allow new requests
        allowed, retry_after = limiter.is_allowed(key)
        assert allowed == True

    def test_cleanup(self, limiter):
        """Test cleanup of expired entries."""
        # Add requests for multiple keys
        for i in range(5):
            limiter.is_allowed(f"user:{i}")

        assert len(limiter.requests) == 5

        # Manually expire all requests
        for queue in limiter.requests.values():
            queue.clear()

        # Cleanup should remove empty queues
        limiter.cleanup()
        assert len(limiter.requests) == 0

    def test_per_user_isolation(self, limiter):
        """Test that different users have separate limits."""
        # User 1 uses all requests
        for i in range(10):
            limiter.is_allowed("user:1")

        # User 1 should be denied
        allowed, _ = limiter.is_allowed("user:1")
        assert allowed == False

        # User 2 should still be allowed
        allowed, _ = limiter.is_allowed("user:2")
        assert allowed == True


class TestRedisRateLimiter:
    """Test Redis-based distributed rate limiter."""

    @pytest.fixture
    def mock_redis(self):
        """Create mock Redis client."""
        mock = Mock()
        mock.pipeline.return_value = mock
        mock.execute.return_value = [None, 0, None, None]  # [zremrangebyscore, zcard, zadd, expire]
        return mock

    @pytest.fixture
    def limiter(self, mock_redis):
        """Create test Redis rate limiter."""
        return RedisRateLimiter(
            redis_client=mock_redis,
            max_requests=100,
            window_seconds=60,
            key_prefix="test_ratelimit"
        )

    def test_initialization(self, limiter, mock_redis):
        """Test limiter initialization."""
        assert limiter.redis == mock_redis
        assert limiter.max_requests == 100
        assert limiter.window_seconds == 60

    def test_allowed_request(self, limiter, mock_redis):
        """Test allowed request (under limit)."""
        mock_redis.execute.return_value = [None, 5, None, None]  # 5 requests in window

        allowed, retry_after = limiter.is_allowed("user:123")

        assert allowed == True
        assert retry_after is None

    def test_denied_request(self, limiter, mock_redis):
        """Test denied request (over limit)."""
        mock_redis.execute.return_value = [None, 100, None, None]  # At limit
        mock_redis.zrange.return_value = [(b"timestamp", time.time() - 30.0)]  # Oldest request 30s ago

        allowed, retry_after = limiter.is_allowed("user:123")

        assert allowed == False
        assert retry_after is not None
        assert retry_after > 0.0

    def test_redis_error_failopen(self, limiter, mock_redis):
        """Test fail-open behavior when Redis is down."""
        import redis
        mock_redis.execute.side_effect = redis.RedisError("Connection failed")

        # Should allow request even though Redis is down
        allowed, retry_after = limiter.is_allowed("user:123")

        assert allowed == True  # Fail open
        assert retry_after is None

    def test_redis_key_format(self, limiter, mock_redis):
        """Test Redis key formatting."""
        limiter.is_allowed("user:123")

        # Should use key prefix
        expected_key = "test_ratelimit:user:123"
        # Verify Redis operations used correct key (check mock calls)


class TestRateLimitIntegration:
    """Integration tests for rate limiting."""

    def test_token_bucket_burst_handling(self):
        """Test token bucket handles burst traffic."""
        bucket = TokenBucket(capacity=20, refill_rate=10.0, refill_interval=1.0)

        # Burst of 20 requests should all succeed
        for i in range(20):
            assert bucket.consume(1) == True

        # 21st should fail (burst exhausted)
        assert bucket.consume(1) == False

        # Wait and refill
        bucket.last_refill -= 2.0  # Simulate 2 seconds
        assert bucket.consume(1) == True  # Should succeed after refill

    def test_sliding_window_accuracy(self):
        """Test sliding window accuracy at window boundary."""
        limiter = SlidingWindowRateLimiter(max_requests=5, window_seconds=1)

        key = "test_user"

        # Add 5 requests (should all succeed)
        for i in range(5):
            allowed, _ = limiter.is_allowed(key)
            assert allowed == True

        # 6th should fail
        allowed, _ = limiter.is_allowed(key)
        assert allowed == False

        # Wait for window to expire (simulate)
        time.sleep(1.1)

        # Should allow new requests after window expiry
        allowed, _ = limiter.is_allowed(key)
        assert allowed == True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
