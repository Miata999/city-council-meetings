"""
Rate limiter for Groq API to respect all limits:
- 20 requests per minute
- 2000 requests per day
- 7200 seconds of audio per hour
- 28800 seconds of audio per day
"""

import time
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


@dataclass
class RateLimitConfig:
    """Configuration for Groq API rate limits."""
    requests_per_minute: int = 20
    requests_per_day: int = 2000
    seconds_per_hour: int = 7200  # Audio seconds
    seconds_per_day: int = 28800  # Audio seconds


class GroqRateLimiter:
    """
    Thread-safe rate limiter for Groq API.
    Tracks requests and audio seconds across multiple time windows.
    """

    def __init__(self, config: RateLimitConfig = None):
        self.config = config or RateLimitConfig()
        self.lock = threading.Lock()

        # Track request timestamps
        self.minute_requests = deque()  # Last minute
        self.day_requests = deque()     # Last 24 hours

        # Track audio seconds
        self.hour_seconds = deque()     # Last hour (timestamp, seconds)
        self.day_seconds = deque()      # Last 24 hours (timestamp, seconds)

        # Statistics
        self.total_requests = 0
        self.total_seconds = 0
        self.start_time = time.time()

    def _clean_old_entries(self):
        """Remove entries outside their time windows."""
        now = time.time()

        # Clean minute requests (60 seconds)
        while self.minute_requests and now - self.minute_requests[0] > 60:
            self.minute_requests.popleft()

        # Clean day requests (24 hours)
        while self.day_requests and now - self.day_requests[0] > 86400:
            self.day_requests.popleft()

        # Clean hour seconds (1 hour)
        while self.hour_seconds and now - self.hour_seconds[0][0] > 3600:
            self.hour_seconds.popleft()

        # Clean day seconds (24 hours)
        while self.day_seconds and now - self.day_seconds[0][0] > 86400:
            self.day_seconds.popleft()

    def get_current_usage(self) -> dict:
        """Get current usage statistics."""
        with self.lock:
            self._clean_old_entries()

            hour_audio = sum(s for _, s in self.hour_seconds)
            day_audio = sum(s for _, s in self.day_seconds)

            return {
                'requests_per_minute': len(self.minute_requests),
                'requests_per_day': len(self.day_requests),
                'seconds_per_hour': hour_audio,
                'seconds_per_day': day_audio,
                'total_requests': self.total_requests,
                'total_seconds': self.total_seconds,
                'uptime_hours': (time.time() - self.start_time) / 3600
            }

    def can_make_request(self, audio_duration_seconds: float) -> tuple[bool, str, float]:
        """
        Check if a request can be made without exceeding limits.

        Returns:
            (can_proceed, reason, wait_time_seconds)
        """
        with self.lock:
            self._clean_old_entries()

            # Check requests per minute
            if len(self.minute_requests) >= self.config.requests_per_minute:
                oldest = self.minute_requests[0]
                wait_time = 60 - (time.time() - oldest) + 1
                return False, f"Rate limit: {len(self.minute_requests)}/20 requests per minute", wait_time

            # Check requests per day
            if len(self.day_requests) >= self.config.requests_per_day:
                oldest = self.day_requests[0]
                wait_time = 86400 - (time.time() - oldest) + 1
                return False, f"Rate limit: {len(self.day_requests)}/2000 requests per day", wait_time

            # Check audio seconds per hour
            hour_audio = sum(s for _, s in self.hour_seconds)
            if hour_audio + audio_duration_seconds > self.config.seconds_per_hour:
                if self.hour_seconds:
                    oldest_time = self.hour_seconds[0][0]
                    wait_time = 3600 - (time.time() - oldest_time) + 1
                else:
                    wait_time = 60
                return False, f"Rate limit: {hour_audio:.0f}+{audio_duration_seconds:.0f}/{self.config.seconds_per_hour} seconds per hour", wait_time

            # Check audio seconds per day
            day_audio = sum(s for _, s in self.day_seconds)
            if day_audio + audio_duration_seconds > self.config.seconds_per_day:
                if self.day_seconds:
                    oldest_time = self.day_seconds[0][0]
                    wait_time = 86400 - (time.time() - oldest_time) + 1
                else:
                    wait_time = 3600
                return False, f"Rate limit: {day_audio:.0f}+{audio_duration_seconds:.0f}/{self.config.seconds_per_day} seconds per day", wait_time

            return True, "OK", 0

    def record_request(self, audio_duration_seconds: float):
        """Record a successful request."""
        with self.lock:
            now = time.time()

            self.minute_requests.append(now)
            self.day_requests.append(now)
            self.hour_seconds.append((now, audio_duration_seconds))
            self.day_seconds.append((now, audio_duration_seconds))

            self.total_requests += 1
            self.total_seconds += audio_duration_seconds

            self._clean_old_entries()

    def wait_if_needed(self, audio_duration_seconds: float, max_wait: float = 3600) -> bool:
        """
        Wait until the request can be made, up to max_wait seconds.

        Returns:
            True if can proceed, False if max_wait exceeded
        """
        start_wait = time.time()

        while True:
            can_proceed, reason, wait_time = self.can_make_request(audio_duration_seconds)

            if can_proceed:
                return True

            # Check if we've waited too long
            elapsed = time.time() - start_wait
            if elapsed >= max_wait:
                logger.error(f"Max wait time {max_wait}s exceeded. {reason}")
                return False

            # Calculate how long to wait
            wait_time = min(wait_time, max_wait - elapsed)

            logger.warning(f"{reason}. Waiting {wait_time:.0f}s...")
            time.sleep(wait_time)

    def log_status(self):
        """Log current rate limit status."""
        usage = self.get_current_usage()
        logger.info(
            f"Rate Limit Status: "
            f"Requests: {usage['requests_per_minute']}/20 per min, {usage['requests_per_day']}/2k per day | "
            f"Audio: {usage['seconds_per_hour']:.0f}/7.2k per hour, {usage['seconds_per_day']:.0f}/28.8k per day | "
            f"Total: {usage['total_requests']} requests, {usage['total_seconds']/3600:.1f}h audio"
        )


# Global rate limiter instance
_global_limiter = None
_limiter_lock = threading.Lock()


def get_rate_limiter() -> GroqRateLimiter:
    """Get or create the global rate limiter instance."""
    global _global_limiter

    with _limiter_lock:
        if _global_limiter is None:
            _global_limiter = GroqRateLimiter()
        return _global_limiter


def reset_rate_limiter():
    """Reset the global rate limiter (useful for testing)."""
    global _global_limiter

    with _limiter_lock:
        _global_limiter = None
