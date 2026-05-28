"""Circuit breaker pattern for fault tolerance."""
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import Callable, Any, Optional
from ..core.exceptions import CircuitBreakerOpen
from ..utils.logger import get_logger

logger = get_logger("circuit_breaker")


class State(Enum):
    CLOSED = "closed"      # Normal operation
    OPEN = "open"          # Failing, reject requests
    HALF_OPEN = "half_open"  # Testing recovery


@dataclass
class CircuitBreakerConfig:
    """Circuit breaker configuration."""
    failure_threshold: int = 5
    success_threshold: int = 3
    timeout_seconds: float = 30.0
    half_open_max: int = 3


class CircuitBreaker:
    """Circuit breaker for fault tolerance."""
    
    def __init__(self, name: str, config: CircuitBreakerConfig = None):
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.state = State.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = 0.0
        self.total_calls = 0
        self.total_failures = 0
    
    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function with circuit breaker protection."""
        self.total_calls += 1
        
        if self.state == State.OPEN:
            if self._should_attempt_reset():
                self.state = State.HALF_OPEN
                logger.info(f"[{self.name}] Circuit half-open, testing...")
            else:
                raise CircuitBreakerOpen(
                    f"Circuit breaker [{self.name}] is OPEN. "
                    f"Retry after {self.config.timeout_seconds}s"
                )
        
        try:
            result = await func(*args, **kwargs) if asyncio_iscoroutine(func) else func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise
    
    def _on_success(self):
        """Handle successful call."""
        if self.state == State.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.config.success_threshold:
                self.state = State.CLOSED
                self.failure_count = 0
                self.success_count = 0
                logger.info(f"[{self.name}] Circuit closed, recovered!")
        else:
            self.failure_count = 0
    
    def _on_failure(self):
        """Handle failed call."""
        self.failure_count += 1
        self.total_failures += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.config.failure_threshold:
            self.state = State.OPEN
            logger.warning(
                f"[{self.name}] Circuit OPEN after {self.failure_count} failures"
            )
    
    def _should_attempt_reset(self) -> bool:
        """Check if we should try to reset."""
        return time.time() - self.last_failure_time >= self.config.timeout_seconds
    
    @property
    def stats(self) -> dict:
        """Get circuit breaker statistics."""
        return {
            "name": self.name,
            "state": self.state.value,
            "failures": self.failure_count,
            "total_calls": self.total_calls,
            "total_failures": self.total_failures,
            "failure_rate": self.total_failures / self.total_calls if self.total_calls > 0 else 0
        }


def asyncio_iscoroutine(func):
    """Check if function is async."""
    import asyncio
    return asyncio.iscoroutinefunction(func)
