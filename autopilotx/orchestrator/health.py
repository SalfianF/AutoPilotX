"""Health monitor with heartbeat checks."""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, List, Callable, Optional
from enum import Enum
from ..utils.logger import get_logger

logger = get_logger("health")


class HealthStatus(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


@dataclass
class HealthCheck:
    """Individual health check definition."""
    name: str
    check_fn: Callable
    interval_seconds: float = 10.0
    timeout_seconds: float = 5.0
    critical: bool = False
    last_check: float = 0.0
    last_status: HealthStatus = HealthStatus.UNKNOWN
    consecutive_failures: int = 0


@dataclass
class ComponentHealth:
    """Health status of a component."""
    name: str
    status: HealthStatus
    message: str = ""
    latency_ms: float = 0.0
    last_heartbeat: float = 0.0


class HealthMonitor:
    """Monitors system health with configurable checks."""
    
    def __init__(self):
        self._checks: Dict[str, HealthCheck] = {}
        self._health: Dict[str, ComponentHealth] = {}
        self._running = False
        self._callbacks: List[Callable] = []
    
    def register_check(self, check: HealthCheck):
        """Register a health check."""
        self._checks[check.name] = check
        self._health[check.name] = ComponentHealth(
            name=check.name, status=HealthStatus.UNKNOWN
        )
    
    def on_status_change(self, callback: Callable):
        """Register callback for status changes."""
        self._callbacks.append(callback)
    
    async def start(self):
        """Start health monitoring."""
        self._running = True
        asyncio.create_task(self._monitor_loop())
        logger.info("Health monitor started")
    
    async def stop(self):
        """Stop health monitoring."""
        self._running = False
    
    async def _monitor_loop(self):
        """Main monitoring loop."""
        while self._running:
            for name, check in self._checks.items():
                if time.time() - check.last_check >= check.interval_seconds:
                    await self._run_check(check)
            await asyncio.sleep(1)
    
    async def _run_check(self, check: HealthCheck):
        """Run a single health check."""
        start = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                check.check_fn(), 
                timeout=check.timeout_seconds
            )
            latency = (time.perf_counter() - start) * 1000
            
            old_status = check.last_status
            check.last_status = HealthStatus.HEALTHY
            check.consecutive_failures = 0
            check.last_check = time.time()
            
            self._health[check.name] = ComponentHealth(
                name=check.name,
                status=HealthStatus.HEALTHY,
                latency_ms=latency,
                last_heartbeat=time.time()
            )
            
            if old_status != HealthStatus.HEALTHY:
                await self._notify(check.name, HealthStatus.HEALTHY)
                
        except Exception as e:
            check.consecutive_failures += 1
            check.last_check = time.time()
            
            status = HealthStatus.UNHEALTHY if check.consecutive_failures >= 3 else HealthStatus.DEGRADED
            
            if check.last_status != status:
                check.last_status = status
                self._health[check.name] = ComponentHealth(
                    name=check.name, status=status, message=str(e)
                )
                await self._notify(check.name, status)
    
    async def _notify(self, component: str, status: HealthStatus):
        """Notify callbacks of status change."""
        for callback in self._callbacks:
            try:
                await callback(component, status)
            except Exception as e:
                logger.error(f"Health callback error: {e}")
    
    def get_overall_health(self) -> HealthStatus:
        """Get overall system health."""
        statuses = [h.status for h in self._health.values()]
        
        if all(s == HealthStatus.HEALTHY for s in statuses):
            return HealthStatus.HEALTHY
        elif any(s == HealthStatus.UNHEALTHY for s in statuses):
            return HealthStatus.UNHEALTHY
        else:
            return HealthStatus.DEGRADED
    
    @property
    def summary(self) -> Dict:
        return {
            "overall": self.get_overall_health().value,
            "components": {
                name: {"status": h.status.value, "latency_ms": round(h.latency_ms, 2)}
                for name, h in self._health.items()
            }
        }
