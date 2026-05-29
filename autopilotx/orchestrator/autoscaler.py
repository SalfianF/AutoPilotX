"""Auto-scaler based on queue depth and utilization."""
import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Callable, List
from ..utils.logger import get_logger

logger = get_logger("autoscaler")


@dataclass
class ScalingPolicy:
    """Scaling policy configuration."""
    min_replicas: int = 1
    max_replicas: int = 8
    scale_up_threshold: float = 0.8
    scale_down_threshold: float = 0.3
    cooldown_seconds: int = 60
    scale_up_step: int = 1
    scale_down_step: int = 1


@dataclass
class Replica:
    """Represents a worker replica."""
    id: str
    device_id: int
    status: str = "starting"
    started_at: float = field(default_factory=time.time)
    requests_processed: int = 0
    current_load: float = 0.0


class AutoScaler:
    """Automatically scales worker replicas based on load."""
    
    def __init__(self, policy: ScalingPolicy = None):
        self.policy = policy or ScalingPolicy()
        self._replicas: Dict[str, Replica] = {}
        self._last_scale_time: float = 0
        self._scale_up_fn: Optional[Callable] = None
        self._scale_down_fn: Optional[Callable] = None
    
    def on_scale_up(self, fn: Callable):
        self._scale_up_fn = fn
    
    def on_scale_down(self, fn: Callable):
        self._scale_down_fn = fn
    
    async def evaluate(self, metrics: Dict[str, float]):
        """Evaluate metrics and scale if needed."""
        if time.time() - self._last_scale_time < self.policy.cooldown_seconds:
            return
        
        queue_depth = metrics.get("queue_depth", 0)
        avg_latency = metrics.get("avg_latency_ms", 0)
        gpu_utilization = metrics.get("gpu_utilization", 0)
        
        # Calculate load score
        load_score = (queue_depth / 100 + gpu_utilization) / 2
        
        current_replicas = len([r for r in self._replicas.values() if r.status == "running"])
        
        if load_score > self.policy.scale_up_threshold:
            await self._scale_up(current_replicas)
        elif load_score < self.policy.scale_down_threshold:
            await self._scale_down(current_replicas)
    
    async def _scale_up(self, current: int):
        """Scale up replicas."""
        target = min(current + self.policy.scale_up_step, self.policy.max_replicas)
        if target <= current:
            return
        
        logger.info(f"Scaling up: {current} -> {target} replicas")
        
        for i in range(target - current):
            replica_id = f"replica-{len(self._replicas)}"
            replica = Replica(
                id=replica_id,
                device_id=i % 4,  # Distribute across devices
                status="running"
            )
            self._replicas[replica_id] = replica
            
            if self._scale_up_fn:
                await self._scale_up_fn(replica)
        
        self._last_scale_time = time.time()
    
    async def _scale_down(self, current: int):
        """Scale down replicas."""
        target = max(current - self.policy.scale_down_step, self.policy.min_replicas)
        if target >= current:
            return
        
        logger.info(f"Scaling down: {current} -> {target} replicas")
        
        # Remove least loaded replicas first
        running = sorted(
            [r for r in self._replicas.values() if r.status == "running"],
            key=lambda r: r.current_load
        )
        
        for i in range(current - target):
            if i < len(running):
                replica = running[i]
                replica.status = "stopping"
                if self._scale_down_fn:
                    await self._scale_down_fn(replica)
                del self._replicas[replica.id]
        
        self._last_scale_time = time.time()
    
    @property
    def stats(self) -> Dict:
        running = [r for r in self._replicas.values() if r.status == "running"]
        return {
            "replicas": len(running),
            "min": self.policy.min_replicas,
            "max": self.policy.max_replicas,
            "avg_load": sum(r.current_load for r in running) / len(running) if running else 0,
            "total_processed": sum(r.requests_processed for r in self._replicas.values())
        }
