"""Load balancer with weighted routing for GPU devices."""
import time
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum
from ..utils.logger import get_logger

logger = get_logger("balancer")


class Strategy(Enum):
    ROUND_ROBIN = "round_robin"
    WEIGHTED = "weighted"
    LEAST_LOADED = "least_loaded"
    RANDOM = "random"


@dataclass
class DeviceLoad:
    """Tracks load for a single device."""
    device_id: int
    weight: float = 1.0
    active_tasks: int = 0
    total_processed: int = 0
    avg_latency_ms: float = 0.0
    error_count: int = 0
    last_used: float = 0.0
    
    @property
    def load_score(self) -> float:
        """Calculate load score (lower is better)."""
        latency_factor = self.avg_latency_ms / 100  # Normalize
        task_factor = self.active_tasks * 0.5
        error_factor = self.error_count * 2
        return (latency_factor + task_factor + error_factor) / self.weight


class LoadBalancer:
    """Distributes inference across GPU devices."""
    
    def __init__(self, device_ids: List[int], strategy: Strategy = Strategy.LEAST_LOADED):
        self.strategy = strategy
        self.devices: Dict[int, DeviceLoad] = {
            did: DeviceLoad(device_id=did) for did in device_ids
        }
        self._round_robin_idx = 0
    
    def select_device(self) -> int:
        """Select next device based on strategy."""
        if self.strategy == Strategy.ROUND_ROBIN:
            return self._round_robin()
        elif self.strategy == Strategy.WEIGHTED:
            return self._weighted_random()
        elif self.strategy == Strategy.LEAST_LOADED:
            return self._least_loaded()
        else:
            return self._random()
    
    def _round_robin(self) -> int:
        """Simple round-robin selection."""
        device_ids = list(self.devices.keys())
        device = device_ids[self._round_robin_idx % len(device_ids)]
        self._round_robin_idx += 1
        return device
    
    def _weighted_random(self) -> int:
        """Weighted random selection based on device weights."""
        devices = list(self.devices.values())
        weights = [d.weight for d in devices]
        return random.choices(devices, weights=weights, k=1)[0].device_id
    
    def _least_loaded(self) -> int:
        """Select device with lowest load score."""
        return min(self.devices.values(), key=lambda d: d.load_score).device_id
    
    def _random(self) -> int:
        """Random device selection."""
        return random.choice(list(self.devices.keys())).device_id
    
    def report_start(self, device_id: int):
        """Report task start on device."""
        if device_id in self.devices:
            self.devices[device_id].active_tasks += 1
            self.devices[device_id].last_used = time.time()
    
    def report_complete(self, device_id: int, latency_ms: float, success: bool = True):
        """Report task completion on device."""
        if device_id in self.devices:
            d = self.devices[device_id]
            d.active_tasks = max(0, d.active_tasks - 1)
            d.total_processed += 1
            # Exponential moving average
            alpha = 0.1
            d.avg_latency_ms = alpha * latency_ms + (1 - alpha) * d.avg_latency_ms
            if not success:
                d.error_count += 1
    
    def set_weight(self, device_id: int, weight: float):
        """Set weight for a device."""
        if device_id in self.devices:
            self.devices[device_id].weight = weight
    
    @property
    def stats(self) -> Dict[str, Dict]:
        """Get load balancer statistics."""
        return {
            did: {
                "active": d.active_tasks,
                "total": d.total_processed,
                "avg_latency": round(d.avg_latency_ms, 2),
                "errors": d.error_count,
                "load_score": round(d.load_score, 2)
            }
            for did, d in self.devices.items()
        }
