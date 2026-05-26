"""Workload tracking models."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import List


@dataclass
class WorkloadMetrics:
    """Metrics for a workload execution."""
    total_tasks: int = 0
    completed: int = 0
    failed: int = 0
    avg_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    throughput_rps: float = 0.0
    gpu_utilization: float = 0.0
    memory_used_mb: float = 0.0


@dataclass
class Workload:
    """Represents a collection of related tasks."""
    id: str
    name: str
    tasks: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    metrics: WorkloadMetrics = field(default_factory=WorkloadMetrics)
    
    def add_task(self, task_id: str):
        self.tasks.append(task_id)
        self.metrics.total_tasks += 1
