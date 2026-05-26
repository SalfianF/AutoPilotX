"""Task data models for inference pipeline."""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
import uuid


class TaskStatus(Enum):
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Task:
    """Represents an inference task."""
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    model_id: str = ""
    inputs: Any = None
    status: TaskStatus = TaskStatus.PENDING
    priority: int = 1
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    device: Optional[str] = None
    error: Optional[str] = None
    
    @property
    def latency_ms(self) -> Optional[float]:
        if self.started_at and self.completed_at:
            return (self.completed_at - self.started_at).total_seconds() * 1000
        return None


@dataclass
class TaskResult:
    """Result of a completed task."""
    task_id: str
    outputs: Any
    latency_ms: float
    device: str
    cached: bool = False
    metadata: dict = field(default_factory=dict)
