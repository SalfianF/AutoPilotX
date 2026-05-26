"""Base abstractions for inference pipeline."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional
import asyncio


class TaskPriority(Enum):
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class InferenceRequest:
    """Represents a single inference request."""
    id: str
    inputs: Any
    priority: TaskPriority = TaskPriority.NORMAL
    timeout: float = 30.0
    metadata: Optional[Dict] = None


@dataclass
class InferenceResult:
    """Represents inference output."""
    request_id: str
    outputs: Any
    latency_ms: float
    model_id: str
    device: str
    cached: bool = False


class ModelBackend(ABC):
    """Abstract base class for model backends."""
    
    @abstractmethod
    async def load(self, model_path: str, device: str) -> None:
        """Load model onto specified device."""
        pass
    
    @abstractmethod
    async def predict(self, inputs: Any) -> Any:
        """Run inference on inputs."""
        pass
    
    @abstractmethod
    def get_memory_usage(self) -> Dict[str, int]:
        """Return current memory usage in bytes."""
        pass
    
    @abstractmethod
    def unload(self) -> None:
        """Unload model from memory."""
        pass


class InferenceEngine(ABC):
    """Abstract inference engine interface."""
    
    @abstractmethod
    async def submit(self, request: InferenceRequest) -> str:
        """Submit inference request, return task ID."""
        pass
    
    @abstractmethod
    async def get_result(self, task_id: str) -> InferenceResult:
        """Get inference result by task ID."""
        pass
    
    @abstractmethod
    async def health_check(self) -> Dict[str, Any]:
        """Return engine health status."""
        pass
