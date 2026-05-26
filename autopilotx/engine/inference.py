"""Async inference engine with task queue."""
import asyncio
from collections import defaultdict
from typing import Dict, Optional, Any
from ..core.base import InferenceEngine, InferenceRequest, InferenceResult
from ..core.exceptions import InferenceError, TimeoutError
from ..models.task import Task, TaskStatus
from ..utils.logger import get_logger

logger = get_logger("engine")


class AsyncInferenceEngine(InferenceEngine):
    """Production-grade async inference engine."""
    
    def __init__(self, max_concurrent: int = 10):
        self._tasks: Dict[str, Task] = {}
        self._results: Dict[str, InferenceResult] = {}
        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._running = False
        self._workers: list = []
    
    async def start(self, num_workers: int = 4):
        """Start the inference engine workers."""
        self._running = True
        for i in range(num_workers):
            worker = asyncio.create_task(self._worker_loop(f"worker-{i}"))
            self._workers.append(worker)
        logger.info(f"Engine started with {num_workers} workers")
    
    async def stop(self):
        """Gracefully stop the engine."""
        self._running = False
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        logger.info("Engine stopped")
    
    async def submit(self, request: InferenceRequest) -> str:
        """Submit an inference request."""
        task = Task(
            id=request.id,
            inputs=request.inputs,
            priority=request.priority.value,
            status=TaskStatus.QUEUED
        )
        self._tasks[task.id] = task
        await self._queue.put((-task.priority, task.id))
        logger.debug(f"Task {task.id} queued with priority {task.priority}")
        return task.id
    
    async def get_result(self, task_id: str) -> InferenceResult:
        """Wait for and return inference result."""
        task = self._tasks.get(task_id)
        if not task:
            raise InferenceError(f"Task {task_id} not found")
        
        while task.status in (TaskStatus.PENDING, TaskStatus.QUEUED, TaskStatus.RUNNING):
            await asyncio.sleep(0.01)
        
        if task.status == TaskStatus.FAILED:
            raise InferenceError(f"Task {task_id} failed: {task.error}")
        
        return self._results.get(task_id)
    
    async def health_check(self) -> Dict[str, Any]:
        """Return engine health status."""
        return {
            "status": "healthy" if self._running else "stopped",
            "queue_size": self._queue.qsize(),
            "active_tasks": sum(1 for t in self._tasks.values() if t.status == TaskStatus.RUNNING),
            "total_tasks": len(self._tasks),
            "workers": len(self._workers)
        }
    
    async def _worker_loop(self, worker_id: str):
        """Worker loop for processing inference tasks."""
        while self._running:
            try:
                _, task_id = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                task = self._tasks[task_id]
                
                async with self._semaphore:
                    task.status = TaskStatus.RUNNING
                    logger.debug(f"{worker_id} processing {task_id}")
                    # Actual inference would happen here
                    await asyncio.sleep(0.01)  # Placeholder
                    task.status = TaskStatus.COMPLETED
                    
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"{worker_id} error: {e}")
