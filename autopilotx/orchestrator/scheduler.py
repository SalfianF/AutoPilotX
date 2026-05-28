"""Priority-based task scheduler."""
import asyncio
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, Optional, Callable, List
from ..utils.logger import get_logger

logger = get_logger("scheduler")


class Priority(IntEnum):
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3


@dataclass
class ScheduledTask:
    """A scheduled task with metadata."""
    id: str
    priority: Priority
    payload: any
    created_at: float = field(default_factory=time.time)
    deadline: Optional[float] = None
    max_retries: int = 3
    retry_count: int = 0
    
    def __lt__(self, other):
        return self.priority < other.priority


class TaskScheduler:
    """Priority-based task scheduler with deadline awareness."""
    
    def __init__(self, max_concurrent: int = 10):
        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._running: Dict[str, ScheduledTask] = {}
        self._completed: Dict[str, any] = {}
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._handlers: Dict[str, Callable] = {}
        self._running_flag = False
    
    def register_handler(self, task_type: str, handler: Callable):
        """Register a handler for task type."""
        self._handlers[task_type] = handler
    
    async def schedule(self, task: ScheduledTask) -> str:
        """Schedule a task for execution."""
        await self._queue.put(task)
        logger.debug(f"Scheduled task {task.id} with priority {task.priority.name}")
        return task.id
    
    async def start(self, workers: int = 4):
        """Start scheduler workers."""
        self._running_flag = True
        tasks = [self._worker(f"scheduler-{i}") for i in range(workers)]
        await asyncio.gather(*tasks)
    
    async def stop(self):
        """Stop the scheduler."""
        self._running_flag = False
    
    async def _worker(self, worker_id: str):
        """Worker loop for processing scheduled tasks."""
        while self._running_flag:
            try:
                task = await asyncio.wait_for(self._queue.get(), timeout=1.0)
                
                # Check deadline
                if task.deadline and time.time() > task.deadline:
                    logger.warning(f"Task {task.id} expired, skipping")
                    continue
                
                async with self._semaphore:
                    self._running[task.id] = task
                    await self._execute_task(task, worker_id)
                    
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Worker {worker_id} error: {e}")
    
    async def _execute_task(self, task: ScheduledTask, worker_id: str):
        """Execute a scheduled task."""
        try:
            start = time.perf_counter()
            # Execute handler
            result = task.payload  # Simplified
            latency = (time.perf_counter() - start) * 1000
            
            self._completed[task.id] = result
            del self._running[task.id]
            logger.debug(f"{worker_id} completed {task.id} in {latency:.1f}ms")
            
        except Exception as e:
            task.retry_count += 1
            if task.retry_count < task.max_retries:
                await self._queue.put(task)
                logger.warning(f"Task {task.id} failed, retrying ({task.retry_count}/{task.max_retries})")
            else:
                logger.error(f"Task {task.id} failed permanently: {e}")
                del self._running[task.id]
    
    @property
    def stats(self) -> Dict:
        return {
            "queue_size": self._queue.qsize(),
            "running": len(self._running),
            "completed": len(self._completed)
        }
