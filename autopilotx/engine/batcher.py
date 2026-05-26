"""Dynamic batch processor with intelligent padding."""
import asyncio
import time
from dataclasses import dataclass, field
from typing import List, Any, Callable, Optional
from ..utils.logger import get_logger

logger = get_logger("batcher")


@dataclass
class BatchConfig:
    """Batch processing configuration."""
    max_batch_size: int = 32
    max_wait_ms: float = 10.0
    pad_to_multiple: int = 8
    dynamic_sizing: bool = True


@dataclass
class BatchItem:
    """Single item in a batch."""
    id: str
    data: Any
    submitted_at: float = field(default_factory=time.time)
    future: asyncio.Future = field(default_factory=asyncio.get_event_loop().create_future)


class DynamicBatcher:
    """Batches requests for efficient GPU utilization."""
    
    def __init__(self, config: BatchConfig, process_fn: Callable):
        self.config = config
        self.process_fn = process_fn
        self._queue: List[BatchItem] = []
        self._lock = asyncio.Lock()
        self._processing = False
    
    async def submit(self, item_id: str, data: Any) -> Any:
        """Submit item for batched processing."""
        item = BatchItem(id=item_id, data=data)
        
        async with self._lock:
            self._queue.append(item)
            if not self._processing:
                self._processing = True
                asyncio.create_task(self._process_batch())
        
        return await item.future
    
    async def _process_batch(self):
        """Process accumulated batch."""
        while self._queue:
            # Wait for minimum batch or timeout
            await asyncio.sleep(self.config.max_wait_ms / 1000)
            
            async with self._lock:
                if not self._queue:
                    self._processing = False
                    return
                
                # Take batch
                batch_size = min(len(self._queue), self.config.max_batch_size)
                batch = self._queue[:batch_size]
                self._queue = self._queue[batch_size:]
            
            # Process
            try:
                inputs = [item.data for item in batch]
                padded = self._pad_batch(inputs)
                results = await self.process_fn(padded)
                
                # Distribute results
                for item, result in zip(batch, results):
                    if not item.future.done():
                        item.future.set_result(result)
                        
            except Exception as e:
                logger.error(f"Batch processing failed: {e}")
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(e)
    
    def _pad_batch(self, inputs: List[Any]) -> List[Any]:
        """Pad batch to optimal size."""
        if not self.config.pad_to_multiple:
            return inputs
        
        remainder = len(inputs) % self.config.pad_to_multiple
        if remainder:
            padding_needed = self.config.pad_to_multiple - remainder
            inputs.extend([inputs[-1]] * padding_needed)
        
        return inputs
    
    @property
    def queue_size(self) -> int:
        return len(self._queue)
