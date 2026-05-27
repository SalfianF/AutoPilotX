"""GPU memory manager with pool allocation."""
import asyncio
from dataclasses import dataclass
from typing import Dict, Optional, List
from ..utils.logger import get_logger

logger = get_logger("memory")


@dataclass
class MemoryBlock:
    """Represents an allocated memory block."""
    device: int
    offset: int
    size: int
    in_use: bool = True
    owner: Optional[str] = None


class GPUMemoryPool:
    """Pool-based GPU memory allocator."""
    
    def __init__(self, device_id: int, total_memory_mb: int = 8192):
        self.device_id = device_id
        self.total_memory = total_memory_mb * 1024 * 1024
        self.allocated: Dict[str, MemoryBlock] = {}
        self.free_blocks: List[MemoryBlock] = []
        self._lock = asyncio.Lock()
        
        # Initialize with full free block
        self.free_blocks.append(MemoryBlock(
            device=device_id, offset=0, size=self.total_memory, in_use=False
        ))
    
    async def allocate(self, size: int, owner: str = "") -> Optional[MemoryBlock]:
        """Allocate GPU memory block."""
        async with self._lock:
            # Find best-fit free block
            best = None
            for block in self.free_blocks:
                if block.size >= size and (best is None or block.size < best.size):
                    best = block
            
            if not best:
                logger.warning(f"No memory block available for {size} bytes on device {self.device_id}")
                return None
            
            # Split block
            self.free_blocks.remove(best)
            allocated = MemoryBlock(
                device=self.device_id,
                offset=best.offset,
                size=size,
                owner=owner
            )
            
            remaining = best.size - size
            if remaining > 0:
                self.free_blocks.append(MemoryBlock(
                    device=self.device_id,
                    offset=best.offset + size,
                    size=remaining
                ))
            
            key = f"{owner}-{best.offset}"
            self.allocated[key] = allocated
            return allocated
    
    async def free(self, block: MemoryBlock):
        """Free a memory block."""
        async with self._lock:
            key = f"{block.owner}-{block.offset}"
            if key in self.allocated:
                del self.allocated[key]
                block.in_use = False
                self.free_blocks.append(block)
                self._merge_free_blocks()
    
    def _merge_free_blocks(self):
        """Merge adjacent free blocks."""
        self.free_blocks.sort(key=lambda b: b.offset)
        merged = []
        for block in self.free_blocks:
            if merged and merged[-1].offset + merged[-1].size == block.offset:
                merged[-1].size += block.size
            else:
                merged.append(block)
        self.free_blocks = merged
    
    @property
    def used_memory(self) -> int:
        return sum(b.size for b in self.allocated.values())
    
    @property
    def free_memory(self) -> int:
        return self.total_memory - self.used_memory
    
    @property
    def utilization(self) -> float:
        return self.used_memory / self.total_memory if self.total_memory > 0 else 0


class MemoryManager:
    """Multi-GPU memory manager."""
    
    def __init__(self, device_ids: List[int], memory_per_device_mb: int = 8192):
        self.pools = {
            did: GPUMemoryPool(did, memory_per_device_mb)
            for did in device_ids
        }
    
    async def allocate(self, size: int, device: int = 0, owner: str = "") -> Optional[MemoryBlock]:
        """Allocate memory on specified device."""
        if device not in self.pools:
            raise ValueError(f"Device {device} not available")
        return await self.pools[device].allocate(size, owner)
    
    def get_utilization(self) -> Dict[int, float]:
        """Get memory utilization across all devices."""
        return {did: pool.utilization for did, pool in self.pools.items()}
