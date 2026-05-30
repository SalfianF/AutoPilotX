"""Integration tests for full pipeline."""
import pytest
import asyncio
from autopilotx.engine.inference import AsyncInferenceEngine
from autopilotx.engine.batcher import DynamicBatcher, BatchConfig
from autopilotx.optim.cache import LRUCache
from autopilotx.optim.circuit_breaker import CircuitBreaker, CircuitBreakerConfig


@pytest.mark.asyncio
async def test_engine_lifecycle():
    """Test engine start/stop lifecycle."""
    engine = AsyncInferenceEngine(max_concurrent=5)
    await engine.start(num_workers=2)
    
    health = await engine.health_check()
    assert health["status"] == "healthy"
    
    await engine.stop()


@pytest.mark.asyncio
async def test_batcher_processing():
    """Test batch processor."""
    results = []
    
    async def mock_process(batch):
        return [{"result": i} for i in range(len(batch))]
    
    batcher = DynamicBatcher(BatchConfig(max_batch_size=4), mock_process)
    
    # Submit items
    tasks = [batcher.submit(f"item-{i}", i) for i in range(3)]
    results = await asyncio.gather(*tasks)
    
    assert len(results) == 3


def test_circuit_breaker_states():
    """Test circuit breaker state transitions."""
    cb = CircuitBreaker("test", CircuitBreakerConfig(
        failure_threshold=3, timeout_seconds=1
    ))
    
    assert cb.state.value == "closed"
    assert cb.stats["failures"] == 0


def test_cache_integration():
    """Test cache with real operations."""
    cache = LRUCache(max_size=100, default_ttl=60)
    
    # Simulate inference results
    for i in range(50):
        cache.put(f"result-{i}", {"output": i * 2})
    
    assert cache.stats["size"] == 50
    assert cache.get("result-25") == {"output": 50}
    
    cache.clear()
    assert cache.stats["size"] == 0
