"""Pytest configuration and fixtures."""
import pytest
import asyncio
from unittest.mock import MagicMock, AsyncMock


@pytest.fixture
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def mock_gpu_device():
    """Mock GPU device for testing."""
    device = MagicMock()
    device.id = 0
    device.name = "AMD Instinct MI300X"
    device.memory_total_mb = 192000
    device.memory_free_mb = 180000
    device.backend.value = "rocm"
    return device


@pytest.fixture
def mock_inference_engine():
    """Mock inference engine."""
    engine = AsyncMock()
    engine.submit.return_value = "test-task-123"
    engine.health_check.return_value = {
        "status": "healthy",
        "queue_size": 0,
        "active_tasks": 0
    }
    return engine


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        "gpu": {"device_ids": [0], "backend": "auto"},
        "inference": {"max_batch_size": 8, "timeout_seconds": 10.0},
        "scaling": {"min_replicas": 1, "max_replicas": 4}
    }
