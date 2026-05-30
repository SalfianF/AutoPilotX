"""Tests for configuration system."""
import pytest
from autopilotx.config.settings import Settings, GPUConfig, load_config


def test_default_settings():
    settings = Settings()
    assert settings.gpu.device_ids == [0]
    assert settings.inference.max_batch_size == 32
    assert settings.api_port == 8000


def test_gpu_config():
    config = GPUConfig(device_ids=[0, 1], memory_fraction=0.8)
    assert len(config.device_ids) == 2
    assert config.memory_fraction == 0.8


def test_settings_override():
    settings = Settings()
    settings.gpu.backend = "rocm"
    assert settings.gpu.backend == "rocm"
