"""Configuration management with YAML and environment variable support."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List
import yaml


@dataclass
class GPUConfig:
    """GPU-specific configuration."""
    device_ids: List[int] = field(default_factory=lambda: [0])
    memory_fraction: float = 0.9
    enable_mixed_precision: bool = True
    backend: str = "auto"  # auto, rocm, cuda


@dataclass 
class InferenceConfig:
    """Inference pipeline configuration."""
    max_batch_size: int = 32
    max_sequence_length: int = 2048
    timeout_seconds: float = 30.0
    num_workers: int = 4
    enable_caching: bool = True
    cache_ttl: int = 300


@dataclass
class ScalingConfig:
    """Auto-scaling configuration."""
    min_replicas: int = 1
    max_replicas: int = 8
    scale_up_threshold: float = 0.8
    scale_down_threshold: float = 0.3
    cooldown_seconds: int = 60


@dataclass
class MonitoringConfig:
    """Monitoring and metrics configuration."""
    enable_prometheus: bool = True
    prometheus_port: int = 9090
    health_check_interval: int = 10
    alert_webhook: Optional[str] = None


@dataclass
class Settings:
    """Main application settings."""
    gpu: GPUConfig = field(default_factory=GPUConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    scaling: ScalingConfig = field(default_factory=ScalingConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    model_path: str = "./models"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000


def load_config(config_path: Optional[str] = None) -> Settings:
    """Load configuration from YAML file with env var overrides."""
    settings = Settings()
    
    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
            settings = _apply_dict(settings, data)
    
    # Environment variable overrides
    env_map = {
        "AUTOPILOTX_MODEL_PATH": ("model_path", str),
        "AUTOPILOTX_LOG_LEVEL": ("log_level", str),
        "AUTOPILOTX_API_PORT": ("api_port", int),
        "AUTOPILOTX_GPU_DEVICES": ("gpu.device_ids", lambda x: [int(i) for i in x.split(",")]),
    }
    
    for env_key, (attr, cast) in env_map.items():
        val = os.environ.get(env_key)
        if val:
            _set_nested(settings, attr, cast(val))
    
    return settings


def _apply_dict(settings: Settings, data: dict) -> Settings:
    """Apply dictionary values to settings."""
    for key, value in data.items():
        if hasattr(settings, key):
            setattr(settings, key, value)
    return settings


def _set_nested(obj, path: str, value):
    """Set a nested attribute using dot notation."""
    parts = path.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)
