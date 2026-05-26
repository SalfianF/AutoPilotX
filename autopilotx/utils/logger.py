"""Structured logging with GPU metrics context."""
import logging
import sys
from contextvars import ContextVar
from typing import Optional

# Context variables for request tracing
request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
gpu_device_var: ContextVar[Optional[int]] = ContextVar("gpu_device", default=None)


class GPUFormatter(logging.Formatter):
    """Custom formatter with GPU context."""
    
    def format(self, record):
        record.request_id = request_id_var.get() or "-"
        record.gpu_device = gpu_device_var.get() or "-"
        return super().format(record)


def setup_logging(level: str = "INFO", json_format: bool = False):
    """Configure application logging."""
    handler = logging.StreamHandler(sys.stdout)
    
    if json_format:
        fmt = GPUFormatter(
            '{"time":"%(asctime)s","level":"%(levelname)s",'
            '"module":"%(module)s","request":"%(request_id)s",'
            '"gpu":"%(gpu_device)s","message":"%(message)s"}'
        )
    else:
        fmt = GPUFormatter(
            "%(asctime)s [%(levelname)s] %(module)s "
            "[req=%(request_id)s gpu=%(gpu_device)s] %(message)s"
        )
    
    handler.setFormatter(fmt)
    root = logging.getLogger("autopilotx")
    root.setLevel(getattr(logging, level.upper()))
    root.addHandler(handler)
    return root


def get_logger(name: str) -> logging.Logger:
    """Get a named logger."""
    return logging.getLogger(f"autopilotx.{name}")
