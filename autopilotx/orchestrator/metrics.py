"""Prometheus-compatible metrics collector."""
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from collections import defaultdict
from ..utils.logger import get_logger

logger = get_logger("metrics")


@dataclass
class MetricSample:
    """Single metric sample."""
    value: float
    timestamp: float
    labels: Dict[str, str] = field(default_factory=dict)


class Counter:
    """Monotonically increasing counter."""
    
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self._value = 0.0
    
    def inc(self, amount: float = 1.0):
        self._value += amount
    
    @property
    def value(self) -> float:
        return self._value


class Gauge:
    """Gauge that can go up and down."""
    
    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self._value = 0.0
    
    def set(self, value: float):
        self._value = value
    
    def inc(self, amount: float = 1.0):
        self._value += amount
    
    def dec(self, amount: float = 1.0):
        self._value -= amount
    
    @property
    def value(self) -> float:
        return self._value


class Histogram:
    """Histogram for tracking distributions."""
    
    def __init__(self, name: str, buckets: List[float] = None, description: str = ""):
        self.name = name
        self.description = description
        self.buckets = buckets or [1, 5, 10, 25, 50, 100, 250, 500, 1000]
        self._values: List[float] = []
    
    def observe(self, value: float):
        self._values.append(value)
    
    def quantile(self, q: float) -> float:
        if not self._values:
            return 0.0
        sorted_vals = sorted(self._values)
        idx = int(len(sorted_vals) * q)
        return sorted_vals[min(idx, len(sorted_vals) - 1)]
    
    @property
    def count(self) -> int:
        return len(self._values)
    
    @property
    def mean(self) -> float:
        return sum(self._values) / len(self._values) if self._values else 0.0


class MetricsCollector:
    """Collects and exports metrics in Prometheus format."""
    
    def __init__(self):
        self.counters: Dict[str, Counter] = {}
        self.gauges: Dict[str, Gauge] = {}
        self.histograms: Dict[str, Histogram] = {}
    
    def counter(self, name: str, description: str = "") -> Counter:
        if name not in self.counters:
            self.counters[name] = Counter(name, description)
        return self.counters[name]
    
    def gauge(self, name: str, description: str = "") -> Gauge:
        if name not in self.gauges:
            self.gauges[name] = Gauge(name, description)
        return self.gauges[name]
    
    def histogram(self, name: str, buckets: List[float] = None, description: str = "") -> Histogram:
        if name not in self.histograms:
            self.histograms[name] = Histogram(name, buckets, description)
        return self.histograms[name]
    
    def export_prometheus(self) -> str:
        """Export metrics in Prometheus text format."""
        lines = []
        
        for name, c in self.counters.items():
            lines.append(f"# HELP {name} {c.description}")
            lines.append(f"# TYPE {name} counter")
            lines.append(f"{name} {c.value}")
        
        for name, g in self.gauges.items():
            lines.append(f"# HELP {name} {g.description}")
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {g.value}")
        
        for name, h in self.histograms.items():
            lines.append(f"# HELP {name} {h.description}")
            lines.append(f"# TYPE {name} histogram")
            for bucket in h.buckets:
                count = sum(1 for v in h._values if v <= bucket)
                lines.append(f'{name}_bucket{{le="{bucket}"}} {count}')
            lines.append(f"{name}_count {h.count}")
            lines.append(f"{name}_sum {sum(h._values)}")
        
        return "\n".join(lines)
