"""Auto-tuner for kernel optimization."""
import time
from dataclasses import dataclass, field
from typing import Dict, List, Any, Callable, Tuple
from ..utils.logger import get_logger

logger = get_logger("autotune")


@dataclass
class TuningResult:
    """Result of a tuning run."""
    config: Dict[str, Any]
    latency_ms: float
    throughput: float
    memory_mb: float


@dataclass
class TuningSpace:
    """Search space for auto-tuning."""
    batch_sizes: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    sequence_lengths: List[int] = field(default_factory=lambda: [128, 256, 512, 1024])
    num_threads: List[int] = field(default_factory=lambda: [1, 2, 4, 8])
    quant_types: List[str] = field(default_factory=lambda: ["fp16", "int8"])


class AutoTuner:
    """Automatically find optimal inference configuration."""
    
    def __init__(self, space: TuningSpace = None):
        self.space = space or TuningSpace()
        self.results: List[TuningResult] = []
        self.best_config: Dict[str, Any] = {}
    
    async def tune(self, benchmark_fn: Callable, num_trials: int = 50) -> Dict[str, Any]:
        """Run auto-tuning to find optimal configuration."""
        logger.info(f"Starting auto-tuning with {num_trials} trials")
        
        best_result = None
        best_score = float("inf")
        
        for trial in range(num_trials):
            config = self._sample_config()
            
            try:
                result = await self._evaluate(benchmark_fn, config)
                self.results.append(result)
                
                # Score: latency + memory penalty
                score = result.latency_ms + (result.memory_mb / 100)
                
                if score < best_score:
                    best_score = score
                    best_result = result
                    self.best_config = config
                    logger.info(f"Trial {trial+1}: new best - {result.latency_ms:.2f}ms")
                    
            except Exception as e:
                logger.warning(f"Trial {trial+1} failed: {e}")
        
        logger.info(f"Auto-tuning complete. Best config: {self.best_config}")
        return self.best_config
    
    def _sample_config(self) -> Dict[str, Any]:
        """Sample a random configuration from search space."""
        import random
        return {
            "batch_size": random.choice(self.space.batch_sizes),
            "sequence_length": random.choice(self.space.sequence_lengths),
            "num_threads": random.choice(self.space.num_threads),
            "quant_type": random.choice(self.space.quant_types)
        }
    
    async def _evaluate(self, benchmark_fn: Callable, config: Dict) -> TuningResult:
        """Evaluate a configuration."""
        start = time.perf_counter()
        result = await benchmark_fn(config)
        latency = (time.perf_counter() - start) * 1000
        
        return TuningResult(
            config=config,
            latency_ms=latency,
            throughput=config["batch_size"] / (latency / 1000),
            memory_mb=result.get("memory_mb", 0)
        )
    
    def get_pareto_front(self) -> List[TuningResult]:
        """Get Pareto-optimal configurations."""
        if not self.results:
            return []
        
        pareto = []
        for r in self.results:
            dominated = False
            for other in self.results:
                if (other.latency_ms <= r.latency_ms and 
                    other.memory_mb <= r.memory_mb and
                    (other.latency_ms < r.latency_ms or other.memory_mb < r.memory_mb)):
                    dominated = True
                    break
            if not dominated:
                pareto.append(r)
        
        return sorted(pareto, key=lambda r: r.latency_ms)
