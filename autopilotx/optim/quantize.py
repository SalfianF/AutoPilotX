"""INT8/FP16 quantization engine for model optimization."""
from enum import Enum
from typing import Any, Dict, Optional
from dataclasses import dataclass
from ..utils.logger import get_logger

logger = get_logger("quantize")


class QuantType(Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"
    INT4 = "int4"


@dataclass
class QuantConfig:
    """Quantization configuration."""
    quant_type: QuantType = QuantType.FP16
    calibration_samples: int = 100
    per_channel: bool = True
    symmetric: bool = True
    clip_percentile: float = 99.99


class QuantizationEngine:
    """Model quantization for inference optimization."""
    
    def __init__(self, config: QuantConfig = None):
        self.config = config or QuantConfig()
        self._calibration_data = []
    
    def quantize_model(self, model: Any, quant_type: Optional[QuantType] = None) -> Any:
        """Quantize a PyTorch model."""
        qt = quant_type or self.config.quant_type
        
        if qt == QuantType.FP32:
            return model
        
        logger.info(f"Quantizing model to {qt.value}")
        
        if qt == QuantType.FP16:
            return self._to_fp16(model)
        elif qt == QuantType.BF16:
            return self._to_bf16(model)
        elif qt == QuantType.INT8:
            return self._to_int8(model)
        elif qt == QuantType.INT4:
            return self._to_int4(model)
        
        return model
    
    def _to_fp16(self, model: Any) -> Any:
        """Convert model to FP16."""
        import torch
        return model.half()
    
    def _to_bf16(self, model: Any) -> Any:
        """Convert model to BF16."""
        import torch
        return model.to(torch.bfloat16)
    
    def _to_int8(self, model: Any) -> Any:
        """Apply INT8 dynamic quantization."""
        import torch
        import torch.quantization as quant
        return torch.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8
        )
    
    def _to_int4(self, model: Any) -> Any:
        """Apply INT4 quantization (requires GPTQ/AWQ)."""
        logger.warning("INT4 quantization requires external library (GPTQ/AWQ)")
        return model
    
    def add_calibration_data(self, data: Any):
        """Add calibration data for quantization."""
        self._calibration_data.append(data)
    
    def benchmark_quantization(self, model: Any, input_data: Any) -> Dict[str, float]:
        """Benchmark different quantization levels."""
        import torch
        import time
        
        results = {}
        for qt in QuantType:
            try:
                qmodel = self.quantize_model(model, qt)
                # Warmup
                with torch.no_grad():
                    for _ in range(3):
                        qmodel(input_data)
                
                # Benchmark
                times = []
                for _ in range(10):
                    start = time.perf_counter()
                    with torch.no_grad():
                        qmodel(input_data)
                    times.append(time.perf_counter() - start)
                
                results[qt.value] = {
                    "avg_ms": sum(times) / len(times) * 1000,
                    "min_ms": min(times) * 1000,
                    "max_ms": max(times) * 1000
                }
            except Exception as e:
                results[qt.value] = {"error": str(e)}
        
        return results
