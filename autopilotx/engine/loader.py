"""Model loader supporting PyTorch and ONNX formats."""
import os
from pathlib import Path
from typing import Optional, Dict, Any
from ..core.base import ModelBackend
from ..core.exceptions import ModelLoadError
from ..utils.logger import get_logger

logger = get_logger("loader")


class ModelRegistry:
    """Registry for managing loaded models."""
    
    def __init__(self):
        self._models: Dict[str, ModelBackend] = {}
        self._metadata: Dict[str, Dict] = {}
    
    def register(self, model_id: str, backend: ModelBackend, metadata: Dict = None):
        """Register a loaded model."""
        self._models[model_id] = backend
        self._metadata[model_id] = metadata or {}
        logger.info(f"Registered model: {model_id}")
    
    def get(self, model_id: str) -> Optional[ModelBackend]:
        """Get a model by ID."""
        return self._models.get(model_id)
    
    def unload(self, model_id: str):
        """Unload a model from registry."""
        if model_id in self._models:
            self._models[model_id].unload()
            del self._models[model_id]
            del self._metadata[model_id]
    
    def list_models(self) -> Dict[str, Dict]:
        """List all registered models."""
        return {k: self._metadata[k] for k in self._models}


class PyTorchBackend(ModelBackend):
    """PyTorch model backend."""
    
    def __init__(self):
        self._model = None
        self._device = None
    
    async def load(self, model_path: str, device: str = "cuda:0"):
        """Load PyTorch model."""
        try:
            import torch
            logger.info(f"Loading PyTorch model from {model_path} to {device}")
            self._model = torch.jit.load(model_path, map_location=device)
            self._device = device
            self._model.eval()
        except Exception as e:
            raise ModelLoadError(f"Failed to load PyTorch model: {e}")
    
    async def predict(self, inputs: Any) -> Any:
        """Run PyTorch inference."""
        import torch
        with torch.no_grad():
            return self._model(inputs)
    
    def get_memory_usage(self) -> Dict[str, int]:
        """Get GPU memory usage."""
        import torch
        if torch.cuda.is_available():
            return {
                "allocated": torch.cuda.memory_allocated(),
                "cached": torch.cuda.memory_reserved()
            }
        return {"allocated": 0, "cached": 0}
    
    def unload(self):
        """Unload model from memory."""
        import torch
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class ONNXBackend(ModelBackend):
    """ONNX Runtime model backend."""
    
    def __init__(self):
        self._session = None
    
    async def load(self, model_path: str, device: str = "cuda:0"):
        """Load ONNX model."""
        try:
            import onnxruntime as ort
            providers = ["CUDAExecutionProvider"] if "cuda" in device else ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(model_path, providers=providers)
            logger.info(f"Loaded ONNX model with providers: {providers}")
        except Exception as e:
            raise ModelLoadError(f"Failed to load ONNX model: {e}")
    
    async def predict(self, inputs: Any) -> Any:
        """Run ONNX inference."""
        return self._session.run(None, inputs)
    
    def get_memory_usage(self) -> Dict[str, int]:
        return {"allocated": 0, "cached": 0}
    
    def unload(self):
        self._session = None


def load_model(model_path: str, format: str = "auto", device: str = "cuda:0") -> ModelBackend:
    """Auto-detect and load model."""
    if format == "auto":
        ext = Path(model_path).suffix.lower()
        format = {"pt": "pytorch", "pth": "pytorch", "onnx": "onnx"}.get(ext, "pytorch")
    
    backend = PyTorchBackend() if format == "pytorch" else ONNXBackend()
    return backend
