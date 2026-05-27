"""GPU detection and profiling for ROCm and NVIDIA."""
import subprocess
from dataclasses import dataclass
from typing import List, Optional, Dict
from enum import Enum
from ..utils.logger import get_logger

logger = get_logger("gpu")


class GPUBackend(Enum):
    ROCM = "rocm"
    CUDA = "cuda"
    CPU = "cpu"


@dataclass
class GPUDevice:
    """Represents a GPU device."""
    id: int
    name: str
    backend: GPUBackend
    memory_total_mb: int
    memory_free_mb: int
    compute_capability: str
    pci_bus_id: str
    temperature: Optional[float] = None
    utilization: Optional[float] = None


class GPUDetector:
    """Detect and profile available GPU devices."""
    
    def __init__(self):
        self.devices: List[GPUDevice] = []
        self.backend = GPUBackend.CPU
    
    def detect(self) -> List[GPUDevice]:
        """Detect all available GPU devices."""
        # Try ROCm first (AMD)
        rocm_devices = self._detect_rocm()
        if rocm_devices:
            self.devices = rocm_devices
            self.backend = GPUBackend.ROCM
            return self.devices
        
        # Try CUDA (NVIDIA)
        cuda_devices = self._detect_cuda()
        if cuda_devices:
            self.devices = cuda_devices
            self.backend = GPUBackend.CUDA
            return self.devices
        
        logger.warning("No GPU detected, falling back to CPU")
        self.backend = GPUBackend.CPU
        return []
    
    def _detect_rocm(self) -> List[GPUDevice]:
        """Detect AMD GPUs via ROCm."""
        try:
            result = subprocess.run(
                ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode != 0:
                return []
            
            import json
            data = json.loads(result.stdout)
            devices = []
            
            for key, value in data.items():
                if key.startswith("card"):
                    devices.append(GPUDevice(
                        id=int(key.replace("card", "")),
                        name=value.get("Card Series", "Unknown AMD"),
                        backend=GPUBackend.ROCM,
                        memory_total_mb=int(value.get("VRAM Total Memory (B)", 0)) // (1024*1024),
                        memory_free_mb=int(value.get("VRAM Total Used Memory (B)", 0)) // (1024*1024),
                        compute_capability="gfx942",  # MI300
                        pci_bus_id=value.get("PCI Bus", "")
                    ))
            
            logger.info(f"Detected {len(devices)} AMD GPU(s) via ROCm")
            return devices
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []
    
    def _detect_cuda(self) -> List[GPUDevice]:
        """Detect NVIDIA GPUs via CUDA."""
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,pci.bus_id",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode != 0:
                return []
            
            devices = []
            for line in result.stdout.strip().split("\n"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    devices.append(GPUDevice(
                        id=int(parts[0]),
                        name=parts[1],
                        backend=GPUBackend.CUDA,
                        memory_total_mb=int(parts[2]),
                        memory_free_mb=int(parts[3]),
                        compute_capability="sm_89",
                        pci_bus_id=parts[4]
                    ))
            
            logger.info(f"Detected {len(devices)} NVIDIA GPU(s)")
            return devices
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []
    
    def get_device(self, device_id: int = 0) -> Optional[GPUDevice]:
        """Get specific GPU device."""
        return next((d for d in self.devices if d.id == device_id), None)
    
    def get_best_device(self) -> Optional[GPUDevice]:
        """Get device with most free memory."""
        if not self.devices:
            return None
        return max(self.devices, key=lambda d: d.memory_free_mb)
