"""FastAPI REST endpoints for inference."""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Any, Dict, Optional, List
import uuid

from ..engine.inference import AsyncInferenceEngine
from ..core.base import InferenceRequest, TaskPriority
from ..utils.logger import get_logger

logger = get_logger("api")


class InferenceInput(BaseModel):
    """Inference request payload."""
    model_id: str
    inputs: Any
    priority: str = "normal"
    timeout: float = 30.0
    parameters: Optional[Dict] = None


class InferenceOutput(BaseModel):
    """Inference response payload."""
    request_id: str
    outputs: Any
    latency_ms: float
    model_id: str
    device: str


class HealthResponse(BaseModel):
    status: str
    queue_size: int
    active_tasks: int
    models: List[str]


def create_app(engine: AsyncInferenceEngine = None) -> FastAPI:
    """Create FastAPI application."""
    app = FastAPI(
        title="AutoPilotX",
        description="Autonomous AI Inference Engine",
        version="0.1.0"
    )
    
    _engine = engine or AsyncInferenceEngine()
    
    @app.on_event("startup")
    async def startup():
        await _engine.start()
    
    @app.on_event("shutdown")
    async def shutdown():
        await _engine.stop()
    
    @app.post("/v1/inference", response_model=InferenceOutput)
    async def inference(request: InferenceInput, background_tasks: BackgroundTasks):
        """Submit inference request."""
        try:
            priority_map = {
                "low": TaskPriority.LOW,
                "normal": TaskPriority.NORMAL,
                "high": TaskPriority.HIGH,
                "critical": TaskPriority.CRITICAL
            }
            
            req = InferenceRequest(
                id=str(uuid.uuid4())[:8],
                inputs=request.inputs,
                priority=priority_map.get(request.priority, TaskPriority.NORMAL),
                timeout=request.timeout
            )
            
            task_id = await _engine.submit(req)
            result = await _engine.get_result(task_id)
            
            return InferenceOutput(
                request_id=result.request_id,
                outputs=result.outputs,
                latency_ms=result.latency_ms,
                model_id=result.model_id,
                device=result.device
            )
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/v1/health", response_model=HealthResponse)
    async def health():
        """Health check endpoint."""
        status = await _engine.health_check()
        return HealthResponse(
            status=status.get("status", "unknown"),
            queue_size=status.get("queue_size", 0),
            active_tasks=status.get("active_tasks", 0),
            models=[]
        )
    
    @app.get("/v1/metrics")
    async def metrics():
        """Prometheus metrics endpoint."""
        return {"status": "ok", "metrics": await _engine.health_check()}
    
    return app
