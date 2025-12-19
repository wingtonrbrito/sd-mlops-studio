"""Health check endpoints."""
from fastapi import APIRouter, Depends

from app.config import Settings, get_settings
from app.models import HealthStatus
from app.services.comfyui import ComfyUIClient
from app.services.queue import get_queue_stats

router = APIRouter()


@router.get("/health", response_model=HealthStatus)
async def health_check(settings: Settings = Depends(get_settings)):
    """Check system health and component connectivity."""
    comfyui_client = ComfyUIClient(settings.comfyui_url)

    # Check ComfyUI connection
    comfyui_connected = await comfyui_client.check_connection()

    # Check GPU status
    gpu_info = await comfyui_client.get_gpu_info() if comfyui_connected else None

    # Get queue stats
    queue_stats = await get_queue_stats()

    return HealthStatus(
        status="healthy" if comfyui_connected else "degraded",
        version="0.1.0",
        comfyui_connected=comfyui_connected,
        redis_connected=queue_stats.get("connected", False),
        gpu_available=gpu_info.get("available", False) if gpu_info else False,
        gpu_memory_free=gpu_info.get("memory_free") if gpu_info else None,
        active_jobs=queue_stats.get("active", 0),
        queued_jobs=queue_stats.get("queued", 0),
    )


@router.get("/health/live")
async def liveness():
    """Kubernetes liveness probe."""
    return {"status": "alive"}


@router.get("/health/ready")
async def readiness(settings: Settings = Depends(get_settings)):
    """Kubernetes readiness probe."""
    comfyui_client = ComfyUIClient(settings.comfyui_url)
    is_ready = await comfyui_client.check_connection()

    if not is_ready:
        return {"status": "not ready", "reason": "ComfyUI not connected"}

    return {"status": "ready"}
