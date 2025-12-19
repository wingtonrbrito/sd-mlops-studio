"""Image generation endpoints."""
import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks

from app.config import Settings, get_settings
from app.models import (
    GenerationRequest,
    GenerationResponse,
    GenerationResult,
    JobStatus,
)
from app.services.queue import enqueue_job, get_job_status, get_job_result
from app.services.comfyui import ComfyUIClient
from app.services.workflow_builder import build_generation_workflow

router = APIRouter()


@router.post("/generate", response_model=GenerationResponse)
async def create_generation(
    request: GenerationRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings),
):
    """
    Submit an image generation job.

    The job is queued and processed asynchronously.
    Use the returned job_id to check status and retrieve results.
    """
    job_id = str(uuid.uuid4())

    # Build ComfyUI workflow from request
    workflow = build_generation_workflow(
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        model_type=request.model,
        width=request.width,
        height=request.height,
        steps=request.steps,
        cfg_scale=request.cfg_scale,
        sampler=request.sampler,
        seed=request.seed,
        batch_size=request.batch_size,
        lora_name=request.lora_name,
        lora_strength=request.lora_strength,
        controlnet_type=request.controlnet_type,
        controlnet_image=request.controlnet_image,
        controlnet_strength=request.controlnet_strength,
        ipadapter_image=request.ipadapter_image,
        ipadapter_strength=request.ipadapter_strength,
        workflow_override=request.workflow_id,
    )

    # Enqueue job
    await enqueue_job(
        job_id=job_id,
        job_type="generation",
        workflow=workflow,
        params=request.model_dump(),
    )

    # Estimate time based on parameters
    estimated_time = estimate_generation_time(request)

    return GenerationResponse(
        job_id=job_id,
        status=JobStatus.PENDING,
        created_at=datetime.utcnow(),
        estimated_time=estimated_time,
    )


@router.get("/generate/{job_id}", response_model=GenerationResult)
async def get_generation(job_id: str):
    """
    Get the status and results of a generation job.

    Returns images when the job is completed.
    """
    status = await get_job_status(job_id)

    if status is None:
        raise HTTPException(status_code=404, detail="Job not found")

    result = await get_job_result(job_id)

    if result is None and status == JobStatus.COMPLETED:
        raise HTTPException(status_code=500, detail="Job completed but results missing")

    return GenerationResult(
        job_id=job_id,
        status=status,
        images=result.get("images", []) if result else [],
        seed_used=result.get("seed", -1) if result else -1,
        generation_time=result.get("generation_time", 0) if result else 0,
        model_used=result.get("model", "") if result else "",
        parameters=result.get("parameters", {}) if result else {},
        created_at=result.get("created_at", datetime.utcnow()) if result else datetime.utcnow(),
        completed_at=result.get("completed_at") if result else None,
    )


@router.delete("/generate/{job_id}")
async def cancel_generation(job_id: str):
    """Cancel a pending or processing generation job."""
    status = await get_job_status(job_id)

    if status is None:
        raise HTTPException(status_code=404, detail="Job not found")

    if status == JobStatus.COMPLETED:
        raise HTTPException(status_code=400, detail="Job already completed")

    # TODO: Implement job cancellation
    return {"message": "Job cancellation requested", "job_id": job_id}


def estimate_generation_time(request: GenerationRequest) -> int:
    """Estimate generation time in seconds based on parameters."""
    # Base time per step (approximate)
    base_time_per_step = 0.3  # SDXL on A10G

    if request.model == "sd15":
        base_time_per_step = 0.1
    elif request.model == "sd3":
        base_time_per_step = 0.5

    # Adjust for resolution
    resolution_factor = (request.width * request.height) / (1024 * 1024)

    # Adjust for batch size
    batch_factor = request.batch_size * 0.8  # Not perfectly linear

    # Adjust for ControlNet
    controlnet_factor = 1.3 if request.controlnet_type else 1.0

    estimated = (
        request.steps
        * base_time_per_step
        * resolution_factor
        * batch_factor
        * controlnet_factor
    )

    return int(estimated) + 5  # Add buffer for model loading
