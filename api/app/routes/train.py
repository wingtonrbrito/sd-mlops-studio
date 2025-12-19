"""Training endpoints for LoRA/fine-tuning."""
import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks

from app.config import Settings, get_settings
from app.models import (
    TrainingRequest,
    TrainingResponse,
    TrainingStatus,
    TrainingResult,
    JobStatus,
)
from app.services.queue import enqueue_job, get_job_status, get_job_result
from app.services.training import validate_dataset, get_training_progress

router = APIRouter()


@router.post("/train", response_model=TrainingResponse)
async def start_training(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings),
):
    """
    Start a LoRA training job.

    The training is queued and processed asynchronously.
    Use the returned job_id to check status and retrieve results.
    """
    # Validate dataset exists and is properly formatted
    dataset_valid, error = validate_dataset(request.dataset_path)
    if not dataset_valid:
        raise HTTPException(status_code=400, detail=f"Invalid dataset: {error}")

    job_id = str(uuid.uuid4())

    # Build training configuration
    training_config = {
        "name": request.name,
        "base_model": request.base_model,
        "dataset_path": request.dataset_path,
        "network_dim": request.network_dim,
        "network_alpha": request.network_alpha,
        "learning_rate": request.learning_rate,
        "train_batch_size": request.train_batch_size,
        "max_train_steps": request.max_train_steps,
        "optimizer": request.optimizer,
        "lr_scheduler": request.lr_scheduler,
        "mixed_precision": request.mixed_precision,
        "gradient_checkpointing": request.gradient_checkpointing,
        "caption_dropout_rate": request.caption_dropout_rate,
        "save_every_n_steps": request.save_every_n_steps,
        "trigger_word": request.trigger_word,
        "output_dir": f"{settings.training_output_path}/{job_id}",
    }

    # Enqueue training job
    await enqueue_job(
        job_id=job_id,
        job_type="training",
        workflow=None,
        params=training_config,
    )

    # Estimate training time (rough: ~1 min per 100 steps on A10G)
    estimated_minutes = request.max_train_steps // 100

    return TrainingResponse(
        job_id=job_id,
        status=JobStatus.PENDING,
        created_at=datetime.utcnow(),
        estimated_time=estimated_minutes * 60,
    )


@router.get("/train/{job_id}", response_model=TrainingStatus)
async def get_training_status(job_id: str):
    """Get the status and progress of a training job."""
    status = await get_job_status(job_id)

    if status is None:
        raise HTTPException(status_code=404, detail="Training job not found")

    progress = await get_training_progress(job_id)

    return TrainingStatus(
        job_id=job_id,
        status=status,
        current_step=progress.get("current_step", 0),
        total_steps=progress.get("total_steps", 0),
        loss=progress.get("loss"),
        learning_rate=progress.get("learning_rate", 0),
        elapsed_time=progress.get("elapsed_time", 0),
        estimated_remaining=progress.get("estimated_remaining"),
        preview_images=progress.get("preview_images", []),
        logs=progress.get("logs", []),
    )


@router.get("/train/{job_id}/result", response_model=TrainingResult)
async def get_training_result(job_id: str):
    """Get the results of a completed training job."""
    status = await get_job_status(job_id)

    if status is None:
        raise HTTPException(status_code=404, detail="Training job not found")

    if status != JobStatus.COMPLETED:
        raise HTTPException(
            status_code=400,
            detail=f"Training not completed. Current status: {status}",
        )

    result = await get_job_result(job_id)

    if result is None:
        raise HTTPException(status_code=500, detail="Results not found")

    return TrainingResult(
        job_id=job_id,
        status=status,
        model_path=result.get("model_path", ""),
        final_loss=result.get("final_loss", 0),
        training_time=result.get("training_time", 0),
        parameters=result.get("parameters", {}),
        sample_images=result.get("sample_images", []),
        mlflow_run_id=result.get("mlflow_run_id"),
    )


@router.delete("/train/{job_id}")
async def cancel_training(job_id: str):
    """Cancel a pending or running training job."""
    status = await get_job_status(job_id)

    if status is None:
        raise HTTPException(status_code=404, detail="Training job not found")

    if status == JobStatus.COMPLETED:
        raise HTTPException(status_code=400, detail="Training already completed")

    # TODO: Implement training cancellation
    return {"message": "Cancellation requested", "job_id": job_id}


@router.get("/train/{job_id}/logs")
async def get_training_logs(job_id: str, tail: int = 100):
    """Get training logs for a job."""
    status = await get_job_status(job_id)

    if status is None:
        raise HTTPException(status_code=404, detail="Training job not found")

    progress = await get_training_progress(job_id)
    logs = progress.get("logs", [])

    return {"job_id": job_id, "logs": logs[-tail:]}


@router.get("/train/{job_id}/samples")
async def get_training_samples(job_id: str):
    """Get sample images generated during training."""
    status = await get_job_status(job_id)

    if status is None:
        raise HTTPException(status_code=404, detail="Training job not found")

    progress = await get_training_progress(job_id)

    return {
        "job_id": job_id,
        "samples": progress.get("preview_images", []),
        "current_step": progress.get("current_step", 0),
    }
