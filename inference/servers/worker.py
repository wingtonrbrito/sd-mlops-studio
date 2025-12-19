#!/usr/bin/env python3
"""
Celery Worker for Processing Generation and Training Jobs.

Handles:
- Image generation jobs from Redis queue
- Training jobs orchestration
- Progress reporting
"""

import json
import logging
import os
import time
from datetime import datetime

from celery import Celery

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Celery configuration
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

app = Celery(
    "sd_mlops_worker",
    broker=REDIS_URL,
    backend=REDIS_URL,
)

app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=600,  # 10 minutes max
    worker_prefetch_multiplier=1,  # One task at a time for GPU work
)


# Lazy loading of inference server
_inference_server = None


def get_inference_server():
    """Get or create inference server instance."""
    global _inference_server
    if _inference_server is None:
        from optimized_server import OptimizedInferenceServer
        import asyncio

        _inference_server = OptimizedInferenceServer()
        asyncio.run(_inference_server.initialize("sdxl"))
    return _inference_server


@app.task(bind=True, name="generation.process")
def process_generation_job(self, job_id: str, workflow: dict, params: dict):
    """
    Process an image generation job.

    Args:
        job_id: Unique job identifier
        workflow: ComfyUI workflow (if using ComfyUI)
        params: Generation parameters
    """
    import asyncio
    from optimized_server import GenerationRequest

    logger.info(f"Processing generation job: {job_id}")
    start_time = time.time()

    try:
        # Update status to processing
        self.update_state(state="PROCESSING", meta={"step": "initializing"})

        server = get_inference_server()

        # Build request from params
        request = GenerationRequest(
            prompt=params.get("prompt", ""),
            negative_prompt=params.get("negative_prompt", ""),
            width=params.get("width", 1024),
            height=params.get("height", 1024),
            steps=params.get("steps", 30),
            cfg_scale=params.get("cfg_scale", 7.0),
            seed=params.get("seed", -1),
            sampler=params.get("sampler", "dpmpp_2m_sde_karras"),
            lora_name=params.get("lora_name"),
            lora_strength=params.get("lora_strength", 0.8),
            batch_size=params.get("batch_size", 1),
        )

        # Generate images
        self.update_state(state="PROCESSING", meta={"step": "generating"})

        result = asyncio.run(server.generate(request))

        # Save images
        output_dir = os.path.join("./outputs", job_id)
        os.makedirs(output_dir, exist_ok=True)

        image_paths = []
        for i, img in enumerate(result.images):
            img_path = os.path.join(output_dir, f"output_{i}.png")
            img.save(img_path)
            image_paths.append(img_path)

        generation_time = time.time() - start_time

        return {
            "status": "completed",
            "job_id": job_id,
            "images": image_paths,
            "seed": result.seed,
            "generation_time": generation_time,
            "model_used": result.model_used,
            "parameters": params,
            "completed_at": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Generation failed for {job_id}: {e}")
        return {
            "status": "failed",
            "job_id": job_id,
            "error": str(e),
            "completed_at": datetime.utcnow().isoformat(),
        }


@app.task(bind=True, name="training.process")
def process_training_job(self, job_id: str, config: dict):
    """
    Process a LoRA training job.

    Args:
        job_id: Unique job identifier
        config: Training configuration
    """
    import sys
    sys.path.insert(0, "./training/scripts")

    logger.info(f"Processing training job: {job_id}")
    start_time = time.time()

    try:
        self.update_state(state="PROCESSING", meta={"step": "initializing"})

        # Progress callback
        def progress_callback(step, total_steps, loss, lr):
            self.update_state(
                state="PROCESSING",
                meta={
                    "step": "training",
                    "current_step": step,
                    "total_steps": total_steps,
                    "loss": loss,
                    "learning_rate": lr,
                }
            )

        # Import and run training
        from train_lora import LoRATrainer

        config["progress_callback"] = progress_callback
        config["output_dir"] = f"./training/outputs/{job_id}"

        trainer = LoRATrainer(config)
        result = trainer.train()

        training_time = time.time() - start_time

        return {
            "status": "completed",
            "job_id": job_id,
            "model_path": result["model_path"],
            "training_time": training_time,
            "final_step": result.get("final_step"),
            "completed_at": datetime.utcnow().isoformat(),
        }

    except Exception as e:
        logger.error(f"Training failed for {job_id}: {e}")
        return {
            "status": "failed",
            "job_id": job_id,
            "error": str(e),
            "completed_at": datetime.utcnow().isoformat(),
        }


@app.task(name="system.health_check")
def health_check():
    """Health check task for monitoring."""
    import torch

    gpu_available = torch.cuda.is_available()
    gpu_info = None

    if gpu_available:
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "memory_total": torch.cuda.get_device_properties(0).total_memory / (1024**3),
            "memory_free": (
                torch.cuda.get_device_properties(0).total_memory -
                torch.cuda.memory_reserved(0)
            ) / (1024**3),
        }

    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "gpu_available": gpu_available,
        "gpu_info": gpu_info,
    }


@app.task(name="system.clear_cache")
def clear_cache():
    """Clear model cache and free GPU memory."""
    global _inference_server

    if _inference_server:
        _inference_server.clear_cache()
        _inference_server = None

    import torch
    torch.cuda.empty_cache()

    return {"status": "cache_cleared", "timestamp": datetime.utcnow().isoformat()}


if __name__ == "__main__":
    app.start()
