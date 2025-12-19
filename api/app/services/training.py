"""Training service for LoRA fine-tuning."""
import json
from pathlib import Path
from typing import Tuple


def validate_dataset(dataset_path: str) -> Tuple[bool, str | None]:
    """
    Validate a dataset for LoRA training.

    Args:
        dataset_path: Path to dataset directory

    Returns:
        Tuple of (is_valid, error_message)
    """
    path = Path(dataset_path)

    if not path.exists():
        return False, f"Dataset path does not exist: {dataset_path}"

    if not path.is_dir():
        return False, "Dataset path must be a directory"

    # Check for images
    image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    images = [f for f in path.iterdir() if f.suffix.lower() in image_extensions]

    if not images:
        return False, "No images found in dataset directory"

    # Check for captions
    missing_captions = []
    for img in images:
        caption_file = img.with_suffix(".txt")
        if not caption_file.exists():
            missing_captions.append(img.name)

    if missing_captions:
        if len(missing_captions) == len(images):
            return False, "No caption files found. Each image needs a .txt file with the same name"
        # Some missing is OK, we can auto-caption

    # Check image sizes (optional)
    # Could add PIL check here for minimum dimensions

    return True, None


async def get_training_progress(job_id: str) -> dict:
    """
    Get training progress for a job.

    In production, this would read from:
    - Training log files
    - MLflow metrics
    - Redis progress updates from training worker
    """
    from app.services.queue import get_redis

    r = get_redis()

    # Check for progress updates
    progress_key = f"training_progress:{job_id}"
    progress_data = await r.hgetall(progress_key)

    if not progress_data:
        return {
            "current_step": 0,
            "total_steps": 0,
            "loss": None,
            "learning_rate": 0,
            "elapsed_time": 0,
            "estimated_remaining": None,
            "preview_images": [],
            "logs": [],
        }

    # Parse progress data
    return {
        "current_step": int(progress_data.get("current_step", 0)),
        "total_steps": int(progress_data.get("total_steps", 0)),
        "loss": float(progress_data["loss"]) if progress_data.get("loss") else None,
        "learning_rate": float(progress_data.get("learning_rate", 0)),
        "elapsed_time": int(progress_data.get("elapsed_time", 0)),
        "estimated_remaining": (
            int(progress_data["estimated_remaining"])
            if progress_data.get("estimated_remaining")
            else None
        ),
        "preview_images": (
            json.loads(progress_data["preview_images"])
            if progress_data.get("preview_images")
            else []
        ),
        "logs": (
            json.loads(progress_data["logs"]) if progress_data.get("logs") else []
        ),
    }


async def update_training_progress(
    job_id: str,
    current_step: int,
    total_steps: int,
    loss: float | None = None,
    learning_rate: float = 0,
    elapsed_time: int = 0,
    preview_images: list | None = None,
    logs: list | None = None,
):
    """Update training progress in Redis."""
    from app.services.queue import get_redis

    r = get_redis()
    progress_key = f"training_progress:{job_id}"

    data = {
        "current_step": str(current_step),
        "total_steps": str(total_steps),
        "learning_rate": str(learning_rate),
        "elapsed_time": str(elapsed_time),
    }

    if loss is not None:
        data["loss"] = str(loss)

    if current_step > 0 and total_steps > 0:
        steps_remaining = total_steps - current_step
        time_per_step = elapsed_time / current_step
        data["estimated_remaining"] = str(int(steps_remaining * time_per_step))

    if preview_images:
        data["preview_images"] = json.dumps(preview_images)

    if logs:
        data["logs"] = json.dumps(logs)

    await r.hset(progress_key, mapping=data)


def generate_training_config(params: dict) -> dict:
    """
    Generate Kohya-ss compatible training configuration.

    Args:
        params: Training parameters from API request

    Returns:
        Configuration dict for training script
    """
    base_model_paths = {
        "sdxl": "models/checkpoints/sd_xl_base_1.0.safetensors",
        "sd15": "models/checkpoints/v1-5-pruned-emaonly.safetensors",
        "sd3": "models/checkpoints/sd3_medium.safetensors",
    }

    config = {
        # Model
        "pretrained_model_name_or_path": base_model_paths.get(
            params.get("base_model", "sdxl"), base_model_paths["sdxl"]
        ),
        # Dataset
        "train_data_dir": params["dataset_path"],
        "resolution": "1024,1024" if params.get("base_model") == "sdxl" else "512,512",
        # Network
        "network_module": "networks.lora",
        "network_dim": params.get("network_dim", 32),
        "network_alpha": params.get("network_alpha", 16),
        # Training
        "learning_rate": params.get("learning_rate", 1e-4),
        "train_batch_size": params.get("train_batch_size", 1),
        "max_train_steps": params.get("max_train_steps", 1000),
        "optimizer_type": params.get("optimizer", "AdamW8bit"),
        "lr_scheduler": params.get("lr_scheduler", "cosine"),
        "mixed_precision": params.get("mixed_precision", "fp16"),
        "gradient_checkpointing": params.get("gradient_checkpointing", True),
        # Regularization
        "caption_dropout_rate": params.get("caption_dropout_rate", 0.05),
        # Output
        "output_dir": params["output_dir"],
        "output_name": params["name"],
        "save_every_n_steps": params.get("save_every_n_steps", 500),
        "save_model_as": "safetensors",
        # Logging
        "logging_dir": f"{params['output_dir']}/logs",
        "log_with": "tensorboard",
        # Sampling
        "sample_every_n_steps": params.get("save_every_n_steps", 500),
        "sample_prompts": f"{params['output_dir']}/sample_prompts.txt",
    }

    # SDXL-specific settings
    if params.get("base_model") == "sdxl":
        config["sdxl"] = True
        config["cache_text_encoder_outputs"] = True

    return config
