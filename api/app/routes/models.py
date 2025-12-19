"""Model management endpoints."""
import os
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException

from app.config import Settings, get_settings
from app.models import ModelInfo, LoRAInfo, ModelType

router = APIRouter()


@router.get("/models", response_model=list[ModelInfo])
async def list_models(
    model_type: ModelType | None = None,
    settings: Settings = Depends(get_settings),
):
    """List all available base models."""
    models_path = Path(settings.models_path) / "checkpoints"

    if not models_path.exists():
        return []

    models = []
    for model_file in models_path.glob("**/*.safetensors"):
        # Detect model type from filename/path
        detected_type = detect_model_type(model_file.name)

        if model_type and detected_type != model_type:
            continue

        size_mb = model_file.stat().st_size / (1024 * 1024)

        models.append(
            ModelInfo(
                id=model_file.stem,
                name=format_model_name(model_file.stem),
                type=detected_type,
                filename=model_file.name,
                size_mb=round(size_mb, 2),
                hash=None,  # Compute on demand
                description=get_model_description(model_file.stem),
            )
        )

    # Also check for .ckpt files
    for model_file in models_path.glob("**/*.ckpt"):
        detected_type = detect_model_type(model_file.name)

        if model_type and detected_type != model_type:
            continue

        size_mb = model_file.stat().st_size / (1024 * 1024)

        models.append(
            ModelInfo(
                id=model_file.stem,
                name=format_model_name(model_file.stem),
                type=detected_type,
                filename=model_file.name,
                size_mb=round(size_mb, 2),
                hash=None,
                description=get_model_description(model_file.stem),
            )
        )

    return models


@router.get("/models/loras", response_model=list[LoRAInfo])
async def list_loras(
    base_model: ModelType | None = None,
    settings: Settings = Depends(get_settings),
):
    """List all available LoRA models."""
    loras_path = Path(settings.models_path) / "loras"

    if not loras_path.exists():
        return []

    loras = []
    for lora_file in loras_path.glob("**/*.safetensors"):
        # Try to detect base model from metadata or filename
        detected_base = detect_lora_base_model(lora_file)

        if base_model and detected_base != base_model:
            continue

        loras.append(
            LoRAInfo(
                id=lora_file.stem,
                name=format_model_name(lora_file.stem),
                filename=lora_file.name,
                base_model=detected_base,
                trigger_words=get_lora_trigger_words(lora_file),
                strength_default=0.8,
                description=get_lora_description(lora_file),
                preview_image=get_lora_preview(lora_file),
                training_info=get_lora_training_info(lora_file),
            )
        )

    return loras


@router.get("/models/{model_id}")
async def get_model(model_id: str, settings: Settings = Depends(get_settings)):
    """Get details for a specific model."""
    models_path = Path(settings.models_path) / "checkpoints"

    # Search for the model
    for model_file in models_path.glob(f"**/{model_id}.*"):
        if model_file.suffix in [".safetensors", ".ckpt"]:
            return ModelInfo(
                id=model_file.stem,
                name=format_model_name(model_file.stem),
                type=detect_model_type(model_file.name),
                filename=model_file.name,
                size_mb=round(model_file.stat().st_size / (1024 * 1024), 2),
                hash=compute_model_hash(model_file),
                description=get_model_description(model_file.stem),
            )

    raise HTTPException(status_code=404, detail="Model not found")


@router.get("/models/loras/{lora_id}")
async def get_lora(lora_id: str, settings: Settings = Depends(get_settings)):
    """Get details for a specific LoRA."""
    loras_path = Path(settings.models_path) / "loras"

    for lora_file in loras_path.glob(f"**/{lora_id}.*"):
        if lora_file.suffix == ".safetensors":
            return LoRAInfo(
                id=lora_file.stem,
                name=format_model_name(lora_file.stem),
                filename=lora_file.name,
                base_model=detect_lora_base_model(lora_file),
                trigger_words=get_lora_trigger_words(lora_file),
                strength_default=0.8,
                description=get_lora_description(lora_file),
                preview_image=get_lora_preview(lora_file),
                training_info=get_lora_training_info(lora_file),
            )

    raise HTTPException(status_code=404, detail="LoRA not found")


# === Helper Functions ===


def detect_model_type(filename: str) -> ModelType:
    """Detect model type from filename."""
    filename_lower = filename.lower()

    if "sd3" in filename_lower or "stable-diffusion-3" in filename_lower:
        return ModelType.SD3
    elif "xl" in filename_lower or "sdxl" in filename_lower:
        return ModelType.SDXL
    else:
        return ModelType.SD15


def detect_lora_base_model(lora_path: Path) -> ModelType:
    """Detect base model for a LoRA from metadata or path."""
    # Check parent folder name
    parent = lora_path.parent.name.lower()
    filename = lora_path.name.lower()

    if "sdxl" in parent or "sdxl" in filename or "xl" in filename:
        return ModelType.SDXL
    elif "sd3" in parent or "sd3" in filename:
        return ModelType.SD3
    else:
        return ModelType.SD15


def format_model_name(stem: str) -> str:
    """Format model filename to readable name."""
    return stem.replace("_", " ").replace("-", " ").title()


def get_model_description(stem: str) -> str:
    """Get description for known models."""
    descriptions = {
        "sd_xl_base_1.0": "Stable Diffusion XL 1.0 base model",
        "sd_xl_refiner_1.0": "SDXL refiner for detail enhancement",
        "v1-5-pruned-emaonly": "Stable Diffusion 1.5 base model",
        "sd3_medium": "Stable Diffusion 3 Medium",
    }
    return descriptions.get(stem, "")


def get_lora_trigger_words(lora_path: Path) -> list[str]:
    """Extract trigger words from LoRA metadata or config."""
    # Check for accompanying text file
    txt_path = lora_path.with_suffix(".txt")
    if txt_path.exists():
        with open(txt_path) as f:
            content = f.read()
            # Look for trigger word patterns
            if "trigger:" in content.lower():
                return [content.split("trigger:")[-1].strip().split()[0]]

    return []


def get_lora_description(lora_path: Path) -> str:
    """Get description from LoRA config."""
    return ""


def get_lora_preview(lora_path: Path) -> str | None:
    """Get preview image path for LoRA."""
    for ext in [".png", ".jpg", ".jpeg", ".webp"]:
        preview_path = lora_path.with_suffix(ext)
        if preview_path.exists():
            return str(preview_path)
    return None


def get_lora_training_info(lora_path: Path) -> dict | None:
    """Get training info from LoRA metadata."""
    return None


def compute_model_hash(model_path: Path) -> str | None:
    """Compute SHA256 hash of model file (first 10 chars)."""
    import hashlib

    try:
        sha256 = hashlib.sha256()
        with open(model_path, "rb") as f:
            # Only read first 10MB for speed
            sha256.update(f.read(10 * 1024 * 1024))
        return sha256.hexdigest()[:10]
    except Exception:
        return None
