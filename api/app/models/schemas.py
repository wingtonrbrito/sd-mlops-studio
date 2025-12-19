"""Pydantic schemas for API request/response models."""
from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class ModelType(str, Enum):
    """Supported Stable Diffusion model types."""
    SD15 = "sd15"
    SDXL = "sdxl"
    SD3 = "sd3"


class JobStatus(str, Enum):
    """Job status states."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Sampler(str, Enum):
    """Supported samplers."""
    EULER = "euler"
    EULER_A = "euler_ancestral"
    DPM_2M = "dpm_2m"
    DPM_2M_KARRAS = "dpm_2m_karras"
    DPM_PP_2M = "dpmpp_2m"
    DPM_PP_2M_SDE = "dpmpp_2m_sde"
    DPM_PP_2M_SDE_KARRAS = "dpmpp_2m_sde_karras"
    DDIM = "ddim"


# === Generation Schemas ===

class GenerationRequest(BaseModel):
    """Request schema for image generation."""
    prompt: str = Field(..., min_length=1, max_length=2000)
    negative_prompt: str = Field(default="", max_length=2000)
    model: ModelType = Field(default=ModelType.SDXL)

    # Generation parameters
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=30, ge=1, le=150)
    cfg_scale: float = Field(default=7.0, ge=1.0, le=30.0)
    sampler: Sampler = Field(default=Sampler.DPM_PP_2M_SDE_KARRAS)
    seed: int = Field(default=-1)
    batch_size: int = Field(default=1, ge=1, le=4)

    # Optional enhancements
    lora_name: Optional[str] = None
    lora_strength: float = Field(default=0.8, ge=0.0, le=2.0)
    controlnet_type: Optional[str] = None
    controlnet_image: Optional[str] = None  # Base64 or URL
    controlnet_strength: float = Field(default=1.0, ge=0.0, le=2.0)

    # IP-Adapter
    ipadapter_image: Optional[str] = None
    ipadapter_strength: float = Field(default=0.8, ge=0.0, le=1.5)

    # Workflow override
    workflow_id: Optional[str] = None


class GenerationResponse(BaseModel):
    """Response schema for generation request."""
    job_id: str
    status: JobStatus
    created_at: datetime
    estimated_time: Optional[int] = None  # seconds


class GenerationResult(BaseModel):
    """Result schema for completed generation."""
    job_id: str
    status: JobStatus
    images: list[str]  # URLs or base64
    seed_used: int
    generation_time: float  # seconds
    model_used: str
    parameters: dict
    created_at: datetime
    completed_at: Optional[datetime] = None


# === Workflow Schemas ===

class WorkflowInfo(BaseModel):
    """Information about a ComfyUI workflow."""
    id: str
    name: str
    description: str
    category: str  # txt2img, img2img, inpaint, etc.
    required_inputs: list[str]
    optional_inputs: list[str]
    created_at: datetime
    updated_at: datetime


class WorkflowCreate(BaseModel):
    """Schema for creating/uploading a workflow."""
    name: str = Field(..., min_length=1, max_length=100)
    description: str = Field(default="", max_length=500)
    category: str = Field(default="custom")
    workflow_json: dict  # ComfyUI workflow JSON


# === Model Schemas ===

class ModelInfo(BaseModel):
    """Information about an available model."""
    id: str
    name: str
    type: ModelType
    filename: str
    size_mb: float
    hash: Optional[str] = None
    base_model: Optional[str] = None  # For LoRAs
    trigger_words: list[str] = []
    description: str = ""


class LoRAInfo(BaseModel):
    """Information about a LoRA model."""
    id: str
    name: str
    filename: str
    base_model: ModelType
    trigger_words: list[str]
    strength_default: float
    description: str
    preview_image: Optional[str] = None
    training_info: Optional[dict] = None


# === Training Schemas ===

class TrainingRequest(BaseModel):
    """Request schema for LoRA training."""
    name: str = Field(..., min_length=1, max_length=100)
    base_model: ModelType = Field(default=ModelType.SDXL)

    # Dataset
    dataset_path: str  # Path to prepared dataset

    # Training parameters
    network_dim: int = Field(default=32, ge=4, le=256)
    network_alpha: int = Field(default=16, ge=1, le=256)
    learning_rate: float = Field(default=1e-4, ge=1e-6, le=1e-2)
    train_batch_size: int = Field(default=1, ge=1, le=8)
    max_train_steps: int = Field(default=1000, ge=100, le=10000)

    # Advanced options
    optimizer: str = Field(default="AdamW8bit")
    lr_scheduler: str = Field(default="cosine")
    mixed_precision: str = Field(default="fp16")
    gradient_checkpointing: bool = True

    # Regularization
    caption_dropout_rate: float = Field(default=0.05, ge=0.0, le=0.5)

    # Output
    save_every_n_steps: int = Field(default=500, ge=100)
    trigger_word: str = Field(default="")


class TrainingResponse(BaseModel):
    """Response schema for training request."""
    job_id: str
    status: JobStatus
    created_at: datetime
    estimated_time: Optional[int] = None  # minutes


class TrainingStatus(BaseModel):
    """Status of a training job."""
    job_id: str
    status: JobStatus
    current_step: int
    total_steps: int
    loss: Optional[float] = None
    learning_rate: float
    elapsed_time: int  # seconds
    estimated_remaining: Optional[int] = None  # seconds
    preview_images: list[str] = []
    logs: list[str] = []


class TrainingResult(BaseModel):
    """Result of completed training."""
    job_id: str
    status: JobStatus
    model_path: str
    final_loss: float
    training_time: int  # seconds
    parameters: dict
    sample_images: list[str]
    mlflow_run_id: Optional[str] = None


# === Health Schemas ===

class HealthStatus(BaseModel):
    """System health status."""
    status: str
    version: str
    comfyui_connected: bool
    redis_connected: bool
    gpu_available: bool
    gpu_memory_free: Optional[float] = None  # GB
    active_jobs: int
    queued_jobs: int
