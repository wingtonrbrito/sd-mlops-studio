"""Application configuration using Pydantic Settings."""
from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False

    # Redis Settings
    redis_url: str = "redis://localhost:6379/0"

    # ComfyUI Settings
    comfyui_url: str = "http://localhost:8188"
    comfyui_timeout: int = 300

    # Storage Settings
    storage_backend: str = "local"  # local, s3, gcs
    storage_path: str = "./outputs"
    s3_bucket: str = ""
    s3_region: str = "us-east-1"
    gcs_bucket: str = ""

    # Model Settings
    models_path: str = "./models"
    default_model: str = "sd_xl_base_1.0.safetensors"

    # Training Settings
    training_output_path: str = "./training/outputs"
    max_training_steps: int = 10000

    # MLflow Settings
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "sd-mlops-studio"

    class Config:
        env_file = ".env"
        env_prefix = "SD_"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
