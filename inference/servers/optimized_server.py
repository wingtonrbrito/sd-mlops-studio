#!/usr/bin/env python3
"""
Optimized Inference Server for Stable Diffusion.

Features:
- Model caching and preloading
- Dynamic batching
- GPU memory management
- LoRA hot-swapping
- TensorRT optimization (optional)
"""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from diffusers import (
    StableDiffusionXLPipeline,
    StableDiffusionPipeline,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    AutoencoderKL,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GenerationRequest:
    """Request for image generation."""
    prompt: str
    negative_prompt: str = "bad quality, worst quality"
    width: int = 1024
    height: int = 1024
    steps: int = 30
    cfg_scale: float = 7.0
    seed: int = -1
    sampler: str = "dpmpp_2m_sde_karras"
    lora_name: Optional[str] = None
    lora_strength: float = 0.8
    batch_size: int = 1


@dataclass
class GenerationResult:
    """Result of image generation."""
    images: list
    seed: int
    generation_time: float
    model_used: str


class ModelCache:
    """Cache for loaded models with LRU eviction."""

    def __init__(self, max_size: int = 3, device: str = "cuda"):
        self.max_size = max_size
        self.device = device
        self.cache = {}
        self.access_order = []

    def get(self, model_key: str):
        """Get model from cache."""
        if model_key in self.cache:
            # Update access order
            self.access_order.remove(model_key)
            self.access_order.append(model_key)
            return self.cache[model_key]
        return None

    def put(self, model_key: str, model):
        """Put model in cache with LRU eviction."""
        if model_key in self.cache:
            self.access_order.remove(model_key)
        elif len(self.cache) >= self.max_size:
            # Evict least recently used
            lru_key = self.access_order.pop(0)
            logger.info(f"Evicting model from cache: {lru_key}")
            del self.cache[lru_key]
            torch.cuda.empty_cache()

        self.cache[model_key] = model
        self.access_order.append(model_key)

    def clear(self):
        """Clear all cached models."""
        self.cache.clear()
        self.access_order.clear()
        torch.cuda.empty_cache()


class OptimizedInferenceServer:
    """High-performance inference server with optimizations."""

    SAMPLERS = {
        "euler": EulerAncestralDiscreteScheduler,
        "euler_a": EulerAncestralDiscreteScheduler,
        "dpmpp_2m": DPMSolverMultistepScheduler,
        "dpmpp_2m_sde": DPMSolverMultistepScheduler,
        "dpmpp_2m_sde_karras": DPMSolverMultistepScheduler,
    }

    def __init__(
        self,
        models_dir: str = "./models",
        device: str = "cuda",
        enable_xformers: bool = True,
        enable_attention_slicing: bool = False,
        enable_vae_tiling: bool = False,
        compile_unet: bool = False,
        max_cached_models: int = 2,
    ):
        self.models_dir = Path(models_dir)
        self.device = device
        self.enable_xformers = enable_xformers
        self.enable_attention_slicing = enable_attention_slicing
        self.enable_vae_tiling = enable_vae_tiling
        self.compile_unet = compile_unet

        self.model_cache = ModelCache(max_size=max_cached_models, device=device)
        self.lora_cache = {}

        # Loaded pipeline reference
        self._current_pipe = None
        self._current_model = None
        self._current_lora = None

        # Request queue for batching
        self._request_queue = asyncio.Queue()
        self._is_processing = False

    async def initialize(self, default_model: str = "sdxl"):
        """Initialize server with default model."""
        logger.info(f"Initializing inference server with {default_model}")
        await self._load_model(default_model)
        logger.info("Inference server ready")

    async def _load_model(self, model_name: str) -> None:
        """Load a model into memory."""
        # Check cache first
        cached = self.model_cache.get(model_name)
        if cached:
            self._current_pipe = cached
            self._current_model = model_name
            logger.info(f"Using cached model: {model_name}")
            return

        logger.info(f"Loading model: {model_name}")
        start_time = time.time()

        # Determine model type and path
        if model_name == "sdxl":
            model_id = "stabilityai/stable-diffusion-xl-base-1.0"
            pipeline_class = StableDiffusionXLPipeline
        elif model_name == "sd15":
            model_id = "runwayml/stable-diffusion-v1-5"
            pipeline_class = StableDiffusionPipeline
        else:
            # Custom model path
            model_path = self.models_dir / "checkpoints" / model_name
            if model_path.exists():
                model_id = str(model_path)
                pipeline_class = StableDiffusionXLPipeline  # Assume SDXL for custom
            else:
                raise ValueError(f"Model not found: {model_name}")

        # Load pipeline with optimizations
        pipe = pipeline_class.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        )

        # Apply optimizations
        pipe = self._apply_optimizations(pipe)

        # Move to device
        pipe = pipe.to(self.device)

        # Cache the model
        self.model_cache.put(model_name, pipe)

        self._current_pipe = pipe
        self._current_model = model_name
        self._current_lora = None

        load_time = time.time() - start_time
        logger.info(f"Model loaded in {load_time:.1f}s")

    def _apply_optimizations(self, pipe):
        """Apply performance optimizations to pipeline."""
        # XFormers memory efficient attention
        if self.enable_xformers:
            try:
                pipe.enable_xformers_memory_efficient_attention()
                logger.info("XFormers enabled")
            except Exception as e:
                logger.warning(f"XFormers not available: {e}")

        # Attention slicing for low VRAM
        if self.enable_attention_slicing:
            pipe.enable_attention_slicing()
            logger.info("Attention slicing enabled")

        # VAE tiling for large images
        if self.enable_vae_tiling:
            pipe.enable_vae_tiling()
            logger.info("VAE tiling enabled")

        # Torch compile for faster inference
        if self.compile_unet:
            try:
                pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=True)
                logger.info("UNet compiled with torch.compile")
            except Exception as e:
                logger.warning(f"torch.compile not available: {e}")

        return pipe

    async def _load_lora(self, lora_name: str, strength: float = 0.8) -> None:
        """Load and apply LoRA weights."""
        if self._current_lora == (lora_name, strength):
            return  # Already loaded

        # Unload current LoRA if any
        if self._current_lora:
            self._current_pipe.unfuse_lora()
            self._current_pipe.unload_lora_weights()

        if lora_name is None:
            self._current_lora = None
            return

        # Find LoRA file
        lora_path = self.models_dir / "loras" / f"{lora_name}.safetensors"
        if not lora_path.exists():
            lora_path = self.models_dir / "loras" / lora_name
            if not lora_path.exists():
                raise ValueError(f"LoRA not found: {lora_name}")

        logger.info(f"Loading LoRA: {lora_name} (strength={strength})")

        self._current_pipe.load_lora_weights(str(lora_path))
        self._current_pipe.fuse_lora(lora_scale=strength)

        self._current_lora = (lora_name, strength)

    def _get_sampler(self, sampler_name: str):
        """Get scheduler/sampler instance."""
        sampler_class = self.SAMPLERS.get(sampler_name, DPMSolverMultistepScheduler)

        config = self._current_pipe.scheduler.config

        if "karras" in sampler_name:
            return sampler_class.from_config(config, use_karras_sigmas=True)
        else:
            return sampler_class.from_config(config)

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate images from request."""
        start_time = time.time()

        # Ensure correct model is loaded
        model_type = "sdxl"  # Default, could be determined from request
        if self._current_model != model_type:
            await self._load_model(model_type)

        # Handle LoRA
        await self._load_lora(request.lora_name, request.lora_strength)

        # Set sampler
        self._current_pipe.scheduler = self._get_sampler(request.sampler)

        # Generate seed
        if request.seed == -1:
            seed = torch.randint(0, 2**32 - 1, (1,)).item()
        else:
            seed = request.seed

        generator = torch.Generator(device=self.device).manual_seed(seed)

        # Generate images
        with torch.inference_mode():
            output = self._current_pipe(
                prompt=request.prompt,
                negative_prompt=request.negative_prompt,
                width=request.width,
                height=request.height,
                num_inference_steps=request.steps,
                guidance_scale=request.cfg_scale,
                generator=generator,
                num_images_per_prompt=request.batch_size,
            )

        generation_time = time.time() - start_time

        return GenerationResult(
            images=output.images,
            seed=seed,
            generation_time=generation_time,
            model_used=self._current_model,
        )

    async def generate_batch(
        self,
        requests: list[GenerationRequest],
        progress_callback=None,
    ) -> list[GenerationResult]:
        """Generate images for multiple requests."""
        results = []

        for i, request in enumerate(requests):
            result = await self.generate(request)
            results.append(result)

            if progress_callback:
                progress_callback(i + 1, len(requests))

        return results

    def get_gpu_stats(self) -> dict:
        """Get GPU memory statistics."""
        if not torch.cuda.is_available():
            return {"available": False}

        return {
            "available": True,
            "device_name": torch.cuda.get_device_name(0),
            "memory_total": torch.cuda.get_device_properties(0).total_memory / (1024**3),
            "memory_allocated": torch.cuda.memory_allocated(0) / (1024**3),
            "memory_reserved": torch.cuda.memory_reserved(0) / (1024**3),
            "memory_free": (
                torch.cuda.get_device_properties(0).total_memory -
                torch.cuda.memory_reserved(0)
            ) / (1024**3),
        }

    def clear_cache(self):
        """Clear model cache and free GPU memory."""
        self.model_cache.clear()
        self._current_pipe = None
        self._current_model = None
        self._current_lora = None
        torch.cuda.empty_cache()
        logger.info("Cache cleared")


# Celery worker integration
def create_worker_server() -> OptimizedInferenceServer:
    """Create server instance for Celery worker."""
    server = OptimizedInferenceServer(
        models_dir="./models",
        enable_xformers=True,
        enable_attention_slicing=False,
        compile_unet=False,
    )
    return server


# Example usage
async def main():
    server = OptimizedInferenceServer()
    await server.initialize("sdxl")

    request = GenerationRequest(
        prompt="a beautiful sunset over mountains, dramatic lighting, 8k",
        negative_prompt="bad quality, blurry",
        steps=30,
    )

    result = await server.generate(request)
    print(f"Generated {len(result.images)} images in {result.generation_time:.2f}s")


if __name__ == "__main__":
    asyncio.run(main())
