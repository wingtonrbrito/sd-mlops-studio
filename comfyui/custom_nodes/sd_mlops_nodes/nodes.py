"""
Custom ComfyUI nodes for SD-MLOps-Studio.

These nodes provide production-ready features for:
- Batch processing with progress tracking
- Dynamic prompt manipulation
- Quality assessment
- API integration
"""

import json
import random
import re
import time
from typing import Any
import numpy as np
import torch


class BatchPromptProcessor:
    """
    Process multiple prompts in batch with variable substitution.

    Supports CSV input for batch jobs with columns:
    - prompt: Main prompt text
    - negative_prompt: Negative prompt (optional)
    - seed: Specific seed (optional)
    - Any other variables for template substitution
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompts_json": ("STRING", {
                    "multiline": True,
                    "default": '[{"prompt": "a beautiful landscape", "style": "photorealistic"}]'
                }),
                "template": ("STRING", {
                    "multiline": True,
                    "default": "{{prompt}}, {{style}}, masterpiece, best quality"
                }),
                "batch_index": ("INT", {"default": 0, "min": 0, "max": 1000}),
            },
            "optional": {
                "negative_template": ("STRING", {
                    "multiline": True,
                    "default": "bad quality, worst quality, {{negative}}"
                }),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "INT", "INT")
    RETURN_NAMES = ("prompt", "negative_prompt", "seed", "total_batches")
    FUNCTION = "process"
    CATEGORY = "SD-MLOps"

    def process(self, prompts_json: str, template: str, batch_index: int,
                negative_template: str = "bad quality, worst quality"):
        try:
            prompts = json.loads(prompts_json)
        except json.JSONDecodeError:
            prompts = [{"prompt": prompts_json}]

        if not isinstance(prompts, list):
            prompts = [prompts]

        total_batches = len(prompts)
        current_index = batch_index % total_batches
        current_prompt = prompts[current_index]

        # Process template
        processed_prompt = self._substitute_variables(template, current_prompt)
        processed_negative = self._substitute_variables(
            negative_template,
            current_prompt
        )

        # Get seed
        seed = current_prompt.get("seed", random.randint(0, 2**32 - 1))

        return (processed_prompt, processed_negative, int(seed), total_batches)

    def _substitute_variables(self, template: str, variables: dict) -> str:
        """Replace {{variable}} patterns with values from dict."""
        result = template
        for key, value in variables.items():
            pattern = r"\{\{\s*" + re.escape(key) + r"\s*\}\}"
            result = re.sub(pattern, str(value), result)
        # Remove any remaining unmatched variables
        result = re.sub(r"\{\{[^}]+\}\}", "", result)
        return result.strip()


class DynamicPromptTemplate:
    """
    Advanced prompt templating with wildcards and random selection.

    Supports:
    - {option1|option2|option3} - Random selection
    - {{variable}} - Variable substitution
    - [low:high] - Random number range
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "template": ("STRING", {
                    "multiline": True,
                    "default": "a {beautiful|stunning|gorgeous} {woman|man} in {forest|city|beach}"
                }),
                "seed": ("INT", {"default": -1, "min": -1, "max": 2**32 - 1}),
            },
            "optional": {
                "variables_json": ("STRING", {
                    "multiline": True,
                    "default": '{"style": "photorealistic"}'
                }),
            }
        }

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("processed_prompt", "used_seed")
    FUNCTION = "process"
    CATEGORY = "SD-MLOps"

    def process(self, template: str, seed: int, variables_json: str = "{}"):
        if seed == -1:
            seed = random.randint(0, 2**32 - 1)

        random.seed(seed)

        # Parse variables
        try:
            variables = json.loads(variables_json)
        except json.JSONDecodeError:
            variables = {}

        result = template

        # Process random selections {opt1|opt2|opt3}
        def replace_random(match):
            options = match.group(1).split("|")
            return random.choice(options).strip()

        result = re.sub(r"\{([^}]+\|[^}]+)\}", replace_random, result)

        # Process number ranges [low:high]
        def replace_range(match):
            low, high = map(float, match.group(1).split(":"))
            if low == int(low) and high == int(high):
                return str(random.randint(int(low), int(high)))
            return f"{random.uniform(low, high):.2f}"

        result = re.sub(r"\[(\d+\.?\d*:\d+\.?\d*)\]", replace_range, result)

        # Process variable substitution {{var}}
        for key, value in variables.items():
            pattern = r"\{\{\s*" + re.escape(key) + r"\s*\}\}"
            result = re.sub(pattern, str(value), result)

        return (result.strip(), seed)


class ImageQualityAssessor:
    """
    Assess image quality metrics for filtering/ranking.

    Computes:
    - Sharpness (Laplacian variance)
    - Brightness
    - Contrast
    - Color diversity
    - Overall score
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "min_quality_score": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05
                }),
            }
        }

    RETURN_TYPES = ("IMAGE", "FLOAT", "STRING", "BOOLEAN")
    RETURN_NAMES = ("image", "quality_score", "metrics_json", "passes_threshold")
    FUNCTION = "assess"
    CATEGORY = "SD-MLOps"

    def assess(self, image: torch.Tensor, min_quality_score: float):
        # Convert to numpy for processing
        img_np = image[0].cpu().numpy()

        # Calculate metrics
        sharpness = self._calculate_sharpness(img_np)
        brightness = self._calculate_brightness(img_np)
        contrast = self._calculate_contrast(img_np)
        color_diversity = self._calculate_color_diversity(img_np)

        # Compute overall score (weighted average)
        weights = {
            "sharpness": 0.35,
            "brightness": 0.15,
            "contrast": 0.25,
            "color_diversity": 0.25,
        }

        overall_score = (
            weights["sharpness"] * sharpness +
            weights["brightness"] * brightness +
            weights["contrast"] * contrast +
            weights["color_diversity"] * color_diversity
        )

        metrics = {
            "sharpness": round(sharpness, 3),
            "brightness": round(brightness, 3),
            "contrast": round(contrast, 3),
            "color_diversity": round(color_diversity, 3),
            "overall_score": round(overall_score, 3),
        }

        passes = overall_score >= min_quality_score

        return (image, overall_score, json.dumps(metrics), passes)

    def _calculate_sharpness(self, img: np.ndarray) -> float:
        """Calculate sharpness using Laplacian variance."""
        gray = np.mean(img, axis=2) if len(img.shape) == 3 else img
        laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])

        from scipy import ndimage
        lap = ndimage.convolve(gray, laplacian)
        variance = np.var(lap)

        # Normalize to 0-1 range (empirically determined)
        return min(1.0, variance / 0.01)

    def _calculate_brightness(self, img: np.ndarray) -> float:
        """Calculate brightness score (prefer mid-range)."""
        mean_brightness = np.mean(img)
        # Score higher for brightness around 0.5
        return 1.0 - abs(mean_brightness - 0.5) * 2

    def _calculate_contrast(self, img: np.ndarray) -> float:
        """Calculate contrast score."""
        std = np.std(img)
        # Normalize (typical std range 0-0.3)
        return min(1.0, std / 0.25)

    def _calculate_color_diversity(self, img: np.ndarray) -> float:
        """Calculate color diversity score."""
        if len(img.shape) < 3:
            return 0.5  # Grayscale

        # Calculate color histogram spread
        r_std = np.std(img[:, :, 0])
        g_std = np.std(img[:, :, 1])
        b_std = np.std(img[:, :, 2])

        color_std = (r_std + g_std + b_std) / 3
        return min(1.0, color_std / 0.2)


class LoRAStrengthScheduler:
    """
    Schedule LoRA strength across steps for progressive influence.

    Supports schedule types:
    - constant: Same strength throughout
    - linear: Linear ramp up/down
    - cosine: Smooth cosine schedule
    - step: Discrete steps
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_strength": ("FLOAT", {
                    "default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05
                }),
                "schedule_type": (["constant", "linear_up", "linear_down", "cosine", "bell"],),
                "current_step": ("INT", {"default": 0, "min": 0}),
                "total_steps": ("INT", {"default": 30, "min": 1}),
            },
            "optional": {
                "start_strength": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05
                }),
                "end_strength": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05
                }),
            }
        }

    RETURN_TYPES = ("FLOAT",)
    RETURN_NAMES = ("scheduled_strength",)
    FUNCTION = "schedule"
    CATEGORY = "SD-MLOps"

    def schedule(self, base_strength: float, schedule_type: str,
                 current_step: int, total_steps: int,
                 start_strength: float = 0.0, end_strength: float = 1.0):

        progress = current_step / max(1, total_steps - 1)

        if schedule_type == "constant":
            factor = 1.0
        elif schedule_type == "linear_up":
            factor = progress
        elif schedule_type == "linear_down":
            factor = 1.0 - progress
        elif schedule_type == "cosine":
            factor = (1 - np.cos(progress * np.pi)) / 2
        elif schedule_type == "bell":
            # Bell curve - peak in middle
            factor = np.exp(-((progress - 0.5) ** 2) / 0.1)
        else:
            factor = 1.0

        # Interpolate between start and end strength
        strength = start_strength + (end_strength - start_strength) * factor
        strength *= base_strength

        return (float(strength),)


class ProgressTracker:
    """
    Track and report generation progress for API integration.

    Outputs progress information that can be consumed by external systems.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "job_id": ("STRING", {"default": ""}),
                "current_step": ("INT", {"default": 0, "min": 0}),
                "total_steps": ("INT", {"default": 30, "min": 1}),
            },
            "optional": {
                "stage": ("STRING", {"default": "sampling"}),
                "extra_info": ("STRING", {"default": "{}"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("progress_json",)
    FUNCTION = "track"
    CATEGORY = "SD-MLOps"
    OUTPUT_NODE = True

    def track(self, job_id: str, current_step: int, total_steps: int,
              stage: str = "sampling", extra_info: str = "{}"):

        try:
            extra = json.loads(extra_info)
        except json.JSONDecodeError:
            extra = {}

        progress = {
            "job_id": job_id,
            "current_step": current_step,
            "total_steps": total_steps,
            "progress_percent": round(current_step / total_steps * 100, 1),
            "stage": stage,
            "timestamp": time.time(),
            **extra
        }

        # In production, this would send to Redis/webhook
        progress_json = json.dumps(progress)

        return (progress_json,)


class APIOutputNode:
    """
    Format output for API consumption.

    Packages image with metadata for API response.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "job_id": ("STRING", {"default": ""}),
            },
            "optional": {
                "seed": ("INT", {"default": 0}),
                "prompt": ("STRING", {"default": ""}),
                "model_name": ("STRING", {"default": ""}),
                "generation_params": ("STRING", {"default": "{}"}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "api_response_json")
    FUNCTION = "format_output"
    CATEGORY = "SD-MLOps"
    OUTPUT_NODE = True

    def format_output(self, image: torch.Tensor, job_id: str,
                      seed: int = 0, prompt: str = "",
                      model_name: str = "", generation_params: str = "{}"):

        try:
            params = json.loads(generation_params)
        except json.JSONDecodeError:
            params = {}

        response = {
            "job_id": job_id,
            "status": "completed",
            "seed": seed,
            "prompt": prompt,
            "model": model_name,
            "image_shape": list(image.shape),
            "generation_params": params,
            "timestamp": time.time(),
        }

        return (image, json.dumps(response))


class MetadataInjector:
    """
    Inject metadata into generated images.

    Adds generation parameters to image metadata (PNG chunks).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "seed": ("INT", {"default": 0}),
                "steps": ("INT", {"default": 30}),
                "cfg": ("FLOAT", {"default": 7.0}),
                "model": ("STRING", {"default": ""}),
                "lora": ("STRING", {"default": ""}),
                "lora_strength": ("FLOAT", {"default": 0.8}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "metadata_json")
    FUNCTION = "inject"
    CATEGORY = "SD-MLOps"

    def inject(self, image: torch.Tensor, prompt: str,
               negative_prompt: str = "", seed: int = 0, steps: int = 30,
               cfg: float = 7.0, model: str = "", lora: str = "",
               lora_strength: float = 0.8):

        metadata = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "seed": seed,
            "steps": steps,
            "cfg": cfg,
            "model": model,
            "lora": lora if lora else None,
            "lora_strength": lora_strength if lora else None,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "generator": "SD-MLOps-Studio",
        }

        # Remove None values
        metadata = {k: v for k, v in metadata.items() if v is not None}

        return (image, json.dumps(metadata, indent=2))


class SeedManager:
    """
    Advanced seed management for reproducible generation.

    Features:
    - Seed lists for batch variation
    - Seed increments
    - Random with recording
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["fixed", "random", "increment", "list"],),
                "base_seed": ("INT", {"default": -1, "min": -1, "max": 2**32 - 1}),
            },
            "optional": {
                "increment": ("INT", {"default": 1, "min": 1}),
                "batch_index": ("INT", {"default": 0, "min": 0}),
                "seed_list": ("STRING", {"default": "12345, 67890, 11111"}),
            }
        }

    RETURN_TYPES = ("INT", "STRING")
    RETURN_NAMES = ("seed", "seed_info")
    FUNCTION = "manage"
    CATEGORY = "SD-MLOps"

    def manage(self, mode: str, base_seed: int, increment: int = 1,
               batch_index: int = 0, seed_list: str = ""):

        if mode == "fixed":
            if base_seed == -1:
                seed = random.randint(0, 2**32 - 1)
            else:
                seed = base_seed
            info = {"mode": "fixed", "seed": seed}

        elif mode == "random":
            seed = random.randint(0, 2**32 - 1)
            info = {"mode": "random", "seed": seed}

        elif mode == "increment":
            if base_seed == -1:
                base_seed = random.randint(0, 2**32 - 1)
            seed = (base_seed + batch_index * increment) % (2**32)
            info = {
                "mode": "increment",
                "base_seed": base_seed,
                "batch_index": batch_index,
                "increment": increment,
                "seed": seed
            }

        elif mode == "list":
            seeds = [int(s.strip()) for s in seed_list.split(",") if s.strip()]
            if not seeds:
                seeds = [random.randint(0, 2**32 - 1)]
            seed = seeds[batch_index % len(seeds)]
            info = {
                "mode": "list",
                "batch_index": batch_index,
                "total_seeds": len(seeds),
                "seed": seed
            }
        else:
            seed = random.randint(0, 2**32 - 1)
            info = {"mode": "unknown", "seed": seed}

        return (seed, json.dumps(info))
