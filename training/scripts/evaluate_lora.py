#!/usr/bin/env python3
"""
LoRA Evaluation Script.

Generate comparison grids and metrics for trained LoRA models.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LoRAEvaluator:
    """Evaluate LoRA models with comparison grids."""

    def __init__(
        self,
        base_model: str,
        lora_path: str,
        output_dir: str,
        device: str = "cuda",
    ):
        self.base_model = base_model
        self.lora_path = Path(lora_path)
        self.output_dir = Path(output_dir)
        self.device = device

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def evaluate(
        self,
        prompts: list[str],
        seeds: list[int] = None,
        lora_scales: list[float] = None,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.0,
    ) -> dict:
        """
        Generate evaluation images.

        Creates:
        1. Grid comparing base model vs LoRA
        2. Grid showing different LoRA strengths
        3. Individual high-res samples
        """
        if seeds is None:
            seeds = [42, 123, 456]

        if lora_scales is None:
            lora_scales = [0.0, 0.5, 0.8, 1.0]

        logger.info("Loading pipeline...")

        # Load base pipeline
        pipe = StableDiffusionXLPipeline.from_pretrained(
            self.base_model,
            torch_dtype=torch.float16,
            variant="fp16",
        ).to(self.device)

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

        results = {
            "prompts": prompts,
            "seeds": seeds,
            "lora_scales": lora_scales,
            "images": [],
        }

        # Generate comparison grid
        logger.info("Generating comparison grid...")

        all_images = []
        for prompt in prompts[:3]:  # Limit to 3 prompts for grid
            for seed in seeds[:3]:
                row_images = []

                for scale in lora_scales:
                    if scale > 0:
                        pipe.load_lora_weights(str(self.lora_path))
                        pipe.fuse_lora(lora_scale=scale)

                    generator = torch.Generator(device=self.device).manual_seed(seed)

                    image = pipe(
                        prompt=prompt,
                        negative_prompt="bad quality, worst quality, blurry",
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        generator=generator,
                        width=1024,
                        height=1024,
                    ).images[0]

                    row_images.append(image)

                    if scale > 0:
                        pipe.unfuse_lora()
                        pipe.unload_lora_weights()

                all_images.append(row_images)

        # Create comparison grid
        grid = self._create_grid(
            all_images,
            row_labels=[f"Prompt {i+1}, Seed {s}" for i, _ in enumerate(prompts[:3]) for s in seeds[:3]],
            col_labels=[f"Scale {s}" for s in lora_scales],
        )

        grid_path = self.output_dir / "comparison_grid.png"
        grid.save(grid_path)
        logger.info(f"Saved comparison grid: {grid_path}")

        results["grid_path"] = str(grid_path)

        # Generate high-res samples with best settings
        logger.info("Generating high-res samples...")

        pipe.load_lora_weights(str(self.lora_path))
        pipe.fuse_lora(lora_scale=0.8)

        for i, prompt in enumerate(prompts):
            for j, seed in enumerate(seeds):
                generator = torch.Generator(device=self.device).manual_seed(seed)

                image = pipe(
                    prompt=prompt,
                    negative_prompt="bad quality, worst quality, blurry",
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                    width=1024,
                    height=1024,
                ).images[0]

                sample_path = self.output_dir / f"sample_{i}_{j}_seed{seed}.png"
                image.save(sample_path)
                results["images"].append(str(sample_path))

        # Save results
        results_path = self.output_dir / "evaluation_results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Evaluation complete. Results saved to {self.output_dir}")

        return results

    def _create_grid(
        self,
        images: list[list[Image.Image]],
        row_labels: list[str] = None,
        col_labels: list[str] = None,
        cell_size: int = 256,
        padding: int = 4,
    ) -> Image.Image:
        """Create a grid image from 2D list of images."""
        num_rows = len(images)
        num_cols = len(images[0]) if images else 0

        # Calculate grid dimensions
        label_space = 30
        grid_width = num_cols * cell_size + (num_cols + 1) * padding + label_space
        grid_height = num_rows * cell_size + (num_rows + 1) * padding + label_space

        # Create grid image
        grid = Image.new("RGB", (grid_width, grid_height), "white")

        # Add images
        for i, row in enumerate(images):
            for j, img in enumerate(row):
                # Resize image to cell size
                img_resized = img.resize((cell_size, cell_size), Image.LANCZOS)

                # Calculate position
                x = label_space + padding + j * (cell_size + padding)
                y = label_space + padding + i * (cell_size + padding)

                grid.paste(img_resized, (x, y))

        return grid


def main():
    parser = argparse.ArgumentParser(description="Evaluate LoRA model")
    parser.add_argument("--base-model", required=True, help="Base model path or HF ID")
    parser.add_argument("--lora", required=True, help="LoRA model path")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--prompts", nargs="+", help="Prompts to test")
    parser.add_argument("--prompts-file", help="JSON file with prompts")

    args = parser.parse_args()

    # Get prompts
    if args.prompts_file:
        with open(args.prompts_file) as f:
            prompts = json.load(f)
    elif args.prompts:
        prompts = args.prompts
    else:
        prompts = [
            "a photo of sks person, professional portrait, studio lighting",
            "a photo of sks person, casual street photography",
            "a photo of sks person, artistic portrait, dramatic lighting",
        ]

    evaluator = LoRAEvaluator(
        base_model=args.base_model,
        lora_path=args.lora,
        output_dir=args.output_dir,
    )

    results = evaluator.evaluate(prompts=prompts)

    print(f"\nEvaluation complete!")
    print(f"  Grid: {results['grid_path']}")
    print(f"  Samples: {len(results['images'])} images generated")


if __name__ == "__main__":
    main()
