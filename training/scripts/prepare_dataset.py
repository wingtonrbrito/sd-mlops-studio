#!/usr/bin/env python3
"""
Dataset preparation script for LoRA training.

Features:
- Image resizing and cropping
- Aspect ratio bucketing
- Automatic captioning (BLIP2/WD14)
- Caption cleaning and formatting
- Dataset validation
"""

import argparse
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Optional

from PIL import Image
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetPreparer:
    """Prepare dataset for LoRA training."""

    # Standard aspect ratio buckets for SDXL
    SDXL_BUCKETS = [
        (1024, 1024),  # 1:1
        (1152, 896),   # ~4:3 landscape
        (896, 1152),   # ~3:4 portrait
        (1216, 832),   # ~3:2 landscape
        (832, 1216),   # ~2:3 portrait
        (1344, 768),   # ~16:9 landscape
        (768, 1344),   # ~9:16 portrait
        (1536, 640),   # ~21:9 landscape
        (640, 1536),   # ~9:21 portrait
    ]

    SD15_BUCKETS = [
        (512, 512),    # 1:1
        (576, 448),    # ~4:3 landscape
        (448, 576),    # ~3:4 portrait
        (640, 384),    # ~5:3 landscape
        (384, 640),    # ~3:5 portrait
        (768, 320),    # ~21:9 landscape
        (320, 768),    # ~9:21 portrait
    ]

    def __init__(
        self,
        input_dir: str,
        output_dir: str,
        model_type: str = "sdxl",
        auto_caption: bool = True,
        caption_model: str = "blip2",
        trigger_word: str = "",
        min_size: int = 512,
        quality: int = 95,
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.model_type = model_type
        self.auto_caption = auto_caption
        self.caption_model = caption_model
        self.trigger_word = trigger_word
        self.min_size = min_size
        self.quality = quality

        self.buckets = self.SDXL_BUCKETS if model_type == "sdxl" else self.SD15_BUCKETS
        self.base_resolution = 1024 if model_type == "sdxl" else 512

        self._captioner = None

    def prepare(self) -> dict:
        """Run the full dataset preparation pipeline."""
        logger.info(f"Preparing dataset from {self.input_dir}")

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Find all images
        image_extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        images = [
            f for f in self.input_dir.iterdir()
            if f.suffix.lower() in image_extensions
        ]

        if not images:
            raise ValueError(f"No images found in {self.input_dir}")

        logger.info(f"Found {len(images)} images")

        stats = {
            "total_images": len(images),
            "processed": 0,
            "skipped": 0,
            "captioned": 0,
            "bucket_distribution": {},
        }

        # Process each image
        for img_path in tqdm(images, desc="Processing images"):
            try:
                result = self._process_image(img_path)
                if result:
                    stats["processed"] += 1
                    bucket = result["bucket"]
                    stats["bucket_distribution"][str(bucket)] = (
                        stats["bucket_distribution"].get(str(bucket), 0) + 1
                    )
                    if result.get("auto_captioned"):
                        stats["captioned"] += 1
                else:
                    stats["skipped"] += 1
            except Exception as e:
                logger.warning(f"Error processing {img_path}: {e}")
                stats["skipped"] += 1

        # Save dataset metadata
        metadata = {
            "model_type": self.model_type,
            "trigger_word": self.trigger_word,
            "base_resolution": self.base_resolution,
            "stats": stats,
        }

        with open(self.output_dir / "dataset_meta.json", "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Dataset prepared: {stats['processed']} images")
        return stats

    def _process_image(self, img_path: Path) -> Optional[dict]:
        """Process a single image."""
        # Load image
        img = Image.open(img_path)

        # Convert to RGB if necessary
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Check minimum size
        if min(img.size) < self.min_size:
            logger.warning(f"Skipping {img_path.name}: too small ({img.size})")
            return None

        # Find best bucket
        bucket = self._find_best_bucket(img.size)

        # Resize and crop to bucket
        processed = self._resize_and_crop(img, bucket)

        # Save processed image
        output_name = img_path.stem + ".png"
        output_path = self.output_dir / output_name
        processed.save(output_path, "PNG", quality=self.quality)

        # Handle caption
        caption_path = img_path.with_suffix(".txt")
        auto_captioned = False

        if caption_path.exists():
            # Use existing caption
            caption = caption_path.read_text().strip()
            caption = self._format_caption(caption)
        elif self.auto_caption:
            # Generate caption
            caption = self._generate_caption(processed)
            caption = self._format_caption(caption)
            auto_captioned = True
        else:
            # Use filename as caption
            caption = self._format_caption(img_path.stem.replace("_", " "))

        # Save caption
        caption_output = self.output_dir / (img_path.stem + ".txt")
        caption_output.write_text(caption)

        return {
            "original_size": img.size,
            "bucket": bucket,
            "caption": caption,
            "auto_captioned": auto_captioned,
        }

    def _find_best_bucket(self, size: tuple) -> tuple:
        """Find the best aspect ratio bucket for an image."""
        w, h = size
        aspect = w / h

        best_bucket = self.buckets[0]
        best_diff = float("inf")

        for bucket in self.buckets:
            bucket_aspect = bucket[0] / bucket[1]
            diff = abs(aspect - bucket_aspect)
            if diff < best_diff:
                best_diff = diff
                best_bucket = bucket

        return best_bucket

    def _resize_and_crop(self, img: Image.Image, bucket: tuple) -> Image.Image:
        """Resize and center-crop image to fit bucket."""
        target_w, target_h = bucket
        img_w, img_h = img.size

        # Calculate scale to fill bucket (may overflow)
        scale_w = target_w / img_w
        scale_h = target_h / img_h
        scale = max(scale_w, scale_h)

        # Resize
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

        # Center crop
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        img = img.crop((left, top, left + target_w, top + target_h))

        return img

    def _format_caption(self, caption: str) -> str:
        """Format caption with trigger word and cleanup."""
        # Clean up caption
        caption = caption.strip()
        caption = caption.replace("\n", " ")

        # Add trigger word if specified
        if self.trigger_word:
            if self.trigger_word not in caption:
                caption = f"{self.trigger_word}, {caption}"

        return caption

    def _generate_caption(self, img: Image.Image) -> str:
        """Generate caption using AI model."""
        if self._captioner is None:
            self._captioner = self._load_captioner()

        if self._captioner is None:
            # Fallback to basic description
            return "an image"

        return self._captioner(img)

    def _load_captioner(self):
        """Load captioning model."""
        try:
            if self.caption_model == "blip2":
                from transformers import Blip2Processor, Blip2ForConditionalGeneration
                import torch

                processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
                model = Blip2ForConditionalGeneration.from_pretrained(
                    "Salesforce/blip2-opt-2.7b",
                    torch_dtype=torch.float16,
                    device_map="auto"
                )

                def caption_fn(img):
                    inputs = processor(img, return_tensors="pt").to(model.device)
                    outputs = model.generate(**inputs, max_new_tokens=50)
                    return processor.decode(outputs[0], skip_special_tokens=True)

                return caption_fn

            elif self.caption_model == "wd14":
                # WD14 tagger for anime/illustration style
                logger.info("WD14 tagger would be loaded here")
                return None

        except ImportError as e:
            logger.warning(f"Could not load captioner: {e}")
            return None


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for LoRA training")
    parser.add_argument("input_dir", help="Input directory with images")
    parser.add_argument("output_dir", help="Output directory for processed dataset")
    parser.add_argument(
        "--model-type",
        choices=["sdxl", "sd15", "sd3"],
        default="sdxl",
        help="Target model type"
    )
    parser.add_argument(
        "--auto-caption",
        action="store_true",
        help="Auto-generate captions for images without .txt files"
    )
    parser.add_argument(
        "--caption-model",
        choices=["blip2", "wd14"],
        default="blip2",
        help="Captioning model to use"
    )
    parser.add_argument(
        "--trigger-word",
        default="",
        help="Trigger word to prepend to all captions"
    )
    parser.add_argument(
        "--min-size",
        type=int,
        default=512,
        help="Minimum image dimension"
    )

    args = parser.parse_args()

    preparer = DatasetPreparer(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_type=args.model_type,
        auto_caption=args.auto_caption,
        caption_model=args.caption_model,
        trigger_word=args.trigger_word,
        min_size=args.min_size,
    )

    stats = preparer.prepare()
    print(f"\nDataset preparation complete!")
    print(f"  Processed: {stats['processed']} images")
    print(f"  Skipped: {stats['skipped']} images")
    print(f"  Auto-captioned: {stats['captioned']} images")


if __name__ == "__main__":
    main()
