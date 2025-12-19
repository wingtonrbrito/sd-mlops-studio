#!/usr/bin/env python3
"""
Prompt Optimizer for Stable Diffusion.

Features:
- Prompt analysis and scoring
- Quality tag suggestions
- Negative prompt generation
- Style preset application
- A/B testing support
"""

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PromptAnalysis:
    """Result of prompt analysis."""
    original_prompt: str
    token_count: int
    has_quality_tags: bool
    has_style_tags: bool
    has_subject: bool
    has_composition: bool
    suggested_additions: list[str]
    warnings: list[str]
    score: float  # 0-1


@dataclass
class OptimizedPrompt:
    """Optimized prompt with suggestions."""
    positive: str
    negative: str
    additions_applied: list[str]
    style_preset: Optional[str]
    confidence_score: float


class PromptOptimizer:
    """Analyze and optimize prompts for better generation results."""

    # Approximate CLIP token limit
    MAX_TOKENS = 77

    # Common quality indicators
    QUALITY_KEYWORDS = {
        "high_quality": ["high quality", "best quality", "masterpiece", "highly detailed", "8k", "4k"],
        "low_quality": ["bad quality", "worst quality", "low quality", "amateur"],
        "style": ["photorealistic", "anime", "cartoon", "oil painting", "watercolor", "sketch"],
        "lighting": ["lighting", "illumination", "shadows", "rays", "glow"],
        "composition": ["close-up", "portrait", "full body", "wide shot", "aerial"],
    }

    def __init__(self, templates_path: Optional[str] = None):
        self.templates_path = Path(templates_path) if templates_path else None
        self.templates = self._load_templates()

    def _load_templates(self) -> dict:
        """Load prompt templates from file."""
        if self.templates_path and self.templates_path.exists():
            with open(self.templates_path) as f:
                return json.load(f)

        # Default templates
        return {
            "quality_tags": {
                "general": ["highly detailed", "sharp focus", "high quality"],
            },
            "style_presets": {},
            "negative_presets": {
                "general": "bad quality, worst quality, blurry, artifacts",
            },
        }

    def analyze(self, prompt: str) -> PromptAnalysis:
        """Analyze a prompt and provide feedback."""
        prompt_lower = prompt.lower()

        # Estimate token count (rough approximation)
        token_count = len(prompt.split()) + prompt.count(",")

        # Check for various elements
        has_quality = any(
            kw in prompt_lower
            for kw in self.QUALITY_KEYWORDS["high_quality"]
        )

        has_style = any(
            kw in prompt_lower
            for kw in self.QUALITY_KEYWORDS["style"]
        )

        has_composition = any(
            kw in prompt_lower
            for kw in self.QUALITY_KEYWORDS["composition"]
        )

        # Simple subject detection (has noun-like content)
        has_subject = bool(re.search(r'\b(a|an|the)\s+\w+', prompt_lower))

        # Generate suggestions
        suggestions = []
        warnings = []

        if not has_quality:
            suggestions.append("Add quality tags like 'highly detailed, sharp focus'")

        if not has_style:
            suggestions.append("Consider adding a style (photorealistic, anime, etc.)")

        if not has_composition:
            suggestions.append("Add composition hints (portrait, close-up, wide shot)")

        if token_count > self.MAX_TOKENS:
            warnings.append(f"Prompt may be truncated (estimated {token_count} tokens, max {self.MAX_TOKENS})")

        if "," not in prompt:
            warnings.append("Consider using commas to separate concepts")

        # Calculate score
        score = 0.0
        if has_subject:
            score += 0.3
        if has_quality:
            score += 0.25
        if has_style:
            score += 0.2
        if has_composition:
            score += 0.15
        if len(warnings) == 0:
            score += 0.1

        return PromptAnalysis(
            original_prompt=prompt,
            token_count=token_count,
            has_quality_tags=has_quality,
            has_style_tags=has_style,
            has_subject=has_subject,
            has_composition=has_composition,
            suggested_additions=suggestions,
            warnings=warnings,
            score=min(1.0, score),
        )

    def optimize(
        self,
        prompt: str,
        style_preset: Optional[str] = None,
        add_quality: bool = True,
        negative_preset: str = "general",
        custom_negative: Optional[str] = None,
    ) -> OptimizedPrompt:
        """
        Optimize a prompt with quality tags and negative prompt.

        Args:
            prompt: Original prompt
            style_preset: Style preset to apply (portrait_photo, landscape_photo, etc.)
            add_quality: Whether to add quality boosters
            negative_preset: Negative prompt preset to use
            custom_negative: Custom negative prompt (overrides preset)

        Returns:
            OptimizedPrompt with enhanced positive and negative prompts
        """
        additions = []

        # Start with original prompt
        optimized = prompt.strip()

        # Apply style preset
        if style_preset and style_preset in self.templates.get("style_presets", {}):
            preset = self.templates["style_presets"][style_preset]
            preset_positive = preset.get("positive", "")
            optimized = f"{optimized}, {preset_positive}"
            additions.append(f"style:{style_preset}")

        # Add quality boosters if needed
        if add_quality:
            analysis = self.analyze(prompt)
            if not analysis.has_quality_tags:
                quality_tags = ", ".join(self.templates["quality_tags"].get("general", [])[:3])
                optimized = f"{optimized}, {quality_tags}"
                additions.append("quality_boost")

        # Clean up prompt
        optimized = self._clean_prompt(optimized)

        # Generate negative prompt
        if custom_negative:
            negative = custom_negative
        elif style_preset and style_preset in self.templates.get("style_presets", {}):
            negative = self.templates["style_presets"][style_preset].get("negative", "")
        else:
            negative = self.templates.get("negative_presets", {}).get(negative_preset, "")

        # Calculate confidence
        analysis = self.analyze(optimized)
        confidence = analysis.score

        return OptimizedPrompt(
            positive=optimized,
            negative=negative,
            additions_applied=additions,
            style_preset=style_preset,
            confidence_score=confidence,
        )

    def _clean_prompt(self, prompt: str) -> str:
        """Clean and normalize prompt."""
        # Remove extra spaces
        prompt = re.sub(r'\s+', ' ', prompt)

        # Remove duplicate commas
        prompt = re.sub(r',\s*,', ',', prompt)

        # Remove leading/trailing commas
        prompt = prompt.strip().strip(',').strip()

        # Remove duplicate tags
        parts = [p.strip() for p in prompt.split(',')]
        seen = set()
        unique_parts = []
        for part in parts:
            part_lower = part.lower()
            if part_lower not in seen and part:
                seen.add(part_lower)
                unique_parts.append(part)

        return ', '.join(unique_parts)

    def generate_variations(
        self,
        base_prompt: str,
        num_variations: int = 4,
        variation_type: str = "style",
    ) -> list[str]:
        """
        Generate prompt variations for A/B testing.

        Args:
            base_prompt: Base prompt to vary
            num_variations: Number of variations to generate
            variation_type: Type of variation (style, quality, composition)

        Returns:
            List of prompt variations
        """
        variations = [base_prompt]

        if variation_type == "style":
            styles = ["photorealistic", "cinematic", "artistic", "hyperrealistic"]
            for style in styles[:num_variations - 1]:
                variations.append(f"{base_prompt}, {style}")

        elif variation_type == "quality":
            quality_sets = [
                "highly detailed, sharp focus",
                "8k uhd, high resolution",
                "masterpiece, best quality",
                "professional, high quality",
            ]
            for quality in quality_sets[:num_variations - 1]:
                variations.append(f"{base_prompt}, {quality}")

        elif variation_type == "composition":
            compositions = [
                "close-up shot",
                "medium shot",
                "wide angle",
                "dramatic angle",
            ]
            for comp in compositions[:num_variations - 1]:
                variations.append(f"{comp}, {base_prompt}")

        return variations[:num_variations]

    def suggest_negative_prompt(
        self,
        positive_prompt: str,
        style: Optional[str] = None,
    ) -> str:
        """
        Suggest an appropriate negative prompt based on positive prompt.

        Args:
            positive_prompt: The positive prompt
            style: Optional style hint

        Returns:
            Suggested negative prompt
        """
        prompt_lower = positive_prompt.lower()
        negative_parts = []

        # Always include base quality negatives
        negative_parts.append("bad quality, worst quality, low quality")

        # Add style-specific negatives
        if "photo" in prompt_lower or "realistic" in prompt_lower:
            negative_parts.append("cartoon, anime, illustration, painting, drawing")

        if "anime" in prompt_lower or "cartoon" in prompt_lower:
            negative_parts.append("photorealistic, photo, realistic")

        if "portrait" in prompt_lower or "face" in prompt_lower:
            negative_parts.append("deformed face, bad anatomy, distorted features")

        if "person" in prompt_lower or "human" in prompt_lower:
            negative_parts.append("extra limbs, missing limbs, bad hands, extra fingers")

        # Add general artifact negatives
        negative_parts.append("blurry, artifacts, noise, watermark, text")

        return ", ".join(negative_parts)


# CLI interface
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Prompt Optimizer CLI")
    parser.add_argument("prompt", help="Prompt to analyze/optimize")
    parser.add_argument("--style", help="Style preset to apply")
    parser.add_argument("--analyze", action="store_true", help="Analyze prompt only")
    parser.add_argument("--variations", type=int, help="Generate N variations")
    parser.add_argument("--templates", help="Path to templates JSON")

    args = parser.parse_args()

    templates_path = args.templates or str(
        Path(__file__).parent.parent / "templates" / "quality_boosters.json"
    )

    optimizer = PromptOptimizer(templates_path)

    if args.analyze:
        analysis = optimizer.analyze(args.prompt)
        print(f"\n=== Prompt Analysis ===")
        print(f"Original: {analysis.original_prompt}")
        print(f"Token count: ~{analysis.token_count}")
        print(f"Score: {analysis.score:.2f}")
        print(f"\nHas quality tags: {analysis.has_quality_tags}")
        print(f"Has style tags: {analysis.has_style_tags}")
        print(f"Has subject: {analysis.has_subject}")
        print(f"Has composition: {analysis.has_composition}")
        if analysis.suggestions:
            print(f"\nSuggestions:")
            for s in analysis.suggestions:
                print(f"  - {s}")
        if analysis.warnings:
            print(f"\nWarnings:")
            for w in analysis.warnings:
                print(f"  ! {w}")

    elif args.variations:
        variations = optimizer.generate_variations(args.prompt, args.variations)
        print("\n=== Prompt Variations ===")
        for i, var in enumerate(variations, 1):
            print(f"{i}. {var}")

    else:
        result = optimizer.optimize(args.prompt, style_preset=args.style)
        print("\n=== Optimized Prompt ===")
        print(f"Positive: {result.positive}")
        print(f"\nNegative: {result.negative}")
        print(f"\nAdditions: {', '.join(result.additions_applied)}")
        print(f"Confidence: {result.confidence_score:.2f}")


if __name__ == "__main__":
    main()
