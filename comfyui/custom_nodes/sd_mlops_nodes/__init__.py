"""
SD-MLOps Custom Nodes for ComfyUI

This package provides custom nodes for production workflows:
- Batch processing with progress tracking
- Dynamic prompt templating
- Quality assessment
- API integration helpers
"""

from .nodes import (
    BatchPromptProcessor,
    DynamicPromptTemplate,
    ImageQualityAssessor,
    LoRAStrengthScheduler,
    ProgressTracker,
    APIOutputNode,
    MetadataInjector,
    SeedManager,
)

NODE_CLASS_MAPPINGS = {
    "SDMLOps_BatchPromptProcessor": BatchPromptProcessor,
    "SDMLOps_DynamicPromptTemplate": DynamicPromptTemplate,
    "SDMLOps_ImageQualityAssessor": ImageQualityAssessor,
    "SDMLOps_LoRAStrengthScheduler": LoRAStrengthScheduler,
    "SDMLOps_ProgressTracker": ProgressTracker,
    "SDMLOps_APIOutputNode": APIOutputNode,
    "SDMLOps_MetadataInjector": MetadataInjector,
    "SDMLOps_SeedManager": SeedManager,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SDMLOps_BatchPromptProcessor": "Batch Prompt Processor",
    "SDMLOps_DynamicPromptTemplate": "Dynamic Prompt Template",
    "SDMLOps_ImageQualityAssessor": "Image Quality Assessor",
    "SDMLOps_LoRAStrengthScheduler": "LoRA Strength Scheduler",
    "SDMLOps_ProgressTracker": "Progress Tracker",
    "SDMLOps_APIOutputNode": "API Output Node",
    "SDMLOps_MetadataInjector": "Metadata Injector",
    "SDMLOps_SeedManager": "Seed Manager",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
