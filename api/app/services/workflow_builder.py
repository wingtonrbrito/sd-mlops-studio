"""Build ComfyUI workflows programmatically."""
import json
from pathlib import Path
from typing import Any

from app.models import ModelType, Sampler


def build_generation_workflow(
    prompt: str,
    negative_prompt: str = "",
    model_type: ModelType = ModelType.SDXL,
    width: int = 1024,
    height: int = 1024,
    steps: int = 30,
    cfg_scale: float = 7.0,
    sampler: Sampler = Sampler.DPM_PP_2M_SDE_KARRAS,
    seed: int = -1,
    batch_size: int = 1,
    lora_name: str | None = None,
    lora_strength: float = 0.8,
    controlnet_type: str | None = None,
    controlnet_image: str | None = None,
    controlnet_strength: float = 1.0,
    ipadapter_image: str | None = None,
    ipadapter_strength: float = 0.8,
    workflow_override: str | None = None,
) -> dict:
    """
    Build a ComfyUI workflow based on parameters.

    If workflow_override is provided, loads that workflow and injects parameters.
    Otherwise, builds a workflow programmatically based on model type and features.
    """
    if workflow_override:
        return load_and_inject_workflow(
            workflow_override,
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
        )

    # Build workflow based on model type
    if model_type == ModelType.SDXL:
        workflow = build_sdxl_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            sampler=sampler,
            seed=seed,
            batch_size=batch_size,
        )
    elif model_type == ModelType.SD3:
        workflow = build_sd3_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            sampler=sampler,
            seed=seed,
            batch_size=batch_size,
        )
    else:
        workflow = build_sd15_workflow(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            sampler=sampler,
            seed=seed,
            batch_size=batch_size,
        )

    # Add LoRA if specified
    if lora_name:
        workflow = inject_lora(workflow, lora_name, lora_strength, model_type)

    # Add ControlNet if specified
    if controlnet_type and controlnet_image:
        workflow = inject_controlnet(
            workflow, controlnet_type, controlnet_image, controlnet_strength, model_type
        )

    # Add IP-Adapter if specified
    if ipadapter_image:
        workflow = inject_ipadapter(workflow, ipadapter_image, ipadapter_strength, model_type)

    return workflow


def build_sdxl_workflow(
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    sampler: Sampler,
    seed: int,
    batch_size: int,
) -> dict:
    """Build SDXL txt2img workflow."""
    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed if seed >= 0 else ["10", 0],  # Random if -1
                "steps": steps,
                "cfg": cfg_scale,
                "sampler_name": get_sampler_name(sampler),
                "scheduler": get_scheduler_name(sampler),
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": width,
                "height": height,
                "batch_size": batch_size,
            },
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": prompt,
                "clip": ["4", 1],
            },
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": negative_prompt or "bad quality, worst quality",
                "clip": ["4", 1],
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["3", 0],
                "vae": ["4", 2],
            },
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": "sdxl_output",
                "images": ["8", 0],
            },
        },
        "10": {
            "class_type": "RandomNoise",
            "inputs": {},
        },
    }


def build_sd15_workflow(
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    sampler: Sampler,
    seed: int,
    batch_size: int,
) -> dict:
    """Build SD 1.5 txt2img workflow."""
    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed if seed >= 0 else ["10", 0],
                "steps": steps,
                "cfg": cfg_scale,
                "sampler_name": get_sampler_name(sampler),
                "scheduler": get_scheduler_name(sampler),
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "v1-5-pruned-emaonly.safetensors"},
        },
        "5": {
            "class_type": "EmptyLatentImage",
            "inputs": {
                "width": width,
                "height": height,
                "batch_size": batch_size,
            },
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": prompt,
                "clip": ["4", 1],
            },
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": negative_prompt or "bad quality, blurry",
                "clip": ["4", 1],
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["3", 0],
                "vae": ["4", 2],
            },
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": "sd15_output",
                "images": ["8", 0],
            },
        },
        "10": {
            "class_type": "RandomNoise",
            "inputs": {},
        },
    }


def build_sd3_workflow(
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    sampler: Sampler,
    seed: int,
    batch_size: int,
) -> dict:
    """Build SD3 txt2img workflow."""
    return {
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed if seed >= 0 else ["10", 0],
                "steps": steps,
                "cfg": cfg_scale,
                "sampler_name": get_sampler_name(sampler),
                "scheduler": "sgm_uniform",  # SD3 prefers this
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
        },
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "sd3_medium_incl_clips.safetensors"},
        },
        "5": {
            "class_type": "EmptySD3LatentImage",
            "inputs": {
                "width": width,
                "height": height,
                "batch_size": batch_size,
            },
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": prompt,
                "clip": ["4", 1],
            },
        },
        "7": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": negative_prompt or "",
                "clip": ["4", 1],
            },
        },
        "8": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["3", 0],
                "vae": ["4", 2],
            },
        },
        "9": {
            "class_type": "SaveImage",
            "inputs": {
                "filename_prefix": "sd3_output",
                "images": ["8", 0],
            },
        },
        "10": {
            "class_type": "RandomNoise",
            "inputs": {},
        },
    }


def inject_lora(workflow: dict, lora_name: str, strength: float, model_type: ModelType) -> dict:
    """Inject LoRA loader into workflow."""
    # Find the checkpoint loader node
    checkpoint_node_id = None
    for node_id, node in workflow.items():
        if node.get("class_type") == "CheckpointLoaderSimple":
            checkpoint_node_id = node_id
            break

    if not checkpoint_node_id:
        return workflow

    # Add LoRA loader node
    lora_node_id = "100"  # Use high ID to avoid conflicts
    workflow[lora_node_id] = {
        "class_type": "LoraLoader",
        "inputs": {
            "lora_name": lora_name,
            "strength_model": strength,
            "strength_clip": strength,
            "model": [checkpoint_node_id, 0],
            "clip": [checkpoint_node_id, 1],
        },
    }

    # Update nodes that reference the checkpoint to use LoRA output
    for node_id, node in workflow.items():
        inputs = node.get("inputs", {})
        for key, value in inputs.items():
            if isinstance(value, list) and len(value) == 2:
                if value[0] == checkpoint_node_id and value[1] in [0, 1]:
                    inputs[key] = [lora_node_id, value[1]]

    return workflow


def inject_controlnet(
    workflow: dict,
    controlnet_type: str,
    image: str,
    strength: float,
    model_type: ModelType,
) -> dict:
    """Inject ControlNet into workflow."""
    # Map controlnet type to model name
    controlnet_models = {
        "canny": "control_v11p_sd15_canny.pth" if model_type == ModelType.SD15 else "controlnet-canny-sdxl-1.0.safetensors",
        "depth": "control_v11f1p_sd15_depth.pth" if model_type == ModelType.SD15 else "controlnet-depth-sdxl-1.0.safetensors",
        "pose": "control_v11p_sd15_openpose.pth" if model_type == ModelType.SD15 else "controlnet-openpose-sdxl-1.0.safetensors",
        "lineart": "control_v11p_sd15_lineart.pth" if model_type == ModelType.SD15 else "controlnet-lineart-sdxl-1.0.safetensors",
    }

    controlnet_model = controlnet_models.get(controlnet_type)
    if not controlnet_model:
        return workflow

    # Add image loader
    workflow["101"] = {
        "class_type": "LoadImage",
        "inputs": {"image": image},
    }

    # Add preprocessor if needed
    preprocessors = {
        "canny": "Canny",
        "depth": "DepthAnything",
        "pose": "DWPose",
        "lineart": "LineArt",
    }

    if controlnet_type in preprocessors:
        workflow["102"] = {
            "class_type": f"{preprocessors[controlnet_type]}Preprocessor",
            "inputs": {"image": ["101", 0]},
        }
        control_image = ["102", 0]
    else:
        control_image = ["101", 0]

    # Add ControlNet loader
    workflow["103"] = {
        "class_type": "ControlNetLoader",
        "inputs": {"control_net_name": controlnet_model},
    }

    # Add ControlNet apply
    # Find positive conditioning node
    positive_node_id = None
    for node_id, node in workflow.items():
        if node.get("class_type") == "CLIPTextEncode":
            inputs = node.get("inputs", {})
            if "bad" not in inputs.get("text", "").lower():
                positive_node_id = node_id
                break

    if positive_node_id:
        workflow["104"] = {
            "class_type": "ControlNetApplyAdvanced",
            "inputs": {
                "strength": strength,
                "start_percent": 0.0,
                "end_percent": 1.0,
                "positive": [positive_node_id, 0],
                "negative": ["7", 0],  # Assuming node 7 is negative
                "control_net": ["103", 0],
                "image": control_image,
            },
        }

        # Update KSampler to use ControlNet conditioning
        for node_id, node in workflow.items():
            if node.get("class_type") == "KSampler":
                node["inputs"]["positive"] = ["104", 0]
                node["inputs"]["negative"] = ["104", 1]

    return workflow


def inject_ipadapter(
    workflow: dict,
    image: str,
    strength: float,
    model_type: ModelType,
) -> dict:
    """Inject IP-Adapter into workflow."""
    # Add image loader
    workflow["110"] = {
        "class_type": "LoadImage",
        "inputs": {"image": image},
    }

    # Add IP-Adapter loader
    ipadapter_model = (
        "ip-adapter_sdxl.safetensors"
        if model_type == ModelType.SDXL
        else "ip-adapter_sd15.safetensors"
    )

    workflow["111"] = {
        "class_type": "IPAdapterModelLoader",
        "inputs": {"ipadapter_file": ipadapter_model},
    }

    # Add CLIP Vision loader
    workflow["112"] = {
        "class_type": "CLIPVisionLoader",
        "inputs": {"clip_name": "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"},
    }

    # Find model node (could be checkpoint or LoRA output)
    model_source = ["4", 0]  # Default to checkpoint
    for node_id, node in workflow.items():
        if node.get("class_type") == "LoraLoader":
            model_source = [node_id, 0]
            break

    # Add IP-Adapter apply
    workflow["113"] = {
        "class_type": "IPAdapterApply",
        "inputs": {
            "weight": strength,
            "model": model_source,
            "ipadapter": ["111", 0],
            "image": ["110", 0],
            "clip_vision": ["112", 0],
        },
    }

    # Update KSampler to use IP-Adapter model
    for node_id, node in workflow.items():
        if node.get("class_type") == "KSampler":
            node["inputs"]["model"] = ["113", 0]

    return workflow


def load_and_inject_workflow(
    workflow_id: str,
    prompt: str,
    negative_prompt: str,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    seed: int,
) -> dict:
    """Load a workflow file and inject parameters."""
    workflow_path = Path(__file__).parent.parent.parent.parent / "comfyui" / "workflows" / f"{workflow_id}.json"

    if not workflow_path.exists():
        raise ValueError(f"Workflow not found: {workflow_id}")

    with open(workflow_path) as f:
        workflow = json.load(f)

    # Inject parameters into workflow
    for node_id, node in workflow.items():
        if node_id.startswith("_"):
            continue

        class_type = node.get("class_type", "")
        inputs = node.get("inputs", {})

        if class_type == "CLIPTextEncode":
            if "positive" in node_id.lower() or inputs.get("text", "").startswith("{{prompt}}"):
                inputs["text"] = prompt
            elif "negative" in node_id.lower():
                inputs["text"] = negative_prompt

        elif class_type == "KSampler":
            inputs["steps"] = steps
            inputs["cfg"] = cfg_scale
            if seed >= 0:
                inputs["seed"] = seed

        elif class_type == "EmptyLatentImage":
            inputs["width"] = width
            inputs["height"] = height

    return workflow


def get_sampler_name(sampler: Sampler) -> str:
    """Convert sampler enum to ComfyUI sampler name."""
    mapping = {
        Sampler.EULER: "euler",
        Sampler.EULER_A: "euler_ancestral",
        Sampler.DPM_2M: "dpm_2",
        Sampler.DPM_2M_KARRAS: "dpm_2",
        Sampler.DPM_PP_2M: "dpmpp_2m",
        Sampler.DPM_PP_2M_SDE: "dpmpp_2m_sde",
        Sampler.DPM_PP_2M_SDE_KARRAS: "dpmpp_2m_sde",
        Sampler.DDIM: "ddim",
    }
    return mapping.get(sampler, "dpmpp_2m_sde")


def get_scheduler_name(sampler: Sampler) -> str:
    """Get scheduler name for sampler."""
    if "karras" in sampler.value.lower():
        return "karras"
    return "normal"
