# SD-MLOps-Studio

Production-ready MLOps platform for Stable Diffusion image generation, ComfyUI workflows, and LoRA training.

## Overview

SD-MLOps-Studio demonstrates enterprise-grade MLOps practices for generative AI:

- **Stable Diffusion Pipelines**: SD 1.5, SDXL, and SD3 support
- **ComfyUI Integration**: Custom workflows and production nodes
- **LoRA Training**: End-to-end fine-tuning pipeline with MLflow tracking
- **Conditioning Techniques**: ControlNet, IP-Adapter, embeddings
- **Scalable Architecture**: Redis queues, Celery workers, Kubernetes deployment

## Features

### Image Generation
- Multi-model support (SD 1.5, SDXL, SD3)
- LoRA hot-swapping
- ControlNet conditioning (Canny, Depth, Pose, Lineart)
- IP-Adapter face/style consistency
- Batch processing with progress tracking

### Training Pipeline
- Dataset preparation with auto-captioning (BLIP2/WD14)
- Aspect ratio bucketing
- LoRA/DreamBooth training
- MLflow experiment tracking
- Evaluation grid generation

### Production Features
- FastAPI REST API
- Async job queue (Redis + Celery)
- GPU memory optimization (XFormers, attention slicing)
- Model caching with LRU eviction
- Health checks and monitoring
- Kubernetes autoscaling

## Quick Start

### Prerequisites

- Python 3.11+
- CUDA 12.1+ (for GPU inference)
- Docker and Docker Compose
- NVIDIA Container Toolkit (for GPU containers)

### Local Development

```bash
# Clone the repository
git clone https://github.com/yourusername/sd-mlops-studio.git
cd sd-mlops-studio

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r api/requirements.txt
pip install -r inference/requirements.txt

# Copy environment file
cp .env.example .env

# Start Redis (required for queue)
docker run -d -p 6379:6379 redis:7-alpine

# Start the API server
cd api && uvicorn app.main:app --reload

# In another terminal, start ComfyUI
# (Download ComfyUI separately and follow their setup)

# In another terminal, start Celery worker
cd inference/servers && celery -A worker worker --loglevel=info
```

### Docker Compose

```bash
# Start all services
cd deployment/docker
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Download Models

Place models in the `models/` directory:

```
models/
├── checkpoints/
│   ├── sd_xl_base_1.0.safetensors
│   └── v1-5-pruned-emaonly.safetensors
├── loras/
│   └── your_lora.safetensors
├── controlnet/
│   └── controlnet-canny-sdxl-1.0.safetensors
└── vae/
    └── sdxl_vae.safetensors
```

## API Usage

### Generate Image

```bash
curl -X POST "http://localhost:8000/api/v1/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a beautiful sunset over mountains, dramatic lighting, 8k",
    "negative_prompt": "bad quality, blurry",
    "model": "sdxl",
    "width": 1024,
    "height": 1024,
    "steps": 30
  }'
```

### Generate with LoRA

```bash
curl -X POST "http://localhost:8000/api/v1/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "photo of sks person, professional portrait",
    "lora_name": "my_character_lora",
    "lora_strength": 0.8
  }'
```

### Generate with ControlNet

```bash
curl -X POST "http://localhost:8000/api/v1/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "a cyberpunk city, neon lights",
    "controlnet_type": "canny",
    "controlnet_image": "base64_encoded_image_or_url",
    "controlnet_strength": 0.8
  }'
```

### Start LoRA Training

```bash
curl -X POST "http://localhost:8000/api/v1/train" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "my_character",
    "base_model": "sdxl",
    "dataset_path": "/path/to/dataset",
    "max_train_steps": 1000,
    "learning_rate": 1e-4
  }'
```

## ComfyUI Workflows

Pre-built workflows in `comfyui/workflows/`:

| Workflow | Description |
|----------|-------------|
| `txt2img_sdxl.json` | Basic SDXL text-to-image |
| `txt2img_sdxl_lora.json` | SDXL with LoRA support |
| `controlnet_canny.json` | Canny edge-guided generation |
| `controlnet_depth.json` | Depth-guided generation |
| `ipadapter_face.json` | Face-consistent generation |
| `inpaint_sdxl.json` | Image inpainting |

### Custom Nodes

The `comfyui/custom_nodes/sd_mlops_nodes/` package provides:

- **BatchPromptProcessor**: Process multiple prompts with variable substitution
- **DynamicPromptTemplate**: Wildcards and random selection
- **ImageQualityAssessor**: Quality scoring and filtering
- **LoRAStrengthScheduler**: Dynamic LoRA strength during generation
- **ProgressTracker**: API-friendly progress reporting
- **APIOutputNode**: Format output for API consumption

## Training Pipeline

### Prepare Dataset

```bash
python training/scripts/prepare_dataset.py \
  ./raw_images \
  ./datasets/my_dataset \
  --model-type sdxl \
  --auto-caption \
  --trigger-word "sks person"
```

### Train LoRA

```bash
python training/scripts/train_lora.py \
  --config training/configs/lora_sdxl_default.json \
  --output-dir ./outputs/my_lora
```

### Evaluate LoRA

```bash
python training/scripts/evaluate_lora.py \
  --base-model stabilityai/stable-diffusion-xl-base-1.0 \
  --lora ./outputs/my_lora/my_lora.safetensors \
  --output-dir ./evaluation \
  --prompts "photo of sks person, portrait" "sks person in city"
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         SD-MLOps-Studio                              │
├─────────────────────────────────────────────────────────────────────┤
│  Clients ──▶ FastAPI ──▶ Redis Queue ──▶ Celery Worker ──▶ ComfyUI │
│                              │                   │                   │
│                              ▼                   ▼                   │
│                          MLflow            GPU Inference             │
│                         Tracking              Server                 │
└─────────────────────────────────────────────────────────────────────┘
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed diagrams.

## Project Structure

```
sd-mlops-studio/
├── api/                    # FastAPI service
│   ├── app/
│   │   ├── routes/         # API endpoints
│   │   ├── services/       # Business logic
│   │   └── models/         # Pydantic schemas
│   └── requirements.txt
├── comfyui/
│   ├── workflows/          # ComfyUI workflow JSONs
│   └── custom_nodes/       # Custom node implementations
├── training/
│   ├── scripts/            # Training and evaluation scripts
│   └── configs/            # Training configurations
├── inference/
│   └── servers/            # Optimized inference server
├── prompts/
│   ├── templates/          # Quality booster templates
│   └── analyzers/          # Prompt optimization tools
├── deployment/
│   ├── docker/             # Dockerfiles and compose
│   └── kubernetes/         # K8s manifests
└── docs/                   # Documentation
```

## Deployment

### Kubernetes

```bash
# Apply manifests
kubectl apply -f deployment/kubernetes/deployment.yaml

# Check status
kubectl get pods -n sd-mlops

# View logs
kubectl logs -f deployment/sd-mlops-worker -n sd-mlops
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `SD_REDIS_URL` | Redis connection URL | `redis://localhost:6379/0` |
| `SD_COMFYUI_URL` | ComfyUI server URL | `http://localhost:8188` |
| `SD_MODELS_PATH` | Path to models directory | `./models` |
| `SD_MLFLOW_TRACKING_URI` | MLflow server URL | `http://localhost:5000` |

See [.env.example](.env.example) for all options.

## Performance

### Optimizations

- **XFormers**: Memory-efficient attention (enabled by default)
- **Torch Compile**: JIT compilation for faster inference
- **VAE Tiling**: Large image generation with limited VRAM
- **Model Caching**: LRU cache for loaded models
- **8-bit Optimizers**: Reduced memory for training

### Benchmarks (A10G GPU)

| Model | Resolution | Steps | Time |
|-------|------------|-------|------|
| SDXL | 1024x1024 | 30 | ~8s |
| SD 1.5 | 512x512 | 30 | ~3s |
| SDXL + ControlNet | 1024x1024 | 30 | ~12s |

## Skills Demonstrated

This project demonstrates expertise in:

- **Stable Diffusion**: SD 1.5, SDXL, SD3 implementations
- **ComfyUI**: Complex workflows with custom nodes
- **LoRA Training**: Fine-tuning pipelines with dataset management
- **ControlNet/IP-Adapter**: Conditioning techniques
- **Python/MLOps**: FastAPI, Celery, Docker, Kubernetes
- **GPU Optimization**: Memory management, model caching

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `pytest`
5. Submit a pull request

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [Stability AI](https://stability.ai/) - Stable Diffusion models
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) - Node-based UI
- [Hugging Face](https://huggingface.co/) - Diffusers library
- [Kohya-ss](https://github.com/kohya-ss/sd-scripts) - Training scripts
