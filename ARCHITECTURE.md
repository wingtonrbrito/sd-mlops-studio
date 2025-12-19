# Architecture Overview

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              SD-MLOPS-STUDIO                                     │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                  │
│  ┌─────────────┐     ┌─────────────────────────────────────────────────────┐   │
│  │   CLIENTS   │     │                    API GATEWAY                       │   │
│  ├─────────────┤     │  ┌─────────────────────────────────────────────┐    │   │
│  │ Web UI      │────▶│  │  FastAPI Service (api/)                     │    │   │
│  │ CLI Tools   │     │  │  - /generate    - /train                    │    │   │
│  │ External    │     │  │  - /workflows   - /models                   │    │   │
│  │ APIs        │     │  │  - /queue       - /health                   │    │   │
│  └─────────────┘     │  └──────────────────────┬──────────────────────┘    │   │
│                      └─────────────────────────┼────────────────────────────┘   │
│                                                │                                 │
│  ┌─────────────────────────────────────────────┼────────────────────────────┐   │
│  │                         ORCHESTRATION LAYER │                            │   │
│  │  ┌──────────────┐  ┌──────────────┐  ┌─────▼────────┐  ┌─────────────┐  │   │
│  │  │    Redis     │  │    Celery    │  │   ComfyUI    │  │   MLflow    │  │   │
│  │  │    Queue     │◀─│   Workers    │──│   Server     │  │   Tracking  │  │   │
│  │  │              │  │              │  │              │  │             │  │   │
│  │  └──────────────┘  └──────────────┘  └──────────────┘  └─────────────┘  │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                                                                  │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │                         INFERENCE LAYER (inference/)                      │   │
│  │  ┌────────────────┐  ┌────────────────┐  ┌────────────────────────────┐  │   │
│  │  │  SD 1.5 Model  │  │  SDXL Model    │  │  SD3 Model                 │  │   │
│  │  │  + LoRAs       │  │  + LoRAs       │  │  + LoRAs                   │  │   │
│  │  └────────────────┘  └────────────────┘  └────────────────────────────┘  │   │
│  │  ┌────────────────┐  ┌────────────────┐  ┌────────────────────────────┐  │   │
│  │  │  ControlNet    │  │  IP-Adapter    │  │  VAE / Upscalers           │  │   │
│  │  │  (Pose/Depth)  │  │  (Face/Style)  │  │  (ESRGAN/4x)               │  │   │
│  │  └────────────────┘  └────────────────┘  └────────────────────────────┘  │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                                                                  │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │                         TRAINING LAYER (training/)                        │   │
│  │  ┌────────────────┐  ┌────────────────┐  ┌────────────────────────────┐  │   │
│  │  │  Dataset       │  │  LoRA/DreamB   │  │  Model                     │  │   │
│  │  │  Preparation   │─▶│  Training      │─▶│  Evaluation                │  │   │
│  │  │  (Captioning)  │  │  (Kohya-ss)    │  │  (Grid Compare)            │  │   │
│  │  └────────────────┘  └────────────────┘  └────────────────────────────┘  │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                                                                  │
│  ┌──────────────────────────────────────────────────────────────────────────┐   │
│  │                         STORAGE LAYER                                     │   │
│  │  ┌────────────────┐  ┌────────────────┐  ┌────────────────────────────┐  │   │
│  │  │  Model Store   │  │  Dataset Store │  │  Output Store              │  │   │
│  │  │  (S3/GCS)      │  │  (S3/GCS)      │  │  (S3/GCS + CDN)            │  │   │
│  │  │  /models       │  │  /datasets     │  │  /outputs                  │  │   │
│  │  └────────────────┘  └────────────────┘  └────────────────────────────┘  │   │
│  └──────────────────────────────────────────────────────────────────────────┘   │
│                                                                                  │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## Data Flow Diagrams

### 1. Image Generation Flow

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  Client  │───▶│  FastAPI │───▶│  Redis   │───▶│  Celery  │───▶│ ComfyUI  │
│  Request │    │  /gen    │    │  Queue   │    │  Worker  │    │ Pipeline │
└──────────┘    └──────────┘    └──────────┘    └──────────┘    └────┬─────┘
                                                                      │
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐         │
│  Client  │◀───│  Webhook │◀───│  S3/GCS  │◀───│  Upload  │◀────────┘
│  Receive │    │  /CDN    │    │  Storage │    │  Result  │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
```

### 2. LoRA Training Flow

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Raw        │    │   Dataset    │    │   Auto       │    │   Training   │
│   Images     │───▶│   Curator    │───▶│   Caption    │───▶│   Config     │
│   Upload     │    │   (Resize)   │    │   (BLIP2)    │    │   Generator  │
└──────────────┘    └──────────────┘    └──────────────┘    └──────┬───────┘
                                                                    │
┌──────────────┐    ┌──────────────┐    ┌──────────────┐           │
│   Model      │    │   LoRA       │    │   Kohya-ss   │◀──────────┘
│   Registry   │◀───│   Export     │◀───│   Training   │
│   (MLflow)   │    │   (.safetens)│    │   Loop       │
└──────────────┘    └──────────────┘    └──────────────┘
```

### 3. ComfyUI Workflow Execution

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        ComfyUI Workflow Engine                          │
│                                                                         │
│  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐  │
│  │  Load   │   │  CLIP   │   │  K-     │   │   VAE   │   │  Save   │  │
│  │  Ckpt   │──▶│  Encode │──▶│ Sampler │──▶│  Decode │──▶│  Image  │  │
│  └─────────┘   └─────────┘   └─────────┘   └─────────┘   └─────────┘  │
│       │                            │                                    │
│       │        ┌───────────────────┘                                    │
│       │        │                                                        │
│       ▼        ▼                                                        │
│  ┌─────────┐   ┌─────────┐                                             │
│  │  LoRA   │   │ Control │                                             │
│  │  Load   │   │   Net   │                                             │
│  └─────────┘   └─────────┘                                             │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Component Details

### API Service (`/api`)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/generate` | POST | Submit image generation job |
| `/generate/{id}` | GET | Get generation status/result |
| `/workflows` | GET/POST | List/upload ComfyUI workflows |
| `/models` | GET | List available models/LoRAs |
| `/train` | POST | Start LoRA training job |
| `/train/{id}` | GET | Get training status |
| `/health` | GET | Service health check |

### ComfyUI Workflows (`/comfyui`)

| Workflow | Description |
|----------|-------------|
| `txt2img_sdxl.json` | Basic text-to-image with SDXL |
| `img2img_controlnet.json` | Image-to-image with ControlNet |
| `inpaint_advanced.json` | Inpainting with mask refinement |
| `batch_lora.json` | Batch generation with LoRA switching |
| `ipadapter_face.json` | Face-consistent generation |

### Training Pipeline (`/training`)

| Script | Purpose |
|--------|---------|
| `prepare_dataset.py` | Image preprocessing and organization |
| `auto_caption.py` | BLIP2/WD14 automatic captioning |
| `train_lora.py` | LoRA training orchestration |
| `evaluate_model.py` | Generate comparison grids |
| `export_model.py` | Convert and optimize for inference |

---

## Deployment Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              AWS / GCP Cloud                                 │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                         Kubernetes Cluster                           │    │
│  │                                                                       │    │
│  │  ┌───────────────┐  ┌───────────────┐  ┌───────────────────────┐    │    │
│  │  │   API Pod     │  │  Worker Pod   │  │   ComfyUI Pod         │    │    │
│  │  │   (2-10)      │  │   (1-5)       │  │   (GPU: 1-4)          │    │    │
│  │  │   CPU         │  │   CPU         │  │   A10G/A100           │    │    │
│  │  └───────────────┘  └───────────────┘  └───────────────────────┘    │    │
│  │                                                                       │    │
│  │  ┌───────────────┐  ┌───────────────┐  ┌───────────────────────┐    │    │
│  │  │   Redis       │  │   PostgreSQL  │  │   MLflow              │    │    │
│  │  │   (ElastiC)   │  │   (RDS)       │  │   (Tracking)          │    │    │
│  │  └───────────────┘  └───────────────┘  └───────────────────────┘    │    │
│  │                                                                       │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  ┌───────────────┐  ┌───────────────┐  ┌───────────────────────────────┐   │
│  │   S3 Bucket   │  │   CloudFront  │  │   ECR / Artifact Registry     │   │
│  │   (Storage)   │  │   (CDN)       │  │   (Docker Images)             │   │
│  └───────────────┘  └───────────────┘  └───────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Security Considerations

1. **API Authentication**: JWT tokens with role-based access
2. **Model Access**: Signed URLs for model downloads
3. **Input Validation**: NSFW detection, prompt filtering
4. **Resource Limits**: Per-user quotas, rate limiting
5. **Secrets Management**: AWS Secrets Manager / GCP Secret Manager
