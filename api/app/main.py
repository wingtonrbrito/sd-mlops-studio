"""
SD-MLOps-Studio API
FastAPI service for Stable Diffusion image generation and LoRA training.
"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import generate, workflows, models, train, health
from app.services.queue import init_redis, close_redis


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle - startup and shutdown."""
    await init_redis()
    yield
    await close_redis()


app = FastAPI(
    title="SD-MLOps-Studio API",
    description="Production API for Stable Diffusion image generation, ComfyUI workflows, and LoRA training",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(health.router, tags=["Health"])
app.include_router(generate.router, prefix="/api/v1", tags=["Generation"])
app.include_router(workflows.router, prefix="/api/v1", tags=["Workflows"])
app.include_router(models.router, prefix="/api/v1", tags=["Models"])
app.include_router(train.router, prefix="/api/v1", tags=["Training"])


@app.get("/")
async def root():
    return {
        "service": "SD-MLOps-Studio",
        "version": "0.1.0",
        "docs": "/docs",
    }
