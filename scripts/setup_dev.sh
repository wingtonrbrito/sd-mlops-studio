#!/bin/bash
# Development environment setup script

set -e

echo "Setting up SD-MLOps-Studio development environment..."

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3.11 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing API dependencies..."
pip install -r api/requirements.txt

echo "Installing inference dependencies..."
pip install -r inference/requirements.txt

echo "Installing training dependencies..."
pip install -r training/requirements.txt

# Install dev dependencies
pip install pytest pytest-asyncio black ruff mypy

# Create directories
echo "Creating directories..."
mkdir -p models/checkpoints
mkdir -p models/loras
mkdir -p models/vae
mkdir -p models/controlnet
mkdir -p models/clip_vision
mkdir -p outputs
mkdir -p datasets
mkdir -p training/outputs

# Copy environment file if not exists
if [ ! -f ".env" ]; then
    echo "Creating .env from example..."
    cp .env.example .env
fi

echo ""
echo "Setup complete!"
echo ""
echo "To activate the environment:"
echo "  source venv/bin/activate"
echo ""
echo "To start the API server:"
echo "  cd api && uvicorn app.main:app --reload"
echo ""
echo "To start Redis (required):"
echo "  docker run -d -p 6379:6379 redis:7-alpine"
echo ""
echo "Download models to models/checkpoints/"
