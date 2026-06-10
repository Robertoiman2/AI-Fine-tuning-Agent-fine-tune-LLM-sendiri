#!/usr/bin/env bash
# ── AI Fine-tuning Agent setup ─────────────────────────────────────────
set -euo pipefail

echo "==> Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

echo "==> Upgrading pip..."
pip install --upgrade pip

echo "==> Installing CUDA-aware PyTorch (matching system CUDA)..."
# Try local CUDA version first; fallback to latest stable
if command -v nvcc &> /dev/null; then
    CUDA_VER=$(nvcc --version | grep "release" | sed -n 's/.*release \([0-9.]*\).*/\1/p' | cut -d. -f1-2)
    echo "Detected CUDA $CUDA_VER"
    pip install torch --index-url "https://download.pytorch.org/whl/cu${CUDA_VER//./}"
else
    echo "nvcc not found — installing latest PyTorch (will use system libs if available)"
    pip install torch
fi

echo "==> Installing dependencies..."
pip install -r requirements.txt

echo "==> Done!"
echo ""
echo "Activate:  source .venv/bin/activate"
echo "Run demo:  python examples/demo.py"
echo ""
