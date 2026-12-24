#!/bin/bash
# Start a development GPU instance on Vast.ai or RunPod
# Usage: ./start-dev.sh [vastai|runpod] [cuda|rocm]

set -e

PROVIDER=${1:-vastai}
BACKEND=${2:-cuda}

echo "Starting $BACKEND development instance on $PROVIDER..."

# The CLIs are optional dependency groups in pyproject.toml.
if [ "$PROVIDER" == "vastai" ] && ! command -v vastai >/dev/null 2>&1; then
    echo "vastai CLI not found. Install it with: uv sync --group vastai (then use .venv/bin or uv run), or: pip install vastai"
    exit 1
elif [ "$PROVIDER" == "runpod" ] && ! command -v runpod >/dev/null 2>&1; then
    echo "runpod CLI not found. Install it with: uv sync --group infra (or --group vastai), or: pip install runpod"
fi

if [ "$PROVIDER" == "vastai" ]; then
    if [ "$BACKEND" == "cuda" ]; then
        # A100 80GB for CUDA development
        echo "Searching for A100 instances..."
        vastai search offers 'gpu_name=A100_PCIE reliability>0.95 inet_down>200' --order 'dph_total'
        echo ""
        echo "To create instance, run:"
        echo "  vastai create instance <OFFER_ID> --image nvidia/cuda:12.4.0-devel-ubuntu22.04 --disk 50"
    elif [ "$BACKEND" == "rocm" ]; then
        # MI250X or MI300X for ROCm development
        echo "Searching for AMD instances..."
        vastai search offers 'gpu_name=MI250X reliability>0.95' --order 'dph_total' || \
        vastai search offers 'gpu_name=MI300X reliability>0.95' --order 'dph_total'
        echo ""
        echo "To create instance, run:"
        echo "  vastai create instance <OFFER_ID> --image rocm/dev-ubuntu-22.04:6.0 --disk 50"
    fi
elif [ "$PROVIDER" == "runpod" ]; then
    if [ "$BACKEND" == "cuda" ]; then
        echo "Available CUDA pods on RunPod:"
        runpod pod list-templates | grep -i "cuda\|nvidia" || echo "Use RunPod web UI for GPU selection"
        echo ""
        echo "To create pod via CLI:"
        echo "  runpod pod create --gpu-type-id 'NVIDIA A100 80GB PCIe' --template-id <TEMPLATE_ID>"
    elif [ "$BACKEND" == "rocm" ]; then
        echo "Note: RunPod has limited AMD GPU availability"
        echo "Consider using CUDO Compute for MI300X access"
    fi
else
    echo "Unknown provider: $PROVIDER"
    echo "Supported: vastai, runpod"
    exit 1
fi
