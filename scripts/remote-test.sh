#!/bin/bash
# Run tests on remote GPU instance
# Usage: ./remote-test.sh <user@host> [cuda|rocm]

set -e

if [ -z "$1" ]; then
    echo "Usage: $0 <user@host> [cuda|rocm]"
    echo "Example: $0 root@ssh.vast.ai -p 12345 cuda"
    exit 1
fi

# Parse SSH args (everything before cuda/rocm)
SSH_ARGS=""
BACKEND="cuda"
for arg in "$@"; do
    if [ "$arg" == "cuda" ] || [ "$arg" == "rocm" ]; then
        BACKEND="$arg"
    else
        SSH_ARGS="$SSH_ARGS $arg"
    fi
done

REMOTE_DIR="/workspace/gpuabi"

echo "Running tests on remote ($BACKEND backend)..."

if [ "$BACKEND" == "cuda" ]; then
    ssh $SSH_ARGS "cd $REMOTE_DIR && \
        cmake -B build -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DGPU_BACKEND=CUDA \
            -DCMAKE_CUDA_ARCHITECTURES='80;89;90' \
            -DBUILD_TESTS=ON && \
        cmake --build build && \
        cd build && ctest --output-on-failure"
elif [ "$BACKEND" == "rocm" ]; then
    ssh $SSH_ARGS "cd $REMOTE_DIR && \
        cmake -B build -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DGPU_BACKEND=ROCM \
            -DGPU_TARGETS='gfx90a;gfx942' \
            -DBUILD_TESTS=ON && \
        cmake --build build && \
        cd build && ctest --output-on-failure"
fi

echo "Remote tests complete!"
