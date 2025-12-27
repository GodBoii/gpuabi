#!/bin/bash
# Local build script
# Usage: ./build.sh [mock|cuda|rocm] [debug|release]

set -e

BACKEND=${1:-mock}
BUILD_TYPE=${2:-debug}

# Normalize build type
case "$BUILD_TYPE" in
    debug|Debug)
        BUILD_TYPE="Debug"
        ;;
    release|Release)
        BUILD_TYPE="Release"
        ;;
    *)
        echo "Unknown build type: $BUILD_TYPE"
        echo "Supported: debug, release"
        exit 1
        ;;
esac

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$PROJECT_DIR/build"

echo "Building gpuabi ($BACKEND, $BUILD_TYPE)..."

cd "$PROJECT_DIR"

case "$BACKEND" in
    mock|MOCK)
        cmake -B build -G Ninja \
            -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
            -DGPU_BACKEND=MOCK \
            -DBUILD_TESTS=ON
        ;;
    cuda|CUDA)
        cmake -B build -G Ninja \
            -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
            -DGPU_BACKEND=CUDA \
            -DCMAKE_CUDA_ARCHITECTURES="80;89;90" \
            -DBUILD_TESTS=ON
        ;;
    rocm|ROCM)
        cmake -B build -G Ninja \
            -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
            -DGPU_BACKEND=ROCM \
            -DGPU_TARGETS="gfx90a;gfx942" \
            -DBUILD_TESTS=ON
        ;;
    *)
        echo "Unknown backend: $BACKEND"
        echo "Supported: mock, cuda, rocm"
        exit 1
        ;;
esac

cmake --build build

echo "Build complete: $BUILD_DIR"
