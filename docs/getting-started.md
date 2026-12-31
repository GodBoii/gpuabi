# Getting Started

This guide walks you through building gpuabi and running your first inference request.

## Prerequisites

### Build Requirements
- CMake 3.20+
- C++17 compiler (GCC 9+, Clang 10+)
- Ninja (recommended) or Make

### GPU Requirements (for non-mock builds)

**NVIDIA (CUDA)**
- CUDA Toolkit 12.0+
- GPU with compute capability 8.0+ (Ampere or newer)
- Supported: A100, A10, H100, RTX 3090/4090

**AMD (ROCm)**
- ROCm 6.0+
- GPU with CDNA2+ architecture
- Supported: MI250, MI250X, MI300X

## Quick Start

### 1. Clone and Build

```bash
git clone https://github.com/skelf-labs/gpuabi.git
cd gpuabi

# Build with mock backend (no GPU required)
./scripts/build.sh mock debug

# Or build with CUDA backend
./scripts/build.sh cuda release

# Or build with ROCm backend
./scripts/build.sh rocm release
```

### 2. Run Tests

```bash
cd build
ctest --output-on-failure
```

Expected output:
```
100% tests passed, 0 tests failed out of 101
```

### 3. Basic Usage

```cpp
#include "gpuabi/runtime.h"
#include "gpuabi/abi.h"

using namespace gpuabi;

int main() {
    // Create runtime
    auto runtime = create_runtime();

    // Configure
    RuntimeConfig config;
    config.max_batch_size = 32;
    config.max_seq_len = 4096;

    // Initialize and start
    runtime->initialize(config);
    runtime->start();

    // Submit a request
    RequestDesc request = {};
    request.model_id = 0;
    request.max_new_tokens = 100;
    request.flags = REQUEST_FLAG_STREAMING;

    uint64_t request_id;
    runtime->enqueue_request(request, &request_id);

    // Poll for streaming tokens
    while (true) {
        StreamingCompletionDesc token;
        bool has_token;
        runtime->poll_streaming(&token, &has_token);

        if (has_token) {
            if (token.flags & STREAM_FLAG_FINAL) break;
            printf("Token %d: %u\n", token.token_index, token.token_id);
        }
    }

    runtime->stop();
    return 0;
}
```

## Build Options

### CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `GPU_BACKEND_CUDA` | OFF | Build with NVIDIA CUDA backend |
| `GPU_BACKEND_ROCM` | OFF | Build with AMD ROCm backend |
| `BUILD_TESTS` | ON | Build unit and integration tests |
| `BUILD_BENCHMARKS` | OFF | Build performance benchmarks |
| `CMAKE_BUILD_TYPE` | Debug | Debug, Release, RelWithDebInfo |

### Backend Selection

If no GPU backend is specified, the mock backend is used automatically:

```bash
# Mock backend (CPU simulation)
cmake -B build -DBUILD_TESTS=ON

# CUDA backend
cmake -B build -DGPU_BACKEND_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="80;89;90"

# ROCm backend
cmake -B build -DGPU_BACKEND_ROCM=ON \
    -DGPU_TARGETS="gfx90a;gfx942"
```

## Docker Builds

Pre-configured Dockerfiles are provided for each backend:

```bash
# CUDA development image
docker build -f docker/Dockerfile.cuda -t gpuabi:cuda .

# ROCm development image
docker build -f docker/Dockerfile.rocm -t gpuabi:rocm .

# Lightweight mock image (for CI)
docker build -f docker/Dockerfile.dev -t gpuabi:dev .
```

Run tests in container:
```bash
docker run --gpus all gpuabi:cuda ./build/tests/gpuabi_unit_tests
```

## Cloud GPU Development

For development without local GPU hardware, use cloud providers:

```bash
# Install CLI tools
uv sync --group vastai       # vastai and runpod CLIs (optional "vastai" group)
# or: uv sync --group infra  # runpod CLI only (optional "infra" group)

# Find and start a GPU instance
./scripts/start-dev.sh vastai cuda

# Sync code to remote
./scripts/sync.sh root@<remote-ip>

# Run tests remotely
./scripts/remote-test.sh root@<remote-ip> cuda
```

See [dev-infrastructure.md](dev-infrastructure.md) for detailed cloud setup.

## Project Structure

```
gpuabi/
├── include/gpuabi/     # Public headers
│   ├── abi.h           # Core ABI definitions
│   ├── runtime.h       # Runtime interface
│   ├── memory.h        # Memory management
│   ├── kernel.h        # Kernel registry
│   ├── scheduler.h     # Batch scheduler
│   ├── adapter.h       # Model adapter interface
│   └── platform.h      # Platform abstraction
├── src/
│   ├── abi/            # ABI implementation
│   ├── runtime/        # Runtime + scheduler
│   ├── memory/         # Memory pools
│   ├── kernel/         # GPU kernels
│   └── adapters/       # Model adapters
├── tests/
│   ├── unit/           # Unit tests
│   └── integration/    # Integration tests
├── docs/               # Documentation
├── docker/             # Dockerfiles
└── scripts/            # Build/dev scripts
```

## Next Steps

- [Architecture Overview](architecture.md) — Understand the system design
- [API Reference](api-reference.md) — Detailed API documentation
- [Development Guide](development.md) — Contributing and extending
- [Kernel Guide](kernel-guide.md) — Implementing GPU kernels
