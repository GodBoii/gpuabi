# gpuabi

A GPU-resident serving runtime with a stable ABI for LLM inference.

gpuabi provides a low-level, targetable ABI that lets multiple frontends and model adapters drive a persistent GPU scheduler, with KV cache and memory management as first-class runtime concepts.

## Features

- **GPU-Resident Runtime**: Persistent kernel loop that owns scheduling and kernel dispatch
- **Stable ABI**: Minimal, versioned interface between host and device
- **Vendor-Agnostic**: Supports NVIDIA (CUDA) and AMD (ROCm) from day one
- **Streaming-First**: Token-by-token output as a core requirement
- **Paged KV Cache**: Efficient memory management with page-based allocation
- **Continuous Batching**: Dynamic batch scheduling with prefill/decode separation
- **Model Adapters**: Pluggable support for different model architectures

## Quick Start

```bash
# Clone the repository
git clone https://github.com/skelf-labs/gpuabi.git
cd gpuabi

# Build with mock backend (no GPU required)
./scripts/build.sh mock debug

# Run tests
cd build && ctest --output-on-failure
```

For GPU backends:

```bash
# CUDA backend
./scripts/build.sh cuda release

# ROCm backend
./scripts/build.sh rocm release
```

See [Getting Started](docs/getting-started.md) for detailed setup instructions.

## Usage Example

```cpp
#include "gpuabi/runtime.h"
#include "gpuabi/abi.h"

using namespace gpuabi;

int main() {
    // Create and configure runtime
    auto runtime = create_runtime();

    RuntimeConfig config;
    config.max_batch_size = 32;
    config.max_seq_len = 4096;
    config.kv_cache_pages = 2048;

    runtime->initialize(config);
    runtime->start();

    // Submit a streaming request
    RequestDesc request = {};
    request.model_id = 0;
    request.max_new_tokens = 100;
    request.flags = RequestFlag::STREAMING;

    uint64_t request_id;
    runtime->enqueue_request(request, &request_id);

    // Poll for streaming tokens
    while (true) {
        StreamingCompletionDesc token;
        bool has_token;
        runtime->poll_streaming(&token, &has_token);

        if (has_token) {
            printf("Token: %u\n", token.token_id);
            if (token.flags & StreamFlag::FINAL) break;
        }
    }

    runtime->stop();
    return 0;
}
```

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
│   ├── unit/           # Unit tests (44 tests)
│   └── integration/    # Integration tests (14 tests)
├── docs/               # Documentation
├── docker/             # Container images
└── scripts/            # Build/dev scripts
```

## Documentation

### Getting Started
- [Getting Started](docs/getting-started.md) — Build, run, and first steps
- [Architecture Overview](docs/architecture.md) — System design and components

### Reference
- [API Reference](docs/api-reference.md) — Complete API documentation
- [Kernel Guide](docs/kernel-guide.md) — Implementing GPU kernels
- [Development Guide](docs/development.md) — Contributing and workflows

### Specifications
- [ABI Specification](docs/abi.md) — Host-device ABI contract
- [Runtime Loop](docs/runtime-loop.md) — GPU runtime loop semantics
- [Memory Protocol](docs/memory-protocol.md) — Host-device data transfer
- [Streaming Protocol](docs/streaming.md) — Token streaming output

### Design Documents
- [Execution Plans](docs/plan.md) — Plan specification
- [Bounded Dynamism](docs/bounded-dynamism.md) — Shape classes
- [Kernel ABI](docs/kernel-abi.md) — Kernel registration
- [Model Adapters](docs/model-adapters.md) — Adapter layer
- [Capabilities](docs/capabilities.md) — Feature negotiation
- [Hardware Abstraction](docs/hardware-abstraction.md) — Vendor-agnostic layer

### Development
- [Roadmap](docs/roadmap.md) — Development phases
- [Dev Infrastructure](docs/dev-infrastructure.md) — Cloud GPU setup

## Goals

- GPU-resident serving loop that owns token-step scheduling and kernel dispatch
- Stable, minimal ABI for host enqueue/completion and device-side execution
- First-class KV cache and memory residency contract
- Bounded dynamism for inputs and shapes without graph explosion
- Pluggable kernel packs and model adapters

## Non-Goals

- A new model format (uses existing formats like safetensors)
- A full framework or training stack
- Per-model bespoke code paths

## Target Hardware

### NVIDIA (CUDA)
- Minimum: Ampere (sm_80) — A100, A10, RTX 3090
- Recommended: Hopper (sm_90) — H100, H200

### AMD (ROCm)
- Minimum: CDNA2 (gfx90a) — MI250, MI250X
- Recommended: CDNA3 (gfx942) — MI300X, MI300A

## Status

**Phase 1: MVP Loop** — In progress

- [x] Core ABI definitions and ring buffers
- [x] Mock backend with full test coverage
- [x] CUDA and ROCm platform stubs
- [x] Continuous batching scheduler
- [x] LLaMA model adapter
- [x] 58 tests passing (44 unit + 14 integration)
- [ ] Optimized Flash Attention kernels
- [ ] Weight loading from safetensors
- [ ] End-to-end inference with real weights

See [Roadmap](docs/roadmap.md) for full development plan.

## Requirements

### Build Requirements
- CMake 3.20+
- C++17 compiler (GCC 9+, Clang 10+)
- Ninja (recommended) or Make

### GPU Requirements (for non-mock builds)
- **CUDA**: CUDA Toolkit 12.0+, compute capability 8.0+
- **ROCm**: ROCm 6.0+, CDNA2+ architecture

## Contributing

See [Development Guide](docs/development.md) for contribution guidelines.

## License

[License TBD]
