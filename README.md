# gpuabi

Lets several serving front-ends drive one long-running GPU inference loop through a small, versioned interface, so serving code does not have to be rewritten for each model or GPU vendor.

gpuabi is a GPU-resident serving runtime with a stable ABI (application binary interface) for LLM inference. Front-ends and model adapters enqueue requests into ring buffers; a persistent scheduler owns batching, kernel dispatch, and the paged KV cache.

## Headline result

**No measured result yet.** No model with real weights has run end to end, and no GPU throughput or latency has been measured. What is verified today is the CPU mock backend: it builds and passes all 96 tests (70 unit + 26 integration), see the local CI log [`receipts/ci/2026-12-17-51619bc.log`](receipts/ci/2026-12-17-51619bc.log). Every number in this repo is listed with its evidence in [CLAIMS.md](CLAIMS.md).

## What doesn't work yet

- **No real-weight inference.** `LlamaAdapter` does not yet load `config.json`, `tokenizer.json` or safetensors weights (`src/adapters/llama_adapter.cpp:19-21`), and returns placeholder tokens. The safetensors parser and weight loader exist and pass 14 tests, but only on small files the tests write themselves.
- **CUDA and ROCm backends are unbuilt and untested.** The CUDA and HIP runtimes leave request processing and cancellation as TODOs (`src/runtime/runtime_cuda.cu:48,53`, `src/runtime/runtime_hip.cpp:48,52`). The `build-cuda` and `build-rocm` CI jobs are disabled (`if: false`) because there is no GPU runner, and these backends have never been compiled in CI.
- **GPU kernels are unoptimised and unmeasured.** The flash-attention and other CUDA/HIP kernels have not run on a GPU. `benchmarks/benchmark_main.cpp` exists but has never produced a published number.
- **SentencePiece tokenisation is a placeholder** (byte encoding, `src/adapters/tokenizer.cpp:509-562`).
- **Scheduler gaps:** log-probs are always 0, EOS is not detected, and the completion output handle is 0 (`src/runtime/scheduler.cpp:378,385,420`).
- **The ABI is not frozen.** ABI v1.0 has not been reviewed externally or frozen (`docs/roadmap.md`, Phase 0).
- **Performance figures in `docs/` are targets, not results**, for example "90% of vLLM throughput" (`docs/roadmap.md:260`) and "within 10% between vendors" (`docs/hardware-abstraction.md:555`).
- **The Python package is a stub.** `main.py` prints a greeting; `pyproject.toml` only carries the `runpod`/`vastai` helpers used by `scripts/start-dev.sh` for renting GPUs.

## Features

- **GPU-Resident Runtime**: Persistent kernel loop that owns scheduling and kernel dispatch
- **Stable ABI**: Minimal, versioned interface between host and device
- **Vendor-Agnostic by design**: CUDA and HIP backends are written for NVIDIA and AMD, but not yet built or tested (see above)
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

## Repo map

| Path | What it is |
|---|---|
| `include/gpuabi/` | Public headers: ABI (`abi.h`), runtime, memory, kernel registry, scheduler, adapter, platform |
| `src/` | Implementation: `abi/`, `runtime/` (mock, CUDA, HIP runtimes and scheduler), `memory/`, `kernel/` (mock, CUDA, HIP kernels), `adapters/` (LLaMA, safetensors, tokenizer) |
| `tests/` | GoogleTest suites: `unit/` (70 tests), `integration/` (26 tests) |
| `benchmarks/` | `benchmark_main.cpp`, built with `-DBUILD_BENCHMARKS=ON`; no published results yet |
| `docs/` | Specifications (ABI, runtime loop, memory, streaming), guides and roadmap |
| `docker/` | Dev images: `Dockerfile.cuda`, `Dockerfile.rocm`, `Dockerfile.dev` (mock backend) |
| `scripts/` | `build.sh` (mock/cuda/rocm builds) and cloud-GPU dev helpers |
| `receipts/ci/` | Local CI run logs and the script that replays `.github/workflows/ci.yml` |
| `main.py`, `pyproject.toml`, `uv.lock`, `.python-version` | Python stub; locked `runpod`/`vastai` helpers for renting GPUs |
| `CLAIMS.md` | Every number in the README and docs, with evidence |
| `CITATION.cff` | How to cite this repo |
| `LICENSE-MIT`, `LICENSE-APACHE` | Dual licence |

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
- [x] 96 tests passing on the mock backend (70 unit + 26 integration)
- [ ] Optimized Flash Attention kernels
- [x] Safetensors parser and weight loader (tested on files the tests write)
- [ ] LLaMA adapter loading real weights, config and tokenizer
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

Dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Copyright the Skelf Labs contributors.

## Reproducibility pins

- Build: CMake ≥ 3.20, C++17. CI runs on `ubuntu-22.04` (GCC 11). GoogleTest is pinned to v1.14.0 (`CMakeLists.txt`). clang-format is pinned to 18.1.8 (`.github/workflows/ci.yml`).
- Python: 3.11 (`.python-version`), dependencies locked in `uv.lock`.
- No models, datasets or random seeds are used yet.

## Citation

See [CITATION.cff](CITATION.cff). gpuabi is a Skelf Labs project.
