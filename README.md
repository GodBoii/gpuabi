<p align="center">
  <img src="docs/assets/logo.svg" alt="gpuabi" width="120" height="120">
</p>

<h1 align="center">gpuabi</h1>

<p align="center">
  <strong>Write LLM serving code once, against a small, versioned interface to an inference loop that stays on the GPU, whatever the model or GPU vendor.</strong>
</p>

<p align="center">
  <a href="https://github.com/skelf-labs/gpuabi/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/skelf-labs/gpuabi/ci.yml?branch=main&style=flat-square&logo=github&label=CI%20(mock%20backend)" alt="CI"></a>
  <a href="https://github.com/skelf-labs/gpuabi/releases"><img src="https://img.shields.io/github/v/release/skelf-labs/gpuabi?include_prereleases&style=flat-square&label=release" alt="Release"></a>
  <img src="https://img.shields.io/badge/status-pre--alpha-orange?style=flat-square" alt="Status: pre-alpha">
  <a href="LICENSE-MIT"><img src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue?style=flat-square" alt="License: MIT OR Apache-2.0"></a>
  <a href="https://skelf-labs.github.io/gpuabi/"><img src="https://github.com/skelf-labs/gpuabi/actions/workflows/docs.yml/badge.svg" alt="docs"></a>
</p>

<p align="center">
  <a href="https://skelf-labs.github.io/gpuabi/">Docs</a> •
  <a href="docs/getting-started.md">Getting started</a> •
  <a href="docs/abi.md">ABI spec</a> •
  <a href="docs/architecture.md">Architecture</a> •
  <a href="CLAIMS.md">Claims</a> •
  <a href="https://github.com/skelf-labs/gpuabi/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22">Good first issues</a> •
  <a href="https://github.com/skelf-labs">Skelf Labs</a>
</p>

**Integrations:** Safetensors weights and Hugging Face `tokenizer.json` (loaders tested on the CPU mock; the tokenizer is [checked against Hugging Face `tokenizers`](docs/hf-tokenizers.md) in CI, with known gaps listed) · CUDA and ROCm/HIP back ends (not yet compiled in CI). **Contribute:** [LLM inference engineer track](https://github.com/orgs/skelf-labs/discussions/19) · [good first issues](https://github.com/skelf-labs/gpuabi/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) · [all tracks](https://github.com/orgs/skelf-labs/discussions/26)

---

## Headline result

**No measured result yet: the mock backend passes 101 tests; no real-weight inference has run.**
The 101 tests (74 unit, 27 integration) run on the CPU mock backend, and the count is what `ctest -N` reports; CI fails if this line drifts from it. Receipt: the local CI replay [`receipts/ci/2026-12-31-added-token-order.log`](receipts/ci/2026-12-31-added-token-order.log). No GPU throughput or latency has been measured. Every number in this repo is listed with its evidence in [CLAIMS.md](CLAIMS.md).

gpuabi is a serving runtime for LLM inference with a stable ABI (application binary interface): front-ends and model adapters enqueue requests into ring buffers, and a persistent scheduler that owns batching, kernel dispatch and the paged KV cache does the rest. Front-ends talk to the ABI, not to the model or the GPU vendor's API.

## What doesn't work yet

- **No real-weight inference.** `LlamaAdapter` does not yet load `config.json`, `tokenizer.json` or safetensors weights (`src/adapters/llama_adapter.cpp:19-21`), and returns placeholder tokens. The safetensors parser and weight loader exist and pass 14 tests, but only on small files the tests write themselves: the parser rejects any file with a `__metadata__` entry, which files saved by Hugging Face tools carry, so it cannot open a real checkpoint yet ([#8](https://github.com/skelf-labs/gpuabi/issues/8)). A CPU reference forward pass that would run a small real model end to end is open as [#30](https://github.com/skelf-labs/gpuabi/issues/30).
- **CUDA and ROCm backends are unbuilt and untested.** The CUDA and HIP runtimes leave request processing and cancellation as TODOs (`src/runtime/runtime_cuda.cu:48,53`, `src/runtime/runtime_hip.cpp:48,52`). The `build-cuda` and `build-rocm` CI jobs are disabled (`if: false`) because there is no GPU runner, and these backends have never been compiled in CI ([#32](https://github.com/skelf-labs/gpuabi/issues/32)). `scripts/build.sh cuda|rocm` currently builds the mock backend by mistake ([#18](https://github.com/skelf-labs/gpuabi/issues/18)).
- **GPU kernels are unoptimised and unmeasured.** The flash-attention and other CUDA/HIP kernels have not run on a GPU. `benchmarks/benchmark_main.cpp` exists but has never produced a published number; the first real-weight GPU measurement is open as [#31](https://github.com/skelf-labs/gpuabi/issues/31).
- **Tokenisation is incomplete.** SentencePiece `.model` loading is a placeholder (byte encoding, `src/adapters/tokenizer.cpp:509-562`). The `tokenizer.json` BPE path assumes GPT-2 style byte-level pre-tokenisation, so LLaMA-2 style (`▁` metaspace) tokenizers do not encode correctly ([#22](https://github.com/skelf-labs/gpuabi/issues/22)).
- **Mock kernels are no-ops.** The CPU backend exercises the ABI, queues, scheduler and memory accounting, but its kernels compute nothing (`src/kernel/kernel_mock.cpp:61-83`), so the mock runtime emits placeholder token IDs.
- **Scheduler gaps:** log-probs are always 0, EOS is not detected, and the completion output handle is 0 (`src/runtime/scheduler.cpp:378,385,420`). Known scheduler bugs (chunked prefill, cancellation during a step, admission limits, oversized requests) are tracked under the [`scheduler` label](https://github.com/skelf-labs/gpuabi/issues?q=is%3Aissue+is%3Aopen+label%3Ascheduler).
- **The ABI is not frozen.** ABI v1.0 has not been reviewed externally or frozen (`docs/roadmap.md`, Phase 0), and `docs/abi.md` disagrees with the header on status codes and some struct layouts ([#23](https://github.com/skelf-labs/gpuabi/issues/23), [#24](https://github.com/skelf-labs/gpuabi/issues/24)).
- **Performance figures in `docs/` are targets, not results**, for example "90% of vLLM throughput" (`docs/roadmap.md:260`) and "within 10% between vendors" (`docs/hardware-abstraction.md:555`).
- **The Python package is a stub.** `main.py` prints a greeting. `pyproject.toml` has no runtime dependencies; the `runpod`/`vastai` CLIs used by `scripts/start-dev.sh` for renting GPUs are optional dependency groups: `uv sync --group vastai` (vastai and runpod) or `uv sync --group infra` (runpod only).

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
| `tests/` | GoogleTest suites: `unit/` (74 tests), `integration/` (27 tests); `hf_compat/` (pytest, Hugging Face tokenizers compatibility) |
| `examples/` | `hf_tokenizers/gpuabi_tokenize`, a tokenizer CLI (`-DBUILD_EXAMPLES=ON`) |
| `benchmarks/` | `benchmark_main.cpp`, built with `-DBUILD_BENCHMARKS=ON`; no published results yet |
| `docs/` | Specifications (ABI, runtime loop, memory, streaming), guides and roadmap |
| `docker/` | Dev images: `Dockerfile.cuda`, `Dockerfile.rocm`, `Dockerfile.dev` (mock backend) |
| `scripts/` | `build.sh` (mock/cuda/rocm builds) and cloud-GPU dev helpers |
| `receipts/ci/` | Local CI run logs, the script that replays `.github/workflows/ci.yml`, and lock-file checks |
| `.github/` | CI (mock build, tests, clang-format, README test-count check), CodeQL, OpenSSF Scorecard, Dependabot, issue and PR templates |
| `main.py`, `pyproject.toml`, `uv.lock`, `.python-version` | Python stub (prints a greeting); the optional `vastai` and `infra` groups lock the `vastai`/`runpod` CLIs for renting GPUs |
| `CLAIMS.md` | Every number in the README and docs, with evidence |
| `CHANGELOG.md` | Release notes (Keep a Changelog) |
| `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md` | How to contribute, conduct, private vulnerability reporting |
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
- [Hugging Face tokenizers compatibility](docs/hf-tokenizers.md) — What matches `tokenizers` today, and the known gaps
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
- [x] Mock (CPU) backend with unit and integration tests
- [x] CUDA and ROCm platform and runtime skeletons (never compiled in CI)
- [x] Continuous batching scheduler
- [x] LLaMA adapter skeleton (shape classes and execution plans; no weight loading yet)
- [x] 101 tests passing on the mock backend (74 unit + 27 integration)
- [ ] Optimized Flash Attention kernels
- [x] Safetensors parser and weight loader (tested only on files the tests write; files with `__metadata__` are rejected)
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

Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the [good first issues](https://github.com/skelf-labs/gpuabi/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22): all of them run on the CPU mock backend. The [Development Guide](docs/development.md) has the longer version. To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

MIT OR Apache-2.0: dual-licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Copyright the Skelf Labs contributors.

### Third-party code

No third-party source code is vendored in this repository. GoogleTest (BSD-3-Clause) is downloaded by CMake at build time, only when tests are built (`CMakeLists.txt`). The attention kernels in `src/kernel/flash_attention_*.{cuh,hpp}` were written for gpuabi (on WMMA) as an implementation of the FlashAttention-2 algorithm (Dao, 2023, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)); they are not taken from the FlashAttention repository.

## Reproducibility pins

- Build: CMake ≥ 3.20, C++17. CI runs on `ubuntu-22.04` (GCC 11). GoogleTest is pinned to v1.14.0 (`CMakeLists.txt`). clang-format is pinned to 18.1.8 (`.github/workflows/ci.yml`).
- Python: 3.11 (`.python-version`); the optional `infra` group is locked in `uv.lock`.
- No models, datasets or random seeds are used yet.

## Citation

See [CITATION.cff](CITATION.cff). gpuabi is a Skelf Labs project.

## More from Skelf Labs

- [smid](https://github.com/skelf-labs/smid) ([docs](https://skelf-labs.github.io/smid/)): compiles one fixed LLM deployment into an immutable .smid bundle and measures it against tuned vLLM.
- [gpuemu](https://github.com/skelf-labs/gpuemu) ([docs](https://skelf-labs.github.io/gpuemu/)): a GPU-less correctness oracle that catches silently-wrong deep-learning kernels before production.
- [obuka](https://github.com/skelf-labs/obuka) ([docs](https://skelf-labs.github.io/obuka/)): a communication and precision layer for large-scale training: topology-aware collectives, gradient overlap, unified FP8.
- [numaperf](https://github.com/skelf-labs/numaperf) ([docs](https://skelf-labs.github.io/numaperf/)): a NUMA-first runtime for latency-critical Rust applications.
- Questions, ideas and show-and-tell: [Skelf Labs discussions](https://github.com/orgs/skelf-labs/discussions)

---

<p align="center"><sub>A public release from <a href="https://github.com/skelf-labs">Skelf Labs</a>, an open-research AI lab based in Scotland.</sub></p>
