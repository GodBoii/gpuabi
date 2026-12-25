# Roadmap

## Design Principles

- **Production serving**: Optimized for real-world deployment with strict stability
- **Vendor-agnostic**: NVIDIA (CUDA) and AMD (ROCm) support from day one
- **Streaming-first**: Token-by-token output is a core requirement
- **Hybrid model loading**: Out-of-band bootstrap + in-band hot-reload

## Target Hardware

### NVIDIA
- Minimum: Ampere (sm_80) — A100, A10, RTX 3090
- Recommended: Hopper (sm_90) — H100, H200

### AMD
- Minimum: CDNA2 (gfx90a) — MI250, MI250X
- Recommended: CDNA3 (gfx942) — MI300X, MI300A

## Target Models

Initial model family support (Phase 1-2):
- LLaMA 2 / LLaMA 3
- Mistral / Mixtral
- Qwen 2
- Gemma 2
- Phi-3

---

## Phase 0: Specification Finalization

**Goal**: Complete and consistent specification before implementation.

### Deliverables
- [x] plan.md — Execution plan specification
- [x] capabilities.md — Capability bits and limits
- [x] hardware-abstraction.md — Vendor-agnostic layer
- [x] memory-protocol.md — Host-device data transfer
- [x] streaming.md — Streaming output protocol
- [x] model-loading.md — Model lifecycle protocol

### Amendments
- [x] abi.md — New commands, streaming completions, status codes
- [x] bounded-dynamism.md — Shape class clarification, query protocol
- [x] kernel-abi.md — Kernel selection flow, vendor-agnostic launch
- [x] memory-kv.md — Page size ownership, alignment requirements
- [x] model-adapters.md — Plan emission, tokenization location

### Validation
- [x] Cross-reference all documents for consistency
- [ ] Review by external stakeholders
- [ ] Freeze ABI v1.0 specification

---

## Phase 0.5: Project Scaffolding ✓

**Goal**: Buildable project with mock backend and CI/CD.

### Build System
- [x] CMakeLists.txt with CUDA/ROCm/Mock backend options
- [x] GoogleTest integration via FetchContent
- [x] Compile definitions: `GPU_BACKEND_CUDA`, `GPU_BACKEND_ROCM`, `GPU_BACKEND_MOCK`

### Header Files
- [x] `include/gpuabi/abi.h` — Core ABI structs, enums, constants (64-byte AbiHeader)
- [x] `include/gpuabi/runtime.h` — Runtime interface with config and stats
- [x] `include/gpuabi/memory.h` — MemoryPool and KVCache interfaces
- [x] `include/gpuabi/kernel.h` — KernelRegistry interface with stable kernel IDs
- [x] `include/gpuabi/platform.h` — Vendor abstraction (GPU_DEVICE_FUNC, etc.)

### Mock Backend
- [x] `runtime_mock.cpp` — Simulates request processing, streaming tokens
- [x] `platform_mock.cpp` — CPU implementations of GPU primitives
- [x] `memory_mock.cpp` — MemoryPool and KVCache with std::malloc
- [x] `kernel_mock.cpp` — KernelRegistry with no-op kernel stubs

### Core Components
- [x] `ring_buffer.cpp` — Lock-free SPSC ring buffer
- [x] `commands.cpp` — Command size calculation and validation
- [x] `completion.cpp` — Completion size helpers

### Unit Tests (70 passing)
- [x] ABI tests — Header size, struct layout, constant values
- [x] Runtime tests — Lifecycle, request handling, streaming, cancellation
- [x] Memory tests — Allocation, pool limits, KV cache paging
- [x] Kernel tests — Registry lookup, function pointers
- [x] Ring buffer tests — FIFO ordering, wraparound, concurrent access
- [x] Safetensors tests — Weight loading, tensor parsing
- [x] Tokenizer tests — BPE encoding/decoding, special tokens

### Docker
- [x] `Dockerfile.cuda` — CUDA 12.4 + sm_80/89/90 targets
- [x] `Dockerfile.rocm` — ROCm 6.0 + gfx90a/942 targets
- [x] `Dockerfile.dev` — Lightweight mock-only for CI

### CI/CD
- [x] `.github/workflows/ci.yml` — Mock build, format check, GPU placeholders

### Development Scripts
- [x] `scripts/build.sh` — Local build (mock/cuda/rocm × debug/release)
- [x] `scripts/start-dev.sh` — Launch cloud GPU instance (Vast.ai/RunPod)
- [x] `scripts/sync.sh` — rsync code to remote
- [x] `scripts/remote-test.sh` — Build and test on remote GPU

---

## Development Infrastructure

See [dev-infrastructure.md](dev-infrastructure.md) for full details.

### Cloud GPU Providers

| Provider | Use Case | GPU | Est. Cost |
|----------|----------|-----|-----------|
| Vast.ai | CUDA development | RTX 4090, A100 | $0.30-1.20/hr |
| RunPod | CI/CD testing | A100, H100 | $1.19-1.99/hr |
| CUDO Compute | ROCm validation | MI300X | $1.99/hr |

**Monthly budget estimate**: $150-200 for active development.

### Setup Status
- [x] `vastai` CLI in the optional `vastai` dependency group (`uv sync --group vastai`)
- [x] `runpod` CLI in the optional `infra` dependency group (`uv sync --group infra`; also in `vastai`)
- [x] Development scripts ready (`start-dev.sh`, `sync.sh`, `remote-test.sh`)

---

## Phase 1: MVP Loop ✓

**Goal**: Single-model, single-GPU serving with streaming output.

**Status**: Complete — all infrastructure and GPU kernels implemented.

### Runtime
- [x] Persistent GPU runtime loop (CUDA stub)
- [x] Persistent GPU runtime loop (ROCm stub)
- [x] H2D/D2H lock-free ring buffer (interface + mock)
- [x] Basic request lifecycle (enqueue → prefill → decode → complete)
- [x] Streaming token output

### Memory
- [x] KV cache paging interface
- [x] Page allocation with free list
- [x] Memory pool interface

### Scheduler
- [x] Continuous batching scheduler
- [x] Prefill/decode batch separation
- [x] KV page management per request
- [x] Request state machine
- [x] LRU eviction under memory pressure

### Model Support
- [x] Model adapter interface
- [x] LLaMA adapter (spec, shape classes, plans)
- [x] Execution plan with kernel mapping
- [x] Weight loading from safetensors
- [x] Tokenizer integration (BPE/SentencePiece)

### Kernels
- [x] Kernel registry with stable IDs
- [x] Embedding kernel (vectorized, FP16)
- [x] RMSNorm kernel (warp reduction, FP16)
- [x] Flash Attention prefill (tiled, online softmax)
- [x] Flash Attention decode (paged KV cache)
- [x] SwiGLU MLP kernel (fused gate/up, down projection)
- [x] LM head kernel (WMMA tensor core acceleration)
- [x] Sampling kernels (greedy, top-k, top-p)
- [x] WMMA matrix operations (CUDA tensor cores)
- [x] MFMA matrix operations (ROCm matrix cores)

### Testing
- [x] Unit tests (72 tests, 100% pass)
- [x] Integration tests (27 tests, 100% pass)
- [x] End-to-end inference tests
- [x] Latency benchmark
- [x] Memory pressure benchmark

---

## Phase 2: Model Coverage

**Goal**: Multiple model families with bounded dynamism.

### Model Support
- Adapters: LLaMA, Mistral, Qwen, Gemma, Phi
- Multiple shape classes per model
- Shape class query protocol

### Quantization
- INT8 weight-only quantization
- INT4 weight-only quantization (AWQ/GPTQ style)

### Features
- Hot-reload: LOAD_MODEL, UNLOAD_MODEL, RELOAD_PLAN
- Log probability output
- Stop sequence detection

### Telemetry
- Queue depth metrics
- KV cache pressure
- Latency histograms (P50, P99, P999)
- Token throughput

### Testing
- Conformance test suite per model family
- Accuracy validation vs reference implementations
- Stress testing with concurrent requests

---

## Phase 3: Scale

**Goal**: Multi-GPU and advanced decoding.

### Parallelism
- Multi-GPU tensor parallel (2, 4, 8 GPUs)
- NVLink/Infinity Fabric utilization

### Decoding
- Speculative decoding
- Prefix caching (prompt cache)

### Hardware
- ROCm production hardening
- Performance parity CUDA vs ROCm

### Testing
- Multi-GPU correctness tests
- Scaling efficiency benchmarks
- Cross-vendor consistency tests

---

## Phase 4: Long Tail

**Goal**: Full production feature set.

### Architecture
- Encoder-decoder models
- Multimodal (vision encoder)
- Pipeline parallel for very large models

### Operations
- Hot kernel pack reload
- Graceful degradation under load
- Distributed serving (multi-node)

### Compatibility
- Compat backend for arbitrary graphs
- Custom kernel integration path

---

## Success Criteria

### Phase 1
- 90% of vLLM throughput on LLaMA-2 7B (single GPU)
- Streaming latency < 10ms per token
- Zero memory leaks under 24h stress test

### Phase 2
- 5 model families passing conformance
- < 1% accuracy degradation with INT8 quantization
- Hot-reload without request drops

### Phase 3
- Linear scaling to 4 GPUs for 70B model
- Speculative decoding achieving 1.5x speedup

### Phase 4
- Production deployment at scale
- Community adoption of ABI specification
