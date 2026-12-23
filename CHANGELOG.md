# Changelog

All notable changes to gpuabi are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Before 1.0, and until ABI v1.0 is
frozen, the ABI structs, status codes and C++ API may change between minor releases.

## [Unreleased]

## [0.1.0] - 2026-12-23

First public release. A pre-release: the CPU mock backend builds and passes 96
tests, but no model with real weights has run end to end, the CUDA and ROCm
backends have never been compiled in CI, and there are no performance results.

### Added

- ABI v1.0 draft (`include/gpuabi/abi.h`): versioned header, command and
  completion types, request and streaming-completion descriptors, status codes,
  capability bits and limits.
- Runtime interface (`include/gpuabi/runtime.h`) with a threaded CPU mock
  runtime that streams placeholder tokens, plus CUDA and HIP runtime skeletons.
- Continuous-batching scheduler with prefill/decode separation, a paged KV-cache
  page allocator and LRU eviction (`src/runtime/scheduler.cpp`).
- Mock memory pool, KV cache and kernel registry for CPU testing; CUDA and HIP
  kernel sources (embedding, RMSNorm, flash-attention style prefill and decode
  attention, SwiGLU MLP, LM head, greedy, top-k and top-p sampling) that have
  not yet been compiled in CI or run on a GPU.
- Safetensors reader and weight loader (`src/adapters/safetensors.cpp`) and a
  `tokenizer.json` BPE tokenizer (`src/adapters/tokenizer.cpp`).
- LLaMA adapter skeleton with shape classes and execution plans (it does not
  yet read a model directory).
- 96 GoogleTest tests (70 unit, 26 integration) on the mock backend, and a
  standalone benchmark harness (`benchmarks/`, no published numbers).
- Specifications and guides in `docs/`.
- Public-release hygiene: README headline and limits, `CLAIMS.md`, local CI
  receipts under `receipts/ci/`, `CITATION.cff`, `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue and pull-request templates,
  CodeQL (mock-backend build) and OpenSSF Scorecard workflows, and a CI check
  that the README's test count matches `ctest -N`.

### Changed

- CI actions are pinned to commit SHAs and run with read-only permissions.
- The `runpod` and `vastai` cloud-GPU CLIs moved from the Python project's
  dependencies to an optional `infra` dependency group (`uv sync --group infra`).
  Nothing was removed.
- `uv.lock` refreshed (`uv lock --upgrade`): runpod 1.10.1 to 1.11.0, vastai
  1.0.0.dev2 to 1.15.1; nltk and transformers are no longer pulled in. This
  closes most Dependabot alerts on the lock file; pillow (needed by vastai) has
  an advisory with no fixed release yet. Check:
  `receipts/ci/2026-12-23-infra-lock.log`.

[Unreleased]: https://github.com/skelf-labs/gpuabi/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/skelf-labs/gpuabi/releases/tag/v0.1.0
