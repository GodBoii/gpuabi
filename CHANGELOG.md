# Changelog

All notable changes to gpuabi are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/). Before 1.0, and until ABI v1.0 is
frozen, the ABI structs, status codes and C++ API may change between minor releases.

## [Unreleased]

### Fixed

- Tokenizer: every added/special token in the text is recognised, regardless of order (#19).
- Mock runtime: cancelling a streaming request ends its stream with a FINAL, CANCELLED entry (#15).

## [0.2.0] - 2026-12-24

Still a pre-release: the CPU mock backend is the only backend built and tested in CI.

### Added

- Docs site at https://skelf-labs.github.io/gpuabi/ (MkDocs Material, `documentation/`, deployed by `.github/workflows/docs.yml`; `mkdocs build --strict` on every pull request): the README, the guides and specifications in `docs/`, a public-headers page for `include/gpuabi/`, claims, changelog and contributing pages. The README gains a docs badge and link and a "More from Skelf Labs" section; CITATION.cff gains `date-released` (0.1.0 pre-release) and `url`.
- Hugging Face `tokenizers` compatibility suite (`tests/hf_compat`, CI job `hf-tokenizers-compat`):
  gpuabi's `BPETokenizer` against `tokenizers` 0.23.3 on a committed byte-level fixture and
  the pinned GPT-2 and TinyLlama `tokenizer.json`; known gaps are strict xfails tied to
  #19, #21, #22, #55 and #56. `examples/hf_tokenizers/gpuabi_tokenize` (built with
  `-DBUILD_EXAMPLES=ON`) is the CLI it drives. Guide: `docs/hf-tokenizers.md`.

### Changed

- The README links the integrations and the contributor track near the top.
- The `vastai` CLI moved from the optional `infra` dependency group to its own optional
  `vastai` group, which `[tool.uv] conflicts` keeps apart from `infra` so uv resolves
  them separately. Every vastai release holds cryptography below its fixed releases
  (1.0.9 needs `cryptography<=46.0.4`; 1.1 and later pin `cryptography==49.0.0` and
  `pillow==12.2.0`), so sharing one resolution kept runpod on cryptography 46.0.4 too.
  - `uv sync --group vastai` installs both CLIs in one environment, as the old `infra`
    group did (now vastai 1.15.1 and runpod 1.12.0; see Security).
  - `uv sync --group infra` now installs runpod alone, at 2.5.0 with cryptography
    51.0.1 and no pillow; its CLI changed in runpod 2.x (for example `--gpu` instead of
    `--gpu-type`). The runpod 1.x CLI is still available through the `vastai` group.
  - The two groups cannot be synced into one environment together. `scripts/start-dev.sh`
    now says how to install a missing CLI. Nothing was removed.
  Check: `receipts/ci/2026-12-24-vastai-group-lock.log`.

### Security

- The `vastai` group no longer holds cryptography at 46.0.4. `[tool.uv]
  override-dependencies` in `pyproject.toml` replaces vastai's exact `pillow==12.2.0` /
  `cryptography==49.0.0` pins with `pillow>=13.0.0` / `cryptography>=50.0.0` (the
  comment there says why). Read from the vastai 1.15.x wheels: vastai never imports
  `cryptography` (its serverless code uses pycryptodome), and imports PIL only in
  `vastai/pdf/vast_pdf.py`, the invoice PDF renderer, which no other module or CLI
  command imports. No other locked package caps either library.
  - The group now locks vastai 1.15.1 (was 1.0.9), runpod 1.12.0 (was 1.9.1), pillow
    13.0.0 and cryptography 51.0.1 (was 46.0.4). Its floors are `vastai>=1.15.0`, so the
    resolver cannot fall back to an old vastai, and `runpod>=1.10,<2`: runpod 1.9.x needs
    `cryptography<47`, and the `<2` keeps the runpod 1.x CLI this group has always given
    (runpod 1.12.0's `--help` output matches 1.9.1's). The vastai commands the scripts and
    docs use (`search offers`, `create instance`, `stop instance`, `set api-key`) take the
    same options in 1.15.1 as in 1.0.9.
  - The `infra` group still locks runpod 2.5.0, cryptography 51.0.1 and no pillow; its
    runpod floor is now `>=1.10` for the same reason. The two groups stay in separate
    resolutions.
  Check: `receipts/ci/2026-12-24-vastai-override.log`.

### Fixed

- Tokenizer: merges stored as pairs in tokenizer.json are loaded instead of being ignored
  (#20; [#53](https://github.com/skelf-labs/gpuabi/pull/53), thanks @GodBoii)
- Mock runtime: `max_new_tokens = 0` no longer produces a token; the CPU mock rejects zero or
  oversized (`> max_seq_len`) output-token requests with `INVALID_REQUEST` before queueing them
  (#14; [#54](https://github.com/skelf-labs/gpuabi/pull/54), thanks @GodBoii)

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
- `uv.lock` refreshed (`uv lock --upgrade`, with a `pillow>=13` constraint):
  runpod 1.9.1, vastai 1.0.9 (a stable release instead of 1.0.0.dev2), pillow
  13.0.0; nltk and transformers are no longer pulled in. Known advisories in the
  locked versions drop from about 135 to 14 (cryptography 46.0.4 and one pillow
  advisory with no fixed release); the newest vastai would hold pillow at 12.x
  with 89. Check: `receipts/ci/2026-12-23-infra-lock.log`.

[Unreleased]: https://github.com/skelf-labs/gpuabi/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/skelf-labs/gpuabi/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/skelf-labs/gpuabi/releases/tag/v0.1.0
