# Claim ledger

Every number in the README and `docs/`, with the evidence behind it. A number that is a goal rather than a measurement is marked **target**.

There are no measured performance results yet. The only measured numbers are test counts.

## Measured

| Claim | Where it appears | Evidence | Command | Commit | Hardware |
|---|---|---|---|---|---|
| 99 tests pass on the mock backend (72 unit, 27 integration) | README (Headline, Repo map, Status), `docs/getting-started.md`, `docs/development.md`, `docs/overview.md`, `docs/roadmap.md` | [`receipts/ci/2026-12-25-mock-stream-cancel.log`](receipts/ci/2026-12-25-mock-stream-cancel.log) (`100% tests passed, 0 tests failed out of 99`; `ctest -N`: `Total Tests: 99`) | `bash receipts/ci/run-ci-local.sh <checkout>`; `ctest -N -V` in `build/` | `6aaa241` plus #15 patch (source and test blob IDs in receipt) | x86_64 CPU, Debian 13, GCC 14.2.0, no GPU |
| 96 tests passed on the mock backend (0.1.0) | `CHANGELOG.md` (0.1.0) | [`receipts/ci/2026-12-23-621ab7d.log`](receipts/ci/2026-12-23-621ab7d.log) (`100% tests passed, 0 tests failed out of 96`; `ctest -N`: `Total Tests: 96`); earlier run [`receipts/ci/2026-12-17-51619bc.log`](receipts/ci/2026-12-17-51619bc.log) | `bash receipts/ci/run-ci-local.sh <fresh clone>`; count: `ctest -N` in `build/`. CI's "README test count matches ctest -N" step fails if the README headline differs | `621ab7d` (and `51619bc`) | x86_64 CPU, Ubuntu 26.04, GCC 15.2, no GPU |
| 70 unit tests, 26 integration tests (0.1.0) | `CHANGELOG.md` (0.1.0) | Same logs; `ctest -N -V` in `build/` splits them as 70 `unit_tests` and 26 `integration_tests` | as above | `621ab7d` | as above |
| 14 safetensors tests (8 `SafetensorsTest`, 2 `MultiTensorTest`, 4 `WeightLoaderTest`) | README (What doesn't work yet) | Same log, test names | as above | `51619bc` | as above |
| clang-format check passes | CI | Same log, `format-check` job | as above | `51619bc` | clang-format 18.1.8 |

## Targets and specifications (not measured)

| Claim | Where it appears | Status |
|---|---|---|
| 90% of vLLM throughput on LLaMA-2 7B (single GPU) | `docs/roadmap.md:260` | **target** |
| < 1% accuracy loss with INT8 quantisation | `docs/roadmap.md:266` | **target** |
| 1.5× speedup from speculative decoding | `docs/roadmap.md:271` | **target** |
| Within 10% throughput between vendors at equivalent tiers | `docs/hardware-abstraction.md:555` | **target** |
| Minimum/recommended GPUs (sm_80/sm_90, gfx90a/gfx942) | README (Target Hardware) | **design target**; no GPU build has run |
| Cloud GPU discounts (30-50%, ~20%, ~25%) | `docs/dev-infrastructure.md:179,216-217` | provider pricing notes, not a result of this project |
| `max_batch_size = 32`, `max_seq_len = 4096`, `kv_cache_pages = 2048` | README (Usage Example) | example configuration values, not results |

## How to check

```bash
git clone https://github.com/skelf-labs/gpuabi.git && cd gpuabi
bash receipts/ci/run-ci-local.sh "$PWD"     # mock build + ctest + clang-format, as in CI
```
