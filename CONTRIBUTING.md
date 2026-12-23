# Contributing to gpuabi

Thanks for helping. gpuabi is pre-alpha: the CPU mock backend builds and passes its
tests, but no model with real weights has run end to end yet (see
[What doesn't work yet](README.md#what-doesnt-work-yet)). Most useful work today
can be done on a laptop without a GPU.

By participating you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

## Where to start

- **[Good first issues](https://github.com/skelf-labs/gpuabi/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)**:
  small, self-contained fixes with the file and line to change, the expected
  behaviour and a test to write. All of them run on the CPU mock backend.
- **[Help wanted](https://github.com/skelf-labs/gpuabi/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22)**:
  bigger pieces, such as loading a real model and the first real-weight measurement.

Comment on an issue to claim it, and it's yours.

## Build and test

You need CMake 3.20+, Ninja and a C++17 compiler. No GPU is needed for the mock backend.

```bash
./scripts/build.sh mock debug           # configure and build into build/
cd build && ctest --output-on-failure   # what CI runs
ctest -N | tail -1                      # the test count the README states
```

CI also checks formatting with clang-format 18.1.8:

```bash
pip install clang-format==18.1.8
find src include tests benchmarks \( -name "*.cpp" -o -name "*.h" -o -name "*.hpp" -o -name "*.cu" -o -name "*.cuh" \) \
  | xargs clang-format --dry-run --Werror
```

`bash receipts/ci/run-ci-local.sh <fresh clone>` replays the CI jobs locally.

The Python files (`main.py`, `pyproject.toml`) are not needed to build or test the
runtime. The cloud-GPU rental CLIs used by `scripts/start-dev.sh` are in the optional
`infra` dependency group: `uv sync --group infra`.

## Pull requests

- Open the PR against `main` and keep it to one logical change.
- Say what the change does and why, and link the issue.
- Add or update a test for any behaviour change. Tests run on the mock backend, so
  they must not need a GPU.
- Add a line to [CHANGELOG.md](CHANGELOG.md) under `## [Unreleased]`.
- If you add or remove tests, update the count in the README headline: CI fails when
  it differs from `ctest -N`.
- Every number in the README and `docs/` needs a row in [CLAIMS.md](CLAIMS.md). A
  performance number needs a committed result file, the command that produced it,
  the commit and the hardware. Targets must be labelled as targets.
- Do not commit model weights. Pin them by Hugging Face repo, revision and SHA256.
- CI must be green before a PR is merged.
- By contributing you agree that your work is dual-licensed under
  [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE), the same as the project.

Security issues go through private reporting, not public issues: see [SECURITY.md](SECURITY.md).
