## What this changes

<!-- One logical change. Link the issue: "Fixes #N". -->

## How it was tested

<!-- Tests run on the mock backend: ./scripts/build.sh mock debug && (cd build && ctest --output-on-failure) -->

## Checklist

- [ ] A test covers the behaviour change, and `ctest --output-on-failure` passes on the mock backend
- [ ] clang-format 18.1.8 reports no changes
- [ ] A line under `## [Unreleased]` in CHANGELOG.md
- [ ] If tests were added or removed, the README headline count matches `ctest -N`
- [ ] Any new number in the README or `docs/` has a row in CLAIMS.md
- [ ] ABI changes (`include/gpuabi/abi.h`) are called out above, with the docs updated
