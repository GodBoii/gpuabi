#!/usr/bin/env bash
# Replays .github/workflows/ci.yml (gpuabi) on the local host, job by job.
# usage: bash receipts/ci/run-ci-local.sh <fresh clone>   (JOBS=<n> to set build parallelism)
set -uo pipefail
cd "$1"
rc=0
step() { echo; echo "-- $*"; "$@"; local r=$?; echo "   [exit $r]"; [ $r -eq 0 ] || rc=1; return 0; }
echo "toolchain: $(cmake --version | head -1); ninja $(ninja --version); $(c++ --version | head -1)"
echo "== job build-mock =="
step cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGPU_BACKEND=MOCK -DBUILD_TESTS=ON
step cmake --build build -j "${JOBS:-2}"
echo; echo "-- ctest --output-on-failure (in build/)"; (cd build && ctest --output-on-failure); r=$?; echo "   [exit $r]"; [ $r -eq 0 ] || rc=1
echo "== job format-check =="
echo "$(clang-format --version)"
echo '-- find src include tests benchmarks ... | xargs clang-format --dry-run --Werror'
find src include tests benchmarks \( -name "*.cpp" -o -name "*.h" -o -name "*.hpp" -o -name "*.cu" -o -name "*.cuh" \) | xargs clang-format --dry-run --Werror; r=$?; echo "   [exit $r]"; [ $r -eq 0 ] || rc=1
echo "== jobs build-cuda, build-rocm: NOT RUN (disabled with 'if: false' in the workflow; they need an NVIDIA or AMD GPU and toolkit, and this host has neither) =="
echo; echo "OVERALL: $([ $rc -eq 0 ] && echo PASS || echo FAIL)"
exit $rc
