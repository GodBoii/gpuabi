# Development Guide

This guide covers development workflows, code organization, testing, and contributing to gpuabi.

> **Test Status**: 101 tests passing (74 unit + 27 integration). Run `ctest --output-on-failure` to verify.

## Development Environment Setup

### Prerequisites

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y \
    build-essential \
    cmake \
    ninja-build \
    git \
    clang-format

# Optional: Install UV for Python tooling
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --group vastai  # Optional: vastai and runpod CLIs for cloud GPUs (runpod only: --group infra)
```

### Clone and Build

```bash
git clone https://github.com/skelf-labs/gpuabi.git
cd gpuabi

# Build with mock backend (no GPU required)
./scripts/build.sh mock debug

# Run tests
cd build && ctest --output-on-failure
```

## Project Structure

```
gpuabi/
├── include/gpuabi/      # Public headers
│   ├── abi.h            # Core ABI definitions
│   ├── runtime.h        # Runtime interface
│   ├── memory.h         # Memory management
│   ├── kernel.h         # Kernel registry
│   ├── scheduler.h      # Batch scheduler
│   ├── adapter.h        # Model adapter interface
│   └── platform.h       # Platform abstraction
├── src/
│   ├── abi/             # ABI helpers
│   │   ├── ring_buffer.cpp
│   │   ├── commands.cpp
│   │   └── completion.cpp
│   ├── runtime/         # Runtime implementation
│   │   ├── runtime_mock.cpp
│   │   ├── runtime_cuda.cu
│   │   ├── runtime_hip.cpp
│   │   ├── platform_mock.cpp
│   │   ├── platform_cuda.cu
│   │   ├── platform_hip.cpp
│   │   └── scheduler.cpp
│   ├── memory/          # Memory pools
│   │   ├── memory_mock.cpp
│   │   └── kv_cache_mock.cpp
│   ├── kernel/          # GPU kernels
│   │   ├── kernel_mock.cpp
│   │   ├── kernels_cuda.cu
│   │   └── kernels_hip.cpp
│   └── adapters/        # Model adapters
│       └── llama_adapter.cpp
├── tests/
│   ├── unit/            # Unit tests
│   └── integration/     # Integration tests
├── docs/                # Documentation
├── docker/              # Container images
└── scripts/             # Build/dev scripts
```

## Build System

### CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `GPU_BACKEND_CUDA` | OFF | Build CUDA backend |
| `GPU_BACKEND_ROCM` | OFF | Build ROCm/HIP backend |
| `BUILD_TESTS` | ON | Build test executables |
| `BUILD_BENCHMARKS` | OFF | Build benchmarks |
| `CMAKE_BUILD_TYPE` | Debug | Debug/Release/RelWithDebInfo |

### Build Commands

```bash
# Mock backend (default)
cmake -B build -G Ninja -DBUILD_TESTS=ON
cmake --build build

# CUDA backend
cmake -B build -G Ninja \
    -DGPU_BACKEND_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="80;89;90"
cmake --build build

# ROCm backend
cmake -B build -G Ninja \
    -DGPU_BACKEND_ROCM=ON \
    -DGPU_TARGETS="gfx90a;gfx942"
cmake --build build

# Release build
cmake -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGPU_BACKEND_CUDA=ON
cmake --build build
```

### Using the Build Script

```bash
# ./scripts/build.sh <backend> <build_type>
./scripts/build.sh mock debug      # Mock, debug
./scripts/build.sh cuda release    # CUDA, release
./scripts/build.sh rocm debug      # ROCm, debug
```

## Code Organization

### Backend Selection

The build system uses compile definitions to select backends:

```cpp
#if defined(GPU_BACKEND_CUDA)
    // CUDA-specific code
#elif defined(GPU_BACKEND_ROCM)
    // ROCm/HIP-specific code
#else
    // Mock backend (CPU fallback)
#endif
```

### Adding New Source Files

1. Create the source file in the appropriate directory
2. Add to `CMakeLists.txt`:

```cmake
# For all backends
set(RUNTIME_SOURCES
    src/runtime/scheduler.cpp
    src/runtime/new_file.cpp  # Add here
)

# For CUDA only
if(GPU_BACKEND_CUDA)
    target_sources(gpuabi PRIVATE
        src/kernel/kernels_cuda.cu
        src/kernel/new_kernel.cu  # Add here
    )
endif()
```

### Header Guidelines

- Public headers go in `include/gpuabi/`
- Use `#pragma once` for include guards
- Include only what you use
- Forward declare when possible

```cpp
#pragma once

#include "gpuabi/abi.h"  // Only if needed
#include <cstdint>
#include <memory>

namespace gpuabi {

class Runtime;  // Forward declaration

class MyClass {
    // ...
};

}  // namespace gpuabi
```

## Testing

### Test Summary

| Category | Count | Description |
|----------|-------|-------------|
| Unit tests | 74 | Component isolation tests |
| Integration tests | 27 | End-to-end and scheduler tests |
| **Total** | **101** | All passing |

### Test Organization

- **Unit tests**: Test individual components in isolation
- **Integration tests**: Test component interactions and end-to-end flows

### Running Tests

```bash
cd build

# All tests
ctest --output-on-failure

# Verbose output
ctest -V

# Run specific test
./tests/gpuabi_unit_tests --gtest_filter="AbiTest.*"

# Run with pattern
./tests/gpuabi_unit_tests --gtest_filter="*Streaming*"
```

### Writing Unit Tests

```cpp
#include <gtest/gtest.h>
#include "gpuabi/runtime.h"

namespace gpuabi {
namespace {

class RuntimeTest : public ::testing::Test {
protected:
    void SetUp() override {
        runtime_ = create_runtime();
    }

    void TearDown() override {
        runtime_.reset();
    }

    std::unique_ptr<Runtime> runtime_;
};

TEST_F(RuntimeTest, Initialize) {
    RuntimeConfig config;
    config.max_batch_size = 32;

    EXPECT_EQ(runtime_->initialize(config), Status::OK);
}

TEST_F(RuntimeTest, StartStop) {
    RuntimeConfig config;
    ASSERT_EQ(runtime_->initialize(config), Status::OK);

    EXPECT_EQ(runtime_->start(), Status::OK);
    EXPECT_EQ(runtime_->stop(), Status::OK);
}

}  // namespace
}  // namespace gpuabi
```

### Writing Integration Tests

```cpp
#include <gtest/gtest.h>
#include "gpuabi/runtime.h"
#include "gpuabi/scheduler.h"

namespace gpuabi {
namespace {

class IntegrationTest : public ::testing::Test {
protected:
    void SetUp() override {
        runtime_ = create_runtime();
        RuntimeConfig config;
        config.max_batch_size = 16;
        config.kv_cache_pages = 256;
        runtime_->initialize(config);
        runtime_->start();
    }

    void TearDown() override {
        runtime_->stop();
    }

    std::unique_ptr<Runtime> runtime_;
};

TEST_F(IntegrationTest, StreamingRequest) {
    RequestDesc request = {};
    request.model_id = 0;
    request.max_new_tokens = 10;
    request.flags = RequestFlag::STREAMING;

    uint64_t request_id;
    ASSERT_EQ(runtime_->enqueue_request(request, &request_id), Status::OK);

    int tokens_received = 0;
    while (tokens_received < 10) {
        StreamingCompletionDesc token;
        bool has_token;
        runtime_->poll_streaming(&token, &has_token);

        if (has_token) {
            tokens_received++;
            if (token.flags & StreamFlag::FINAL) break;
        }
    }

    EXPECT_GT(tokens_received, 0);
}

}  // namespace
}  // namespace gpuabi
```

## Code Style

### Formatting

We use clang-format for consistent formatting:

```bash
# Format a file
clang-format -i src/runtime/scheduler.cpp

# Check formatting
clang-format --dry-run -Werror src/**/*.cpp

# Format all files
find src include -name "*.cpp" -o -name "*.h" | xargs clang-format -i
```

### Style Guidelines

1. **Naming**:
   - Classes: `PascalCase`
   - Functions/methods: `snake_case`
   - Variables: `snake_case`
   - Constants: `UPPER_SNAKE_CASE`
   - Member variables: `name_` (trailing underscore)

2. **Namespaces**:
   - Use `namespace gpuabi`
   - No `using namespace` in headers
   - Close with `// namespace name` comment

3. **Comments**:
   - Use `//` for single-line comments
   - Use `/* */` for block comments
   - Document public APIs with `///` Doxygen style

```cpp
namespace gpuabi {

/// Brief description of the function.
///
/// Longer description if needed.
///
/// @param request The request descriptor
/// @param request_id Output parameter for assigned ID
/// @return Status::OK on success
Status enqueue_request(const RequestDesc& request, uint64_t* request_id);

class Scheduler {
public:
    // Public methods first
    Status add_request(/*...*/);

private:
    // Private members with trailing underscore
    std::mutex mutex_;
    uint64_t next_id_ = 1;
};

}  // namespace gpuabi
```

## Debugging

### Debug Builds

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
```

### GDB

```bash
gdb ./build/tests/gpuabi_unit_tests
(gdb) break gpuabi::Runtime::enqueue_request
(gdb) run --gtest_filter="RuntimeTest.*"
```

### CUDA Debugging

```bash
# Compute sanitizer
compute-sanitizer ./build/tests/gpuabi_unit_tests

# CUDA-GDB
cuda-gdb ./build/tests/gpuabi_unit_tests
```

### ROCm Debugging

```bash
# ROCm debugger
rocgdb ./build/tests/gpuabi_unit_tests
```

### Logging

Add debug logging using stderr:

```cpp
#ifndef NDEBUG
#define LOG_DEBUG(fmt, ...) \
    fprintf(stderr, "[DEBUG] " fmt "\n", ##__VA_ARGS__)
#else
#define LOG_DEBUG(fmt, ...) ((void)0)
#endif

// Usage
LOG_DEBUG("Enqueued request %lu", request_id);
```

## Cloud GPU Development

For development without local GPU hardware:

### Vast.ai

```bash
# Search for instances
vastai search offers 'gpu_name=A100'

# Start instance
./scripts/start-dev.sh vastai cuda

# Sync code
./scripts/sync.sh root@<ip>

# Remote test
./scripts/remote-test.sh root@<ip> cuda
```

### RunPod

```bash
# Start pod
./scripts/start-dev.sh runpod cuda

# SSH and develop
ssh root@<pod-ip>
cd /workspace/gpuabi
./scripts/build.sh cuda debug
```

See [dev-infrastructure.md](dev-infrastructure.md) for detailed setup.

## Adding a New Model Adapter

1. Create adapter class:

```cpp
// src/adapters/mistral_adapter.cpp
#include "gpuabi/adapter.h"

namespace gpuabi {

class MistralAdapter : public ModelAdapter {
public:
    Status load(const std::string& path) override {
        // Load weights from path
        return Status::OK;
    }

    const ModelSpec& get_spec() const override {
        return spec_;
    }

    std::vector<ShapeClass> get_shape_classes() const override {
        return {
            {0, 1, 2048, 1, 32, 0},
            {1, 2049, 8192, 1, 16, 1},
        };
    }

    // ... implement other methods

private:
    ModelSpec spec_;
    ModelWeights weights_;
};

// Register adapter
REGISTER_ADAPTER("mistral", MistralAdapter);

}  // namespace gpuabi
```

2. Add to CMakeLists.txt:

```cmake
set(ADAPTER_SOURCES
    src/adapters/llama_adapter.cpp
    src/adapters/mistral_adapter.cpp
)
```

3. Add tests:

```cpp
TEST(AdapterTest, MistralSpec) {
    auto adapter = AdapterRegistry::instance().create_adapter("mistral");
    ASSERT_NE(adapter, nullptr);

    EXPECT_EQ(adapter->load("models/mistral-7b"), Status::OK);
    EXPECT_STREQ(adapter->get_spec().model_family, "mistral");
}
```

## Adding a New Kernel

See [Kernel Implementation Guide](kernel-guide.md) for detailed instructions on implementing GPU kernels.

## Contributing

### Pull Request Process

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make changes with tests
4. Run tests: `ctest --output-on-failure`
5. Format code: `clang-format -i <files>`
6. Commit with clear message
7. Push and create PR

### Commit Messages

```
component: brief description

Longer explanation if needed. Wrap at 72 characters.

- Bullet points for multiple changes
- Reference issues: Fixes #123
```

Examples:
```
scheduler: add chunked prefill support

runtime: fix streaming token race condition

Fixes #42

docs: update API reference for KVCache
```

### Review Checklist

- [ ] Tests pass
- [ ] Code formatted
- [ ] Documentation updated
- [ ] No new warnings
- [ ] Backward compatible (or noted in PR)

## See Also

- [Architecture Overview](architecture.md)
- [API Reference](api-reference.md)
- [Kernel Implementation Guide](kernel-guide.md)
