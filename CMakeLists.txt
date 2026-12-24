cmake_minimum_required(VERSION 3.20)
project(gpuabi VERSION 0.2.0 LANGUAGES CXX)

# C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Build options
option(GPU_BACKEND_CUDA "Build with CUDA backend" OFF)
option(GPU_BACKEND_ROCM "Build with ROCm backend" OFF)
option(BUILD_TESTS "Build tests" ON)
option(BUILD_BENCHMARKS "Build benchmarks" OFF)
option(BUILD_EXAMPLES "Build examples (examples/)" OFF)

# Validate backend selection
if(NOT GPU_BACKEND_CUDA AND NOT GPU_BACKEND_ROCM)
    message(STATUS "No GPU backend selected, building host-only (mock) version")
    set(GPU_BACKEND_MOCK ON)
endif()

if(GPU_BACKEND_CUDA AND GPU_BACKEND_ROCM)
    message(FATAL_ERROR "Cannot build with both CUDA and ROCm backends")
endif()

# Find GPU backends
if(GPU_BACKEND_CUDA)
    find_package(CUDAToolkit REQUIRED)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_compile_definitions(GPU_BACKEND_CUDA)
    message(STATUS "Building with CUDA backend")
endif()

if(GPU_BACKEND_ROCM)
    list(APPEND CMAKE_PREFIX_PATH /opt/rocm)
    find_package(hip REQUIRED)
    add_compile_definitions(GPU_BACKEND_ROCM)
    message(STATUS "Building with ROCm backend")
endif()

if(GPU_BACKEND_MOCK)
    add_compile_definitions(GPU_BACKEND_MOCK)
    message(STATUS "Building with mock backend (no GPU)")
endif()

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)

# Source files
set(ABI_SOURCES
    src/abi/commands.cpp
    src/abi/completion.cpp
    src/abi/ring_buffer.cpp
)

set(MEMORY_SOURCES
    # Memory sources added per backend
)

set(RUNTIME_SOURCES
    src/runtime/scheduler.cpp
)

set(KERNEL_SOURCES
    # Kernel sources added per backend
)

set(ADAPTER_SOURCES
    src/adapters/llama_adapter.cpp
    src/adapters/safetensors.cpp
    src/adapters/tokenizer.cpp
)

# Main library
add_library(gpuabi STATIC
    ${ABI_SOURCES}
    ${MEMORY_SOURCES}
    ${RUNTIME_SOURCES}
    ${KERNEL_SOURCES}
    ${ADAPTER_SOURCES}
)

target_include_directories(gpuabi PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# GPU-specific sources
if(GPU_BACKEND_CUDA)
    target_sources(gpuabi PRIVATE
        src/runtime/runtime_cuda.cu
        src/runtime/platform_cuda.cu
        src/kernel/kernels_cuda.cu
    )
    target_link_libraries(gpuabi PUBLIC CUDA::cudart CUDA::cuda_driver)
    set_target_properties(gpuabi PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()

if(GPU_BACKEND_ROCM)
    target_sources(gpuabi PRIVATE
        src/runtime/runtime_hip.cpp
        src/runtime/platform_hip.cpp
        src/kernel/kernels_hip.cpp
    )
    target_link_libraries(gpuabi PUBLIC hip::host)
endif()

if(GPU_BACKEND_MOCK)
    target_sources(gpuabi PRIVATE
        src/runtime/runtime_mock.cpp
        src/runtime/platform_mock.cpp
        src/memory/memory_mock.cpp
        src/kernel/kernel_mock.cpp
    )
endif()

# Tests
if(BUILD_TESTS)
    enable_testing()
    find_package(GTest QUIET)

    if(NOT GTest_FOUND)
        include(FetchContent)
        FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
        )
        FetchContent_MakeAvailable(googletest)
    endif()

    add_subdirectory(tests)
endif()

# Benchmarks (standalone, no external dependencies)
if(BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# Examples (examples/hf_tokenizers: the tokenizer CLI used by tests/hf_compat)
if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Install
install(TARGETS gpuabi
    EXPORT gpuabiTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY include/gpuabi
    DESTINATION include
)

# Summary
message(STATUS "")
message(STATUS "gpuabi configuration:")
message(STATUS "  Version:      ${PROJECT_VERSION}")
message(STATUS "  CUDA backend: ${GPU_BACKEND_CUDA}")
message(STATUS "  ROCm backend: ${GPU_BACKEND_ROCM}")
message(STATUS "  Mock backend: ${GPU_BACKEND_MOCK}")
message(STATUS "  Tests:        ${BUILD_TESTS}")
message(STATUS "  Benchmarks:   ${BUILD_BENCHMARKS}")
message(STATUS "  Examples:     ${BUILD_EXAMPLES}")
message(STATUS "")
