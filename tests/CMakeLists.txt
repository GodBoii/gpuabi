# Unit tests (always built)
add_executable(gpuabi_unit_tests
    unit/main.cpp
    unit/test_abi.cpp
    unit/test_runtime.cpp
    unit/test_memory.cpp
    unit/test_kernel.cpp
    unit/test_ring_buffer.cpp
    unit/test_safetensors.cpp
    unit/test_tokenizer.cpp
)

target_link_libraries(gpuabi_unit_tests
    gpuabi
    GTest::gtest
)

include(GoogleTest)
gtest_discover_tests(gpuabi_unit_tests)

# Integration tests (built for all backends, but some tests may skip without GPU)
add_executable(gpuabi_integration_tests
    integration/main.cpp
    integration/test_runtime.cpp
    integration/test_e2e_inference.cpp
)

target_link_libraries(gpuabi_integration_tests
    gpuabi
    GTest::gtest
)

gtest_discover_tests(gpuabi_integration_tests)
