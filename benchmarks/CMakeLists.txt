# Standalone benchmark executable (no external dependencies)
add_executable(gpuabi_benchmarks
    benchmark_main.cpp
)

target_link_libraries(gpuabi_benchmarks PRIVATE gpuabi)

# Add as a custom target for easy running
add_custom_target(run_benchmarks
    COMMAND gpuabi_benchmarks
    DEPENDS gpuabi_benchmarks
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running gpuabi benchmarks"
)
