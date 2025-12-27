#pragma once

#include <cstdint>
#include <cstddef>

// Platform detection and abstraction

#if defined(GPU_BACKEND_CUDA)
    #include <cuda_runtime.h>
    #include <cuda.h>
    #define GPU_DEVICE_FUNC __device__
    #define GPU_HOST_FUNC __host__
    #define GPU_GLOBAL_FUNC __global__
    #define GPU_SHARED __shared__
    #define GPU_SYNCTHREADS() __syncthreads()
    #define GPU_THREADFENCE() __threadfence()
    #define THREADS_PER_GROUP 32
#elif defined(GPU_BACKEND_ROCM)
    #include <hip/hip_runtime.h>
    #define GPU_DEVICE_FUNC __device__
    #define GPU_HOST_FUNC __host__
    #define GPU_GLOBAL_FUNC __global__
    #define GPU_SHARED __shared__
    #define GPU_SYNCTHREADS() __syncthreads()
    #define GPU_THREADFENCE() __threadfence()
    #define THREADS_PER_GROUP 64
#else
    // Mock backend
    #define GPU_DEVICE_FUNC
    #define GPU_HOST_FUNC
    #define GPU_GLOBAL_FUNC
    #define GPU_SHARED
    #define GPU_SYNCTHREADS()
    #define GPU_THREADFENCE()
    #define THREADS_PER_GROUP 32
#endif

namespace gpuabi {
namespace platform {

// Error handling
enum class GpuError {
    SUCCESS = 0,
    OUT_OF_MEMORY,
    INVALID_DEVICE,
    LAUNCH_FAILED,
    SYNC_FAILED,
    NOT_SUPPORTED,
};

// Device info
struct DeviceInfo {
    int device_id;
    char name[256];
    size_t total_memory;
    int compute_capability_major;
    int compute_capability_minor;
    int multiprocessor_count;
    int max_threads_per_block;
    size_t shared_memory_per_block;
};

// Platform functions (implemented per backend)
GpuError get_device_count(int* count);
GpuError get_device_info(int device_id, DeviceInfo* info);
GpuError set_device(int device_id);
GpuError get_device(int* device_id);

GpuError malloc_device(void** ptr, size_t size);
GpuError free_device(void* ptr);
GpuError malloc_host(void** ptr, size_t size);
GpuError free_host(void* ptr);
GpuError malloc_managed(void** ptr, size_t size);

GpuError memcpy_h2d(void* dst, const void* src, size_t size);
GpuError memcpy_d2h(void* dst, const void* src, size_t size);
GpuError memcpy_d2d(void* dst, const void* src, size_t size);
GpuError memcpy_h2d_async(void* dst, const void* src, size_t size, void* stream);
GpuError memcpy_d2h_async(void* dst, const void* src, size_t size, void* stream);

GpuError stream_create(void** stream);
GpuError stream_destroy(void* stream);
GpuError stream_synchronize(void* stream);

GpuError event_create(void** event);
GpuError event_destroy(void* event);
GpuError event_record(void* event, void* stream);
GpuError event_synchronize(void* event);
GpuError event_elapsed_time(float* ms, void* start, void* end);

GpuError device_synchronize();
GpuError get_last_error();
const char* get_error_string(GpuError error);

} // namespace platform
} // namespace gpuabi
