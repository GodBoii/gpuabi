#include "gpuabi/platform.h"
#include <cuda_runtime.h>
#include <cuda.h>

namespace gpuabi {
namespace platform {

// CUDA platform implementation

// Helper to convert CUDA errors
static GpuError from_cuda_error(cudaError_t err) {
    switch (err) {
        case cudaSuccess:
            return GpuError::SUCCESS;
        case cudaErrorMemoryAllocation:
            return GpuError::OUT_OF_MEMORY;
        case cudaErrorInvalidDevice:
            return GpuError::INVALID_DEVICE;
        case cudaErrorLaunchFailure:
            return GpuError::LAUNCH_FAILED;
        default:
            return GpuError::SYNC_FAILED;
    }
}

static thread_local cudaError_t last_error = cudaSuccess;

GpuError get_device_count(int* count) {
    cudaError_t err = cudaGetDeviceCount(count);
    last_error = err;
    return from_cuda_error(err);
}

GpuError get_device_info(int device_id, DeviceInfo* info) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) {
        last_error = err;
        return from_cuda_error(err);
    }

    info->device_id = device_id;
    strncpy(info->name, prop.name, sizeof(info->name) - 1);
    info->name[sizeof(info->name) - 1] = '\0';
    info->total_memory = prop.totalGlobalMem;
    info->compute_capability_major = prop.major;
    info->compute_capability_minor = prop.minor;
    info->multiprocessor_count = prop.multiProcessorCount;
    info->max_threads_per_block = prop.maxThreadsPerBlock;
    info->shared_memory_per_block = prop.sharedMemPerBlock;

    return GpuError::SUCCESS;
}

GpuError set_device(int device_id) {
    cudaError_t err = cudaSetDevice(device_id);
    last_error = err;
    return from_cuda_error(err);
}

GpuError get_device(int* device_id) {
    cudaError_t err = cudaGetDevice(device_id);
    last_error = err;
    return from_cuda_error(err);
}

GpuError malloc_device(void** ptr, size_t size) {
    cudaError_t err = cudaMalloc(ptr, size);
    last_error = err;
    return from_cuda_error(err);
}

GpuError free_device(void* ptr) {
    cudaError_t err = cudaFree(ptr);
    last_error = err;
    return from_cuda_error(err);
}

GpuError malloc_host(void** ptr, size_t size) {
    cudaError_t err = cudaMallocHost(ptr, size);
    last_error = err;
    return from_cuda_error(err);
}

GpuError free_host(void* ptr) {
    cudaError_t err = cudaFreeHost(ptr);
    last_error = err;
    return from_cuda_error(err);
}

GpuError malloc_managed(void** ptr, size_t size) {
    cudaError_t err = cudaMallocManaged(ptr, size);
    last_error = err;
    return from_cuda_error(err);
}

GpuError memcpy_h2d(void* dst, const void* src, size_t size) {
    cudaError_t err = cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice);
    last_error = err;
    return from_cuda_error(err);
}

GpuError memcpy_d2h(void* dst, const void* src, size_t size) {
    cudaError_t err = cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost);
    last_error = err;
    return from_cuda_error(err);
}

GpuError memcpy_d2d(void* dst, const void* src, size_t size) {
    cudaError_t err = cudaMemcpy(dst, src, size, cudaMemcpyDeviceToDevice);
    last_error = err;
    return from_cuda_error(err);
}

GpuError memcpy_h2d_async(void* dst, const void* src, size_t size, void* stream) {
    cudaError_t err = cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice,
                                       static_cast<cudaStream_t>(stream));
    last_error = err;
    return from_cuda_error(err);
}

GpuError memcpy_d2h_async(void* dst, const void* src, size_t size, void* stream) {
    cudaError_t err = cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost,
                                       static_cast<cudaStream_t>(stream));
    last_error = err;
    return from_cuda_error(err);
}

GpuError stream_create(void** stream) {
    cudaStream_t s;
    cudaError_t err = cudaStreamCreate(&s);
    if (err == cudaSuccess) {
        *stream = static_cast<void*>(s);
    }
    last_error = err;
    return from_cuda_error(err);
}

GpuError stream_destroy(void* stream) {
    cudaError_t err = cudaStreamDestroy(static_cast<cudaStream_t>(stream));
    last_error = err;
    return from_cuda_error(err);
}

GpuError stream_synchronize(void* stream) {
    cudaError_t err = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    last_error = err;
    return from_cuda_error(err);
}

GpuError event_create(void** event) {
    cudaEvent_t e;
    cudaError_t err = cudaEventCreate(&e);
    if (err == cudaSuccess) {
        *event = static_cast<void*>(e);
    }
    last_error = err;
    return from_cuda_error(err);
}

GpuError event_destroy(void* event) {
    cudaError_t err = cudaEventDestroy(static_cast<cudaEvent_t>(event));
    last_error = err;
    return from_cuda_error(err);
}

GpuError event_record(void* event, void* stream) {
    cudaError_t err = cudaEventRecord(static_cast<cudaEvent_t>(event),
                                       static_cast<cudaStream_t>(stream));
    last_error = err;
    return from_cuda_error(err);
}

GpuError event_synchronize(void* event) {
    cudaError_t err = cudaEventSynchronize(static_cast<cudaEvent_t>(event));
    last_error = err;
    return from_cuda_error(err);
}

GpuError event_elapsed_time(float* ms, void* start, void* end) {
    cudaError_t err = cudaEventElapsedTime(ms,
                                            static_cast<cudaEvent_t>(start),
                                            static_cast<cudaEvent_t>(end));
    last_error = err;
    return from_cuda_error(err);
}

GpuError device_synchronize() {
    cudaError_t err = cudaDeviceSynchronize();
    last_error = err;
    return from_cuda_error(err);
}

GpuError get_last_error() {
    return from_cuda_error(last_error);
}

const char* get_error_string(GpuError error) {
    switch (error) {
        case GpuError::SUCCESS:
            return "Success";
        case GpuError::OUT_OF_MEMORY:
            return "Out of memory";
        case GpuError::INVALID_DEVICE:
            return "Invalid device";
        case GpuError::LAUNCH_FAILED:
            return "Kernel launch failed";
        case GpuError::SYNC_FAILED:
            return "Synchronization failed";
        case GpuError::NOT_SUPPORTED:
            return "Operation not supported";
        default:
            return "Unknown error";
    }
}

} // namespace platform
} // namespace gpuabi
