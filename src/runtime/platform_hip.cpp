#include "gpuabi/platform.h"
#include <hip/hip_runtime.h>
#include <cstring>

namespace gpuabi {
namespace platform {

// ROCm/HIP platform implementation

// Helper to convert HIP errors
static GpuError from_hip_error(hipError_t err) {
    switch (err) {
        case hipSuccess:
            return GpuError::SUCCESS;
        case hipErrorOutOfMemory:
            return GpuError::OUT_OF_MEMORY;
        case hipErrorInvalidDevice:
            return GpuError::INVALID_DEVICE;
        case hipErrorLaunchFailure:
            return GpuError::LAUNCH_FAILED;
        default:
            return GpuError::SYNC_FAILED;
    }
}

static thread_local hipError_t last_error = hipSuccess;

GpuError get_device_count(int* count) {
    hipError_t err = hipGetDeviceCount(count);
    last_error = err;
    return from_hip_error(err);
}

GpuError get_device_info(int device_id, DeviceInfo* info) {
    hipDeviceProp_t prop;
    hipError_t err = hipGetDeviceProperties(&prop, device_id);
    if (err != hipSuccess) {
        last_error = err;
        return from_hip_error(err);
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
    hipError_t err = hipSetDevice(device_id);
    last_error = err;
    return from_hip_error(err);
}

GpuError get_device(int* device_id) {
    hipError_t err = hipGetDevice(device_id);
    last_error = err;
    return from_hip_error(err);
}

GpuError malloc_device(void** ptr, size_t size) {
    hipError_t err = hipMalloc(ptr, size);
    last_error = err;
    return from_hip_error(err);
}

GpuError free_device(void* ptr) {
    hipError_t err = hipFree(ptr);
    last_error = err;
    return from_hip_error(err);
}

GpuError malloc_host(void** ptr, size_t size) {
    hipError_t err = hipHostMalloc(ptr, size);
    last_error = err;
    return from_hip_error(err);
}

GpuError free_host(void* ptr) {
    hipError_t err = hipHostFree(ptr);
    last_error = err;
    return from_hip_error(err);
}

GpuError malloc_managed(void** ptr, size_t size) {
    hipError_t err = hipMallocManaged(ptr, size);
    last_error = err;
    return from_hip_error(err);
}

GpuError memcpy_h2d(void* dst, const void* src, size_t size) {
    hipError_t err = hipMemcpy(dst, src, size, hipMemcpyHostToDevice);
    last_error = err;
    return from_hip_error(err);
}

GpuError memcpy_d2h(void* dst, const void* src, size_t size) {
    hipError_t err = hipMemcpy(dst, src, size, hipMemcpyDeviceToHost);
    last_error = err;
    return from_hip_error(err);
}

GpuError memcpy_d2d(void* dst, const void* src, size_t size) {
    hipError_t err = hipMemcpy(dst, src, size, hipMemcpyDeviceToDevice);
    last_error = err;
    return from_hip_error(err);
}

GpuError memcpy_h2d_async(void* dst, const void* src, size_t size, void* stream) {
    hipError_t err = hipMemcpyAsync(dst, src, size, hipMemcpyHostToDevice,
                                     static_cast<hipStream_t>(stream));
    last_error = err;
    return from_hip_error(err);
}

GpuError memcpy_d2h_async(void* dst, const void* src, size_t size, void* stream) {
    hipError_t err = hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToHost,
                                     static_cast<hipStream_t>(stream));
    last_error = err;
    return from_hip_error(err);
}

GpuError stream_create(void** stream) {
    hipStream_t s;
    hipError_t err = hipStreamCreate(&s);
    if (err == hipSuccess) {
        *stream = static_cast<void*>(s);
    }
    last_error = err;
    return from_hip_error(err);
}

GpuError stream_destroy(void* stream) {
    hipError_t err = hipStreamDestroy(static_cast<hipStream_t>(stream));
    last_error = err;
    return from_hip_error(err);
}

GpuError stream_synchronize(void* stream) {
    hipError_t err = hipStreamSynchronize(static_cast<hipStream_t>(stream));
    last_error = err;
    return from_hip_error(err);
}

GpuError event_create(void** event) {
    hipEvent_t e;
    hipError_t err = hipEventCreate(&e);
    if (err == hipSuccess) {
        *event = static_cast<void*>(e);
    }
    last_error = err;
    return from_hip_error(err);
}

GpuError event_destroy(void* event) {
    hipError_t err = hipEventDestroy(static_cast<hipEvent_t>(event));
    last_error = err;
    return from_hip_error(err);
}

GpuError event_record(void* event, void* stream) {
    hipError_t err = hipEventRecord(static_cast<hipEvent_t>(event),
                                     static_cast<hipStream_t>(stream));
    last_error = err;
    return from_hip_error(err);
}

GpuError event_synchronize(void* event) {
    hipError_t err = hipEventSynchronize(static_cast<hipEvent_t>(event));
    last_error = err;
    return from_hip_error(err);
}

GpuError event_elapsed_time(float* ms, void* start, void* end) {
    hipError_t err = hipEventElapsedTime(ms,
                                          static_cast<hipEvent_t>(start),
                                          static_cast<hipEvent_t>(end));
    last_error = err;
    return from_hip_error(err);
}

GpuError device_synchronize() {
    hipError_t err = hipDeviceSynchronize();
    last_error = err;
    return from_hip_error(err);
}

GpuError get_last_error() {
    return from_hip_error(last_error);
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
