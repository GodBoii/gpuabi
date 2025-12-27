#include "gpuabi/platform.h"
#include <cstdlib>
#include <cstring>

namespace gpuabi {
namespace platform {

// Mock platform implementation for testing without GPU hardware

static int current_device = 0;
static int device_count = 1;

GpuError get_device_count(int* count) {
    *count = device_count;
    return GpuError::SUCCESS;
}

GpuError get_device_info(int device_id, DeviceInfo* info) {
    if (device_id < 0 || device_id >= device_count) {
        return GpuError::INVALID_DEVICE;
    }

    info->device_id = device_id;
    std::strcpy(info->name, "Mock GPU Device");
    info->total_memory = 80ULL * 1024 * 1024 * 1024;  // 80 GB
    info->compute_capability_major = 8;
    info->compute_capability_minor = 0;
    info->multiprocessor_count = 108;
    info->max_threads_per_block = 1024;
    info->shared_memory_per_block = 48 * 1024;

    return GpuError::SUCCESS;
}

GpuError set_device(int device_id) {
    if (device_id < 0 || device_id >= device_count) {
        return GpuError::INVALID_DEVICE;
    }
    current_device = device_id;
    return GpuError::SUCCESS;
}

GpuError get_device(int* device_id) {
    *device_id = current_device;
    return GpuError::SUCCESS;
}

GpuError malloc_device(void** ptr, size_t size) {
    *ptr = std::malloc(size);
    return *ptr ? GpuError::SUCCESS : GpuError::OUT_OF_MEMORY;
}

GpuError free_device(void* ptr) {
    std::free(ptr);
    return GpuError::SUCCESS;
}

GpuError malloc_host(void** ptr, size_t size) {
    *ptr = std::malloc(size);
    return *ptr ? GpuError::SUCCESS : GpuError::OUT_OF_MEMORY;
}

GpuError free_host(void* ptr) {
    std::free(ptr);
    return GpuError::SUCCESS;
}

GpuError malloc_managed(void** ptr, size_t size) {
    *ptr = std::malloc(size);
    return *ptr ? GpuError::SUCCESS : GpuError::OUT_OF_MEMORY;
}

GpuError memcpy_h2d(void* dst, const void* src, size_t size) {
    std::memcpy(dst, src, size);
    return GpuError::SUCCESS;
}

GpuError memcpy_d2h(void* dst, const void* src, size_t size) {
    std::memcpy(dst, src, size);
    return GpuError::SUCCESS;
}

GpuError memcpy_d2d(void* dst, const void* src, size_t size) {
    std::memcpy(dst, src, size);
    return GpuError::SUCCESS;
}

GpuError memcpy_h2d_async(void* dst, const void* src, size_t size, void* /*stream*/) {
    std::memcpy(dst, src, size);
    return GpuError::SUCCESS;
}

GpuError memcpy_d2h_async(void* dst, const void* src, size_t size, void* /*stream*/) {
    std::memcpy(dst, src, size);
    return GpuError::SUCCESS;
}

GpuError stream_create(void** stream) {
    *stream = reinterpret_cast<void*>(1);  // Mock stream handle
    return GpuError::SUCCESS;
}

GpuError stream_destroy(void* /*stream*/) {
    return GpuError::SUCCESS;
}

GpuError stream_synchronize(void* /*stream*/) {
    return GpuError::SUCCESS;
}

GpuError event_create(void** event) {
    *event = reinterpret_cast<void*>(1);  // Mock event handle
    return GpuError::SUCCESS;
}

GpuError event_destroy(void* /*event*/) {
    return GpuError::SUCCESS;
}

GpuError event_record(void* /*event*/, void* /*stream*/) {
    return GpuError::SUCCESS;
}

GpuError event_synchronize(void* /*event*/) {
    return GpuError::SUCCESS;
}

GpuError event_elapsed_time(float* ms, void* /*start*/, void* /*end*/) {
    *ms = 1.0f;  // Mock elapsed time
    return GpuError::SUCCESS;
}

GpuError device_synchronize() {
    return GpuError::SUCCESS;
}

GpuError get_last_error() {
    return GpuError::SUCCESS;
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
