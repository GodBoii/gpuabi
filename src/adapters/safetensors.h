#pragma once

#include "gpuabi/abi.h"
#include "gpuabi/memory.h"
#include "gpuabi/adapter.h"
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace gpuabi {

// Data types supported by safetensors
enum class SafetensorsDtype : uint32_t {
    F16 = 0,
    BF16 = 1,
    F32 = 2,
    F64 = 3,
    I8 = 4,
    I16 = 5,
    I32 = 6,
    I64 = 7,
    U8 = 8,
    U16 = 9,
    U32 = 10,
    U64 = 11,
    BOOL = 12,
};

// Tensor metadata from safetensors header
struct TensorInfo {
    std::string name;
    SafetensorsDtype dtype;
    std::vector<size_t> shape;
    size_t data_offset;    // Offset from start of data section
    size_t data_size;      // Size in bytes
};

// Safetensors file reader
class SafetensorsReader {
public:
    SafetensorsReader() = default;
    ~SafetensorsReader();

    // Open and parse a safetensors file
    Status open(const std::string& path);

    // Close the file and free resources
    void close();

    // Check if file is open
    bool is_open() const { return data_ != nullptr; }

    // Get all tensor names
    std::vector<std::string> get_tensor_names() const;

    // Get tensor info by name
    const TensorInfo* get_tensor_info(const std::string& name) const;

    // Get raw pointer to tensor data (memory-mapped)
    const void* get_tensor_data(const std::string& name) const;

    // Get total file size
    size_t get_file_size() const { return file_size_; }

    // Get data section offset
    size_t get_data_offset() const { return data_offset_; }

private:
    std::string path_;
    int fd_ = -1;
    void* data_ = nullptr;
    size_t file_size_ = 0;
    size_t header_size_ = 0;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

// Weight loader that loads from safetensors into device memory
class WeightLoader {
public:
    WeightLoader() = default;
    ~WeightLoader() = default;

    // Load weights from a safetensors file or directory
    Status load(const std::string& path, MemoryPool* pool);

    // Get weight handle by name
    WeightHandle get_weight(const std::string& name) const;

    // Check if weight exists
    bool has_weight(const std::string& name) const;

    // Get all loaded weight names
    std::vector<std::string> get_weight_names() const;

    // Get total weight size in bytes
    size_t get_total_size() const { return total_size_; }

private:
    Status load_file(const std::string& path, MemoryPool* pool);
    Status parse_llama_weights();

    std::vector<std::unique_ptr<SafetensorsReader>> readers_;
    std::unordered_map<std::string, WeightHandle> weights_;
    size_t total_size_ = 0;
};

// Helper to get dtype size in bytes
inline size_t dtype_size(SafetensorsDtype dtype) {
    switch (dtype) {
        case SafetensorsDtype::F16:
        case SafetensorsDtype::BF16:
        case SafetensorsDtype::I16:
        case SafetensorsDtype::U16:
            return 2;
        case SafetensorsDtype::F32:
        case SafetensorsDtype::I32:
        case SafetensorsDtype::U32:
            return 4;
        case SafetensorsDtype::F64:
        case SafetensorsDtype::I64:
        case SafetensorsDtype::U64:
            return 8;
        case SafetensorsDtype::I8:
        case SafetensorsDtype::U8:
        case SafetensorsDtype::BOOL:
            return 1;
        default:
            return 0;
    }
}

// Helper to convert safetensors dtype string to enum
inline SafetensorsDtype parse_dtype(const std::string& dtype_str) {
    if (dtype_str == "F16") return SafetensorsDtype::F16;
    if (dtype_str == "BF16") return SafetensorsDtype::BF16;
    if (dtype_str == "F32") return SafetensorsDtype::F32;
    if (dtype_str == "F64") return SafetensorsDtype::F64;
    if (dtype_str == "I8") return SafetensorsDtype::I8;
    if (dtype_str == "I16") return SafetensorsDtype::I16;
    if (dtype_str == "I32") return SafetensorsDtype::I32;
    if (dtype_str == "I64") return SafetensorsDtype::I64;
    if (dtype_str == "U8") return SafetensorsDtype::U8;
    if (dtype_str == "U16") return SafetensorsDtype::U16;
    if (dtype_str == "U32") return SafetensorsDtype::U32;
    if (dtype_str == "U64") return SafetensorsDtype::U64;
    if (dtype_str == "BOOL") return SafetensorsDtype::BOOL;
    return SafetensorsDtype::F32;  // Default
}

} // namespace gpuabi
