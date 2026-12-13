#include "safetensors.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

namespace gpuabi {

// Simple JSON parser for safetensors header
// Safetensors header format:
// {
//   "tensor_name": {"dtype": "F16", "shape": [1024, 768], "data_offsets": [0, 1572864]},
//   ...
//   "__metadata__": {"key": "value"}  // optional
// }

namespace {

// Skip whitespace
const char* skip_ws(const char* p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
        p++;
    }
    return p;
}

// Parse a JSON string (assumes starting at opening quote)
const char* parse_string(const char* p, const char* end, std::string& out) {
    out.clear();
    if (p >= end || *p != '"') return nullptr;
    p++;

    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) {
            p++;
            switch (*p) {
                case 'n':
                    out += '\n';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case '"':
                    out += '"';
                    break;
                case '\\':
                    out += '\\';
                    break;
                default:
                    out += *p;
                    break;
            }
        } else {
            out += *p;
        }
        p++;
    }

    if (p >= end) return nullptr;
    return p + 1;  // Skip closing quote
}

// Parse a JSON number (integer only for offsets/shapes)
const char* parse_number(const char* p, const char* end, size_t& out) {
    out = 0;
    while (p < end && *p >= '0' && *p <= '9') {
        out = out * 10 + (*p - '0');
        p++;
    }
    return p;
}

// Parse a JSON array of numbers
const char* parse_number_array(const char* p, const char* end, std::vector<size_t>& out) {
    out.clear();
    p = skip_ws(p, end);
    if (p >= end || *p != '[') return nullptr;
    p++;

    while (true) {
        p = skip_ws(p, end);
        if (p >= end) return nullptr;

        if (*p == ']') {
            return p + 1;
        }

        size_t val;
        p = parse_number(p, end, val);
        out.push_back(val);

        p = skip_ws(p, end);
        if (p >= end) return nullptr;

        if (*p == ',') {
            p++;
        } else if (*p == ']') {
            return p + 1;
        } else {
            return nullptr;
        }
    }
}

// Parse tensor info object
const char* parse_tensor_info(const char* p, const char* end, TensorInfo& info) {
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return nullptr;
    p++;

    std::vector<size_t> data_offsets;

    while (true) {
        p = skip_ws(p, end);
        if (p >= end) return nullptr;

        if (*p == '}') {
            return p + 1;
        }

        // Parse key
        std::string key;
        p = parse_string(p, end, key);
        if (!p) return nullptr;

        p = skip_ws(p, end);
        if (p >= end || *p != ':') return nullptr;
        p++;
        p = skip_ws(p, end);

        if (key == "dtype") {
            std::string dtype_str;
            p = parse_string(p, end, dtype_str);
            if (!p) return nullptr;
            info.dtype = parse_dtype(dtype_str);
        } else if (key == "shape") {
            p = parse_number_array(p, end, info.shape);
            if (!p) return nullptr;
        } else if (key == "data_offsets") {
            p = parse_number_array(p, end, data_offsets);
            if (!p) return nullptr;
            if (data_offsets.size() >= 2) {
                info.data_offset = data_offsets[0];
                info.data_size = data_offsets[1] - data_offsets[0];
            }
        } else {
            // Skip unknown value
            int depth = 0;
            bool in_string = false;
            while (p < end) {
                if (in_string) {
                    if (*p == '\\' && p + 1 < end) {
                        p += 2;
                        continue;
                    }
                    if (*p == '"') {
                        in_string = false;
                    }
                } else {
                    if (*p == '"')
                        in_string = true;
                    else if (*p == '{' || *p == '[')
                        depth++;
                    else if (*p == '}' || *p == ']') {
                        if (depth == 0) break;
                        depth--;
                    } else if (*p == ',' && depth == 0)
                        break;
                }
                p++;
            }
        }

        p = skip_ws(p, end);
        if (p >= end) return nullptr;

        if (*p == ',') {
            p++;
        }
    }
}

// Parse entire header
bool parse_header(const char* json, size_t len,
                  std::unordered_map<std::string, TensorInfo>& tensors) {
    const char* p = json;
    const char* end = json + len;

    p = skip_ws(p, end);
    if (p >= end || *p != '{') return false;
    p++;

    while (true) {
        p = skip_ws(p, end);
        if (p >= end) return false;

        if (*p == '}') {
            return true;
        }

        // Parse tensor name
        std::string name;
        p = parse_string(p, end, name);
        if (!p) return false;

        p = skip_ws(p, end);
        if (p >= end || *p != ':') return false;
        p++;

        // Skip __metadata__
        if (name == "__metadata__") {
            p = skip_ws(p, end);
            int depth = 0;
            bool in_string = false;
            while (p < end) {
                if (in_string) {
                    if (*p == '\\' && p + 1 < end) {
                        p += 2;
                        continue;
                    }
                    if (*p == '"') in_string = false;
                } else {
                    if (*p == '"')
                        in_string = true;
                    else if (*p == '{')
                        depth++;
                    else if (*p == '}') {
                        if (depth == 0) {
                            p++;
                            break;
                        }
                        depth--;
                    }
                }
                p++;
            }
        } else {
            // Parse tensor info
            TensorInfo info;
            info.name = name;
            p = parse_tensor_info(p, end, info);
            if (!p) return false;
            tensors[name] = std::move(info);
        }

        p = skip_ws(p, end);
        if (p >= end) return false;

        if (*p == ',') {
            p++;
        }
    }
}

}  // namespace

// ============================================================================
// SafetensorsReader Implementation
// ============================================================================

SafetensorsReader::~SafetensorsReader() { close(); }

Status SafetensorsReader::open(const std::string& path) {
    close();
    path_ = path;

    // Open file
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        return Status::INVALID_REQUEST;
    }

    // Get file size
    struct stat st;
    if (fstat(fd_, &st) < 0) {
        close();
        return Status::INVALID_REQUEST;
    }
    file_size_ = static_cast<size_t>(st.st_size);

    if (file_size_ < 8) {
        close();
        return Status::INVALID_REQUEST;
    }

    // Memory map the file
    data_ = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (data_ == MAP_FAILED) {
        data_ = nullptr;
        close();
        return Status::OUT_OF_MEMORY;
    }

    // Read header size (first 8 bytes, little-endian)
    const uint8_t* bytes = static_cast<const uint8_t*>(data_);
    header_size_ = 0;
    for (int i = 0; i < 8; i++) {
        header_size_ |= static_cast<size_t>(bytes[i]) << (i * 8);
    }

    if (8 + header_size_ > file_size_) {
        close();
        return Status::INVALID_REQUEST;
    }

    data_offset_ = 8 + header_size_;

    // Parse header JSON
    const char* header_json = reinterpret_cast<const char*>(bytes + 8);
    if (!parse_header(header_json, header_size_, tensors_)) {
        close();
        return Status::INVALID_REQUEST;
    }

    return Status::OK;
}

void SafetensorsReader::close() {
    if (data_) {
        munmap(data_, file_size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    tensors_.clear();
    file_size_ = 0;
    header_size_ = 0;
    data_offset_ = 0;
}

std::vector<std::string> SafetensorsReader::get_tensor_names() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto& [name, _] : tensors_) {
        names.push_back(name);
    }
    return names;
}

const TensorInfo* SafetensorsReader::get_tensor_info(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        return nullptr;
    }
    return &it->second;
}

const void* SafetensorsReader::get_tensor_data(const std::string& name) const {
    const TensorInfo* info = get_tensor_info(name);
    if (!info || !data_) {
        return nullptr;
    }

    const uint8_t* bytes = static_cast<const uint8_t*>(data_);
    return bytes + data_offset_ + info->data_offset;
}

// ============================================================================
// WeightLoader Implementation
// ============================================================================

Status WeightLoader::load(const std::string& path, MemoryPool* pool) {
    // Check if path is a directory or file
    struct stat st;
    if (stat(path.c_str(), &st) < 0) {
        return Status::INVALID_REQUEST;
    }

    if (S_ISDIR(st.st_mode)) {
        // Load all .safetensors files in directory
        DIR* dir = opendir(path.c_str());
        if (!dir) {
            return Status::INVALID_REQUEST;
        }

        std::vector<std::string> files;
        struct dirent* entry;
        while ((entry = readdir(dir)) != nullptr) {
            std::string name = entry->d_name;
            if (name.size() > 12 && name.substr(name.size() - 12) == ".safetensors") {
                files.push_back(path + "/" + name);
            }
        }
        closedir(dir);

        // Sort for consistent ordering
        std::sort(files.begin(), files.end());

        for (const auto& file : files) {
            Status status = load_file(file, pool);
            if (status != Status::OK) {
                return status;
            }
        }
    } else {
        // Load single file
        return load_file(path, pool);
    }

    return Status::OK;
}

Status WeightLoader::load_file(const std::string& path, MemoryPool* pool) {
    auto reader = std::make_unique<SafetensorsReader>();
    Status status = reader->open(path);
    if (status != Status::OK) {
        return status;
    }

    // For each tensor, allocate device memory and copy data
    for (const auto& name : reader->get_tensor_names()) {
        const TensorInfo* info = reader->get_tensor_info(name);
        if (!info) continue;

        const void* src_data = reader->get_tensor_data(name);
        if (!src_data) continue;

        // Allocate buffer
        BufferHandle handle;
        status = pool->allocate(info->data_size, &handle);
        if (status != Status::OK) {
            return status;
        }

        // Copy data to buffer (for mock, this is just CPU memory)
        void* dst = pool->get_pointer(handle);
        if (dst) {
            std::memcpy(dst, src_data, info->data_size);
        }

        // Store weight handle
        WeightHandle wh;
        wh.buffer = handle;
        wh.offset = 0;
        wh.size = info->data_size;
        wh.dtype = static_cast<uint32_t>(info->dtype);

        weights_[name] = wh;
        total_size_ += info->data_size;
    }

    readers_.push_back(std::move(reader));
    return Status::OK;
}

WeightHandle WeightLoader::get_weight(const std::string& name) const {
    auto it = weights_.find(name);
    if (it == weights_.end()) {
        return WeightHandle{};
    }
    return it->second;
}

bool WeightLoader::has_weight(const std::string& name) const {
    return weights_.find(name) != weights_.end();
}

std::vector<std::string> WeightLoader::get_weight_names() const {
    std::vector<std::string> names;
    names.reserve(weights_.size());
    for (const auto& [name, _] : weights_) {
        names.push_back(name);
    }
    return names;
}

}  // namespace gpuabi
