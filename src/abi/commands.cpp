#include <cstring>

#include "gpuabi/abi.h"

namespace gpuabi {

// Command serialization helpers

size_t get_command_size(CommandType type) {
    switch (type) {
        case CommandType::ENQUEUE_REQUEST:
            return sizeof(uint32_t) + sizeof(RequestDesc);
        case CommandType::CANCEL_REQUEST:
            return sizeof(uint32_t) + sizeof(uint64_t);  // cmd_type + request_id
        case CommandType::UPDATE_POLICY:
            return sizeof(uint32_t) * 3;  // cmd_type + policy_type + value
        case CommandType::SHUTDOWN:
        case CommandType::HEARTBEAT:
            return sizeof(uint32_t);  // just cmd_type (+ optional timestamp for heartbeat)
        case CommandType::ALLOC_BUFFER:
            return sizeof(AllocBufferCmd);
        case CommandType::FREE_BUFFER:
            return sizeof(FreeBufferCmd);
        default:
            return 0;
    }
}

bool validate_command(const void* data, size_t size) {
    if (size < sizeof(uint32_t)) return false;

    uint32_t cmd_type;
    std::memcpy(&cmd_type, data, sizeof(cmd_type));

    size_t expected = get_command_size(static_cast<CommandType>(cmd_type));
    if (expected == 0) return false;

    return size >= expected;
}

}  // namespace gpuabi
