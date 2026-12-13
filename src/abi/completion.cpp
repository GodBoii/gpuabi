#include "gpuabi/abi.h"

namespace gpuabi {

// Completion helpers

size_t get_completion_size(CompletionType type) {
    switch (type) {
        case CompletionType::REQUEST:
            return sizeof(CompletionHeader) + sizeof(CompletionDesc);
        case CompletionType::STREAM:
            return sizeof(CompletionHeader) + sizeof(StreamingCompletionDesc);
        case CompletionType::ALLOC_BUFFER:
            return sizeof(CompletionHeader) + sizeof(AllocBufferCompletion);
        default:
            return sizeof(CompletionHeader);
    }
}

}  // namespace gpuabi
