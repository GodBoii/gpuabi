#include "gpuabi/scheduler.h"

#include <algorithm>
#include <chrono>

namespace gpuabi {

Scheduler::Scheduler(const SchedulerConfig& config)
    : config_(config), pages_(config.max_kv_pages) {}

Scheduler::~Scheduler() = default;

Status Scheduler::add_request(const RequestDesc& desc, const std::vector<uint32_t>& tokens,
                              uint64_t* request_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Check capacity
    if (requests_.size() >= config_.max_batch_size * 4) {
        return Status::QUEUE_FULL;
    }

    // Create request context
    auto ctx = std::make_unique<RequestContext>();
    ctx->request_id = next_request_id_++;
    ctx->model_id = desc.model_id;
    ctx->state = RequestState::PENDING;
    ctx->input_tokens = tokens;
    ctx->input_len = static_cast<uint32_t>(tokens.size());
    ctx->output_len = 0;
    ctx->max_output_len = desc.max_new_tokens;
    ctx->kv_position = 0;

    ctx->temperature = desc.temperature;
    ctx->top_p = desc.top_p;
    ctx->top_k = desc.top_k;
    ctx->streaming_enabled = (desc.flags & REQUEST_FLAG_STREAMING) != 0;
    ctx->tokens_streamed = 0;

    auto now = std::chrono::steady_clock::now();
    ctx->submit_time_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    ctx->start_time_ns = 0;
    ctx->first_token_time_ns = 0;
    ctx->complete_time_ns = 0;

    // Select shape class
    ctx->shape_class_id = select_shape_class(ctx.get());

    uint64_t id = ctx->request_id;
    pending_queue_.push(id);
    requests_[id] = std::move(ctx);

    if (request_id) {
        *request_id = id;
    }

    return Status::OK;
}

Status Scheduler::cancel_request(uint64_t request_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        return Status::INVALID_REQUEST;
    }

    auto* ctx = it->second.get();
    if (ctx->state == RequestState::COMPLETED || ctx->state == RequestState::CANCELLED ||
        ctx->state == RequestState::FAILED) {
        return Status::INVALID_STATE;
    }

    complete_request(ctx, Status::CANCELLED);
    return Status::OK;
}

Status Scheduler::get_request_state(uint64_t request_id, RequestState* state) const {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = requests_.find(request_id);
    if (it == requests_.end()) {
        return Status::INVALID_REQUEST;
    }

    *state = it->second->state;
    return Status::OK;
}

Batch Scheduler::schedule_batch() {
    std::lock_guard<std::mutex> lock(mutex_);

    Batch batch;
    batch.total_prefill_tokens = 0;
    batch.total_decode_tokens = 0;
    batch.max_seq_len = 0;

    // First, add decode requests (they have priority for latency)
    for (uint64_t id : running_requests_) {
        auto it = requests_.find(id);
        if (it == requests_.end()) continue;

        auto* ctx = it->second.get();
        if (ctx->state != RequestState::DECODING) continue;

        if (batch.decode_requests.size() >= config_.max_decode_batch) break;

        batch.decode_requests.push_back(ctx);
        batch.total_decode_tokens += 1;  // One token per decode step
        batch.max_seq_len = std::max(batch.max_seq_len, ctx->input_len + ctx->output_len);
    }

    // Then, add prefill requests if we have capacity
    while (!pending_queue_.empty() && batch.prefill_requests.size() < config_.max_prefill_batch &&
           batch.total_prefill_tokens < config_.max_prefill_tokens) {
        uint64_t id = pending_queue_.front();

        auto it = requests_.find(id);
        if (it == requests_.end()) {
            pending_queue_.pop();
            continue;
        }

        auto* ctx = it->second.get();
        if (ctx->state != RequestState::PENDING) {
            pending_queue_.pop();
            continue;
        }

        // Check if we can fit this request's prefill
        uint32_t prefill_len = ctx->input_len;
        if (config_.enable_chunked_prefill && prefill_len > config_.prefill_chunk_size) {
            prefill_len = config_.prefill_chunk_size;
        }

        if (batch.total_prefill_tokens + prefill_len > config_.max_prefill_tokens) {
            break;  // Can't fit, try next iteration
        }

        // Allocate KV pages
        uint32_t pages_needed = (ctx->input_len + ctx->max_output_len + config_.kv_page_size - 1) /
                                config_.kv_page_size;
        if (allocate_kv_pages(ctx, pages_needed) != Status::OK) {
            break;  // No memory, wait
        }

        pending_queue_.pop();
        ctx->state = RequestState::PREFILLING;

        auto now = std::chrono::steady_clock::now();
        ctx->start_time_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();

        batch.prefill_requests.push_back(ctx);
        batch.total_prefill_tokens += prefill_len;
        batch.max_seq_len = std::max(batch.max_seq_len, ctx->input_len);
    }

    return batch;
}

void Scheduler::complete_batch(const Batch& batch, const std::vector<uint32_t>& new_tokens) {
    std::lock_guard<std::mutex> lock(mutex_);

    size_t token_idx = 0;

    // Process prefill completions
    for (auto* ctx : batch.prefill_requests) {
        // Prefill completed, transition to decode
        ctx->state = RequestState::DECODING;
        ctx->kv_position = ctx->input_len;

        // Add to running requests
        running_requests_.push_back(ctx->request_id);
    }

    // Process decode completions
    for (auto* ctx : batch.decode_requests) {
        if (token_idx >= new_tokens.size()) break;

        uint32_t new_token = new_tokens[token_idx++];
        advance_request(ctx, new_token);
    }

    // Clean up completed requests from running list
    running_requests_.erase(std::remove_if(running_requests_.begin(), running_requests_.end(),
                                           [this](uint64_t id) {
                                               auto it = requests_.find(id);
                                               if (it == requests_.end()) return true;
                                               return it->second->state != RequestState::DECODING;
                                           }),
                            running_requests_.end());
}

Status Scheduler::allocate_kv_pages(RequestContext* request, uint32_t num_pages) {
    // Check if we need to evict
    if (pages_allocated_ + num_pages > config_.max_kv_pages) {
        if (config_.preemption_enabled) {
            // Try to evict LRU requests to free pages
            uint32_t freed = evict_lru_requests(num_pages);
            if (freed < num_pages) {
                return Status::OUT_OF_MEMORY;
            }
        } else {
            return Status::OUT_OF_MEMORY;
        }
    }

    auto now = std::chrono::steady_clock::now();
    uint64_t now_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();

    request->kv_page_ids.clear();
    for (uint32_t i = 0; i < config_.max_kv_pages && request->kv_page_ids.size() < num_pages; i++) {
        if (!pages_[i].used) {
            pages_[i].used = true;
            pages_[i].owner_request_id = request->request_id;
            pages_[i].last_access_ns = now_ns;
            request->kv_page_ids.push_back(i);
            pages_allocated_++;
        }
    }

    if (request->kv_page_ids.size() < num_pages) {
        // Rollback
        free_kv_pages(request);
        return Status::OUT_OF_MEMORY;
    }

    // Update request access time
    request_last_access_[request->request_id] = now_ns;

    return Status::OK;
}

void Scheduler::free_kv_pages(RequestContext* request) {
    for (uint32_t page_id : request->kv_page_ids) {
        if (page_id < config_.max_kv_pages) {
            pages_[page_id].used = false;
            pages_[page_id].owner_request_id = 0;
            pages_[page_id].last_access_ns = 0;
            pages_allocated_--;
        }
    }
    request->kv_page_ids.clear();

    // Remove from LRU tracking
    request_last_access_.erase(request->request_id);
}

void Scheduler::touch_request(RequestContext* request) {
    auto now = std::chrono::steady_clock::now();
    uint64_t now_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();

    request_last_access_[request->request_id] = now_ns;

    // Update page access times
    for (uint32_t page_id : request->kv_page_ids) {
        if (page_id < config_.max_kv_pages) {
            pages_[page_id].last_access_ns = now_ns;
        }
    }
}

RequestContext* Scheduler::find_lru_candidate() const {
    uint64_t oldest_time = UINT64_MAX;
    RequestContext* candidate = nullptr;

    for (const auto& [id, ctx] : requests_) {
        // Only evict running (decoding) requests, not pending or prefilling
        if (ctx->state != RequestState::DECODING) continue;
        if (ctx->kv_page_ids.empty()) continue;

        auto access_it = request_last_access_.find(id);
        if (access_it == request_last_access_.end()) continue;

        if (access_it->second < oldest_time) {
            oldest_time = access_it->second;
            candidate = ctx.get();
        }
    }

    return candidate;
}

uint32_t Scheduler::evict_lru_requests(uint32_t pages_needed) {
    uint32_t pages_freed = 0;
    uint32_t target = std::max(pages_needed, config_.min_evict_pages);

    while (pages_freed < target) {
        RequestContext* victim = find_lru_candidate();
        if (!victim) break;

        // Mark as failed due to eviction
        uint32_t victim_pages = static_cast<uint32_t>(victim->kv_page_ids.size());
        complete_request(victim, Status::OUT_OF_MEMORY);
        requests_evicted_++;

        pages_freed += victim_pages;

        // Remove from running requests
        running_requests_.erase(
            std::remove(running_requests_.begin(), running_requests_.end(), victim->request_id),
            running_requests_.end());
    }

    return pages_freed;
}

bool Scheduler::has_streaming_tokens() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !streaming_queue_.empty();
}

std::vector<StreamingCompletionDesc> Scheduler::get_streaming_tokens() {
    std::lock_guard<std::mutex> lock(mutex_);

    std::vector<StreamingCompletionDesc> result;
    while (!streaming_queue_.empty()) {
        result.push_back(streaming_queue_.front());
        streaming_queue_.pop();
    }
    return result;
}

bool Scheduler::has_completions() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return !completion_queue_.empty();
}

std::vector<CompletionDesc> Scheduler::get_completions() {
    std::lock_guard<std::mutex> lock(mutex_);

    std::vector<CompletionDesc> result;
    while (!completion_queue_.empty()) {
        result.push_back(completion_queue_.front());
        completion_queue_.pop();
    }
    return result;
}

Scheduler::Stats Scheduler::get_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);

    Stats stats;
    stats.requests_pending = pending_queue_.size();
    stats.requests_running = running_requests_.size();
    stats.requests_completed = requests_completed_;
    stats.requests_evicted = requests_evicted_;
    stats.kv_pages_used = pages_allocated_;
    stats.kv_pages_free = config_.max_kv_pages - pages_allocated_;
    return stats;
}

void Scheduler::advance_request(RequestContext* request, uint32_t new_token) {
    request->output_tokens.push_back(new_token);
    request->output_len++;
    request->kv_position++;

    // Update LRU timestamp
    touch_request(request);

    // Record first token time
    if (request->output_len == 1) {
        auto now = std::chrono::steady_clock::now();
        request->first_token_time_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    }

    // Stream token if enabled
    if (request->streaming_enabled) {
        StreamingCompletionDesc token;
        token.request_id = request->request_id;
        token.status = STREAM_STATUS_STREAMING;
        token.token_index = request->tokens_streamed++;
        token.token_id = new_token;
        token.logprob = 0.0f;  // TODO: Get actual logprob
        token.flags = STREAM_FLAG_HAS_LOGPROB;

        streaming_queue_.push(token);
    }

    // Check for completion
    // TODO: Check for EOS token as well
    if (request->output_len >= request->max_output_len) {
        complete_request(request, Status::OK);
    }
}

void Scheduler::complete_request(RequestContext* request, Status status) {
    request->state = (status == Status::OK)          ? RequestState::COMPLETED
                     : (status == Status::CANCELLED) ? RequestState::CANCELLED
                                                     : RequestState::FAILED;

    auto now = std::chrono::steady_clock::now();
    request->complete_time_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();

    // Emit final streaming token if streaming
    if (request->streaming_enabled) {
        StreamingCompletionDesc token;
        token.request_id = request->request_id;
        token.status = (status == Status::OK)          ? STREAM_STATUS_COMPLETE
                       : (status == Status::CANCELLED) ? STREAM_STATUS_CANCELLED
                                                       : STREAM_STATUS_ERROR;
        token.token_index = request->tokens_streamed;
        token.token_id = 0;
        token.logprob = 0.0f;
        token.flags = STREAM_FLAG_FINAL;

        streaming_queue_.push(token);
    }

    // Emit completion
    CompletionDesc comp;
    comp.request_id = request->request_id;
    comp.status = static_cast<uint32_t>(status);
    comp.tokens_generated = request->output_len;
    comp.output_tokens_handle = 0;  // TODO: Return actual handle
    comp.output_logprobs_handle = 0;

    completion_queue_.push(comp);
    requests_completed_++;

    // Free resources
    free_kv_pages(request);
}

uint32_t Scheduler::select_shape_class(const RequestContext* request) const {
    // Simple selection based on input length
    uint32_t total_len = request->input_len + request->max_output_len;

    if (total_len <= 512) return 0;
    if (total_len <= 2048) return 1;
    return 2;
}

bool Scheduler::can_add_to_batch(const Batch& batch, const RequestContext* request) const {
    // Check batch size
    if (batch.size() >= config_.max_batch_size) return false;

    // Check prefill token budget
    if (request->state == RequestState::PENDING) {
        if (batch.prefill_requests.size() >= config_.max_prefill_batch) return false;
        if (batch.total_prefill_tokens + request->input_len > config_.max_prefill_tokens) {
            return false;
        }
    }

    // Check decode budget
    if (request->state == RequestState::DECODING) {
        if (batch.decode_requests.size() >= config_.max_decode_batch) return false;
    }

    return true;
}

}  // namespace gpuabi
