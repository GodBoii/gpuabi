// Simple benchmarking framework for gpuabi
// Runs without requiring Google Benchmark

#include "gpuabi/runtime.h"
#include "gpuabi/scheduler.h"
#include "gpuabi/adapter.h"
#include <chrono>
#include <iostream>
#include <vector>
#include <thread>
#include <iomanip>
#include <cmath>

using namespace gpuabi;

// ============================================================================
// Utility Functions
// ============================================================================

struct BenchmarkResult {
    std::string name;
    double mean_ms;
    double stddev_ms;
    double min_ms;
    double max_ms;
    size_t iterations;
};

template<typename Func>
BenchmarkResult run_benchmark(const std::string& name, size_t iterations, Func&& fn) {
    std::vector<double> times;
    times.reserve(iterations);

    // Warmup
    for (size_t i = 0; i < std::min(size_t(5), iterations / 10 + 1); i++) {
        fn();
    }

    // Actual runs
    for (size_t i = 0; i < iterations; i++) {
        auto start = std::chrono::high_resolution_clock::now();
        fn();
        auto end = std::chrono::high_resolution_clock::now();

        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        times.push_back(ms);
    }

    // Compute statistics
    double sum = 0;
    double min_val = times[0];
    double max_val = times[0];

    for (double t : times) {
        sum += t;
        min_val = std::min(min_val, t);
        max_val = std::max(max_val, t);
    }

    double mean = sum / times.size();

    double var_sum = 0;
    for (double t : times) {
        var_sum += (t - mean) * (t - mean);
    }
    double stddev = std::sqrt(var_sum / times.size());

    return {name, mean, stddev, min_val, max_val, iterations};
}

void print_result(const BenchmarkResult& r) {
    std::cout << std::left << std::setw(40) << r.name
              << std::right << std::setw(10) << std::fixed << std::setprecision(3) << r.mean_ms << " ms"
              << " +/- " << std::setw(8) << r.stddev_ms << " ms"
              << " [" << std::setw(8) << r.min_ms << " - " << std::setw(8) << r.max_ms << "]"
              << " (" << r.iterations << " iters)"
              << std::endl;
}

// ============================================================================
// Latency Benchmarks
// ============================================================================

void benchmark_request_enqueue() {
    auto runtime = create_runtime();

    RuntimeConfig config;
    config.max_batch_size = 64;
    config.max_seq_len = 4096;
    config.kv_cache_pages = 2048;

    runtime->initialize(config);
    runtime->start();

    auto result = run_benchmark("Request enqueue latency", 1000, [&]() {
        RequestDesc request = {};
        request.model_id = 0;
        request.max_new_tokens = 10;
        request.flags = 0;

        uint64_t request_id;
        runtime->enqueue_request(request, &request_id);
    });

    runtime->stop();
    print_result(result);
}

void benchmark_streaming_poll() {
    auto runtime = create_runtime();

    RuntimeConfig config;
    config.max_batch_size = 64;
    config.max_seq_len = 4096;

    runtime->initialize(config);
    runtime->start();

    // Submit a streaming request
    RequestDesc request = {};
    request.model_id = 0;
    request.max_new_tokens = 100;
    request.flags = REQUEST_FLAG_STREAMING;

    uint64_t request_id;
    runtime->enqueue_request(request, &request_id);

    // Benchmark polling
    auto result = run_benchmark("Streaming poll latency", 10000, [&]() {
        StreamingCompletionDesc token;
        bool has_token;
        runtime->poll_streaming(&token, &has_token);
    });

    runtime->stop();
    print_result(result);
}

void benchmark_batch_scheduling() {
    SchedulerConfig config;
    config.max_batch_size = 64;
    config.max_prefill_batch = 8;
    config.max_prefill_tokens = 8192;
    config.max_decode_batch = 256;
    config.max_kv_pages = 4096;

    Scheduler scheduler(config);

    // Add some requests first
    for (int i = 0; i < 16; i++) {
        RequestDesc desc = {};
        desc.max_new_tokens = 50;
        std::vector<uint32_t> tokens(100, 1);

        uint64_t id;
        scheduler.add_request(desc, tokens, &id);
    }

    // Run prefill
    for (int i = 0; i < 16; i++) {
        Batch batch = scheduler.schedule_batch();
        if (batch.is_empty()) break;
        scheduler.complete_batch(batch, {});
    }

    // Benchmark decode scheduling
    auto result = run_benchmark("Batch scheduling (16 decode)", 1000, [&]() {
        Batch batch = scheduler.schedule_batch();
        std::vector<uint32_t> tokens(batch.decode_requests.size(), 100);
        scheduler.complete_batch(batch, tokens);
    });

    print_result(result);
}

void benchmark_tokenization() {
    auto adapter = AdapterRegistry::instance().create_adapter("llama");
    if (!adapter) {
        std::cerr << "Failed to create LLaMA adapter" << std::endl;
        return;
    }
    adapter->load("");

    std::string text = "The quick brown fox jumps over the lazy dog. "
                       "This is a sample text for benchmarking tokenization performance.";

    auto result = run_benchmark("Tokenization (placeholder)", 10000, [&]() {
        std::vector<uint32_t> tokens;
        adapter->tokenize(text, &tokens);
    });

    print_result(result);
}

// ============================================================================
// Memory Pressure Benchmarks
// ============================================================================

void benchmark_kv_allocation() {
    SchedulerConfig config;
    config.max_batch_size = 64;
    config.max_kv_pages = 4096;
    config.kv_page_size = 16;
    config.preemption_enabled = false;

    Scheduler scheduler(config);

    auto result = run_benchmark("KV page allocation (8 pages)", 10000, [&]() {
        // Add request and schedule to allocate pages
        RequestDesc desc = {};
        desc.max_new_tokens = 50;
        std::vector<uint32_t> tokens(50, 1);

        uint64_t id;
        scheduler.add_request(desc, tokens, &id);

        Batch batch = scheduler.schedule_batch();
        scheduler.complete_batch(batch, {});

        // Complete the request to free pages
        for (int i = 0; i < 55; i++) {
            batch = scheduler.schedule_batch();
            if (batch.decode_requests.empty()) break;
            std::vector<uint32_t> new_tokens(batch.decode_requests.size(), 100);
            scheduler.complete_batch(batch, new_tokens);
        }
    });

    print_result(result);
}

void benchmark_eviction_pressure() {
    SchedulerConfig config;
    config.max_batch_size = 64;
    config.max_kv_pages = 64;  // Very limited
    config.kv_page_size = 16;
    config.preemption_enabled = true;
    config.min_evict_pages = 8;

    Scheduler scheduler(config);

    // Fill with requests
    for (int i = 0; i < 8; i++) {
        RequestDesc desc = {};
        desc.max_new_tokens = 20;
        std::vector<uint32_t> tokens(30, 1);

        uint64_t id;
        scheduler.add_request(desc, tokens, &id);

        Batch batch = scheduler.schedule_batch();
        if (!batch.is_empty()) {
            scheduler.complete_batch(batch, {});
        }
    }

    // Decode a bit
    for (int i = 0; i < 5; i++) {
        Batch batch = scheduler.schedule_batch();
        if (batch.decode_requests.empty()) break;
        std::vector<uint32_t> tokens(batch.decode_requests.size(), 100);
        scheduler.complete_batch(batch, tokens);
    }

    // Benchmark adding requests under pressure
    auto result = run_benchmark("Request add under memory pressure", 100, [&]() {
        RequestDesc desc = {};
        desc.max_new_tokens = 30;
        std::vector<uint32_t> tokens(50, 1);

        uint64_t id;
        scheduler.add_request(desc, tokens, &id);
    });

    print_result(result);

    auto stats = scheduler.get_stats();
    std::cout << "  Evictions triggered: " << stats.requests_evicted << std::endl;
}

void benchmark_concurrent_throughput() {
    auto runtime = create_runtime();

    RuntimeConfig config;
    config.max_batch_size = 32;
    config.max_seq_len = 4096;
    config.max_requests = 256;

    runtime->initialize(config);
    runtime->start();

    const int num_requests = 100;
    auto start = std::chrono::high_resolution_clock::now();

    // Submit all requests
    for (int i = 0; i < num_requests; i++) {
        RequestDesc request = {};
        request.model_id = 0;
        request.max_new_tokens = 10;

        uint64_t id;
        runtime->enqueue_request(request, &id);
    }

    // Wait for all completions
    int completed = 0;
    while (completed < num_requests) {
        CompletionDesc comp;
        bool has_comp;
        runtime->poll_completion(&comp, &has_comp);
        if (has_comp) {
            completed++;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

    auto end = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(end - start).count();

    runtime->stop();

    std::cout << std::left << std::setw(40) << "Throughput test"
              << std::right << std::setw(10) << std::fixed << std::setprecision(3)
              << (num_requests / (total_ms / 1000.0)) << " req/s"
              << " (" << num_requests << " requests in " << total_ms << " ms)"
              << std::endl;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    std::cout << "========================================" << std::endl;
    std::cout << "gpuabi Benchmarks" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << std::endl;

    std::cout << "--- Latency Benchmarks ---" << std::endl;
    benchmark_request_enqueue();
    benchmark_streaming_poll();
    benchmark_batch_scheduling();
    benchmark_tokenization();
    std::cout << std::endl;

    std::cout << "--- Memory Pressure Benchmarks ---" << std::endl;
    benchmark_kv_allocation();
    benchmark_eviction_pressure();
    std::cout << std::endl;

    std::cout << "--- Throughput Benchmarks ---" << std::endl;
    benchmark_concurrent_throughput();
    std::cout << std::endl;

    std::cout << "========================================" << std::endl;
    std::cout << "Benchmark complete" << std::endl;
    std::cout << "========================================" << std::endl;

    return 0;
}
