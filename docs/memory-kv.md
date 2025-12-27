# Memory and KV Cache Contract

This document defines runtime memory pools and the KV cache contract.

## Memory pools

The runtime manages distinct pools:

- Weights: static, read-only, model-owned
- KV cache: paged, mutable, request-owned
- Scratch: transient workspace for kernels
- Host-pinned staging: input and output buffers

## KV cache model

- KV storage is divided into fixed-size pages.
- Each request owns a page table that maps logical token positions to pages.
- Pages are the unit of allocation and eviction.

## Sequence state

Each active sequence has:

- current length
- max length
- page table pointer
- residency state
- priority class

## Residency states

- resident: all KV pages in device memory
- partial: some KV pages resident, others pending
- evicted: no KV pages resident

## Eviction policy

- The runtime uses a policy module (default LRU or clock).
- Eviction occurs at page granularity.
- Pinned sequences cannot be evicted.
- The host can set priority or pinning hints via control commands.

## Observability

The runtime exposes counters and events:

- pages allocated, freed, evicted
- eviction latency
- residency ratio
- per-request stalls due to KV pressure

## Invariants

- Page size is fixed per model and part of the ModelSpec (not per shape class).
- Page size must be a power of 2, with a minimum of 16 tokens.
- Page table memory is runtime-owned and device-resident.
- KV allocation is deterministic for a given request and shape class.

## Cross-Vendor Requirements

Memory alignment for vendor compatibility:

| Allocation | Alignment |
|------------|-----------|
| KV page | 256 bytes |
| Page table | 16 bytes |
| Scratch buffer | 256 bytes |

These alignments satisfy both CUDA and ROCm requirements.

See [hardware-abstraction.md](hardware-abstraction.md) for full alignment specifications.

## Vendor-Specific Memory Considerations

### High-Bandwidth Memory (HBM)

| Vendor | GPU | HBM Type | Bandwidth | Capacity |
|--------|-----|----------|-----------|----------|
| NVIDIA | A100 | HBM2e | 2.0 TB/s | 80 GB |
| NVIDIA | H100 | HBM3 | 3.35 TB/s | 80 GB |
| AMD | MI250X | HBM2e | 3.2 TB/s | 128 GB |
| AMD | MI300X | HBM3 | 5.3 TB/s | 192 GB |

KV cache sizing should account for available HBM capacity.

### Memory Allocation Strategy

```c
// KV cache pool sizing
size_t kv_cache_size = device_memory_size * KV_CACHE_FRACTION;  // e.g., 0.8
size_t weights_size = model_spec.total_weight_bytes;
size_t scratch_size = max_batch_size * scratch_per_request;

// Validation
assert(weights_size + kv_cache_size + scratch_size <= device_memory_size);
```

### NUMA Considerations (Multi-GPU)

On multi-GPU systems, memory access patterns matter:

| Topology | NVIDIA | AMD |
|----------|--------|-----|
| Local access | Fast (HBM) | Fast (HBM) |
| Peer access | NVLink (fast) | Infinity Fabric (fast) |
| CPU fallback | PCIe (slow) | PCIe (slow) |

For tensor parallel, ensure KV cache pages are allocated on the GPU that will access them.
