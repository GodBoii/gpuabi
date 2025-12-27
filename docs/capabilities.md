# Capabilities and Limits

This document defines capability bits, runtime limits, and the negotiation protocol between host and device.

## Overview

The ABI uses capability bits and limits arrays to communicate optional features and resource constraints. This enables:
- Forward compatibility (new features don't break old hosts)
- Runtime feature detection
- Resource planning before request submission

## Capability Bits

Capabilities are advertised in `AbiHeader.caps` as a 32-bit bitmask.

### Defined Capabilities

```c
// Core capabilities (bits 0-7)
#define CAP_STREAMING           (1 << 0)   // Streaming token output supported
#define CAP_LOGPROBS            (1 << 1)   // Log probabilities available
#define CAP_STOP_SEQUENCES      (1 << 2)   // Stop sequence detection on device

// Quantization (bits 8-11)
#define CAP_QUANT_INT8          (1 << 8)   // INT8 weight quantization
#define CAP_QUANT_INT4          (1 << 9)   // INT4 weight quantization
#define CAP_QUANT_FP8           (1 << 10)  // FP8 weight quantization

// Parallelism (bits 12-15)
#define CAP_TENSOR_PARALLEL     (1 << 12)  // Multi-GPU tensor parallelism
#define CAP_PIPELINE_PARALLEL   (1 << 13)  // Multi-GPU pipeline parallelism

// Advanced features (bits 16-23)
#define CAP_SPECULATIVE         (1 << 16)  // Speculative decoding
#define CAP_HOT_RELOAD          (1 << 17)  // In-band model loading/reloading
#define CAP_ZERO_COPY           (1 << 18)  // Zero-copy input buffers
#define CAP_PREFIX_CACHING      (1 << 19)  // Prefix/prompt caching

// Reserved (bits 24-31)
// Reserved for future use
```

### Capability Dependencies

Some capabilities imply or require others:

| Capability | Requires |
|------------|----------|
| CAP_SPECULATIVE | - |
| CAP_PIPELINE_PARALLEL | CAP_TENSOR_PARALLEL |
| CAP_ZERO_COPY | - |

## Limits Array

Runtime limits are communicated in `AbiHeader.limits[8]`:

```c
struct AbiHeader {
  // ...
  uint32_t limits[8];
};
```

### Limit Definitions

| Index | Name | Description |
|-------|------|-------------|
| 0 | max_h2d_queue_size | Maximum entries in host-to-device command ring |
| 1 | max_d2h_queue_size | Maximum entries in device-to-host completion ring |
| 2 | max_models | Maximum simultaneously loaded models |
| 3 | max_requests | Maximum in-flight requests |
| 4 | max_shape_classes | Maximum shape classes per model |
| 5 | max_kv_pages | Total KV cache pages available |
| 6 | max_batch_size | Maximum batch size for decode |
| 7 | max_seq_len | Maximum sequence length supported |

### Limit Semantics

- Limits are static for a runtime instance
- Exceeding limits results in QUEUE_FULL or OOM status
- Host should read limits before submitting requests
- Value of 0 means "unlimited" (use with caution)

## Negotiation Protocol

### Initialization Sequence

1. Host maps shared control block
2. Host reads `AbiHeader.magic` to verify ABI
3. Host reads `AbiHeader.major` and `AbiHeader.minor`
4. If major version mismatch: abort
5. Host reads `AbiHeader.caps` to discover features
6. Host reads `AbiHeader.limits` to learn constraints
7. Host proceeds with supported feature subset

### Version Compatibility

```
Host major == Device major: Compatible
Host major != Device major: Incompatible, abort

Host minor <= Device minor: Full compatibility
Host minor >  Device minor: Host must not use features from newer minor
```

### Feature Usage Rules

1. Host must not use features not advertised in caps
2. Host must not exceed values in limits
3. Runtime may reject requests that require unavailable capabilities
4. Runtime returns `UNSUPPORTED_FEATURE` status for capability violations

## Capability Queries

### At Initialization

```c
uint32_t caps = header->caps;
bool can_stream = (caps & CAP_STREAMING) != 0;
bool can_speculate = (caps & CAP_SPECULATIVE) != 0;
```

### Per-Request Validation

Some capabilities affect request descriptor fields:

| Field/Flag | Required Capability |
|------------|---------------------|
| REQUEST_FLAG_STREAMING in RequestDesc.flags | CAP_STREAMING |
| REQUEST_FLAG_LOGPROBS in RequestDesc.flags | CAP_LOGPROBS |

Note: Speculative decoding configuration is per-model (in Plan), not per-request.

## Runtime Capability Reporting

The runtime sets capability bits based on:
- Hardware capabilities (GPU compute capability, memory)
- Loaded kernel pack features
- Configuration flags

Capabilities are fixed for the lifetime of a runtime instance.

## Example

```c
// Host initialization
AbiHeader* header = map_control_block();

// Version check
if (header->magic != ABI_MAGIC || header->major != EXPECTED_MAJOR) {
  abort("ABI mismatch");
}

// Feature detection
uint32_t caps = header->caps;
bool streaming_available = (caps & CAP_STREAMING) != 0;

// Limit check
uint32_t max_batch = header->limits[6];
if (desired_batch_size > max_batch) {
  desired_batch_size = max_batch;
}

// Proceed with known capabilities and limits
```

## Extending Capabilities

New capabilities are added by:
1. Allocating a new bit position
2. Documenting the capability semantics
3. Incrementing the minor ABI version
4. Updating kernel packs to advertise the capability

Existing hosts continue to work (they ignore unknown capability bits).
