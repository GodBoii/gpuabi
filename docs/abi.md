# Runtime ABI

This document defines the host-device contract. It is intentionally minimal and stable.

See also:
- [capabilities.md](capabilities.md) for capability bits and limits definitions
- [streaming.md](streaming.md) for streaming output protocol
- [memory-protocol.md](memory-protocol.md) for buffer allocation
- [model-loading.md](model-loading.md) for model lifecycle commands

## Versioning and negotiation

- The ABI uses a major/minor version in a shared header.
- Host and device must match major version.
- Capability bits indicate optional features.

Example header (pseudocode):

```c
struct AbiHeader {
  uint32_t magic;        // 'GPAB'
  uint16_t major;
  uint16_t minor;
  uint32_t caps;
  uint32_t limits[8];    // queue sizes, max models, max requests
};
```

## Queues

Two lock-free rings are used:

- H2D command ring: host writes, device reads.
- D2H completion ring: device writes, host reads.

Each ring uses a head/tail index and a doorbell counter.

## Command types

### Core commands (always available)

| Command | Value | Description |
|---------|-------|-------------|
| ENQUEUE_REQUEST | 0x01 | Submit inference request |
| CANCEL_REQUEST | 0x02 | Cancel pending/active request |
| UPDATE_POLICY | 0x03 | Update scheduling policy (see below) |
| SHUTDOWN | 0x04 | Graceful runtime shutdown |
| HEARTBEAT | 0x05 | Liveness check (see below) |

#### UPDATE_POLICY

Updates runtime scheduling policy without restart.

```c
struct UpdatePolicyCmd {
  uint32_t cmd_type;           // CMD_UPDATE_POLICY
  uint32_t policy_type;        // which policy to update
  uint32_t policy_value;       // new value
};

// Policy types
#define POLICY_MAX_BATCH_SIZE      1  // max decode batch size
#define POLICY_PREFILL_PRIORITY    2  // prefill vs decode priority (0-100)
#define POLICY_EVICTION_POLICY     3  // LRU=0, CLOCK=1
#define POLICY_BACKPRESSURE_MODE   4  // STALL=0, DROP=1
```

#### HEARTBEAT

Bidirectional liveness check.

```c
struct HeartbeatCmd {
  uint32_t cmd_type;           // CMD_HEARTBEAT
  uint64_t timestamp;          // host timestamp (optional)
};

struct HeartbeatCompletion {
  uint32_t completion_type;    // COMPLETION_HEARTBEAT
  uint32_t status;             // OK or INTERNAL_ERROR
  uint64_t host_timestamp;     // echoed from command
  uint64_t device_timestamp;   // device-side timestamp
  uint32_t requests_in_flight; // current request count
  uint32_t kv_pages_used;      // current KV usage
};
```

If no heartbeat response within timeout (implementation-defined), host should
assume runtime is stalled and initiate recovery.

### Memory commands (always available)

| Command | Value | Description |
|---------|-------|-------------|
| ALLOC_BUFFER | 0x10 | Allocate staging buffer |
| FREE_BUFFER | 0x11 | Free staging buffer |

### Model commands (requires CAP_HOT_RELOAD)

| Command | Value | Description |
|---------|-------|-------------|
| LOAD_MODEL | 0x20 | Load model into runtime |
| UNLOAD_MODEL | 0x21 | Unload model from runtime |
| RELOAD_PLAN | 0x22 | Update plans for loaded model |

### Query commands

| Command | Value | Description |
|---------|-------|-------------|
| QUERY_SHAPE_CLASSES | 0x30 | List shape classes for a model |

## Request descriptor

```c
struct RequestDesc {
  uint64_t request_id;
  uint32_t model_id;
  uint32_t plan_id;
  uint32_t input_len;
  uint32_t max_new_tokens;
  uint32_t shape_class_id;
  uint32_t flags;                   // REQUEST_FLAG_* bits
  uint32_t sampling_flags;
  float temperature;
  float top_p;
  uint32_t top_k;
  uint32_t stream_buffer_size;      // tokens to buffer for streaming (0 = default)
  uint64_t input_tokens_handle;
  uint64_t output_tokens_handle;    // optional if streaming-only
  uint64_t output_logprobs_handle;  // optional
};

// Request flags
#define REQUEST_FLAG_STREAMING    (1 << 0)  // enable streaming output
#define REQUEST_FLAG_LOGPROBS     (1 << 1)  // request log probabilities
```

All handles are opaque to the host and refer to runtime-managed memory.
See [memory-protocol.md](memory-protocol.md) for handle allocation.

## Completion descriptors

All completions in the D2H ring start with a common header:

```c
struct CompletionHeader {
  uint32_t completion_type;    // COMPLETION_* value
  uint32_t size;               // total size of this completion in bytes
};

// Completion types
#define COMPLETION_REQUEST       0x01  // CompletionDesc (batch request done)
#define COMPLETION_STREAM        0x02  // StreamingCompletionDesc (streaming token)
#define COMPLETION_ALLOC_BUFFER  0x10  // AllocBufferCompletion
#define COMPLETION_LOAD_MODEL    0x20  // LoadModelCompletion
#define COMPLETION_UNLOAD_MODEL  0x21  // UnloadModelCompletion
#define COMPLETION_HEARTBEAT     0x05  // HeartbeatCompletion
#define COMPLETION_SHAPE_CLASSES 0x30  // QueryShapeClassesCompletion
```

### Batch completion (non-streaming requests)

```c
struct CompletionDesc {
  uint64_t request_id;
  uint32_t status;
  uint32_t tokens_emitted;
  uint64_t output_tokens_handle;
  uint64_t output_logprobs_handle;
};
```

### Streaming completion (streaming requests)

```c
struct StreamingCompletionDesc {
  uint64_t request_id;
  uint32_t status;             // STREAM_TOKEN, STREAM_COMPLETE, STREAM_ERROR
  uint32_t token_index;        // 0-based position in sequence
  uint32_t token_id;           // generated token
  float    logprob;            // log probability (if requested)
  uint32_t flags;              // STREAM_FLAG_* bits
  uint32_t reserved;
};

// Stream status codes
#define STREAM_TOKEN         0  // normal token
#define STREAM_COMPLETE      1  // final token, generation done
#define STREAM_ERROR         2  // error, stream terminated
#define STREAM_CANCELLED     3  // request cancelled
#define STREAM_BACKPRESSURE  4  // host too slow

// Stream flags
#define STREAM_FLAG_FINAL       (1 << 0)  // last token
#define STREAM_FLAG_HAS_LOGPROB (1 << 1)  // logprob field valid
#define STREAM_FLAG_EOS         (1 << 2)  // end-of-sequence token
#define STREAM_FLAG_STOP        (1 << 3)  // stop sequence detected
```

See [streaming.md](streaming.md) for full streaming protocol.

## Status codes

| Status | Value | Description |
|--------|-------|-------------|
| OK | 0 | Success |
| QUEUE_FULL | 1 | H2D or D2H queue is full |
| UNSUPPORTED_SHAPE | 2 | Request doesn't fit any shape class |
| OOM | 3 | Out of memory (device or staging) |
| CANCELLED | 4 | Request was cancelled |
| INTERNAL_ERROR | 5 | Runtime internal error |
| MODEL_NOT_READY | 6 | Model is LOADING, DRAINING, or UNLOADED |
| INVALID_MODEL | 7 | Unknown model_id |
| INVALID_PLAN | 8 | Unknown plan_id |
| INVALID_BUFFER | 9 | Invalid buffer handle |
| UNSUPPORTED_FEATURE | 10 | Required capability not available |
| LIMIT_EXCEEDED | 11 | Runtime limit exceeded |
| INVALID_SPEC | 12 | ModelSpec validation failed |
| MODEL_EXISTS | 13 | model_id already in use (for LOAD_MODEL without REPLACE) |
| INVALID_SIZE | 14 | Buffer size invalid or too large |
| INVALID_TYPE | 15 | Unknown buffer type or command type |

## Limits

The `AbiHeader.limits[8]` array defines runtime constraints:

| Index | Name | Description |
|-------|------|-------------|
| 0 | max_h2d_queue_size | Maximum H2D command ring entries |
| 1 | max_d2h_queue_size | Maximum D2H completion ring entries |
| 2 | max_models | Maximum simultaneously loaded models |
| 3 | max_requests | Maximum in-flight requests |
| 4 | max_shape_classes | Maximum shape classes per model |
| 5 | max_kv_pages | Total KV cache pages |
| 6 | max_batch_size | Maximum decode batch size |
| 7 | max_seq_len | Maximum sequence length |

See [capabilities.md](capabilities.md) for capability bit definitions.

## Invariants

- Host never writes device-only memory.
- Device never writes host-only memory.
- Queue entries are fixed-size and aligned.
- Command processing is ordered, but execution may complete out of order.
- Major version mismatch is fatal; minor version differences are forward-compatible.
