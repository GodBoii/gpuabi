# Memory Protocol

This document defines how memory handles are allocated and how data moves between host and device.

## Overview

The gpuabi runtime uses opaque handles for all host-device data transfer. The host never directly accesses device memory; instead, it writes to staging buffers and the runtime manages the actual transfers.

## Handle Types

```c
typedef uint64_t BufferHandle;

#define HANDLE_TYPE_MASK      0xF000000000000000ULL
#define HANDLE_TYPE_INPUT     0x1000000000000000ULL
#define HANDLE_TYPE_OUTPUT    0x2000000000000000ULL
#define HANDLE_TYPE_LOGPROB   0x3000000000000000ULL
#define HANDLE_TYPE_STAGING   0x4000000000000000ULL
```

| Handle Type | Direction | Description |
|-------------|-----------|-------------|
| INPUT | Host → Device | Input token IDs |
| OUTPUT | Device → Host | Generated token IDs |
| LOGPROB | Device → Host | Log probabilities |
| STAGING | Bidirectional | General-purpose staging buffer |

## Buffer Allocation

### ALLOC_BUFFER Command

Host requests a buffer via the H2D command ring:

```c
struct AllocBufferCmd {
  uint32_t cmd_type;         // CMD_ALLOC_BUFFER
  uint32_t buffer_type;      // INPUT, OUTPUT, LOGPROB, STAGING
  uint32_t size_bytes;       // requested size
  uint32_t alignment;        // required alignment (0 = default)
  uint64_t user_tag;         // opaque tag returned in completion
};
```

### Allocation Completion

Runtime responds via D2H completion ring:

```c
struct AllocBufferCompletion {
  uint32_t completion_type;  // COMPLETION_ALLOC_BUFFER
  uint32_t status;           // OK, OOM, INVALID_SIZE
  uint64_t user_tag;         // from request
  BufferHandle handle;       // allocated handle (if OK)
  void* staging_ptr;         // host-accessible pointer (if OK)
  uint32_t actual_size;      // may be >= requested
};
```

### Allocation Semantics

1. Host sends ALLOC_BUFFER command
2. Runtime allocates device memory and host-pinned staging buffer
3. Runtime returns handle and staging pointer
4. Host writes data to staging pointer
5. Host includes handle in RequestDesc
6. Runtime transfers staging → device when processing request

## Buffer Lifecycle

```
ALLOC_BUFFER → Handle created
    │
    ▼
Host writes to staging_ptr
    │
    ▼
Handle used in RequestDesc
    │
    ▼
Runtime transfers staging → device (input)
    │
    ▼
Request processing
    │
    ▼
Runtime transfers device → staging (output)
    │
    ▼
Host reads from staging_ptr
    │
    ▼
FREE_BUFFER or implicit free on request completion
```

## FREE_BUFFER Command

```c
struct FreeBufferCmd {
  uint32_t cmd_type;         // CMD_FREE_BUFFER
  BufferHandle handle;       // handle to free
};
```

Buffers are also freed implicitly when:
- The associated request completes
- The runtime shuts down

## Data Transfer Protocol

### Input Transfer (Host → Device)

```
1. Host: allocate input buffer
2. Host: write token IDs to staging_ptr
3. Host: enqueue request with input_tokens_handle
4. Runtime: detect input buffer in request
5. Runtime: memcpy staging → device (async)
6. Runtime: process request after transfer completes
```

### Output Transfer (Device → Host)

```
1. Runtime: generate tokens to device buffer
2. Runtime: memcpy device → staging (async)
3. Runtime: emit completion with output_tokens_handle
4. Host: read tokens from staging_ptr
5. Host: free buffer (or let it auto-free)
```

## Staging Buffer Management

### Staging Pool

The runtime maintains a pool of host-pinned staging buffers:

```c
struct StagingPool {
  void* base_ptr;            // pinned memory base
  size_t total_size;         // from ABI limits
  uint32_t page_size;        // allocation granularity (4KB default)
  Bitmap allocation_map;     // which pages are in use
};
```

### Allocation Strategy

- Small buffers (< 64KB): Sub-allocated from pool
- Large buffers (>= 64KB): Dedicated pinned allocation
- Pool exhaustion: ALLOC_BUFFER returns OOM

## Zero-Copy Path (Optional)

When `CAP_ZERO_COPY` is advertised, the host can use zero-copy buffers:

```c
struct AllocBufferCmd {
  // ...
  uint32_t flags;            // FLAG_ZERO_COPY
};
```

Zero-copy buffers:
- Directly mapped to device address space
- No explicit staging → device transfer
- Higher latency per access, lower total latency for single-use
- Useful for very large prompts

## Memory Limits

Relevant limits from `AbiHeader.limits[]`:

| Limit | Index | Description |
|-------|-------|-------------|
| max_staging_bytes | (computed) | limits[3] * max_input_size |
| max_kv_pages | 5 | Total KV cache pages |

Host should check limits before allocating large buffers.

## Error Handling

### Allocation Errors

| Status | Cause | Recovery |
|--------|-------|----------|
| OOM | Insufficient memory | Wait for requests to complete, retry |
| INVALID_SIZE | Size too large | Use smaller buffer |
| INVALID_TYPE | Unknown buffer type | Check ABI version |

### Transfer Errors

Transfer errors are reported as request failures:

| Status | Cause |
|--------|-------|
| INTERNAL_ERROR | DMA failure |
| INVALID_BUFFER | Handle freed before transfer |

## Buffer Reuse

Handles can be reused across requests:

```c
// Allocate once
BufferHandle input = alloc_buffer(INPUT, max_prompt_size);

// Reuse for multiple requests
for each request:
  write_to_staging(staging_ptr, tokens, len);
  enqueue_request(input_tokens_handle = input, ...);
```

Reuse is safe if:
- Previous request using the buffer has completed
- Host has finished writing to staging

## Invariants

1. Handle is valid from ALLOC_BUFFER completion until FREE_BUFFER or request completion
2. Host must not write to staging after enqueueing request
3. Host must not read from output staging until completion received
4. Handles are unique per runtime instance (never recycled)
5. All transfers are asynchronous; completion signals data is ready

## Example: Complete Flow

```c
// 1. Allocate input buffer
send_cmd(CMD_ALLOC_BUFFER, {
  .buffer_type = HANDLE_TYPE_INPUT,
  .size_bytes = 4096 * sizeof(uint32_t),
});
AllocBufferCompletion alloc = wait_completion();
BufferHandle input_handle = alloc.handle;
uint32_t* input_staging = (uint32_t*)alloc.staging_ptr;

// 2. Write input tokens
memcpy(input_staging, prompt_tokens, num_tokens * sizeof(uint32_t));

// 3. Allocate output buffer
send_cmd(CMD_ALLOC_BUFFER, {
  .buffer_type = HANDLE_TYPE_OUTPUT,
  .size_bytes = 1024 * sizeof(uint32_t),
});
AllocBufferCompletion out_alloc = wait_completion();
BufferHandle output_handle = out_alloc.handle;
uint32_t* output_staging = (uint32_t*)out_alloc.staging_ptr;

// 4. Enqueue request
send_cmd(CMD_ENQUEUE_REQUEST, {
  .request_id = 1,
  .input_tokens_handle = input_handle,
  .output_tokens_handle = output_handle,
  .input_len = num_tokens,
  .max_new_tokens = 1024,
  // ...
});

// 5. Wait for completion
RequestCompletion comp = wait_completion();
assert(comp.status == OK);

// 6. Read output
for (int i = 0; i < comp.tokens_emitted; i++) {
  printf("Token %d: %u\n", i, output_staging[i]);
}

// 7. Free buffers (optional, auto-freed on completion)
send_cmd(CMD_FREE_BUFFER, { .handle = input_handle });
send_cmd(CMD_FREE_BUFFER, { .handle = output_handle });
```
