# Streaming Output Protocol

This document defines the token-by-token streaming output protocol.

## Overview

Streaming allows the host to receive generated tokens incrementally as they are produced, rather than waiting for the entire generation to complete. This is essential for interactive applications and reduces perceived latency.

## Capability

Streaming requires `CAP_STREAMING` capability bit. Host must check `AbiHeader.caps & CAP_STREAMING` before using streaming features.

## Request Configuration

### Enabling Streaming

Streaming is enabled per-request via the RequestDesc:

```c
struct RequestDesc {
  // ... existing fields ...
  uint32_t flags;              // REQUEST_FLAG_STREAMING = (1 << 0)
  uint32_t stream_buffer_size; // tokens to buffer before backpressure (0 = default)
};
```

### Streaming vs Batch

| Mode | Completion Type | Token Delivery |
|------|-----------------|----------------|
| Batch (default) | Single CompletionDesc | All tokens at once |
| Streaming | Multiple StreamingCompletionDesc | One token at a time |

## Streaming Completion Descriptor

```c
struct StreamingCompletionDesc {
  uint64_t request_id;         // identifies the request
  uint32_t status;             // stream status (see below)
  uint32_t token_index;        // 0-based position in generated sequence
  uint32_t token_id;           // the generated token
  float    logprob;            // log probability (if requested)
  uint32_t flags;              // STREAM_FLAG_* bits
  uint32_t reserved;           // padding for alignment
};
```

### Stream Status Codes

| Status | Value | Description |
|--------|-------|-------------|
| STREAM_TOKEN | 0 | Normal token emission |
| STREAM_COMPLETE | 1 | Final token, generation complete |
| STREAM_ERROR | 2 | Error occurred, stream terminated |
| STREAM_CANCELLED | 3 | Request was cancelled |
| STREAM_BACKPRESSURE | 4 | Host too slow, token dropped |

### Stream Flags

```c
#define STREAM_FLAG_FINAL      (1 << 0)  // This is the last token
#define STREAM_FLAG_HAS_LOGPROB (1 << 1) // logprob field is valid
#define STREAM_FLAG_EOS        (1 << 2)  // End-of-sequence token
#define STREAM_FLAG_STOP       (1 << 3)  // Stop sequence detected
```

## Protocol Flow

### Normal Streaming

```
Host                              Runtime
  │                                  │
  ├─ ENQUEUE_REQUEST ───────────────>│ (streaming=true)
  │                                  │
  │<── StreamingCompletionDesc ──────┤ (token_index=0)
  │<── StreamingCompletionDesc ──────┤ (token_index=1)
  │<── StreamingCompletionDesc ──────┤ (token_index=2)
  │         ...                      │
  │<── StreamingCompletionDesc ──────┤ (status=STREAM_COMPLETE, FINAL)
  │                                  │
```

### Streaming with Error

```
Host                              Runtime
  │                                  │
  ├─ ENQUEUE_REQUEST ───────────────>│
  │                                  │
  │<── StreamingCompletionDesc ──────┤ (token_index=0)
  │<── StreamingCompletionDesc ──────┤ (token_index=1)
  │<── StreamingCompletionDesc ──────┤ (status=STREAM_ERROR)
  │                                  │
```

### Streaming with Cancellation

```
Host                              Runtime
  │                                  │
  ├─ ENQUEUE_REQUEST ───────────────>│
  │<── StreamingCompletionDesc ──────┤ (token_index=0)
  ├─ CANCEL_REQUEST ────────────────>│
  │<── StreamingCompletionDesc ──────┤ (token_index=1, may arrive before cancel processed)
  │<── StreamingCompletionDesc ──────┤ (status=STREAM_CANCELLED)
  │                                  │
```

## Backpressure

### Problem

If the host is slow to consume the D2H completion ring, the runtime may run out of ring space for new streaming completions.

### Solution: Token Buffering

The runtime buffers tokens per-request:

1. Runtime generates token
2. If D2H ring has space: emit StreamingCompletionDesc
3. If D2H ring is full: buffer token (up to stream_buffer_size)
4. If buffer is full: stall generation or emit STREAM_BACKPRESSURE

### Configuration

```c
RequestDesc.stream_buffer_size = 64;  // buffer up to 64 tokens
```

Default: 16 tokens per request

### Backpressure Handling

When buffer overflows:

| Policy | Behavior |
|--------|----------|
| Stall (default) | Generation pauses until host consumes completions |
| Drop | Tokens dropped, STREAM_BACKPRESSURE emitted |

Policy is runtime configuration, not per-request.

## Completion Ring Usage

### Mixed Completions

The D2H completion ring carries both streaming and batch completions. They are distinguished
by the completion type field in the common CompletionHeader (see [abi.md](abi.md)):

```c
// From abi.md
struct CompletionHeader {
  uint32_t completion_type;    // COMPLETION_REQUEST or COMPLETION_STREAM
  uint32_t size;               // size of this completion
};

// Followed by either:
// - CompletionDesc (for COMPLETION_REQUEST)
// - StreamingCompletionDesc (for COMPLETION_STREAM)
```

### Ordering

Within a single request, streaming completions are ordered by token_index. Across requests, completions may be interleaved:

```
Request A, token 0
Request B, token 0
Request A, token 1
Request B, token 1
Request A, token 2 (FINAL)
Request B, token 2
Request B, token 3 (FINAL)
```

## Log Probabilities

### Requesting Logprobs

```c
RequestDesc.flags |= REQUEST_FLAG_STREAMING | REQUEST_FLAG_LOGPROBS;
```

### Logprob Delivery

Each StreamingCompletionDesc includes logprob when:
- Request has REQUEST_FLAG_LOGPROBS set
- Runtime has CAP_LOGPROBS capability
- STREAM_FLAG_HAS_LOGPROB is set in completion flags

### Logprob Format

```c
float logprob;  // natural log probability, range (-inf, 0]
```

## Output Buffer Handling

For streaming requests, the output buffer handling differs:

### Option 1: Streaming-Only (No Output Buffer)

```c
RequestDesc.output_tokens_handle = 0;  // no output buffer
```

Tokens delivered only via StreamingCompletionDesc. Host must buffer if needed.

### Option 2: Streaming + Buffer

```c
RequestDesc.output_tokens_handle = allocated_handle;
```

Tokens delivered via StreamingCompletionDesc AND written to output buffer. Final completion includes total tokens_emitted.

## Performance Considerations

### Completion Ring Sizing

For high-throughput streaming:
- Increase D2H queue size (limits[1])
- Use larger stream_buffer_size
- Host should poll completion ring frequently

### Batching Efficiency

Streaming has overhead per token. For batch-oriented workloads, prefer non-streaming mode.

| Metric | Streaming | Batch |
|--------|-----------|-------|
| Latency to first token | Lower | Higher |
| Total throughput | Lower | Higher |
| Ring bandwidth | Higher | Lower |

## Invariants

1. token_index is strictly increasing within a request
2. Exactly one completion has status STREAM_COMPLETE or STREAM_ERROR per request
3. No completions after STREAM_COMPLETE/STREAM_ERROR/STREAM_CANCELLED
4. STREAM_FLAG_FINAL is set only on the last completion
5. If logprobs requested and available, all tokens have valid logprob

## Example: Streaming Consumer

```c
void consume_stream(int request_id) {
  while (true) {
    CompletionHeader* hdr = poll_completion_ring();
    if (hdr->completion_type != COMPLETION_STREAM) continue;

    StreamingCompletionDesc* stream = (StreamingCompletionDesc*)(hdr + 1);
    if (stream->request_id != request_id) continue;

    switch (stream->status) {
      case STREAM_TOKEN:
        printf("Token[%d]: %u (logp=%.4f)\n",
               stream->token_index,
               stream->token_id,
               (stream->flags & STREAM_FLAG_HAS_LOGPROB) ? stream->logprob : 0.0f);
        break;

      case STREAM_COMPLETE:
        printf("Generation complete, %d tokens\n", stream->token_index + 1);
        return;

      case STREAM_ERROR:
        printf("Stream error\n");
        return;

      case STREAM_CANCELLED:
        printf("Stream cancelled\n");
        return;
    }
  }
}
```
