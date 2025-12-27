# Runtime ABI

This document defines the host-device contract. It is intentionally minimal and stable.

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

Minimum command set:

- ENQUEUE_REQUEST
- CANCEL_REQUEST
- UPDATE_POLICY
- SHUTDOWN
- HEARTBEAT

## Request descriptor

```c
struct RequestDesc {
  uint64_t request_id;
  uint32_t model_id;
  uint32_t plan_id;
  uint32_t input_len;
  uint32_t max_new_tokens;
  uint32_t shape_class_id;
  uint32_t sampling_flags;
  float temperature;
  float top_p;
  uint32_t top_k;
  uint64_t input_tokens_handle;
  uint64_t output_tokens_handle;
  uint64_t output_logprobs_handle;
};
```

All handles are opaque to the host and refer to runtime-managed memory.

## Completion descriptor

```c
struct CompletionDesc {
  uint64_t request_id;
  uint32_t status;
  uint32_t tokens_emitted;
  uint64_t output_tokens_handle;
  uint64_t output_logprobs_handle;
};
```

## Status codes

- OK
- QUEUE_FULL
- UNSUPPORTED_SHAPE
- OOM
- CANCELLED
- INTERNAL_ERROR

## Invariants

- Host never writes device-only memory.
- Device never writes host-only memory.
- Queue entries are fixed-size and aligned.
- Command processing is ordered, but execution may complete out of order.
