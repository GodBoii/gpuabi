# Model Loading Protocol

This document defines how models are loaded, registered, and hot-reloaded in the runtime.

## Overview

Model loading uses a hybrid approach:
- **Bootstrap (out-of-band)**: Initial models loaded before runtime starts
- **Hot-reload (in-band)**: Models can be loaded/unloaded via ABI commands during operation

## Model Lifecycle

```
                    ┌─────────────┐
                    │   (none)    │
                    └──────┬──────┘
                           │ LOAD_MODEL
                           ▼
                    ┌─────────────┐
                    │   LOADING   │
                    └──────┬──────┘
                           │ weights transferred
                           ▼
                    ┌─────────────┐
          ┌────────>│    READY    │<────────┐
          │         └──────┬──────┘         │
          │                │ UNLOAD_MODEL   │ requests complete
          │                ▼                │
          │         ┌─────────────┐         │
          │         │  DRAINING   │─────────┘
          │         └──────┬──────┘
          │                │ all requests complete
          │                ▼
          │         ┌─────────────┐
          │         │  UNLOADED   │
          │         └──────┬──────┘
          │                │ (memory freed)
          │                ▼
          └────────────────┘
             LOAD_MODEL (re-use model_id)
```

### State Definitions

| State | Description |
|-------|-------------|
| LOADING | Weight transfer in progress |
| READY | Model available for requests |
| DRAINING | No new requests, waiting for in-flight to complete |
| UNLOADED | Resources freed, model_id available for reuse |

## Bootstrap Loading (Out-of-Band)

### Initialization Sequence

```
1. Host: Load checkpoint via model adapter
2. Adapter: Parse config, load weights, emit ModelSpec + Plans
3. Host: Prepare weight buffers in pinned memory
4. Host: Initialize runtime with model registry
5. Runtime: Transfer weights to device
6. Runtime: Register plans in plan registry
7. Runtime: Model enters READY state
```

### Bootstrap Configuration

```c
struct BootstrapConfig {
  uint32_t num_models;
  BootstrapModel models[];
};

struct BootstrapModel {
  uint32_t model_id;           // assigned by host
  ModelSpec spec;              // from adapter
  uint32_t num_plans;
  Plan plans[];                // from adapter
  WeightBuffer weights;        // pinned memory with weights
};
```

### Weight Buffer Format

```c
struct WeightBuffer {
  void* host_ptr;              // host-pinned memory
  size_t total_bytes;
  uint32_t num_tensors;
  TensorDesc tensors[];        // offset, size, dtype per tensor
};
```

## Hot-Reload Loading (In-Band)

### LOAD_MODEL Command

```c
struct LoadModelCmd {
  uint32_t cmd_type;           // CMD_LOAD_MODEL
  uint32_t model_id;           // 0 = auto-assign, else use specified
  uint64_t spec_handle;        // buffer handle containing ModelSpec
  uint64_t weights_handle;     // buffer handle containing weights
  uint64_t plans_handle;       // buffer handle containing plans
  uint32_t flags;              // LOAD_FLAG_* bits
};

#define LOAD_FLAG_REPLACE      (1 << 0)  // replace existing model_id
#define LOAD_FLAG_PRIORITY     (1 << 1)  // high-priority load
```

### Load Completion

```c
struct LoadModelCompletion {
  uint32_t completion_type;    // COMPLETION_LOAD_MODEL
  uint32_t status;             // OK, OOM, INVALID_SPEC, etc.
  uint32_t model_id;           // assigned model_id
  uint32_t num_plans;          // number of plans registered
  uint32_t plan_ids[];         // assigned plan_ids
};
```

### Loading Process

1. Runtime receives LOAD_MODEL command
2. Runtime validates ModelSpec
3. Runtime allocates device memory for weights
4. Runtime transfers weights (async)
5. Runtime registers plans in plan registry
6. Runtime emits LoadModelCompletion
7. Model enters READY state

### Load Errors

| Status | Cause |
|--------|-------|
| OK | Model loaded successfully |
| OOM | Insufficient device memory |
| INVALID_SPEC | ModelSpec validation failed |
| INVALID_PLAN | Plan validation failed |
| MODEL_EXISTS | model_id in use and REPLACE not set |
| LIMIT_EXCEEDED | max_models limit reached |

## UNLOAD_MODEL Command

```c
struct UnloadModelCmd {
  uint32_t cmd_type;           // CMD_UNLOAD_MODEL
  uint32_t model_id;           // model to unload
  uint32_t flags;              // UNLOAD_FLAG_* bits
};

#define UNLOAD_FLAG_FORCE      (1 << 0)  // cancel in-flight requests
#define UNLOAD_FLAG_KEEP_ID    (1 << 1)  // don't reuse model_id
```

### Unload Process

1. Runtime receives UNLOAD_MODEL command
2. Model enters DRAINING state
3. New requests for this model_id rejected (MODEL_NOT_READY)
4. If FORCE: cancel in-flight requests
5. Wait for all in-flight requests to complete
6. Free device memory (weights, KV cache, plans)
7. Model enters UNLOADED state
8. Emit UnloadModelCompletion

### Unload Completion

```c
struct UnloadModelCompletion {
  uint32_t completion_type;    // COMPLETION_UNLOAD_MODEL
  uint32_t status;             // OK, INVALID_MODEL
  uint32_t model_id;
  uint32_t requests_cancelled; // if FORCE was used
};
```

## RELOAD_PLAN Command

Updates plans for an existing model without reloading weights.

```c
struct ReloadPlanCmd {
  uint32_t cmd_type;           // CMD_RELOAD_PLAN
  uint32_t model_id;
  uint64_t plans_handle;       // new plans
  uint32_t flags;
};

#define RELOAD_FLAG_REPLACE_ALL (1 << 0)  // replace all plans
#define RELOAD_FLAG_ADD         (1 << 1)  // add new plans, keep existing
```

### Use Cases

- Add new shape classes without model reload
- Update kernel mappings after kernel pack update
- Fix plan bugs without service restart

## Model Registry

### Device-Resident Registry

```c
struct ModelRegistry {
  uint32_t num_models;
  uint32_t max_models;         // from ABI limits
  ModelEntry entries[];
};

struct ModelEntry {
  uint32_t model_id;
  uint32_t state;              // LOADING, READY, DRAINING, UNLOADED
  ModelSpec spec;
  uint32_t num_plans;
  uint32_t plan_ids[];
  void* weights_ptr;           // device memory
  size_t weights_bytes;
};
```

### Model Lookup

Requests include `model_id`. Runtime validates:
1. model_id exists in registry
2. Model state is READY
3. Request's plan_id is valid for this model

## Weight Transfer Protocol

### Chunked Transfer

Large models use chunked transfer to avoid blocking:

```c
struct WeightTransfer {
  uint32_t model_id;
  uint32_t chunk_index;
  uint32_t total_chunks;
  size_t offset;
  size_t size;
  void* data;
};
```

### Transfer Progress

Optional telemetry for load progress:

```c
struct LoadProgress {
  uint32_t model_id;
  uint32_t bytes_transferred;
  uint32_t bytes_total;
  uint32_t state;
};
```

## Capability Requirement

Hot-reload requires `CAP_HOT_RELOAD` capability. Without it:
- LOAD_MODEL returns UNSUPPORTED_FEATURE
- UNLOAD_MODEL returns UNSUPPORTED_FEATURE
- Only bootstrap loading is available

## Error Handling

### Load Failure Recovery

If LOAD_MODEL fails:
1. Any partially transferred weights are freed
2. No plans are registered
3. model_id is not allocated
4. Host can retry or use different model

### Unload During Load

If UNLOAD_MODEL received while model is LOADING:
1. Load is cancelled
2. Partial resources freed
3. LoadModelCompletion emitted with status CANCELLED

## Concurrency

### Concurrent Loads

Multiple LOAD_MODEL commands can execute concurrently:
- Each gets separate model_id
- Weight transfers may be serialized (implementation-dependent)
- Completions may arrive out of order

### Load During Serving

Loading new models does not block serving:
- Existing requests continue
- New model becomes READY when load completes
- No requests routed to LOADING models

## Invariants

1. model_id is unique among LOADING, READY, DRAINING states
2. Model in READY state has valid weights and at least one plan
3. Requests are only accepted for READY models
4. DRAINING model transitions to UNLOADED when request count hits zero
5. Weight memory is never shared between models

## Example: Hot-Load New Model

```c
// 1. Prepare model via adapter (host-side)
ModelSpec spec = adapter_load_checkpoint("llama-7b/");
Plan* plans = adapter_compile_plans(&spec, shape_classes);
void* weights = adapter_get_weights(&spec);
size_t weights_size = adapter_get_weights_size(&spec);

// 2. Allocate staging buffers
BufferHandle spec_buf = alloc_buffer(STAGING, sizeof(ModelSpec));
BufferHandle weights_buf = alloc_buffer(STAGING, weights_size);
BufferHandle plans_buf = alloc_buffer(STAGING, plans_size);

// 3. Copy to staging
memcpy(staging_ptr(spec_buf), &spec, sizeof(spec));
memcpy(staging_ptr(weights_buf), weights, weights_size);
memcpy(staging_ptr(plans_buf), plans, plans_size);

// 4. Issue LOAD_MODEL
send_cmd(CMD_LOAD_MODEL, {
  .model_id = 0,  // auto-assign
  .spec_handle = spec_buf,
  .weights_handle = weights_buf,
  .plans_handle = plans_buf,
});

// 5. Wait for completion
LoadModelCompletion comp = wait_completion(COMPLETION_LOAD_MODEL);
if (comp.status == OK) {
  printf("Model loaded as model_id=%u with %u plans\n",
         comp.model_id, comp.num_plans);
} else {
  printf("Load failed: %u\n", comp.status);
}

// 6. Free staging buffers
free_buffer(spec_buf);
free_buffer(weights_buf);
free_buffer(plans_buf);

// 7. Model is now ready for requests
```
