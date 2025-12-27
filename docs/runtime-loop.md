# GPU Runtime Loop

This document defines the device-side serving loop and its invariants.

## Core idea

A persistent device kernel owns the scheduling loop. The host only enqueues requests and
consumes completions. All per-token scheduling decisions and kernel dispatch happen on GPU.

This design works on both NVIDIA and AMD GPUs using vendor-specific persistent kernel
mechanisms. See [hardware-abstraction.md](hardware-abstraction.md) for vendor details.

## Device control block

The runtime exposes a device control block in global memory:

- queue pointers and sizes
- runtime status and error codes
- model registry and plan registry
- KV cache allocator state
- scheduling configuration and counters

The control block is mapped to host for read-only status and optional telemetry.

## Request lifecycle

1) Enqueue: host submits a request descriptor into the H2D command ring.
2) Admit: GPU runtime validates the request and assigns a RequestState slot.
3) Allocate: KV pages and scratch memory are reserved for the request.
4) Prefill: runtime batches compatible requests and runs prefill kernels.
5) Decode: runtime iterates token steps, updates KV, and runs sampling.
6) Complete: runtime emits completion and releases resources.

## Scheduling

The runtime maintains per-model queues and forms work items:

- Prefill batches prioritize prompt length alignment.
- Decode batches prioritize active sequences and fairness.
- The scheduler enforces max batch size and memory limits.

Scheduling policy is a runtime module but the control loop and queueing semantics are stable.

## Progress and fairness

- No request can starve indefinitely if resources are available.
- The scheduler may preempt decode steps to admit new prefills within policy limits.
- Backpressure is applied via H2D queue limits and explicit status codes.

## Failure handling

- Invalid shapes or unsupported configs are rejected at admit time.
- OOM during allocation results in a deterministic error status.
- Kernel failures produce a fatal runtime error and halt new admits.

## Safety and watchdogs

- A device watchdog can signal stalled progress or deadlocks.
- The host can request a graceful shutdown via an ABI command.

### Watchdog Implementation

The device-side watchdog uses a heartbeat counter:

```c
// Device side: increment on each loop iteration
__device__ void runtime_loop() {
  while (!shutdown_requested) {
    atomic_fetch_add(&control_block->heartbeat, 1, memory_order_relaxed);

    // Process commands
    process_h2d_ring();

    // Schedule and execute work
    schedule_prefill_batch();
    schedule_decode_batch();

    // Emit completions
    flush_d2h_ring();
  }
}
```

Host monitors heartbeat via mapped memory:
- If heartbeat stops incrementing for N seconds → runtime stalled
- Host issues SHUTDOWN, waits, then forcibly resets GPU if needed

### Vendor-Specific Recovery

| Scenario | CUDA | ROCm |
|----------|------|------|
| Kernel timeout | TDR (Windows) / GPU reset | GPU reset |
| Infinite loop | Watchdog + reset | Watchdog + reset |
| Memory error | ECC error reporting | ECC error reporting |
| Recovery | cudaDeviceReset | hipDeviceReset |

## Kernel Dispatch from Runtime Loop

The runtime loop dispatches work kernels (attention, MLP, etc.) from within the
persistent kernel. This requires special handling:

### NVIDIA: Dynamic Parallelism

```c
__device__ void dispatch_attention_kernel(BatchState* batch) {
  // Launch child kernel from device code
  attention_kernel<<<grid, block, smem, child_stream>>>(batch->params);
  cudaDeviceSynchronize();  // wait in device code
}
```

Requires: Compute capability 3.5+, enabled in compile flags.

### AMD: Device-Side Enqueue

```c
__device__ void dispatch_attention_kernel(BatchState* batch) {
  // HIP device-side enqueue
  hipLaunchKernelGGL(attention_kernel, grid, block, smem, child_stream,
                     batch->params);
  __hip_device_sync();
}
```

### Alternative: Megakernel

For simpler implementation, all operations can be fused into a single megakernel:

```c
__global__ void runtime_megakernel() {
  while (!shutdown) {
    // All operations inline, no child kernel launch
    if (has_prefill_work) {
      inline_attention_prefill();
      inline_mlp_prefill();
    }
    if (has_decode_work) {
      inline_attention_decode();
      inline_mlp_decode();
    }
  }
}
```

Trade-offs:
- Megakernel: Simpler, no dynamic parallelism overhead, harder to optimize
- Dynamic dispatch: More flexible, better kernel specialization, more complex
