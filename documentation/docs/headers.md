# Public headers

The C++ API is the set of headers in
[`include/gpuabi/`](https://github.com/skelf-labs/gpuabi/tree/main/include/gpuabi),
all in namespace `gpuabi`. They are the source of truth: the
[API reference](../../docs/api-reference.md) walks through them, and where it and
the ABI spec disagree with a header, the header wins (see
[#23](https://github.com/skelf-labs/gpuabi/issues/23) and
[#24](https://github.com/skelf-labs/gpuabi/issues/24)). ABI v1.0 is not frozen
yet, so these may change between minor releases.

| Header | What it declares |
|---|---|
| [`abi.h`](https://github.com/skelf-labs/gpuabi/blob/main/include/gpuabi/abi.h) | The host-device ABI: version constants (`ABI_MAJOR`, `ABI_MINOR`, `ABI_MAGIC`), `Status` codes, command and completion types, `RequestDesc`, `CompletionDesc`, `StreamingCompletionDesc` and the buffer alloc/free commands |
| [`runtime.h`](https://github.com/skelf-labs/gpuabi/blob/main/include/gpuabi/runtime.h) | `Runtime` (initialize, start, enqueue requests, poll completions and streaming tokens, stop), `RuntimeConfig`, `RuntimeStats` and `create_runtime()` |
| [`memory.h`](https://github.com/skelf-labs/gpuabi/blob/main/include/gpuabi/memory.h) | `MemoryPool`, the paged `KVCache` and `KVCacheConfig`, with `create_memory_pool()` and `create_kv_cache()` |
| [`kernel.h`](https://github.com/skelf-labs/gpuabi/blob/main/include/gpuabi/kernel.h) | Vendor-stable `KernelId`s, `KernelDesc`, `KernelLaunchParams`, `KernelRegistry` and `create_kernel_registry()` |
| [`scheduler.h`](https://github.com/skelf-labs/gpuabi/blob/main/include/gpuabi/scheduler.h) | The continuous-batching `Scheduler`, `SchedulerConfig`, `RequestContext`, `RequestState` and `Batch` |
| [`adapter.h`](https://github.com/skelf-labs/gpuabi/blob/main/include/gpuabi/adapter.h) | Model adapters: `ModelSpec`, `ShapeClass`, `ExecutionPlan` and its stages, weight handles, `ModelAdapter` and `AdapterRegistry` |
| [`platform.h`](https://github.com/skelf-labs/gpuabi/blob/main/include/gpuabi/platform.h) | Backend selection (CUDA, HIP or the CPU mock), `GpuError` and `DeviceInfo` |

There is no generated (Doxygen) reference. A minimal program using these
headers is in the README's [usage example](../../README.md#usage-example).
