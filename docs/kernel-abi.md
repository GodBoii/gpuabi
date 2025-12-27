# Kernel ABI

This document defines how kernels are registered and invoked by the GPU runtime.

## Kernel registry

The runtime maintains a device-resident table of kernel descriptors.
Kernels are indexed by a stable kernel_id.

```c
struct KernelDesc {
  uint32_t kernel_id;
  uint16_t abi_major;
  uint16_t abi_minor;
  uint32_t flags;
  uint32_t num_args;
  uint32_t workspace_bytes;
  uint32_t launch_type;    // grid/block or cooperative
  uint32_t dtype_mask;
};
```

## Argument model

Each kernel declares its arguments in a fixed order. Arguments are either:

- buffer handles (opaque memory handles)
- scalar parameters (int32, int64, float32)

All buffers include explicit stride and layout metadata provided by the runtime.

## Dispatch

Kernel selection flow:

1. **At plan compilation time**: The adapter selects kernel_id for each operation based on
   ModelSpec, available kernels, and optimization criteria.
2. **At request admission time**: The runtime validates the request fits a shape class
   that is compatible with the plan's kernels.
3. **At execution time**: The runtime reads kernel_id from the plan and dispatches.

The runtime does NOT select kernels at execution time. The plan contains the complete
kernel mapping. This ensures:
- No runtime kernel lookup overhead
- Deterministic execution path
- Pre-validated kernel compatibility

```c
// Dispatch from plan
PlanOperation* op = &plan->stages[stage].operations[op_idx];
KernelDesc* kernel = kernel_registry[op->kernel_id];
gpu_kernel_launch(kernel, launch_params, args, op->num_inputs + op->num_outputs);
```

Launch parameters are derived from:
- Plan operation metadata
- Current batch state (batch size, sequence lengths)
- Device capabilities

Kernels must not call back into the host.

See [plan.md](plan.md) for plan structure and kernel mapping details.

## Compatibility

- Major version mismatch is fatal.
- Minor version mismatch is allowed if required features are present.
- Kernels declare required features via flags.

## Vendor-Agnostic Launch

Kernel launch uses abstract parameters that map to vendor APIs:

```c
struct KernelLaunchParams {
  uint32_t grid_x, grid_y, grid_z;     // grid dimensions
  uint32_t block_x, block_y, block_z;  // block dimensions
  uint32_t shared_mem_bytes;           // dynamic shared memory
  void* stream;                        // execution stream (opaque)
};
```

| Parameter | CUDA | ROCm |
|-----------|------|------|
| grid_x/y/z | gridDim | gridDim |
| block_x/y/z | blockDim | blockDim |
| shared_mem_bytes | dynamicSharedMem | dynamicSharedMem |
| stream | cudaStream_t | hipStream_t |

See [hardware-abstraction.md](hardware-abstraction.md) for full vendor abstraction layer.

## Vendor-Specific Kernel Considerations

### Kernel Binary Format

| Vendor | Format | Extension | Loading API |
|--------|--------|-----------|-------------|
| CUDA | CUBIN/fatbin | .cubin, .fatbin | cuModuleLoad |
| ROCm | HSACO | .hsaco | hipModuleLoad |

Kernels are compiled ahead-of-time for target architectures. JIT compilation from
PTX/LLVM IR is supported but not recommended for production.

### Warp/Wavefront Awareness

Kernels must be aware of thread group size differences:

```c
// Reduction example - vendor-agnostic
__device__ float warp_reduce_sum(float val) {
  #if defined(GPU_BACKEND_CUDA)
    // CUDA: 32-thread warp
    for (int offset = 16; offset > 0; offset /= 2) {
      val += __shfl_down_sync(0xffffffff, val, offset);
    }
  #elif defined(GPU_BACKEND_ROCM)
    // ROCm: 64-thread wavefront
    for (int offset = 32; offset > 0; offset /= 2) {
      val += __shfl_down(val, offset);
    }
  #endif
  return val;
}
```

### Shared Memory Bank Conflicts

| Vendor | Banks | Bank Width | Conflict-Free Access |
|--------|-------|------------|---------------------|
| CUDA | 32 | 4 bytes | Different banks or broadcast |
| ROCm | 32 | 4 bytes | Different banks or broadcast |

Both vendors have similar shared memory banking; kernels can use same layout patterns.

### Register Pressure

| Vendor | Registers/Thread | Impact |
|--------|------------------|--------|
| CUDA (A100) | 255 max | More regs → fewer warps per SM |
| ROCm (MI250) | 256 max | More regs → fewer waves per CU |

Kernel implementations should target ~128 registers for good occupancy on both platforms.

### Tensor Core / Matrix Core Usage

| Feature | CUDA | ROCm |
|---------|------|------|
| Matrix multiply | WMMA / MMA (Tensor Cores) | MFMA (Matrix Cores) |
| Supported sizes | 16x16x16, 8x8x4, etc. | 16x16x16, 32x32x8, etc. |
| FP16 accumulate | FP16 or FP32 | FP32 |
| BF16 support | Yes (Ampere+) | Yes (CDNA2+) |

Flash Attention and other optimized kernels require separate implementations for
NVIDIA Tensor Cores vs AMD Matrix Cores.
