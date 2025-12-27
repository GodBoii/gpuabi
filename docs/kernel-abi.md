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

- The GPU runtime selects a kernel_id based on ModelSpec and plan.
- Launch parameters are derived from the plan and current batch state.
- Kernels must not call back into the host.

## Compatibility

- Major version mismatch is fatal.
- Minor version mismatch is allowed if required features are present.
- Kernels declare required features via flags.
