# Execution Plan Specification

This document defines what an execution plan is, how it is created, and how the runtime uses it.

## Overview

A **plan** is a compiled representation of how to execute a model for a given set of shape classes. Plans are the bridge between model adapters (which understand model architecture) and the GPU runtime (which dispatches kernels). The plan specifies which kernels to invoke, in what order, and with what parameters.

## Plan Structure

```c
struct Plan {
  uint32_t plan_id;
  uint32_t model_id;
  uint16_t abi_major;
  uint16_t abi_minor;
  uint32_t flags;
  uint32_t num_stages;
  uint32_t num_shape_classes;
  uint32_t shape_class_ids[];      // valid shape classes for this plan
  PlanStage stages[];              // execution stages
};

struct PlanStage {
  uint32_t stage_type;             // PREFILL, DECODE, SAMPLING
  uint32_t num_operations;
  PlanOperation operations[];
};

struct PlanOperation {
  uint32_t op_type;                // ATTENTION, MLP, NORM, SAMPLE, etc.
  uint32_t kernel_id;              // kernel to dispatch
  uint32_t layer_index;            // which layer (0 for non-layer ops)
  uint32_t num_inputs;
  uint32_t num_outputs;
  BufferBinding inputs[];
  BufferBinding outputs[];
  uint32_t workspace_bytes;        // scratch memory required
};

struct BufferBinding {
  uint32_t buffer_type;            // WEIGHTS, KV_CACHE, SCRATCH, ACTIVATIONS
  uint32_t offset;
  uint32_t stride_config;          // layout metadata
};
```

## Plan Compilation

Plans are created by model adapters during model loading. The compilation flow is:

```
ModelSpec + ShapeClasses + KernelRegistry → PlanCompiler → Plan
```

### Inputs to Plan Compilation

1. **ModelSpec**: Architecture, layer count, dimensions, dtypes
2. **Shape Classes**: Batch size buckets, sequence length limits
3. **Kernel Registry**: Available kernels and their capabilities

### Compilation Steps

1. **Architecture Analysis**: Determine operation sequence from ModelSpec
2. **Kernel Selection**: For each operation, select best kernel_id from registry
3. **Memory Planning**: Compute buffer sizes and workspace requirements
4. **Shape Validation**: Verify plan works for declared shape classes
5. **Optimization**: Fuse operations where supported by kernels

### Compilation Output

- One or more Plan structures
- Each plan is valid for a set of shape classes
- Plans are immutable after compilation

## Plan Registry

The runtime maintains a device-resident plan registry:

```c
struct PlanRegistry {
  uint32_t num_plans;
  uint32_t max_plans;              // from ABI limits
  Plan* plans[];                   // indexed by plan_id
};
```

### Plan Lifecycle

1. **Registration**: Adapter registers plan via LOAD_MODEL or RELOAD_PLAN
2. **Active**: Plan available for request dispatch
3. **Deprecated**: Plan marked for removal, existing requests complete
4. **Removed**: Plan memory freed

## Plan and Shape Class Relationship

- A plan declares which shape_class_ids it supports
- A shape class may be supported by multiple plans (allows kernel variants)
- At request admission, runtime selects a plan that supports the request's shape_class_id
- If multiple plans match, runtime uses selection policy (default: first match)

```
Request(shape_class_id=5) → PlanRegistry lookup → Plan with 5 in shape_class_ids
```

## Plan and Kernel Mapping

The plan explicitly maps operations to kernels:

```
Plan.stages[DECODE].operations[ATTENTION].kernel_id = 42
```

This decouples kernel selection from request processing:
- Kernel selection happens at plan compilation time
- Request processing uses pre-selected kernel_ids
- No runtime kernel lookup overhead

### Kernel Compatibility

Plans reference kernels by kernel_id. The runtime validates:
- Kernel exists in kernel registry
- Kernel ABI version is compatible with plan ABI version
- Kernel supports required dtypes and features

## Plan Versioning

Plans carry ABI version information:
- `abi_major`: Must match runtime major version
- `abi_minor`: Runtime minor >= plan minor

Plan reload allows updating plans without reloading model weights.

## Operation Types

Standard operation types:

| op_type | Description |
|---------|-------------|
| OP_EMBED | Token embedding lookup |
| OP_NORM_PRE | Pre-attention normalization |
| OP_ATTENTION | Self-attention (Q, K, V projection + attention + output projection) |
| OP_NORM_POST | Post-attention normalization |
| OP_MLP | Feed-forward network |
| OP_NORM_FINAL | Final layer normalization |
| OP_LM_HEAD | Language model head (logits projection) |
| OP_SAMPLE | Token sampling |

## Stage Types

| stage_type | Description |
|------------|-------------|
| STAGE_PREFILL | Process input prompt (parallel token processing) |
| STAGE_DECODE | Generate tokens (sequential, one token per step) |
| STAGE_SAMPLING | Sample next token from logits |

## Invariants

- Plan is immutable after registration
- plan_id is unique within a runtime instance
- All kernel_ids in a plan must exist in the kernel registry
- Shape class validation happens at request admission, not plan execution
- Plans do not contain model weights (only references via BufferBinding)

## Example

A minimal decoder-only transformer plan:

```
Plan {
  plan_id: 1
  model_id: 100
  shape_class_ids: [1, 2, 3]  // supports 3 shape classes
  stages: [
    PlanStage(PREFILL) {
      operations: [
        { OP_EMBED, kernel_id=10 },
        { OP_NORM_PRE, kernel_id=20, layer=0 },
        { OP_ATTENTION, kernel_id=30, layer=0 },
        { OP_NORM_POST, kernel_id=20, layer=0 },
        { OP_MLP, kernel_id=40, layer=0 },
        ... // repeat for all layers
        { OP_NORM_FINAL, kernel_id=20 },
        { OP_LM_HEAD, kernel_id=50 },
      ]
    },
    PlanStage(DECODE) {
      operations: [
        { OP_EMBED, kernel_id=10 },
        { OP_NORM_PRE, kernel_id=21 },      // different kernel for decode
        { OP_ATTENTION, kernel_id=31 },     // decode attention kernel
        ...
      ]
    },
    PlanStage(SAMPLING) {
      operations: [
        { OP_SAMPLE, kernel_id=60 },
      ]
    }
  ]
}
```
