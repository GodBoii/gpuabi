# Architecture

This document defines the high-level components and their boundaries.

## Components

1) Host API
- Receives requests and returns tokens or completions.
- Packages inputs into ABI request descriptors.
- Transfers input tokens and sampling parameters into host-pinned buffers.

2) ABI Queues
- Host-to-device command ring for enqueue and control.
- Device-to-host completion ring for results and status.
- Shared control block for versioning and capability negotiation.

3) GPU Runtime Loop
- A persistent device-side scheduler that owns token-step scheduling.
- Builds and executes work items for prefill and decode.
- Manages KV cache allocation, residency, and eviction.
- Dispatches kernels via a device-resident function table.

4) Kernel Pack
- A set of device kernels registered against a stable kernel ABI.
- Provides fast-path implementations for attention, MLP, norms, and sampling.

5) Model Adapter Layer
- Loads checkpoints (for example, safetensors) and maps weight layouts.
- Emits a ModelSpec and a set of runtime-native weight handles.
- Produces a plan for fast-path execution and shape classes.

## Data Flow

Request -> Host API -> ABI enqueue -> GPU runtime -> kernel pack -> completion

## Control Flow

- The host submits requests and does not participate in per-token scheduling.
- The GPU runtime loops until shutdown or a watchdog timeout.
- The runtime posts completion events and per-request status to the host.

## Extension Points

- Additional kernel packs for new dtypes or architectures.
- New adapters for model families and checkpoint layouts.
- Alternate schedulers or batching policies that still respect the ABI.
