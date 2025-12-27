# GPU Runtime Loop

This document defines the device-side serving loop and its invariants.

## Core idea

A persistent device kernel owns the scheduling loop. The host only enqueues requests and
consumes completions. All per-token scheduling decisions and kernel dispatch happen on GPU.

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
