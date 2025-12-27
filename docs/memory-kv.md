# Memory and KV Cache Contract

This document defines runtime memory pools and the KV cache contract.

## Memory pools

The runtime manages distinct pools:

- Weights: static, read-only, model-owned
- KV cache: paged, mutable, request-owned
- Scratch: transient workspace for kernels
- Host-pinned staging: input and output buffers

## KV cache model

- KV storage is divided into fixed-size pages.
- Each request owns a page table that maps logical token positions to pages.
- Pages are the unit of allocation and eviction.

## Sequence state

Each active sequence has:

- current length
- max length
- page table pointer
- residency state
- priority class

## Residency states

- resident: all KV pages in device memory
- partial: some KV pages resident, others pending
- evicted: no KV pages resident

## Eviction policy

- The runtime uses a policy module (default LRU or clock).
- Eviction occurs at page granularity.
- Pinned sequences cannot be evicted.
- The host can set priority or pinning hints via control commands.

## Observability

The runtime exposes counters and events:

- pages allocated, freed, evicted
- eviction latency
- residency ratio
- per-request stalls due to KV pressure

## Invariants

- Page size is fixed per model and part of the ModelSpec.
- Page table memory is runtime-owned and device-resident.
- KV allocation is deterministic for a given request and shape class.
