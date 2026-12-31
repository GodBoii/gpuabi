# Overview

This project specifies a GPU-resident serving loop and a stable runtime ABI for LLM inference.
The intent is to remove the CPU from the per-token control path while keeping a minimal, reusable
interface that multiple frontends and model adapters can target.

## Problem

Modern serving stacks pay a large CPU tax for scheduling, batching, and dispatch. KV cache
management is intertwined with policy and framework code, and dynamic shapes lead to graph
variant explosion or runtime instability. Kernel libraries exist, but they do not define a
serving-first runtime contract.

## Approach

- A persistent GPU runtime loop owns scheduling and kernel dispatch.
- A narrow ABI connects host and device with explicit queues and memory handles.
- KV cache and memory residency are first-class runtime concepts.
- Dynamic shapes are allowed only within bounded, pre-declared shape classes.
- Kernels are pluggable via a stable kernel ABI.
- Models are supported via adapters that map checkpoints into a canonical ModelSpec.

## Deliverables

- Host-device ABI for enqueue, completion, and control events.
- GPU runtime loop semantics and invariants.
- KV cache and memory contract.
- Bounded dynamism model and failure modes.
- Kernel ABI and registry.
- Model adapter interface and ModelSpec schema.
- Phased roadmap for an MVP to production-grade runtime.

## Current Status

**Phase 1: MVP Loop** — Complete ✓

The project has a fully functional single-model, single-GPU serving implementation with:

- **101 passing tests** (74 unit + 27 integration)
- **Full kernel suite** for CUDA and ROCm:
  - Embedding (vectorized, FP16)
  - RMSNorm (warp/wavefront reduction)
  - Flash Attention v2 (prefill and paged decode)
  - SwiGLU MLP (fused gate/up projection)
  - LM Head (WMMA/MFMA tensor core acceleration)
  - Sampling (greedy, top-k, top-p)
- **Continuous batching scheduler** with prefill/decode separation
- **Paged KV cache** with LRU eviction
- **Streaming token output** via lock-free ring buffers
- **Model adapter** for LLaMA with safetensors loading and tokenization

See [roadmap.md](roadmap.md) for detailed progress and next phases.
