# gpuabi

A design-first project for a GPU-resident serving loop and a stable runtime ABI for LLM inference.

This is not another serving engine. The goal is to define a low-level, targetable ABI that lets
multiple frontends and model adapters drive a persistent GPU scheduler, with KV cache and memory
management as first-class runtime concepts.

## Goals

- GPU-resident serving loop that owns token-step scheduling and kernel dispatch
- Stable, minimal ABI for host enqueue/completion and device-side execution
- First-class KV cache and memory residency contract
- Bounded dynamism for inputs and shapes without graph explosion
- Pluggable kernel packs and model adapters

## Non-goals

- A new model format
- A full framework or training stack
- Per-model bespoke code paths

## Architecture sketch

Host API -> ABI queues -> GPU runtime loop -> kernel pack
                |                |
                |                +-> KV cache + memory pools
                +-> model adapters + plan compiler

The host is responsible for packaging requests and transferring inputs. The GPU runtime owns the
serving loop, scheduling, and dispatch. The ABI is the contract between the host and device.

## Documents

- docs/overview.md
- docs/architecture.md
- docs/runtime-loop.md
- docs/abi.md
- docs/memory-kv.md
- docs/bounded-dynamism.md
- docs/kernel-abi.md
- docs/model-adapters.md
- docs/roadmap.md

## Status

Design and specification phase. No code yet.
