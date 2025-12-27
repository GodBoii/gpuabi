# Model Adapters

This document defines the Model Adapter Layer (MAL).

## Purpose

Model adapters load checkpoints and emit a canonical ModelSpec plus runtime-native weight
handles. This decouples model support from the runtime loop and kernel implementations.

## Adapter responsibilities

- Parse model config and determine architecture family
- Load weights and map parameter layouts
- Emit a ModelSpec used by the runtime and kernel pack
- Provide quantization metadata when applicable

## ModelSpec (minimum fields)

```text
model_id
architecture: decoder-only | encoder-decoder | multimodal
n_layers, n_heads, head_dim, hidden_dim
kv_layout, kv_page_size
rope_type, rope_scale
mlp_type, activation_type
vocab_size, max_seq_len
dtype, quant_scheme
```

## Weight handling

- Weights are converted into runtime-native layouts.
- Weight handles are opaque and owned by the runtime.
- Adapters do not manage KV or scratch memory.

## Supported inputs

The first target is HF-style checkpoints:

- config.json
- tokenizer.json or tokenizer.model
- safetensors weight shards

## Extension

Adapters can be added per family without changing the runtime ABI.
