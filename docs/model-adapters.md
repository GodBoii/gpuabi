# Model Adapters

This document defines the Model Adapter Layer (MAL).

## Purpose

Model adapters load checkpoints and emit a canonical ModelSpec plus runtime-native weight
handles. This decouples model support from the runtime loop and kernel implementations.

## Adapter responsibilities

- Parse model config and determine architecture family
- Load weights and map parameter layouts
- Emit a ModelSpec used by the runtime and kernel pack
- **Emit execution Plan(s)** for the model (see [plan.md](plan.md))
- **Define shape classes** the model supports
- Provide quantization metadata when applicable
- Provide tokenizer for host-side tokenization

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

## Plan emission

Adapters compile Plans alongside ModelSpec:

```c
struct AdapterOutput {
  ModelSpec spec;
  uint32_t num_plans;
  Plan plans[];
  uint32_t num_shape_classes;
  ShapeClass shape_classes[];
  WeightBuffer weights;
  TokenizerHandle tokenizer;
};
```

Plan compilation considers:
- Available kernel registry
- Target shape classes
- Optimization goals (latency vs throughput)

See [plan.md](plan.md) for plan structure.

## Tokenization

Tokenization is performed **host-side**, not device-side:

1. Adapter provides tokenizer (from checkpoint)
2. Host uses tokenizer to convert text → token IDs
3. Host submits token IDs via input buffer
4. Runtime receives only token IDs, never raw text

This design:
- Avoids text processing on GPU
- Allows tokenizer updates without runtime changes
- Simplifies runtime implementation

## Extension

Adapters can be added per family without changing the runtime ABI.
