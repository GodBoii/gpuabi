# Roadmap

## Phase 1: MVP loop

- Decoder-only transformer fast path
- Single GPU
- FP16/BF16
- GPU runtime loop with H2D and D2H queues
- Basic KV paging and LRU eviction
- Adapters for top 3 to 5 model families

## Phase 2: Stability and coverage

- Bounded dynamism with shape class management
- Speculative decoding support
- INT8 and INT4 weight-only quantization
- Multi-GPU tensor parallel
- Expanded telemetry and observability

## Phase 3: Long tail

- Compat backend for arbitrary graphs
- Multimodal support
- Pipeline parallel and distributed serving
- Hot reload of model plans and kernel packs
