Yes — we can validate the specs pretty directly. The evidence says:

* **Most of the pieces exist**, but split across projects.
* The **missing glue** is exactly what your ABI/runtime proposes: **GPU-resident serving loop + first-class KV/memory contract + a targetable low-level runtime ABI**.

Below is the research-backed map.

---

## 1) Existing projects that already cover parts of your spec

### Serving engines (policy + system, mostly CPU-orchestrated)

**SGLang**

* Explicitly markets a “**zero-overhead CPU scheduler**”, radix/prefix caching, paged attention, speculative decoding, and multi-GPU parallelism. ([GitHub][1])
* Real-world issue reports show **scheduling overhead can dominate** in multi-GPU settings (TP8). ([GitHub][2])
* They’re also building observability around KV eviction/reload because it affects p99. ([GitHub][3])

**vLLM**

* Has a clear architectural answer to KV cache memory: **PagedAttention** with fixed-size blocks. ([docs.vllm.ai][4])
* vLLM’s own v1 architecture work explicitly calls out **CPU overhead** (recreating inputs/metadata each step) and introduces “Persistent Batch” to reduce it. ([vLLM Blog][5])
* Users raise CPU scheduling bottlenecks at high concurrency due to Python coroutine scheduling. ([GitHub][6])
* vLLM is even discussing redesigns where **some persistent state is kept on GPU** (block tables), which is directionally aligned but not “GPU owns the loop”. ([GitHub][7])

**MAX (Modular)**

* MAX Serve provides an **OpenAI-compatible endpoint** and advertises built-in lifecycle handling plus prefix caching and speculative decoding. ([docs.modular.com][8])
* It’s more “integrated platform” than “low-level targetable ABI.” ([GitHub][9])

**MLC / MLCEngine**

* Positions itself as a **compiler-backed unified inference engine** across platforms/backends, with OpenAI-compatible server. ([MLC LLM][10])
* Again: an engine, not a substrate ABI that other engines target.

### Kernel packs (your “kernel pack” idea is already real)

**FlashInfer**

* Explicitly a **kernel library + generator** for LLM serving: FlashAttention, PageAttention, Sampling, etc. ([GitHub][11])
  This strongly validates “kernel packs” as a good modular unit.

---

## 2) “GPU owns the loop” prior art (validates feasibility, highlights constraints)

Two key facts from NVIDIA docs:

* **Device-side graph launch exists** (GPU can launch captured graphs), but it has restrictions (node types, single context/device, no CDP in device-launch graphs, special stream constraints). ([NVIDIA Docs][12])

Research uses these primitives for **device-side scheduling** in multi-GPU task graphs. ([HPCRL][13])

**What this validates:** GPU-resident control is feasible.
**What it also validates:** “just use CUDA Graphs” is not enough for dynamic serving — constraints + dynamic-shape issues (next section) push you toward a custom runtime model.

---

## 3) Real-world pain points that match your spec motivations

### A) Dynamic shapes + CUDA graphs “never quiesce” and/or bloat memory

PyTorch maintainers explicitly state: they graph each distinct size seen; sometimes this **“never quiesces”** and they want a cap/diagnostics. ([GitHub][14])
Related issues discuss **high GPU memory footprint** from many captured shapes and the need to manage/limit it. ([GitHub][15])
PyTorch’s own CUDAGraph Trees doc highlights limitations: fixed addresses/args, no control flow, etc. ([docs.pytorch.org][16])

✅ This directly supports your “bounded dynamism, no graph explosion” pillar.

### B) CPU scheduling/dispatch becomes a bottleneck in serving

* vLLM users call out CPU bottlenecks under concurrency because scheduling logic lives in Python coroutines. ([GitHub][6])
* vLLM’s v1 architecture post explicitly targets CPU overhead in per-step tensor/metadata recreation. ([vLLM Blog][5])
* SGLang users report multi-GPU scheduling dominating runtime in some cases. ([GitHub][2])

✅ This supports “remove CPU from the per-token loop.”

### C) KV cache eviction/reload affects tail latency and needs observability

SGLang issue explicitly mentions **eviction/load-back dominating latency** and tuning eviction thresholds reducing p99. ([GitHub][3])
vLLM’s whole PagedAttention approach is framed as OS-like paging for KV cache memory management. ([arXiv][17])

✅ This supports “serving-first memory contract (KV as first-class).”

---

## 4) Formats and “how many models” can be covered

### A) Formats: HF safetensors + config.json dominates; GGUF dominates local CPU-first

* Hugging Face’s safetensors docs: safe, fast, zero-copy-ish tensor storage. ([huggingface.co][18])
* HF ecosystem guidance notes new models are widely stored in **safetensors**, and there are very large numbers of safetensors-weighted models on the Hub (order of 10^5). ([huggingface.co][19])
* HF TGI depends on safetensors for tensor-parallel sharding and will convert if missing. ([huggingface.co][20])
* llama.cpp requires **GGUF** for its ecosystem. ([GitHub][21])

**Implication for your ABI:** a “Model Adapter Layer” should prioritize:

1. **HF safetensors + config.json**, then
2. optional importers for GGUF if you want the llama.cpp model zoo.

### B) How many models can use your “fast-path template” (decoder-only transformer)?

We can’t give a single exact % without crawling the hub, but we can validate the approach strongly:

* vLLM lists supported architectures and explicitly says you can check HF `config.json` `"architectures"` to know if it’s supported. ([docs.vllm.ai][22])
  That’s basically your adapter strategy: **architecture-driven support**, not model-by-model hacks.
* The highest-demand open LLM families (Llama/Qwen/Mistral/Gemma/Phi etc.) are all decoder-only transformer variants; safetensors is now a default for these. ([huggingface.co][19])

**Practical validation:** if you ship a fast path for “Llama-like decoder-only + variants (GQA/MQA/SWA/RoPE differences)”, you’ll cover a huge chunk of “models people actually serve.”

---

## 5) What’s *not* already done (validated gap)

From the above:

* Engines optimize **CPU scheduling** (“zero-overhead CPU scheduler”, persistent batch) ([GitHub][1])
* Kernel libraries optimize **GPU kernels** (FlashInfer) ([GitHub][11])
* CUDA exposes **device-side launch primitives** with constraints ([NVIDIA Docs][12])

But I do not see a mainstream, adopted system that combines:

1. **GPU-resident serving loop** (not CPU “zero-overhead”)
2. **bounded dynamism** (no graph explosion) with clear guarantees
3. **first-class KV residency/eviction semantics** as a runtime contract
4. a **targetable low-level runtime ABI** so multiple frontends can compile into it

That’s the validated white space.

---

## Recommended “validation next step” (high leverage)

If you want to lock this down quantitatively, the next research artifact should be:

* A small script + dataset plan to measure on real servers:

  * CPU time in scheduler/dispatch
  * launch/sync counts per token
  * p99 drift over long runs (KV eviction/fragmentation)
  * dynamic-shape “variant count” growth under real traffic

And a hub-side survey plan:

* sample top N downloaded text-gen models
* classify by architecture family via `config.json`
* estimate % covered by “decoder-only fast path”

If you want, I’ll draft the exact measurement checklist + the architecture classification schema (fields to read from HF config) so it’s executable.

[1]: https://github.com/sgl-project/sglang?utm_source=chatgpt.com "SGLang is a fast serving framework for large language ..."
[2]: https://github.com/sgl-project/sglang/issues/1857?utm_source=chatgpt.com "TP8 scheduling overhead is very high for small model ..."
[3]: https://github.com/sgl-project/sglang/issues/10218?utm_source=chatgpt.com "[Feature] Add Observability for KV Eviction/Reload and ..."
[4]: https://docs.vllm.ai/en/stable/design/paged_attention/?utm_source=chatgpt.com "Paged Attention - vLLM"
[5]: https://blog.vllm.ai/2025/01/27/v1-alpha-release.html?utm_source=chatgpt.com "vLLM V1: A Major Upgrade to vLLM's Core Architecture"
[6]: https://github.com/vllm-project/vllm/issues/4806?utm_source=chatgpt.com "Qwen 7b chat model, under 128 concurrency, the CPU ..."
[7]: https://github.com/vllm-project/vllm/issues/23446?utm_source=chatgpt.com "[RFC]: Redesigning Persistent Batch in vLLM #23446"
[8]: https://docs.modular.com/max/serve/?utm_source=chatgpt.com "Serving"
[9]: https://github.com/modular/modular?utm_source=chatgpt.com "The Modular Platform (includes MAX & Mojo)"
[10]: https://llm.mlc.ai/?utm_source=chatgpt.com "MLC LLM | Home"
[11]: https://github.com/flashinfer-ai/flashinfer?utm_source=chatgpt.com "FlashInfer: Kernel Library for LLM Serving"
[12]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html?utm_source=chatgpt.com "4.2. CUDA Graphs — CUDA Programming Guide"
[13]: https://hpcrl.github.io/ICS2025-webpage/program/Proceedings_ICS25/ics25-66.pdf?utm_source=chatgpt.com "A Device-Side Execution Model for Multi-GPU Task Graphs"
[14]: https://github.com/pytorch/pytorch/issues/119640?utm_source=chatgpt.com "If dynamic shapes runtime CUDA graphs never quiesces ..."
[15]: https://github.com/pytorch/pytorch/issues/128424?utm_source=chatgpt.com "very long compile time + GPU memory continuously to ..."
[16]: https://docs.pytorch.org/docs/stable/torch.compiler_cudagraph_trees.html?utm_source=chatgpt.com "CUDAGraph Trees"
[17]: https://arxiv.org/abs/2309.06180?utm_source=chatgpt.com "Efficient Memory Management for Large Language Model ..."
[18]: https://huggingface.co/docs/safetensors/en/index?utm_source=chatgpt.com "Safetensors"
[19]: https://huggingface.co/blog/ngxson/common-ai-model-formats?utm_source=chatgpt.com "Common AI Model Formats - Hugging Face"
[20]: https://huggingface.co/docs/text-generation-inference/en/conceptual/safetensors?utm_source=chatgpt.com "Safetensors"
[21]: https://github.com/ggml-org/llama.cpp?utm_source=chatgpt.com "ggml-org/llama.cpp: LLM inference in C/C++"
[22]: https://docs.vllm.ai/en/v0.6.4/models/supported_models.html?utm_source=chatgpt.com "Supported Models - vLLM"

