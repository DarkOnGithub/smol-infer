# Engine map

The engine provides continuous text generation, request cache management, and reference kernels. One model and its exclusively owned cache manager serve waiting and active requests under separate scheduling limits. Model internals are outside this map.

| Start here | Read when changing… |
| --- | --- |
| [Continuous generation](generation.md) | Admission, scheduling limits, chunked prefill, token emission, speculative decoding, cancellation, retirement, or execution-mode measurements. |
| [Cache lifecycle](cache.md) | Request progress, physical block ownership, prefix caching, cache groups, or the metadata supplied to a forward pass. |
| [Backends and kernels](backends.md) | Kernel dispatch, reference tensor operations, or adding a backend. |
| [Quantized weights](quantization.md) | GGUF loading, the packed weight format, quantized layers, or adding a tensor type. |
| [Telemetry and logging](telemetry.md) | Forward or cache measurements, kernel profiling, or log messages. |
| [HTTP server](server.md) | The OpenAI-compatible API, driving the engine from asyncio, or streaming text. |

## Execution boundary

```mermaid
flowchart LR
    Caller -->|submit, cancel, step| Engine[Generation engine]
    Engine -->|admit, reserve, commit, release| CacheManager
    CacheManager -->|cache context| Engine
    Engine -->|packed tokens, positions, forward context| Model[Model forward]
    Model -->|attend, run_recurrent| Context[CacheContext]
    CacheManager -->|storage, executors| Context
    Context -->|slots, block tables| Kernels[Kernels]
    Model -->|hidden states and selected logits| Engine
    Engine -->|retired output by request ID| Caller
```

## Model registry

[`@register_model`](../src/smol_infer/model/registry.py) maps the `architectures` name of a Hugging Face config to a `BaseModel` that uses the checkpoint's parameter names. `resolve_model(config)` returns its `ModelInfo` without loading weights, and rejects unknown architectures and quantization methods the model does not declare. Models register on import from [`model/__init__.py`](../src/smol_infer/model/__init__.py). Add a capability to `ModelInfo` only when something checks it.

## Adding a model

[`load_model(model_id, device, dtype)`](../src/smol_infer/model/loader.py) uses our implementation of a registered architecture and otherwise runs the Hugging Face one through [`TransformersModel`](../src/smol_infer/model/hf/model.py). Prefer the adapter for coverage; write a native model to optimize or study an architecture. With `gguf=...`, weights come from a [GGUF file](quantization.md) instead, for models whose tensors we map.

**Native.** Layers see packed `[tokens, hidden]` states and contain only model math. Attention layers declare `key` and `value` tensors and call `cache.attend`; recurrent layers declare their states and call `cache.run_recurrent`. See the [forward contract](cache.md#operations-during-a-forward). Compute [rotary embeddings](../src/smol_infer/components/rotary.py) once per forward.

**Adapter.** HF keeps its weights and layer code. Its cache `update` maps to `write_kv`, a registered attention function to `run_attention`, and each recurrent module runs inside `run_recurrent`, which keeps packed requests apart. HF marks some kernels as replaceable under names that model families share; [`adapter/kernels`](../src/smol_infer/model/hf/adapter/kernels/__init__.py) swaps in ours for the gated delta rule and RMS norms, per model instance. Qwen3.5's linear attention block, also used by its MoE variant, gets more: [`GatedDeltaLayer`](../src/smol_infer/model/hf/qwen35/gated_delta.py) runs its convolution and delta rule through the [`GatedDeltaMixer`](../src/smol_infer/components/gated_delta.py) of our native model, which updates states in place and rewinds them in one pass. Everything else, such as Mamba scans and causal convolutions, stays HF's. One-token probes find each layer's tensor shapes, so no per-model code is needed. [`load_mtp`](../src/smol_infer/model/hf/mtp.py) loads a multi-token prediction head as Transformers' `MtpModel`, whose layer then uses our cache like the others. The adapter takes over the HF model and head passed to it. Outside the families below, construction rejects layers other than full attention, sliding windows, or recurrent state, and models that change logits after the output head in any way but `final_logit_softcapping`. It depends on `transformers` internals, hence the narrow version range; run [`test_transformers_model.py`](../tests/model/test_transformers_model.py) when changing it.

Families that need more than that have an `adapter` module in their folder under [`model/hf`](../src/smol_infer/model/hf/), listed in [`families.py`](../src/smol_infer/model/hf/adapter/families.py). Its `adapt(decoder)` replaces forwards on that model's modules and returns the cache layers that HF indexes and the engine layers that own storage. These differ when one HF layer has keys and values as well as states, or runs several times per forward. HF code that derives masks, distances, or lengths from the sequence dimension is wrong for packs and has to be replaced.

Check a port with reduced models: `python -m tools.reduced NAME PATH` writes a small random checkpoint in the published format, and `python -m tools.parity PATH` compares our next-token distributions with those of Transformers and vLLM at every token. Rounding changes many tokens of random models in bfloat16, so `--dtype float32` is the sharper test of logic.

## Engine boundary

[ForwardContext](../src/smol_infer/model/forward_context.py) carries the cache context; there is no uncached forward. `BaseModel.cache_layers()` lists the layers a `CacheManager` allocates for. The generation engine advances progress only after successful retirement and owns cache lifetime. Direct model callers can still manage this lifecycle themselves. [EngineConfig](../src/smol_infer/config/engine_config.py) wraps model configuration; [SchedulerConfig](../src/smol_infer/config/scheduler_config.py) supplies scheduling limits separately.
