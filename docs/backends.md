# Backends and kernels

This page covers kernel registration, device selection, and the reference operations used with engine caches. For allocation, ownership, and request lifecycle see [Cache lifecycle](cache.md).

## Kernel registry and extension boundary

[`register_kernel`](../src/smol_infer/kernels/registry.py) registers a callable under `(name, variant)` and declares which backends it accepts. Only `cpu` and `cuda` are recognized. Registration rejects duplicate name/variant pairs and returns the original function. [`use_kernel`](../src/smol_infer/kernels/registry.py) validates the requested backend and returns the selected function; it does not dispatch per call or fall back to another implementation.

Without a variant, `use_kernel(name, backend, dtype=dtype)` returns the one registered as `optimized_for` that dtype on that backend, or else the reference, which declares no such dtypes. `flashinfer` and `fla` declare bfloat16 and float16, so CPU and float32 get `sdpa` and `torch`. The `triton` decode kernel is also exact in float32 and declares it too. The choice depends only on those arguments: an optimized kernel that cannot handle an input raises.

Label a kernel with [`@profiled`](../src/smol_infer/telemetry/kernels.py) below `@register_kernel` so profiler traces attribute its time; label `plan` and `run` when the registered callable is a factory. See [Telemetry](telemetry.md).

Kernel modules register by import: [`kernels/__init__.py`](../src/smol_infer/kernels/__init__.py) imports the attention and cache reference implementations. An extension can register another implementation using the same API and declare its supported CPU/CUDA backends; its module must be imported before lookup. Current integration is narrower than the registry API: [`Qwen35GatedDeltaNet`](../src/smol_infer/model/qwen35/components.py) and the Hugging Face adapter always use the default `gated_delta_rule`. `CacheContext` and the `sdpa` attention kernel call the paged gather/scatter functions directly, so registering alternate variants for those names does not replace those call sites.

## Device selection

There is no engine-wide backend option in [`EngineConfig`](../src/smol_infer/config/engine_config.py); it contains the model config. The model's device is determined by the caller (for example, `model.to(device)`). `CacheManager` separately allocates cache tensors on its `device` argument, which defaults to `cuda`; callers must keep it aligned with the model's tensors. Cache layout customization and allocation contracts are covered in [cache.md](cache.md).

Host-built index and mask tensors on the inference path go through [`upload`](../src/smol_infer/device.py). Constructing them with `torch.tensor(..., device=...)` instead blocks the host until queued CUDA work drains.

The gated delta rule follows the device and dtype of its input tensors. Full attention follows those of the cache tensors, unless `CacheManager(paged_attention=...)` names a variant.

## Reference kernels and hot-path limits

- [`PagedAttention`](../src/smol_infer/kernels/attention/paged_attention.py) is the attention contract. `use_kernel("paged_attention", backend, variant)` returns a factory that takes a `PagedAttentionSpec` and creates an executor. Call `plan` once per forward with host-side block tables and lengths, then `run` for every layer that shares the spec and cache group. Queries are packed, so one plan can mix decode and prefill, and `run` reads `(blocks, block_size, kv_heads, dim)` caches after the caller scatters new keys and values. Every model reaches it through [`CacheContext`](cache.md#operations-during-a-forward), which shares one executor per cache group across layers and plans it once per forward. `fixed_decode(batch_size, max_blocks)` returns an executor for one decode shape whose plans overwrite the same tensors, so its `run` can be recorded in a device graph.
  - [`sdpa`](../src/smol_infer/kernels/attention/paged_attention_sdpa.py) is the reference, for CPU and CUDA. It gathers histories and calls PyTorch SDPA: once over padded histories for decode-only plans, and per request otherwise. Gathering costs memory and time that grow with batch × context.
  - [`flashinfer`](../src/smol_infer/kernels/attention/paged_attention_flashinfer.py) is CUDA only and reads blocks in place. Each executor owns a 128 MiB device workspace, shared with its fixed decode executors, which add 8 MiB each. The first decode and prefill plans for a new spec compile kernels for several seconds; FlashInfer caches them on disk. It cannot compile every shape and dtype (`float32` and `head_dim` 4 fail); name `sdpa` for half-precision models with such head sizes.
- `gated_delta_rule` advances recurrent states over `[batch, time, heads, dim]` inputs.
  - [`torch`](../src/smol_infer/kernels/attention/gated_delta_rule.py) is the reference, for CPU and CUDA. It processes inputs in float32. Prompts run in 64-token chunks: one triangular solve yields a chunk's state updates, so only chunks are sequential, not tokens. Single tokens, as in decode, apply the recurrence directly. Cached calls return the final state for the caller to store.
  - [`fla`](../src/smol_infer/kernels/attention/gated_delta_rule_fla.py) is CUDA only and runs prompts through the Triton kernels of flash-linear-attention, in the same state layout. Single tokens go to `torch`; native models decode through the next kernel instead. Intermediates are rounded to the input dtype, and float32 inputs also differ from the reference by about 1e-3, so the default keeps float32 on `torch`. The first prompt for new head sizes or a new dtype compiles for up to a minute; Triton caches the result on disk, but each process still spends about a second choosing among the compiled kernels.
- `gated_delta_decode` advances cached states by one token per row, straight from read slots to write slots. It also computes Qwen's decay and beta from the raw projections. States take about 19 MB per request in Qwen3.5-0.8B, so passes over them dominate large decode batches. [`torch`](../src/smol_infer/kernels/attention/gated_delta_rule.py) is the reference and copies them several times; [`triton`](../src/smol_infer/kernels/attention/gated_delta_decode_triton.py) reads and writes them once. Read and write slots must differ, because an abandoned forward must not change committed state.
- `quantized_linear` multiplies `[tokens, columns]` inputs by a packed weight. See [Quantized weights](quantization.md#layers-and-kernels) for its variants.
- [`scatter_paged`](../src/smol_infer/kernels/cache/paged.py) writes entries to linear physical slots; [`gather_paged`](../src/smol_infer/kernels/cache/paged.py) copies a request's logical prefix out of physical blocks. They do not allocate blocks or manage ownership. The caller must reserve slots and ensure scatter destinations are unique and all indices are in range: values are not checked, because reading them back would synchronize CUDA with the host. Gather materializes the requested sequence rather than exposing physical pages to attention.

## Useful tests

- [`tests/kernels/cache/test_cache_ops.py`](../tests/kernels/cache/test_cache_ops.py) covers paged gather/scatter layouts, casts, and invalid inputs; it also resolves the `torch` variants explicitly through `use_kernel`.
- [`tests/kernels/attention/`](../tests/kernels/attention) compares the FlashInfer and FLA kernels with their references and paged attention with contiguous causal attention, including unwritten NaN slots.
- [`tests/kernels/quantized/`](../tests/kernels/quantized) compares packed weights and the Triton kernel with dense matrices.
- [`tests/model/qwen35/test_qwen35_cache.py`](../tests/model/qwen35/test_qwen35_cache.py) checks chunked and batched Qwen3.5 forwards against one whole-prompt forward, including CPU and CUDA cases when CUDA is available, and recurrent delta-rule continuation/empty chunks.
