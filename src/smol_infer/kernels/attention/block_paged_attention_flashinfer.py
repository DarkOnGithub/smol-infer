from __future__ import annotations

from collections.abc import Sequence
from itertools import accumulate
from typing import Any

import torch
from torch import Tensor

from smol_infer.kernels.attention.paged_attention import (
    PagedAttention,
    PagedAttentionSpec,
)
from smol_infer.kernels.attention.paged_attention_flashinfer import (
    FlashInferPagedAttention,
    _page_layout,
)
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

# FlashInfer's own windows move with each query. This one, compiled into its FA2
# kernels, is the same for a request's whole block. ``window_left`` only tells the
# kernels where to start reading, so it covers the whole history.
_VARIANT = """
struct BlockWindowAttention : AttentionVariantBase {
  static constexpr bool use_softmax = true;

  uint32_t qo_len, kv_len, window_left;
  float sm_scale_log2;

  template <typename Params>
  __device__ __host__ BlockWindowAttention(const Params& params, uint32_t batch_idx,
                                           uint8_t* smem_ptr) {
    qo_len = params.get_qo_len(batch_idx);
    kv_len = params.get_kv_len(batch_idx);
    window_left = kv_len;
    sm_scale_log2 = params.sm_scale * math::log2e;
  }

  REGISTER_LOGITS_MASK(params, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
    return int64_t(kv_idx) + qo_len + params.block_window > kv_len;
  })
};
"""


class FlashInferBlockPagedAttention(FlashInferPagedAttention):
    """Read blocks in place, for the attention of :class:`SDPABlockPagedAttention`.

    Without a window, this is FlashInfer's ordinary attention without causality.
    """

    def _create_wrapper(self, **options: Any) -> Any:
        import flashinfer

        spec = self.spec
        if spec.window is None:
            return super()._create_wrapper(**options)
        return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self._workspace,
            "NHD",
            backend="fa2",
            jit_args=[
                # Names the compiled module, so it must tell all of them apart.
                f"smol_infer_block_window_{spec.dtype}_{spec.head_dim}".replace(
                    ".", "_"
                ),
                spec.dtype,
                spec.dtype,
                spec.dtype,
                torch.int32,
                spec.head_dim,
                spec.head_dim,
                [],
                [],
                ["sm_scale", "block_window"],
                ["double", "int64_t"],
                "BlockWindowAttention",
                _VARIANT,
            ],
            jit_kwargs={"paged_kv_stride_mode": "equal"},
            # Otherwise the hook only runs where FlashInfer expects a mask's edge.
            variant_owns_mask=True,
            **options,
        )

    @profiled("block_paged_attention.flashinfer.plan")
    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        spec = self.spec
        self._wrapper.plan(
            torch.tensor([0, *accumulate(query_lens)], dtype=torch.int32),
            *_page_layout(spec, block_tables, seq_lens),
            spec.num_heads,
            spec.num_kv_heads,
            spec.head_dim,
            spec.block_size,
            causal=False,
            q_data_type=spec.dtype,
            kv_data_type=spec.dtype,
            sm_scale=spec.scale,
        )

    @profiled("block_paged_attention.flashinfer.run")
    def run(self, query: Tensor, key_cache: Tensor, value_cache: Tensor) -> Tensor:
        spec = self.spec
        extra: tuple[float, ...] = ()
        if spec.window is not None:
            scale = spec.head_dim**-0.5 if spec.scale is None else spec.scale
            extra = (scale, spec.window)
        return self._wrapper.run(query.contiguous(), (key_cache, value_cache), *extra)


@register_kernel(
    name="block_paged_attention",
    variant="flashinfer",
    backends={"cuda"},
    # FlashInfer cannot compile float32.
    optimized_for={torch.bfloat16, torch.float16},
)
def flashinfer_block_paged_attention(spec: PagedAttentionSpec) -> PagedAttention:
    """Create the FlashInfer executor."""
    return FlashInferBlockPagedAttention(spec)
