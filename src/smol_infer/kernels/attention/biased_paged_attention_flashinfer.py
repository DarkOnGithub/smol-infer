from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from smol_infer.kernels.attention.biased_paged_attention import BiasedPagedAttention
from smol_infer.kernels.attention.paged_attention import PagedAttentionSpec
from smol_infer.kernels.attention.paged_attention_flashinfer import (
    FlashInferPagedAttention,
)
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

_DTYPES = {torch.bfloat16: "nv_bfloat16", torch.float16: "half"}

# Compiled into FlashInfer's FA2 kernels, which call these hooks for each logit.
# ``kv_idx`` counts from the start of the request's history, whose last ``qo_len``
# tokens are the queries. Padding rows have a ``qo_idx`` past them.
_VARIANT = """
struct DistanceBiasAttention : AttentionVariantBase {
  static constexpr bool use_softmax = true;

  uint32_t qo_len, kv_len, window_left;
  int64_t first_query;
  float scale, sm_scale_log2;

  template <typename Params>
  __device__ __host__ DistanceBiasAttention(const Params& params, uint32_t batch_idx,
                                            uint8_t* smem_ptr) {
    qo_len = params.get_qo_len(batch_idx);
    kv_len = params.get_kv_len(batch_idx);
    window_left = (params.window_left >= 0) ? params.window_left : kv_len;
    first_query = params.q_indptr[batch_idx];
    scale = params.sm_scale;
    sm_scale_log2 = math::log2e;
  }

  REGISTER_LOGITS_TRANSFORM(params, logits, batch_idx, qo_idx, kv_idx, qo_head_idx,
                            kv_head_idx, {
    const int64_t distance = int64_t(kv_len) - qo_len + qo_idx - kv_idx;
    float bias = 0.f;
    if (qo_idx < qo_len && distance >= 0 && distance < params.extent) {
      const int64_t row = (first_query + qo_idx) * params.num_qo_heads + qo_head_idx;
      bias = float(params.distance_bias[row * params.extent + distance]);
    }
    return logits * scale + bias;
  })

  REGISTER_LOGITS_MASK(params, batch_idx, qo_idx, kv_idx, qo_head_idx, kv_head_idx, {
    return kv_idx + qo_len + window_left >= kv_len + qo_idx;
  })
};
"""


class FlashInferBiasedPagedAttention(FlashInferPagedAttention, BiasedPagedAttention):
    """FlashInfer's paged attention with our bias compiled into it.

    Reads the bias in place, so that nothing grows with the number of queries times
    their history. Plans, workspaces, and recorded decodes are those of
    :class:`FlashInferPagedAttention`.
    """

    def _create_wrapper(self, **options: Any) -> Any:
        import flashinfer

        spec = self.spec
        dtype = _DTYPES[spec.dtype]
        slides = spec.window is not None
        return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self._workspace,
            "NHD",
            backend="fa2",
            jit_args=[
                # Names the compiled module, so it must tell all of them apart.
                f"smol_infer_distance_bias_{dtype}_{spec.head_dim}_swa_{slides}",
                spec.dtype,
                spec.dtype,
                spec.dtype,
                torch.int32,
                spec.head_dim,
                spec.head_dim,
                ["distance_bias"],
                [dtype],
                ["sm_scale", "extent"],
                ["double", "int64_t"],
                "DistanceBiasAttention",
                _VARIANT,
            ],
            jit_kwargs={
                "use_sliding_window": slides,
                "paged_kv_stride_mode": "equal",
            },
            **options,
        )

    @profiled("biased_paged_attention.flashinfer.run")
    def run(  # type: ignore[override]
        self,
        query: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        bias: Tensor,
        sink: Tensor,
    ) -> Tensor:
        spec = self.spec
        scale = spec.head_dim**-0.5 if spec.scale is None else spec.scale
        attended, log_sum = self._wrapper.run(
            query.contiguous(),
            (key_cache, value_cache),
            bias.contiguous(),
            scale,
            bias.shape[-1],
            return_lse=True,
        )
        # The sink's value is zero, so it only takes a share of the probability
        # from the others: exp(sink) / (exp(sink) + sum(exp(logits))).
        kept = log_sum.mul_(math.log(2)).sub_(sink).sigmoid_()
        return attended.mul_(kept.unsqueeze(-1))


@register_kernel(
    name="biased_paged_attention",
    variant="flashinfer",
    backends={"cuda"},
    # FlashInfer cannot compile float32.
    optimized_for={torch.bfloat16, torch.float16},
)
def flashinfer_biased_paged_attention(spec: PagedAttentionSpec) -> BiasedPagedAttention:
    """Create the FlashInfer executor."""
    return FlashInferBiasedPagedAttention(spec)
