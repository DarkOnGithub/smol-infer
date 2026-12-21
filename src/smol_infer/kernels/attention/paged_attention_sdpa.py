from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from smol_infer.device import upload
from smol_infer.kernels.attention.paged_attention import (
    PagedAttention,
    PagedAttentionSpec,
)
from smol_infer.kernels.cache.paged import gather_paged
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


class SDPAPagedAttention(PagedAttention):
    """Reference that gathers each request's history before calling SDPA."""

    def __init__(self, spec: PagedAttentionSpec) -> None:
        self.spec = spec
        self._requests: list[tuple[int, Tensor, Tensor]] = []
        self._query_lens: list[int] = []

    @profiled("paged_attention.sdpa.plan")
    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        device = self.spec.device
        self._query_lens = list(query_lens)
        self._requests = []
        for blocks, seq_len, query_len in zip(block_tables, seq_lens, query_lens):
            block_table = upload(blocks, device)
            positions = torch.arange(seq_len, device=device)
            causal_mask = positions <= positions[seq_len - query_len :, None]
            self._requests.append((seq_len, block_table, causal_mask))

    @profiled("paged_attention.sdpa.run")
    def run(self, query: Tensor, key_cache: Tensor, value_cache: Tensor) -> Tensor:
        outputs = []
        for request_query, (seq_len, block_table, causal_mask) in zip(
            query.split(self._query_lens), self._requests
        ):
            keys = gather_paged(key_cache, block_table, seq_len)
            values = gather_paged(value_cache, block_table, seq_len)
            attended = F.scaled_dot_product_attention(
                request_query.transpose(0, 1).unsqueeze(0),
                keys.transpose(0, 1).unsqueeze(0),
                values.transpose(0, 1).unsqueeze(0),
                attn_mask=causal_mask,
                scale=self.spec.scale,
                enable_gqa=self.spec.num_heads != self.spec.num_kv_heads,
            )
            outputs.append(attended.squeeze(0).transpose(0, 1))
        return torch.cat(outputs)


@register_kernel(name="paged_attention", backends={"cpu", "cuda"}, variant="sdpa")
def sdpa_paged_attention(spec: PagedAttentionSpec) -> PagedAttention:
    """Create the SDPA reference executor."""
    return SDPAPagedAttention(spec)
