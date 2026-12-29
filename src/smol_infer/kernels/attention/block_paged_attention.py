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
from smol_infer.kernels.cache.paged import gather_paged_batch
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


class SDPABlockPagedAttention(PagedAttention):
    """Attention from blocks of queries that also see each other.

    Differs from :class:`PagedAttention` only in what is visible: all queries of a
    request see the same tokens, up to the last query. With a window, those start
    where the first query's window does. This suits heads that guess a whole block
    of tokens at once. All requests must have equally many queries.

    This reference gathers histories, padded to ``max_blocks`` or the longest one,
    before calling SDPA.
    """

    pads_histories = True

    def __init__(self, spec: PagedAttentionSpec, max_blocks: int | None = None) -> None:
        self.spec = spec
        self.max_blocks = max_blocks
        self._block_tables: Tensor | None = None
        self._lengths: Tensor | None = None
        self._mask: Tensor | None = None

    @profiled("block_paged_attention.sdpa.plan")
    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        device, block_size = self.spec.device, self.spec.block_size
        size = self.max_blocks
        if size is None:
            size = -(-max(seq_lens) // block_size)
            # Shapes can differ from the last plan's.
            self._block_tables = self._lengths = self._mask = None
        tables = [
            [*blocks[:size], *[0] * (size - len(blocks))] for blocks in block_tables
        ]
        self._block_tables = upload(tables, device, out=self._block_tables)
        self._lengths = upload(seq_lens, device, out=self._lengths)
        self._query_len = query_lens[0]
        positions = torch.arange(size * block_size, device=device)
        lengths = self._lengths[:, None]
        mask = positions < lengths
        if self.spec.window is not None:
            mask &= positions > lengths - self._query_len - self.spec.window
        # The same for every head and query.
        mask = mask[:, None, None]
        self._mask = mask if self._mask is None else self._mask.copy_(mask)

    @profiled("block_paged_attention.sdpa.run")
    def run(self, query: Tensor, key_cache: Tensor, value_cache: Tensor) -> Tensor:
        keys, values = (
            gather_paged_batch(
                cache,
                self._block_tables,
                self._lengths,
                self._block_tables.shape[1] * self.spec.block_size,
            )
            for cache in (key_cache, value_cache)
        )
        attended = F.scaled_dot_product_attention(
            query.unflatten(0, (-1, self._query_len)).transpose(1, 2),
            keys.transpose(1, 2),
            values.transpose(1, 2),
            attn_mask=self._mask,
            scale=self.spec.scale,
            enable_gqa=self.spec.num_heads != self.spec.num_kv_heads,
        )
        return attended.transpose(1, 2).flatten(0, 1)

    def fixed_decode(
        self, batch_size: int, query_len: int, max_blocks: int
    ) -> PagedAttention:
        return SDPABlockPagedAttention(self.spec, max_blocks)


@register_kernel(name="block_paged_attention", variant="sdpa")
def sdpa_block_paged_attention(spec: PagedAttentionSpec) -> PagedAttention:
    """Create the SDPA reference executor."""
    return SDPABlockPagedAttention(spec)
