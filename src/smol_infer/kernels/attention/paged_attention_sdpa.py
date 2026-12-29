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
from smol_infer.kernels.cache.paged import gather_paged, gather_paged_batch
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


class _SDPADecode(PagedAttention):
    """Attend ``query_len`` queries per request over padded histories.

    Every history is padded to ``max_blocks``.
    """

    pads_histories = True

    def __init__(
        self, spec: PagedAttentionSpec, query_len: int, max_blocks: int
    ) -> None:
        self.spec = spec
        self.query_len = query_len
        self.max_blocks = max_blocks
        self._block_tables: Tensor | None = None
        self._lengths: Tensor | None = None
        self._mask: Tensor | None = None

    @profiled("paged_attention.sdpa.plan")
    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        device, size = self.spec.device, self.max_blocks
        tables = [
            [*blocks[:size], *[0] * (size - len(blocks))] for blocks in block_tables
        ]
        self._block_tables = upload(tables, device, out=self._block_tables)
        self._lengths = upload(seq_lens, device, out=self._lengths)
        positions = torch.arange(size * self.spec.block_size, device=device)
        # Each query sees the history up to and including its own token.
        visible = self._lengths[:, None] - torch.arange(
            self.query_len - 1, -1, -1, device=device
        )
        mask = (positions < visible[..., None])[:, None]
        if self.spec.window is not None:
            mask &= (positions >= visible[..., None] - self.spec.window)[:, None]
        self._mask = mask if self._mask is None else self._mask.copy_(mask)

    @profiled("paged_attention.sdpa.run")
    def run(self, query: Tensor, key_cache: Tensor, value_cache: Tensor) -> Tensor:
        keys, values = (
            gather_paged_batch(
                cache,
                self._block_tables,
                self._lengths,
                self.max_blocks * self.spec.block_size,
            )
            for cache in (key_cache, value_cache)
        )
        attended = F.scaled_dot_product_attention(
            query.unflatten(0, (-1, self.query_len)).transpose(1, 2),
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
        return _SDPADecode(self.spec, query_len, max_blocks)


class SDPAPagedAttention(PagedAttention):
    """Reference that gathers each request's history before calling SDPA.

    Decode-only plans share one call over padded histories. Other plans call
    SDPA per request, because padding would waste work on uneven prefills.
    """

    pads_histories = True

    def __init__(self, spec: PagedAttentionSpec) -> None:
        self.spec = spec
        self._decode: _SDPADecode | None = None
        self._requests: list[tuple[int, Tensor, Tensor | None, bool]] = []
        self._query_lens: list[int] = []

    @profiled("paged_attention.sdpa.plan")
    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        device = self.spec.device
        self._decode = None
        if len(query_lens) > 1 and all(length == 1 for length in query_lens):
            block_size = self.spec.block_size
            max_blocks = (max(seq_lens) + block_size - 1) // block_size
            self._decode = _SDPADecode(self.spec, 1, max_blocks)
            self._decode.plan(block_tables, seq_lens, query_lens)
            return
        self._query_lens = list(query_lens)
        self._requests = []
        for blocks, seq_len, query_len in zip(block_tables, seq_lens, query_lens):
            # One query sees everything, and a whole prompt is plainly causal;
            # neither needs a mask, which would rule out faster SDPA kernels.
            mask = None
            window = self.spec.window
            slides = window is not None and seq_len > window
            is_causal = 1 < query_len == seq_len and not slides
            if slides or 1 < query_len < seq_len:
                positions = torch.arange(seq_len, device=device)
                queries = positions[seq_len - query_len :, None]
                mask = positions <= queries
                if slides:
                    mask &= positions > queries - window
            self._requests.append((seq_len, upload(blocks, device), mask, is_causal))

    def fixed_decode(
        self, batch_size: int, query_len: int, max_blocks: int
    ) -> PagedAttention:
        return _SDPADecode(self.spec, query_len, max_blocks)

    @profiled("paged_attention.sdpa.run")
    def run(self, query: Tensor, key_cache: Tensor, value_cache: Tensor) -> Tensor:
        if self._decode is not None:
            return self._decode.run(query, key_cache, value_cache)
        enable_gqa = self.spec.num_heads != self.spec.num_kv_heads
        outputs = []
        for request_query, (seq_len, block_table, mask, is_causal) in zip(
            query.split(self._query_lens), self._requests
        ):
            keys = gather_paged(key_cache, block_table, seq_len)
            values = gather_paged(value_cache, block_table, seq_len)
            attended = F.scaled_dot_product_attention(
                request_query.transpose(0, 1).unsqueeze(0),
                keys.transpose(0, 1).unsqueeze(0),
                values.transpose(0, 1).unsqueeze(0),
                attn_mask=mask,
                is_causal=is_causal,
                scale=self.spec.scale,
                enable_gqa=enable_gqa,
            )
            outputs.append(attended.squeeze(0).transpose(0, 1))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


@register_kernel(name="paged_attention", backends={"cpu", "cuda"}, variant="sdpa")
def sdpa_paged_attention(spec: PagedAttentionSpec) -> PagedAttention:
    """Create the SDPA reference executor."""
    return SDPAPagedAttention(spec)
