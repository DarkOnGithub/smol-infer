from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence

import torch
from torch import Tensor

from smol_infer.device import upload
from smol_infer.kernels.attention.paged_attention import (
    PagedAttention,
    PagedAttentionSpec,
)
from smol_infer.kernels.cache.paged import gather_paged_batch
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


class BiasedPagedAttention(PagedAttention):
    """Paged attention with a bias per distance and one sink per query and head.

    It is planned like :class:`PagedAttention`.
    """

    @abstractmethod
    def run(  # type: ignore[override]
        self,
        query: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        bias: Tensor,
        sink: Tensor,
    ) -> Tensor:
        """Attend ``(total_queries, heads, dim)`` and return the same shape.

        ``bias`` is ``(total_queries, heads, extent)``. Entry ``d`` is added to the
        logit of the token ``d`` before the query's own; tokens further back get
        none. ``sink`` is ``(total_queries, heads)``, the logit of an extra token
        whose value is zero. Queries and caches are as in
        :meth:`PagedAttention.run`, and ``bias`` has their dtype.
        """


class _TorchBiasedDecode(BiasedPagedAttention):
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

    def run(  # type: ignore[override]
        self,
        query: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        bias: Tensor,
        sink: Tensor,
    ) -> Tensor:
        spec = self.spec
        history = self.max_blocks * spec.block_size
        # [requests, history, heads, dim]
        keys, values = (
            gather_paged_batch(cache, self._block_tables, self._lengths, history)
            .float()
            .repeat_interleave(spec.num_heads // spec.num_kv_heads, dim=2)
            for cache in (key_cache, value_cache)
        )
        # [requests, queries, heads, ...]
        queries, bias, sink = (
            packed.unflatten(0, (-1, self.query_len)).float()
            for packed in (query, bias, sink)
        )
        steps = torch.arange(history, device=query.device)
        positions = self._lengths[:, None] - self.query_len + steps[: self.query_len]
        # [requests, queries, 1, history]
        distance = (positions[..., None] - steps)[:, :, None]

        scale = spec.head_dim**-0.5 if spec.scale is None else spec.scale
        logits = torch.einsum("rqhd,rkhd->rqhk", queries, keys) * scale
        extent = bias.shape[-1]
        nearest = distance.clamp(0, extent - 1).expand_as(logits)
        logits += bias.gather(-1, nearest).masked_fill_(distance >= extent, 0)
        hidden = distance < 0
        if spec.window is not None:
            hidden = hidden | (distance >= spec.window)
        logits.masked_fill_(hidden, -torch.inf)
        weights = torch.cat((logits, sink[..., None]), dim=-1).softmax(dim=-1)
        attended = torch.einsum("rqhk,rkhd->rqhd", weights[..., :-1], values)
        return attended.flatten(0, 1).to(query.dtype)

    def fixed_decode(
        self, batch_size: int, query_len: int, max_blocks: int
    ) -> BiasedPagedAttention:
        return _TorchBiasedDecode(self.spec, query_len, max_blocks)


class TorchBiasedPagedAttention(BiasedPagedAttention):
    """Reference that gathers each request's history and computes every logit."""

    pads_histories = True

    def __init__(self, spec: PagedAttentionSpec) -> None:
        self.spec = spec
        self._requests: list[_TorchBiasedDecode] = []
        self._query_lens: list[int] = []

    @profiled("biased_paged_attention.torch.plan")
    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        self._query_lens = list(query_lens)
        self._requests = []
        for blocks, seq_len, query_len in zip(block_tables, seq_lens, query_lens):
            num_blocks = (seq_len + self.spec.block_size - 1) // self.spec.block_size
            request = _TorchBiasedDecode(self.spec, query_len, num_blocks)
            request.plan([blocks], [seq_len], [query_len])
            self._requests.append(request)

    @profiled("biased_paged_attention.torch.run")
    def run(  # type: ignore[override]
        self,
        query: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        bias: Tensor,
        sink: Tensor,
    ) -> Tensor:
        parts = zip(*(packed.split(self._query_lens) for packed in (query, bias, sink)))
        outputs = [
            request.run(request_query, key_cache, value_cache, *extras)
            for request, (request_query, *extras) in zip(self._requests, parts)
        ]
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def fixed_decode(
        self, batch_size: int, query_len: int, max_blocks: int
    ) -> BiasedPagedAttention:
        return _TorchBiasedDecode(self.spec, query_len, max_blocks)


@register_kernel(name="biased_paged_attention", variant="torch")
def torch_biased_paged_attention(spec: PagedAttentionSpec) -> BiasedPagedAttention:
    """Create the reference executor."""
    return TorchBiasedPagedAttention(spec)
