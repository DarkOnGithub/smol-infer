from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, slots=True)
class PagedAttentionSpec:
    """Shape, storage, and scaling shared by every layer using one executor.

    ``num_heads`` must be a multiple of ``num_kv_heads``. ``dtype`` applies to
    queries and caches. ``scale`` defaults to ``head_dim**-0.5``. With a
    ``window``, a query sees its own token and the ``window - 1`` before it.
    """

    num_heads: int
    num_kv_heads: int
    head_dim: int
    block_size: int
    dtype: torch.dtype
    device: torch.device
    scale: float | None = None
    window: int | None = None


class PagedAttention(ABC):
    """Causal attention from packed queries to paged keys and values.

    Call :meth:`plan` once per forward, then :meth:`run` for each layer. Layers
    may share an executor when they share a spec and a cache group. Planning
    uploads the request layout once, so ``run`` needs no host data. A new plan
    replaces the previous one.
    """

    spec: PagedAttentionSpec
    # Whether decoding costs more with a higher ``max_blocks``, because histories
    # are padded to it. Otherwise it only sizes a buffer.
    pads_histories: bool

    @abstractmethod
    def plan(
        self,
        block_tables: Sequence[Sequence[int]],
        seq_lens: Sequence[int],
        query_lens: Sequence[int],
    ) -> None:
        """Set each request's physical blocks, total length, and query length.

        The queries are the last ``query_lens[i]`` of ``seq_lens[i]`` tokens, so
        one plan can mix decode and prefill. Query lengths must be positive.
        Tables may hold more blocks than the length needs.
        """

    @abstractmethod
    def run(self, query: Tensor, key_cache: Tensor, value_cache: Tensor) -> Tensor:
        """Attend ``(total_queries, heads, dim)`` and return the same shape.

        Queries are packed in request order. Caches have shape
        ``(blocks, block_size, kv_heads, dim)`` and must already contain the
        queried tokens' entries.
        """

    @abstractmethod
    def fixed_decode(
        self, batch_size: int, query_len: int, max_blocks: int
    ) -> PagedAttention:
        """Return an executor whose ``run`` can be recorded in a device graph.

        It only plans ``query_len`` queries for each of ``batch_size`` requests,
        reading at most ``max_blocks`` blocks each. Plans overwrite the same device
        tensors, so a graph recorded after one plan replays correctly after
        another. It may share scratch memory with this executor.
        """
