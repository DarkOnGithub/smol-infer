"""Replay prefill and mixed forwards from device graphs around cache operations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from smol_infer.device import upload
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.metadata import CacheMetadata
from smol_infer.engine.cache.segments import SegmentedGraph
from smol_infer.model.base_model import BaseModel
from smol_infer.model.forward_context import ForwardContext

# Longer forwards are limited by the device, so padding would only slow them. The
# sizes up to here also need just twelve graphs, so none are ever dropped.
MAX_TOKENS = 256


def _capacity(num_tokens: int) -> int:
    """Round up to a multiple of 16, or to four sizes per doubling above 64."""
    step = max(16, 1 << max(0, (num_tokens - 1).bit_length() - 3))
    return -(-num_tokens // step) * step


@dataclass(frozen=True, slots=True)
class _PrefillGraph:
    """A recorded forward and the device buffers it reads and writes."""

    graph: SegmentedGraph
    input_ids: Tensor
    positions: Tensor
    hidden_states: Tensor


class PrefillGraphs:
    """Run forwards of any mix of prompt chunks and decoding requests.

    There is one graph per token count, rounded up and padded. It fits any split
    into requests; see :class:`SegmentedGraph`. A size is recorded the second time
    it occurs. Graphs share a memory pool, which is safe because only one forward
    is in flight.
    """

    def __init__(self, model: BaseModel, cache_manager: CacheManager) -> None:
        self.model = model
        self.cache_manager = cache_manager
        self.device = next(model.parameters()).device
        self._pool = torch.cuda.graph_pool_handle()
        self._stream = torch.cuda.Stream(self.device)
        self._seen: set[int] = set()
        self._graphs: dict[int, _PrefillGraph] = {}

    def __len__(self) -> int:
        return len(self._graphs)

    def run(
        self,
        token_ids: Sequence[int],
        positions: Sequence[int],
        metadata: Sequence[CacheMetadata],
    ) -> Tensor | None:
        """Return hidden states, valid until the next call, with padding rows last.

        Returns ``None`` without running anything if the forward should launch
        normally.
        """
        num_tokens = len(token_ids)
        capacity = _capacity(num_tokens)
        if capacity > MAX_TOKENS:
            return None
        if capacity not in self._seen:
            self._seen.add(capacity)
            return None
        padding = [0] * (capacity - num_tokens)
        token_ids = [*token_ids, *padding]
        positions = [*positions, *padding]
        recorded = self._graphs.get(capacity)
        if recorded is not None:
            upload(token_ids, self.device, out=recorded.input_ids)
            upload(positions, self.device, out=recorded.positions)
            context = self.cache_manager.create_cache_context(metadata)
            recorded.graph.replay(context, num_tokens)
            return recorded.hidden_states

        graph = SegmentedGraph(capacity, self._pool, self._stream)
        context = self.cache_manager.create_cache_context(metadata, recorder=graph)
        input_ids = upload(token_ids, self.device)
        position_ids = upload(positions, self.device)
        hidden_states = graph.record(
            lambda: self.model(
                input_ids, position_ids, forward_context=ForwardContext(cache=context)
            ),
            context,
            num_tokens,
        )
        self._graphs[capacity] = _PrefillGraph(
            graph, input_ids, position_ids, hidden_states
        )
        return hidden_states
