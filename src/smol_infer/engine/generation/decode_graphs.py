"""Replay decode forwards from device graphs instead of launching each operation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from smol_infer.device import upload
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.context import CacheContext, DecodeShape
from smol_infer.engine.cache.metadata import CacheMetadata, FullCacheGroupMetadata
from smol_infer.model.base_model import BaseModel
from smol_infer.model.forward_context import ForwardContext

# Bounds memory when batch sizes keep changing; the least recently used go first.
MAX_GRAPHS = 32
# Short histories share one shape, so early growth does not record again.
MIN_BLOCKS = 16


@dataclass(frozen=True, slots=True)
class _DecodeGraph:
    """A recorded forward and the device buffers it reads and writes."""

    graph: torch.cuda.CUDAGraph
    input_ids: Tensor
    positions: Tensor
    context: CacheContext
    logits: Tensor


def _decode_shape(metadata: Sequence[CacheMetadata]) -> DecodeShape:
    """Return the batch size, tokens per request, and a rounded-up block count.

    Doubling keeps the number of recordings logarithmic in sequence length.
    """
    most_blocks = max(
        (
            len(group.block_table)
            for item in metadata
            for group in item.group_metadata
            if isinstance(group, FullCacheGroupMetadata)
        ),
        default=0,
    )
    blocks = MIN_BLOCKS
    while blocks < most_blocks:
        blocks *= 2
    return len(metadata), metadata[0].num_new_tokens, blocks


class DecodeGraphs:
    """Run forwards in which every request decodes exactly one token.

    A small model's decode step is limited by the host launching thousands of
    operations. A graph launches them all at once, but fixes every shape and
    address, so there is one per :data:`DecodeShape`. Graphs share a memory pool,
    which is safe because only one forward is in flight.

    A shape is recorded the second time it occurs, since one seen once, such as
    while a batch drains, would not repay the extra launch.

    This is CUDA only. ``torch.accelerator.Graph`` is the device-neutral API, but
    PyTorch (up to 2.16) does not implement it for CUDA, the only accelerator our
    kernels support. See https://github.com/pytorch/pytorch/pull/171313.
    """

    def __init__(self, model: BaseModel, cache_manager: CacheManager) -> None:
        self.model = model
        self.cache_manager = cache_manager
        self.device = next(model.parameters()).device
        self._pool = torch.cuda.graph_pool_handle()
        self._seen: set[DecodeShape] = set()
        self._graphs: dict[DecodeShape, _DecodeGraph] = {}

    def __len__(self) -> int:
        return len(self._graphs)

    def run(
        self,
        token_ids: Sequence[int],
        positions: Sequence[int],
        metadata: Sequence[CacheMetadata],
    ) -> Tensor:
        """Return ``[requests, vocab]`` logits, valid until the next call."""
        shape = _decode_shape(metadata)
        recorded = self._graphs.pop(shape, None)
        if recorded is not None:
            self._graphs[shape] = recorded  # Now the most recently used.
            upload(token_ids, self.device, out=recorded.input_ids)
            upload(positions, self.device, out=recorded.positions)
            recorded.context.reload(metadata)
            recorded.graph.replay()
            return recorded.logits

        should_record = shape in self._seen
        self._seen.add(shape)
        context = self.cache_manager.create_cache_context(
            metadata, shape if should_record else None
        )
        input_ids = upload(token_ids, self.device)
        position_ids = upload(positions, self.device)
        # This also uploads the context's inputs, which must not be recorded.
        logits = self._forward(input_ids, position_ids, context)
        if should_record:
            if len(self._graphs) >= MAX_GRAPHS:
                del self._graphs[next(iter(self._graphs))]
            graph = torch.cuda.CUDAGraph()
            # Recording does not execute, so the step above is not repeated.
            with torch.cuda.graph(graph, pool=self._pool):
                output = self._forward(input_ids, position_ids, context)
            self._graphs[shape] = _DecodeGraph(
                graph, input_ids, position_ids, context, output
            )
        return logits

    def _forward(
        self, input_ids: Tensor, positions: Tensor, context: CacheContext
    ) -> Tensor:
        hidden_states = self.model(
            input_ids, positions, forward_context=ForwardContext(cache=context)
        )
        return self.model.compute_logits(hidden_states)
