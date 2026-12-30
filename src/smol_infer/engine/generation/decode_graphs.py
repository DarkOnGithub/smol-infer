"""Replay decode forwards from device graphs instead of launching each operation."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.context import CacheContext, DecodeShape, RecurrentCall
from smol_infer.engine.cache.metadata import CacheMetadata, FullCacheGroupMetadata
from smol_infer.engine.cache.segments import borrow, without_garbage_collection
from smol_infer.model.base_model import BaseModel

logger = logging.getLogger(__name__)

# Bounds memory when batch sizes keep changing; the least recently used go first.
MAX_GRAPHS = 32
# Where the block count matters, short histories share one shape, so early growth
# does not record again.
MIN_BLOCKS = 16

# Called as ``forward(input_ids, positions, context, *inputs)``.
type DecodeForward = Callable[..., tuple[Tensor, ...]]


def can_record(model: BaseModel, device_graphs: bool) -> bool:
    device = next(model.parameters()).device
    return device_graphs and device.type == "cuda" and model.supports_device_graphs


@dataclass(frozen=True, slots=True)
class DecodeRun:
    """Outputs of a decode forward, and what is needed to rewind its states."""

    outputs: tuple[Tensor, ...]
    _context: CacheContext
    # Either the layers to launch again, or a recording of doing so.
    _calls: tuple[RecurrentCall, ...] = ()
    _rewind_graph: torch.cuda.CUDAGraph | None = None

    def rewind(self, metadata: Sequence[CacheMetadata]) -> None:
        """Store recurrent states at the shorter lengths in ``metadata``.

        Only valid until the next run, and for forwards of several tokens.
        """
        self._context.load_state_lengths(metadata)
        if self._rewind_graph is None:
            self._context.rewind(self._calls)
        else:
            self._rewind_graph.replay()


@dataclass(frozen=True, slots=True)
class _DecodeGraph:
    """A recorded forward and the device buffers it reads and writes."""

    graph: torch.cuda.CUDAGraph
    inputs: tuple[Tensor, ...]
    run: DecodeRun


def _decode_shape(
    metadata: Sequence[CacheMetadata], cache_manager: CacheManager
) -> DecodeShape:
    """Return the batch size, tokens per request, and a limit on their blocks.

    The limit is the whole cache unless attention pads histories to it. Then it is
    the longest history, rounded up by doubling, which keeps the number of
    recordings logarithmic in sequence length.
    """
    batch_size, num_tokens = len(metadata), metadata[0].num_new_tokens
    if not cache_manager.pads_histories:
        return batch_size, num_tokens, cache_manager.config.num_blocks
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
    return batch_size, num_tokens, blocks


class DecodeGraphs:
    """Run forwards in which every request adds the same few tokens.

    A small model's decode step is limited by the host launching thousands of
    operations. A graph launches them all at once, but fixes every shape and
    address, so there is one per :data:`DecodeShape`. Graphs share a memory pool,
    which is safe because forwards run in order on one stream.

    A shape is recorded the second time it occurs, since one seen once, such as
    while a batch drains, would not repay the extra launch. With ``record`` off,
    every forward launches normally.

    ``forward`` must not refer to the owner of this object, which would leave dead
    graphs and their memory to the garbage collector.

    This is CUDA only. ``torch.accelerator.Graph`` is the device-neutral API, but
    PyTorch (up to 2.16) does not implement it for CUDA, the only accelerator our
    kernels support. See https://github.com/pytorch/pytorch/pull/171313.
    """

    def __init__(
        self, forward: DecodeForward, cache_manager: CacheManager, *, record: bool
    ) -> None:
        self._forward = forward
        self.cache_manager = cache_manager
        self.record = record
        self._pool = torch.cuda.graph_pool_handle() if record else None
        self._seen: set[DecodeShape] = set()
        self._graphs: dict[DecodeShape, _DecodeGraph] = {}

    def __len__(self) -> int:
        return len(self._graphs)

    def run(
        self,
        input_ids: Tensor,
        positions: Tensor,
        metadata: Sequence[CacheMetadata],
        *inputs: Tensor,
    ) -> DecodeRun:
        """Return the forward's outputs, valid until the next call.

        All tensors have one row per token, and further ``inputs`` keep their
        shape between calls of equal :data:`DecodeShape`.
        """
        shape = _decode_shape(metadata, self.cache_manager)
        inputs = (input_ids, positions, *inputs)
        recorded = self._graphs.pop(shape, None)
        if recorded is not None:
            self._graphs[shape] = recorded  # Now the most recently used.
            for buffer, value in zip(recorded.inputs, inputs, strict=True):
                buffer.copy_(value)
            recorded.run._context.reload(metadata)
            recorded.graph.replay()
            return recorded.run

        should_record = self.record and shape in self._seen
        self._seen.add(shape)
        context = self.cache_manager.create_cache_context(
            metadata, shape if should_record else None, rewindable=shape[1] > 1
        )
        if should_record:
            # Later replays overwrite these, so they cannot belong to the caller.
            inputs = tuple(value.clone() for value in inputs)
        # This also uploads the context's inputs, which must not be recorded.
        outputs = self._forward(*inputs[:2], context, *inputs[2:])
        calls = context.take_recurrent_calls()
        if should_record:
            self._record(shape, context, inputs)
        return DecodeRun(outputs, context, calls)

    def _record(
        self, shape: DecodeShape, context: CacheContext, inputs: tuple[Tensor, ...]
    ) -> None:
        if len(self._graphs) >= MAX_GRAPHS:
            evicted = next(iter(self._graphs))
            del self._graphs[evicted]
            logger.debug("evicted decode graph for shape %s", evicted)
        logger.debug("recording decode graph for shape %s", shape)
        graph = torch.cuda.CUDAGraph()
        # Recording does not execute, so the forward that just ran is not repeated.
        with without_garbage_collection(), torch.cuda.graph(graph, pool=self._pool):
            outputs = self._forward(*inputs[:2], context, *inputs[2:])
        # Holding their inputs keeps the next recording from overwriting them.
        calls = context.take_recurrent_calls()
        rewind_graph = None
        if calls:
            rewind_graph = torch.cuda.CUDAGraph()
            with (
                without_garbage_collection(),
                torch.cuda.graph(rewind_graph, pool=self._pool),
            ):
                context.rewind(calls)
        # From here on, other shapes may reuse the memory, since results are only
        # valid until the next run. Logits would otherwise add up to a lot.
        outputs = tuple(map(borrow, outputs))
        run = DecodeRun(outputs, context, _rewind_graph=rewind_graph)
        self._graphs[shape] = _DecodeGraph(graph, inputs, run)
