"""Record a forward as device graphs, with its cache operations in between."""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from smol_infer.engine.cache.context import CacheContext

# Called as ``operation(context, *inputs)`` with the inputs' real rows.
type CacheOperation = Callable[..., Tensor | None]


@contextmanager
def without_garbage_collection() -> Iterator[None]:
    """Keep the garbage collector from freeing dead engines during a recording.

    Freeing the graphs of one aborts the recording. Engines are only left to the
    collector if a caller has them in a reference cycle, such as a traceback.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_enabled:
            gc.enable()


def borrow(tensor: Tensor) -> Tensor:
    """Alias graph pool memory without keeping it allocated.

    Later segments can then reuse it, which is safe because replays run in
    recording order. The pool itself lives as long as its graphs.
    """
    owner = tensor.untyped_storage()
    storage = torch._C._construct_storage_from_data_pointer(
        owner.data_ptr(), tensor.device, owner.nbytes()
    )
    alias = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
    return alias.set_(storage, tensor.storage_offset(), tensor.shape, tensor.stride())


@dataclass(slots=True)
class _Segment:
    """One graph and the cache operations to run after it.

    ``output`` receives the last operation's result, for the next graph to read.
    """

    graph: torch.cuda.CUDAGraph
    operations: list[tuple[CacheOperation, tuple[Tensor, ...]]] = field(
        default_factory=list
    )
    output: Tensor | None = None

    def run_operations(self, context: CacheContext, num_tokens: int) -> Tensor | None:
        result = None
        for operation, inputs in self.operations:
            result = operation(context, *(packed[:num_tokens] for packed in inputs))
        return result


class SegmentedGraph:
    """A packed forward of up to ``capacity`` tokens.

    Graphs hold everything that treats rows independently, and always process
    ``capacity`` rows. Cache operations depend on how tokens divide into
    requests, so they run normally between graphs, on the real rows only.
    Padding thus never reaches the cache, whatever its rows contain.

    Unlike a plain CUDA graph, recording also executes the forward: operations
    need the values of the segment before them.
    """

    def __init__(self, capacity: int, pool: Any, stream: torch.cuda.Stream) -> None:
        self.capacity = capacity
        self._pool = pool
        # Only for capturing, which the default stream does not support.
        self._capture_stream = stream
        self._segments: list[_Segment] = []

    def record(
        self, forward: Callable[[], Tensor], context: CacheContext, num_tokens: int
    ) -> Tensor:
        """Run ``forward``, whose cache context must record to this graph."""
        self._context = context
        self._num_tokens = num_tokens
        self._stream = torch.cuda.current_stream()
        self._result: Tensor | None = None
        with without_garbage_collection():
            self._begin()
            try:
                output = forward()
            except BaseException:
                if torch.cuda.is_current_stream_capturing():
                    self._segments[-1].graph.capture_end()
                torch.cuda.set_stream(self._stream)
                raise
            self._end()
        del self._context, self._result
        return output

    def replay(self, context: CacheContext, num_tokens: int) -> None:
        """Repeat the forward for other requests, overwriting its output."""
        for segment in self._segments:
            segment.graph.replay()
            result = segment.run_operations(context, num_tokens)
            if segment.output is not None:
                segment.output[:num_tokens].copy_(result)

    def defer(self, operation: CacheOperation, *inputs: Tensor) -> None:
        """Record an operation without a result, to run before the next one."""
        self._segments[-1].operations.append((operation, inputs))

    def run(self, operation: CacheOperation, *inputs: Tensor) -> Tensor:
        """Record an operation that returns a row for each input row."""
        self.defer(operation, *inputs)
        self._end()
        segment = self._segments[-1]
        self._result = segment.run_operations(self._context, self._num_tokens)
        segment.operations = [
            (operation, tuple(map(borrow, inputs)))
            for operation, inputs in segment.operations
        ]
        self._begin()
        # Allocated while capturing, so that it comes from the graph pool.
        output = self._result.new_empty((self.capacity, *self._result.shape[1:]))
        segment.output = borrow(output)
        return output

    def _begin(self) -> None:
        torch.cuda.set_stream(self._capture_stream)
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=self._pool)
        self._segments.append(_Segment(graph))

    def _end(self) -> None:
        graph = self._segments[-1].graph
        graph.capture_end()
        torch.cuda.set_stream(self._stream)
        if self._result is not None:
            self._segments[-2].output[: self._num_tokens].copy_(self._result)
        graph.replay()
