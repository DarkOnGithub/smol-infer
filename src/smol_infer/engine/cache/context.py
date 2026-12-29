"""Cache operations a model uses during one packed forward."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import torch
from torch import Tensor

from smol_infer.components.mixins.attention_mixin import AttentionMixin
from smol_infer.device import upload
from smol_infer.engine.cache.metadata import CacheMetadata
from smol_infer.engine.cache.segments import SegmentedGraph
from smol_infer.kernels import (
    PagedAttention,
    PagedAttentionSpec,
    scatter_paged,
    use_kernel,
)
from smol_infer.kernels.attention.sparse_paged_attention import (
    IndexGroups,
    PoolKeys,
    SparsePagedAttentionSpec,
)

type AttentionSpec = PagedAttentionSpec | SparsePagedAttentionSpec
type States = tuple[Tensor, ...]
type RecurrentStep = Callable[..., tuple[Tensor, States]]
type RecurrentDecode = Callable[..., Tensor]
# Requests in a decode forward, tokens each adds, and the most blocks any may read.
type DecodeShape = tuple[int, int, int]

# Longest run of tokens per request that goes through a layer's ``decode``, which
# processes them one after another.
_MAX_DECODE_LENGTH = 16


@dataclass(frozen=True, slots=True)
class LayerCacheContext:
    """Model-facing bindings for one attention layer's cache storage.

    ``window`` is the attention window of SLIDING layers.
    """

    group_index: int
    tensors: Mapping[str, Tensor]
    window: int | None = None


class PagedExecutors:
    """A cache manager's attention executors.

    ``variant`` names the ``paged_attention`` kernel, or is ``None`` for the default
    of each spec. Other attention kernels always use their default.
    They outlive a forward because creating one can allocate a workspace and
    compile kernels. Layers of a cache group with equal specs share one.
    """

    def __init__(self, variant: str | None) -> None:
        self.variant = variant
        self._executors: dict[tuple[str, int, AttentionSpec], PagedAttention] = {}

    @property
    def pads_histories(self) -> bool:
        """Whether any executor created so far pads recorded decodes."""
        return any(executor.pads_histories for executor in self._executors.values())

    def get(self, kernel: str, group_index: int, spec: AttentionSpec) -> PagedAttention:
        executor = self._executors.get((kernel, group_index, spec))
        if executor is None:
            variant = self.variant if kernel == "paged_attention" else None
            factory = use_kernel(kernel, spec.device.type, variant, spec.dtype)
            executor = self._executors[kernel, group_index, spec] = factory(spec)
        return executor


class _GroupInputs(Protocol):
    """Device inputs of one forward that the layers of a cache group share.

    The first ``load`` creates the tensors. Later ones overwrite them in place,
    and only happen for decode forwards of an unchanged shape.
    """

    def load(self, metadata: Sequence[CacheMetadata]) -> None: ...


class _TokenSlots:
    """Physical slots of the pack's new keys and values."""

    def __init__(self, group_index: int, device: torch.device) -> None:
        self.group_index = group_index
        self.device = device
        self.slots: Tensor | None = None

    def load(self, metadata: Sequence[CacheMetadata]) -> None:
        self.slots = upload(
            [
                slot
                for item in metadata
                for slot in item.group_metadata[self.group_index].slot_mapping
            ],
            self.device,
            out=self.slots,
        )


class _PlannedAttention:
    """An attention executor planned for the pack."""

    def __init__(self, group_index: int, executor: PagedAttention) -> None:
        self.group_index = group_index
        self.executor = executor

    def load(self, metadata: Sequence[CacheMetadata]) -> None:
        groups = [item.group_metadata[self.group_index] for item in metadata]
        block_size = self.executor.spec.block_size
        self.executor.plan(
            [group.block_table for group in groups],
            # Histories start at the first block that a sliding window still holds.
            [
                item.total_seq_len - group.first_block * block_size
                for item, group in zip(metadata, groups)
            ],
            [item.num_new_tokens for item in metadata],
        )


@dataclass(frozen=True, slots=True)
class _RecurrentRows:
    """Requests that add equally many tokens, so they form a rectangular batch.

    Each adds ``length`` tokens. ``tokens`` holds their packed positions, or
    ``None`` if they are the whole pack. ``slots`` has a row of slots to read, a
    row to write, and a row of token counts after which to store the state.
    ``has_history`` is ``None`` when every row has a committed state.
    """

    count: int
    length: int
    tokens: Tensor | None
    slots: Tensor
    has_history: Tensor | None

    @property
    def can_decode(self) -> bool:
        return self.length <= _MAX_DECODE_LENGTH and self.has_history is None

    def batch(self, packed: Tensor) -> Tensor:
        """Turn ``[tokens, ...]`` into ``[rows, time, ...]``."""
        if self.tokens is not None:
            packed = packed.index_select(0, self.tokens)
        return packed.unflatten(0, (self.count, self.length))

    def read(self, cache: Tensor) -> Tensor:
        """Copy the committed states, with zeros for requests that have none."""
        states = cache.flatten(0, 1).index_select(0, self.slots[0])
        if self.has_history is not None:
            # Fill rather than multiply: unwritten slots may hold NaN.
            mask = self.has_history.view(-1, *[1] * (states.ndim - 1))
            states.masked_fill_(~mask, 0)
        return states


class _RecurrentBatches:
    """The pack's requests, grouped by how many tokens they add."""

    def __init__(self, group_index: int, device: torch.device) -> None:
        self.group_index = group_index
        self.device = device
        self.batches: list[_RecurrentRows] = []

    def _upload_slots(
        self, metadata: Sequence[CacheMetadata], out: Tensor | None = None
    ) -> Tensor:
        slots = [
            (*item.group_metadata[self.group_index].state_slots, item.state_length)
            for item in metadata
        ]
        return upload(list(zip(*slots)), self.device, out=out)

    def load(self, metadata: Sequence[CacheMetadata]) -> None:
        if self.batches:
            # Decoding requests form a single batch in which only slots change.
            self._upload_slots(metadata, out=self.batches[0].slots)
            return
        device = self.device
        by_length: dict[int, list[tuple[int, CacheMetadata]]] = {}
        offset = 0
        for item in metadata:
            by_length.setdefault(item.num_new_tokens, []).append((offset, item))
            offset += item.num_new_tokens
        for length, rows in by_length.items():
            has_history = [item.previous_seq_len > 0 for _, item in rows]
            tokens = None
            if len(by_length) > 1:
                tokens = upload(
                    [start + index for start, _ in rows for index in range(length)],
                    device,
                )
            self.batches.append(
                _RecurrentRows(
                    count=len(rows),
                    length=length,
                    tokens=tokens,
                    slots=self._upload_slots([item for _, item in rows]),
                    has_history=None
                    if all(has_history)
                    else upload(has_history, device, torch.bool),
                )
            )


@dataclass(frozen=True, slots=True)
class RecurrentCall:
    """One layer's :meth:`CacheContext.run_recurrent`, kept to be repeated."""

    layer: AttentionMixin
    step: RecurrentStep
    decode: RecurrentDecode | None
    inputs: tuple[Tensor, ...]


@dataclass(frozen=True, slots=True)
class CacheContext:
    """Cache inputs and operations for one model forward.

    Model tensors are packed: the first dimension holds the new tokens of every
    request, in reservation order, whatever mix of prefill and decode that is.
    Each reservation must add at least one token. Layers never see requests,
    blocks, or slots; allocation and request lifecycle stay with the manager.

    Host-built indices are uploaded by the first layer of a cache group and
    reused by the others, so uploads do not grow with the number of layers.

    ``decode_shape`` is set only for decode forwards to be recorded in a CUDA
    graph. All host-built inputs then live in tensors that ``reload`` overwrites.

    ``recorder`` is set only while recording any other forward. Operations then
    run between its graphs, and again on every replay with the context of that
    forward. Results have ``recorder.capacity`` rows.

    ``rewindable`` keeps the inputs of recurrent layers, so that ``rewind`` can
    store their states at an earlier token once it is known which to keep.
    """

    metadata: tuple[CacheMetadata, ...]
    layer_caches: Mapping[int, LayerCacheContext]
    executors: PagedExecutors
    decode_shape: DecodeShape | None = None
    recorder: SegmentedGraph | None = None
    rewindable: bool = False
    _shared: dict[Hashable, _GroupInputs] = field(
        default_factory=dict, repr=False, compare=False
    )
    _recurrent_calls: list[RecurrentCall] = field(
        default_factory=list, repr=False, compare=False
    )

    def get_layer_cache(self, layer: AttentionMixin) -> LayerCacheContext:
        return self.layer_caches[id(layer)]

    def reload(self, metadata: Sequence[CacheMetadata]) -> None:
        """Overwrite the inputs of a recorded forward for its next replay.

        The reservations must have the ``decode_shape`` this was created with.
        """
        for inputs in self._shared.values():
            inputs.load(metadata)

    def _share[T: _GroupInputs](self, key: Hashable, create: Callable[[], T]) -> T:
        inputs = self._shared.get(key)
        if inputs is None:
            inputs = self._shared[key] = create()
            inputs.load(self.metadata)
        return inputs

    def attend(
        self,
        layer: AttentionMixin,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        scale: float | None = None,
    ) -> Tensor:
        """Store new keys and values, then attend causally to each request's history.

        Inputs are ``[tokens, heads, dim]``; keys and values may have fewer
        heads. Returns the shape of ``query``. ``scale`` defaults to
        ``dim**-0.5``. The layer must declare FULL or SLIDING tensors ``key`` and
        ``value``.
        """
        self.write_kv(layer, key, value)
        return self.run_attention(layer, query, scale)

    def write_kv(self, layer: AttentionMixin, key: Tensor, value: Tensor) -> None:
        """First half of :meth:`attend`, for models that split the two."""
        if self.recorder is None:
            self._write_kv(layer, key, value)
        else:
            self.recorder.defer(
                lambda context, *inputs: context._write_kv(layer, *inputs), key, value
            )

    def _write_kv(self, layer: AttentionMixin, key: Tensor, value: Tensor) -> None:
        cache = self.get_layer_cache(layer)
        group = cache.group_index
        key_cache = cache.tensors["key"]
        slots = self._share(
            ("slots", group), lambda: _TokenSlots(group, key_cache.device)
        ).slots
        scatter_paged(key_cache, key, slots)
        scatter_paged(cache.tensors["value"], value, slots)

    def run_attention(
        self, layer: AttentionMixin, query: Tensor, scale: float | None = None
    ) -> Tensor:
        """Second half of :meth:`attend`: read the cache through the kernel."""
        if self.recorder is None:
            return self._run_attention(layer, query, scale)
        return self.recorder.run(
            lambda context, query: context._run_attention(layer, query, scale), query
        )

    def run_block_attention(
        self, layer: AttentionMixin, query: Tensor, scale: float | None = None
    ) -> Tensor:
        """Like :meth:`run_attention`, but all queries of a request see each other."""
        if self.recorder is None:
            return self._run_block_attention(layer, query, scale)
        return self.recorder.run(
            lambda context, query: context._run_block_attention(layer, query, scale),
            query,
        )

    def run_biased_attention(
        self,
        layer: AttentionMixin,
        query: Tensor,
        bias: Tensor,
        sink: Tensor,
        scale: float | None = None,
    ) -> Tensor:
        """Like :meth:`run_attention`, with logits that depend on distance.

        ``bias`` is ``[tokens, heads, extent]`` and adds ``bias[..., d]`` to the
        logit of the token ``d`` before the query's own, and nothing from ``extent``
        on. ``sink`` is ``[tokens, heads]``, the logit of an extra zero value.
        """
        if self.recorder is None:
            return self._run_biased_attention(layer, query, bias, sink, scale)
        return self.recorder.run(
            lambda context, *inputs: context._run_biased_attention(
                layer, *inputs, scale
            ),
            query,
            bias,
            sink,
        )

    def attend_sparse(
        self,
        layer: AttentionMixin,
        groups: IndexGroups,
        pool: PoolKeys,
        *inputs: Tensor,
    ) -> Tensor:
        """Like :meth:`attend`, but only to groups of tokens that score highest.

        ``inputs`` are packed: query, key, value, gate, index query, index key, and
        then further inputs of ``pool``. The layer must also declare a FULL tensor
        ``index_key``. The output is multiplied by ``sigmoid(gate)``.
        """
        if self.recorder is None:
            return self._attend_sparse(layer, groups, pool, *inputs)
        return self.recorder.run(
            lambda context, *inputs: context._attend_sparse(
                layer, groups, pool, *inputs
            ),
            *inputs,
        )

    def _attend_sparse(
        self,
        layer: AttentionMixin,
        groups: IndexGroups,
        pool: PoolKeys,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        gate: Tensor,
        index_query: Tensor,
        index_key: Tensor,
        *pool_inputs: Tensor,
    ) -> Tensor:
        self._write_kv(layer, key, value)
        cache = self.get_layer_cache(layer)
        key_cache, index_cache = cache.tensors["key"], cache.tensors["index_key"]
        spec = SparsePagedAttentionSpec(
            num_heads=query.shape[1],
            num_kv_heads=key_cache.shape[2],
            head_dim=key_cache.shape[3],
            block_size=key_cache.shape[1],
            dtype=key_cache.dtype,
            device=key_cache.device,
            groups=groups,
        )
        executor = self._plan("sparse_paged_attention", cache.group_index, spec)
        executor.write_index(index_cache, index_key, pool, *pool_inputs)
        return executor.run(
            query, gate, index_query, key_cache, cache.tensors["value"], index_cache
        )

    def _plan(self, kernel: str, group: int, spec: AttentionSpec) -> PagedAttention:
        """Return the executor for ``spec``, planned for this forward."""

        def create() -> _PlannedAttention:
            executor = self.executors.get(kernel, group, spec)
            if self.decode_shape is not None:
                executor = executor.fixed_decode(*self.decode_shape)
            return _PlannedAttention(group, executor)

        return self._share((kernel, group, spec), create).executor

    def _run_attention(
        self, layer: AttentionMixin, query: Tensor, scale: float | None
    ) -> Tensor:
        return self._attend_with("paged_attention", layer, scale, query)

    def _run_block_attention(
        self, layer: AttentionMixin, query: Tensor, scale: float | None
    ) -> Tensor:
        return self._attend_with("block_paged_attention", layer, scale, query)

    def _run_biased_attention(
        self,
        layer: AttentionMixin,
        query: Tensor,
        bias: Tensor,
        sink: Tensor,
        scale: float | None,
    ) -> Tensor:
        return self._attend_with(
            "biased_paged_attention", layer, scale, query, bias, sink
        )

    def _attend_with(
        self,
        kernel: str,
        layer: AttentionMixin,
        scale: float | None,
        query: Tensor,
        *extra: Tensor,
    ) -> Tensor:
        """Run ``kernel``, passing it ``extra`` after the query and caches."""
        cache = self.get_layer_cache(layer)
        key_cache = cache.tensors["key"]
        spec = PagedAttentionSpec(
            num_heads=query.shape[1],
            num_kv_heads=key_cache.shape[2],
            head_dim=key_cache.shape[3],
            block_size=key_cache.shape[1],
            dtype=key_cache.dtype,
            device=key_cache.device,
            scale=scale,
            window=cache.window,
        )

        executor = self._plan(kernel, cache.group_index, spec)
        return executor.run(query, key_cache, cache.tensors["value"], *extra)

    def run_recurrent(
        self,
        layer: AttentionMixin,
        step: RecurrentStep,
        *inputs: Tensor,
        decode: RecurrentDecode | None = None,
    ) -> Tensor:
        """Run ``step`` over each request's tokens, loading and storing its state.

        States are stored after each request's last token, or after fewer if its
        metadata says so. Output rows past that length mean nothing but are finite.

        ``inputs`` are packed ``[tokens, ...]``. ``step(states, *inputs)`` gets
        them as ``[rows, time, ...]`` and returns its ``[rows, time, ...]``
        output with the new states. States are ``[rows, *shape]`` in the order
        the layer declares them, zeroed for new requests, and are copies that
        ``step`` may modify. It is called once per distinct token count, so
        decoding requests share a call, as do equally long prompt chunks.

        ``decode(states, read_slots, write_slots, lengths, *inputs)`` optionally
        replaces ``step`` for requests that continue with a few tokens, to avoid
        copying states. It gets each state's whole storage as ``[slots, *shape]``.
        It must write the state after ``lengths[row]`` tokens to the row's write
        slot, which may equal its read slot. Only layers with a ``decode`` can be
        rewound within a device graph.
        """
        if self.recorder is None:
            return self._run_recurrent(layer, step, *inputs, decode=decode)
        return self.recorder.run(
            lambda context, *inputs: context._run_recurrent(
                layer, step, *inputs, decode=decode
            ),
            *inputs,
        )

    def _run_recurrent(
        self,
        layer: AttentionMixin,
        step: RecurrentStep,
        *inputs: Tensor,
        decode: RecurrentDecode | None,
    ) -> Tensor:
        call = RecurrentCall(layer, step, decode, inputs)
        if self.rewindable:
            self._recurrent_calls.append(call)
        output: Tensor | None = None
        for rows in self._recurrent_batches(call).batches:
            result = self._advance_states(call, rows).flatten(0, 1)
            if rows.tokens is None:
                return result
            if output is None:
                output = result.new_empty((inputs[0].shape[0], *result.shape[1:]))
            output.index_copy_(0, rows.tokens, result)
        return output

    def _recurrent_batches(self, call: RecurrentCall) -> _RecurrentBatches:
        cache = self.get_layer_cache(call.layer)
        group = cache.group_index
        device = next(iter(cache.tensors.values())).device
        return self._share(
            ("recurrent", group), lambda: _RecurrentBatches(group, device)
        )

    def _advance_states(self, call: RecurrentCall, rows: _RecurrentRows) -> Tensor:
        """Process ``rows``, store their states, and return ``[rows, time, ...]``."""
        tensors = tuple(self.get_layer_cache(call.layer).tensors.values())
        inputs = tuple(rows.batch(packed) for packed in call.inputs)
        if call.decode is not None and rows.can_decode:
            storage = tuple(tensor.flatten(0, 1) for tensor in tensors)
            return call.decode(storage, *rows.slots, *inputs)
        result, states = call.step(
            tuple(rows.read(tensor) for tensor in tensors), *inputs
        )
        for tensor, state in zip(tensors, states, strict=True):
            scatter_paged(tensor, state, rows.slots[1])
        return result

    def _shorten_states(self, call: RecurrentCall, rows: _RecurrentRows) -> None:
        """Replace stored states by those after each row's first tokens.

        ``step`` only returns states after its last token, so this takes one token
        at a time and picks each row's state when it gets there. Shapes thus do not
        depend on the lengths, which lets a device graph record it.
        """
        tensors = tuple(self.get_layer_cache(call.layer).tensors.values())
        inputs = tuple(rows.batch(packed) for packed in call.inputs)
        states = tuple(rows.read(tensor) for tensor in tensors)
        _, write_slots, lengths = rows.slots
        # Rows that keep all their tokens already have the right state.
        kept = [tensor.flatten(0, 1).index_select(0, write_slots) for tensor in tensors]
        for index in range(rows.length - 1):
            _, states = call.step(states, *(x[:, index : index + 1] for x in inputs))
            ends_here = lengths == index + 1
            kept = [
                torch.where(ends_here.view(-1, *[1] * (old.ndim - 1)), state, old)
                for state, old in zip(states, kept, strict=True)
            ]
        for tensor, state in zip(tensors, kept, strict=True):
            scatter_paged(tensor, state, write_slots)

    def take_recurrent_calls(self) -> tuple[RecurrentCall, ...]:
        """Return the calls of the forward that just ran, and forget them."""
        calls = tuple(self._recurrent_calls)
        self._recurrent_calls.clear()
        return calls

    def load_state_lengths(self, metadata: Sequence[CacheMetadata]) -> None:
        """Set after how many tokens :meth:`rewind` stores each recurrent state.

        Everything else must equal the metadata of the forward that just ran.
        """
        for inputs in self._shared.values():
            if isinstance(inputs, _RecurrentBatches):
                inputs.load(metadata)

    def rewind(self, calls: Sequence[RecurrentCall]) -> None:
        """Store recurrent states again, at the lengths loaded before.

        ``calls`` are those of the forward that just ran. Their layers start over
        from the committed states, which that forward left intact. Nothing else in
        the model needs to run again, because KV past a length is ignored.
        """
        for call in calls:
            for rows in self._recurrent_batches(call).batches:
                if call.decode is not None and rows.can_decode:
                    self._advance_states(call, rows)
                else:
                    self._shorten_states(call, rows)
