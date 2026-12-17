from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import prod
from types import MappingProxyType

import torch

from smol_infer.components.mixins.attention_mixin import (
    AttentionMixin,
    CacheRetention,
    TensorSpec,
)
from smol_infer.config.cache_config import CacheConfig
from smol_infer.engine.cache.block_allocator import BlockAllocator

LayoutHook = Callable[[TensorSpec, tuple[int, ...]], Sequence[int]]


@dataclass(frozen=True, slots=True)
class CacheMetadata:
    """Immutable CPU execution metadata for one reservation.

    Tables and slot mappings are indexed by cache group. Each new-token slot is
    ``block_id * block_size + offset``; backends translate these coordinates
    into their physical layout.
    """

    block_tables: tuple[tuple[int, ...], ...]
    previous_seq_len: int
    num_new_tokens: int
    slot_mappings: tuple[tuple[int, ...], ...]

    @property
    def total_seq_len(self) -> int:
        return self.previous_seq_len + self.num_new_tokens

    @property
    def cached_lengths(self) -> tuple[int, ...]:
        return (self.previous_seq_len,) * len(self.block_tables)


class RequestCache:
    """Persistent block ownership and cached sequence length for one request.

    Block tables are indexed by cache group. The caller owns this
    object and calls :meth:`advance` after successful execution to record tokens
    that have actually been written. Per-step slot mappings live separately in
    :class:`CacheMetadata`; this object keeps no execution history.
    """

    __slots__ = (
        "_active",
        "_block_tables",
        "_cached_seq_len",
        "_owner_token",
        "_reserved_seq_len",
    )

    _owner_token: object
    _block_tables: tuple[tuple[int, ...], ...]
    _cached_seq_len: int
    _reserved_seq_len: int
    _active: bool

    def __init__(self, owner_token: object, group_count: int) -> None:
        self._owner_token = owner_token
        self._block_tables = ((),) * group_count
        self._cached_seq_len = 0
        self._reserved_seq_len = 0
        self._active = True

    @property
    def block_tables(self) -> tuple[tuple[int, ...], ...]:
        return self._block_tables

    @property
    def cached_seq_len(self) -> int:
        return self._cached_seq_len

    @property
    def active(self) -> bool:
        return self._active

    def advance(self, num_tokens: int) -> None:
        """Record successfully written tokens within the last reservation."""
        if not self._active:
            raise ValueError("RequestCache is inactive")
        if type(num_tokens) is not int or num_tokens < 0:
            raise ValueError("num_tokens must be a nonnegative integer")
        cached_seq_len = self._cached_seq_len + num_tokens
        if cached_seq_len > self._reserved_seq_len:
            raise ValueError("Cannot advance beyond the last reserved sequence length")
        self._cached_seq_len = cached_seq_len


class CacheManager:
    """Preallocate per-layer storage and manage full-attention block ownership.

    Grouping uses only ``CacheSpec.grouping_key`` and is performed once.
    ``layout_hook(spec, default_shape)`` optionally selects a backend's physical
    shape, preserving the number of entries but allowing any axis order. The
    default is ``(num_blocks, block_size, *spec.shape)``. The hook receives the
    tensor name and dtype through ``spec`` for layouts such as packed keys.
    Reading/writing these layouts remains the backend's responsibility.

    Reservation/release operate only on CPU metadata, never tensor storage.
    Calls must be serialized by the engine. The caller must ensure GPU work
    has completed before releasing blocks; this class does not synchronize.
    """

    def __init__(
        self,
        attention_layers: Iterable[AttentionMixin],
        config: CacheConfig,
        device: str | torch.device = "cuda",
        layout_hook: LayoutHook | None = None,
    ) -> None:
        self.config = config
        self._allocators: list[BlockAllocator] = []
        self._group_keys: list[tuple] = []
        self._group_layers: list[list[AttentionMixin]] = []
        self._layer_groups: dict[int, int] = {}
        self._cache_tensors: dict[int, Mapping[str, torch.Tensor]] = {}
        self._owner_token = object()
        key_to_group: dict[tuple, int] = {}

        for layer in attention_layers:
            layer_id = id(layer)
            if layer_id in self._layer_groups:
                continue
            spec = layer.get_cache_specs()
            if spec.retention != CacheRetention.FULL:
                raise NotImplementedError("Only FULL retention is supported")
            key = spec.grouping_key
            if key not in key_to_group:
                key_to_group[key] = len(self._allocators)
                self._group_keys.append(key)
                self._group_layers.append([])
                self._allocators.append(BlockAllocator(config.num_blocks))
            group_index = key_to_group[key]

            tensors: dict[str, torch.Tensor] = {}
            for tensor_spec in spec.tensors:
                if tensor_spec.name in tensors:
                    raise ValueError(
                        f"Duplicate cache tensor name: {tensor_spec.name!r}"
                    )
                default_shape = (
                    config.num_blocks,
                    config.block_size,
                    *tensor_spec.shape,
                )
                physical_shape = default_shape
                if layout_hook is not None:
                    physical_shape = tuple(layout_hook(tensor_spec, default_shape))
                    if any(type(dim) is not int or dim < 0 for dim in physical_shape):
                        raise ValueError(
                            "Layout dimensions must be nonnegative integers"
                        )
                    if prod(physical_shape) != prod(default_shape):
                        raise ValueError(
                            "Layout must preserve the number of cache entries"
                        )
                tensors[tensor_spec.name] = torch.empty(
                    physical_shape, dtype=tensor_spec.dtype, device=device
                )
            self._layer_groups[layer_id] = group_index
            self._group_layers[group_index].append(layer)
            self._cache_tensors[layer_id] = MappingProxyType(tensors)

    @property
    def group_count(self) -> int:
        return len(self._allocators)

    @property
    def group_keys(self) -> tuple[tuple, ...]:
        return tuple(self._group_keys)

    def get_cache_tensors(self, layer: AttentionMixin) -> Mapping[str, torch.Tensor]:
        """Return the layer's preallocated tensors by their declared names."""
        return self._cache_tensors[id(layer)]

    def get_group_index(self, layer: AttentionMixin) -> int:
        return self._layer_groups[id(layer)]

    def get_group_layers(self, group_index: int) -> tuple[AttentionMixin, ...]:
        if type(group_index) is not int or not 0 <= group_index < self.group_count:
            raise IndexError(f"Invalid cache group index: {group_index!r}")
        return tuple(self._group_layers[group_index])

    def create_request_cache(self) -> RequestCache:
        """Create an active request cache with no blocks or cached tokens."""
        return RequestCache(self._owner_token, self.group_count)

    def reserve(
        self, request_cache: RequestCache, num_new_tokens: int
    ) -> CacheMetadata:
        """Reserve blocks and return an immutable execution-metadata snapshot.

        Reservations operate only on CPU metadata and do not advance the cached
        length. Every group is preflighted before any physical blocks are
        reserved; failed capacity checks leave the request cache unchanged.
        Retrying without advancing reuses reserved but unwritten capacity.
        """
        if type(num_new_tokens) is not int or num_new_tokens < 0:
            raise ValueError("num_new_tokens must be a nonnegative integer")
        self._validate_request_cache(request_cache)

        previous_seq_len = request_cache.cached_seq_len
        total_seq_len = previous_seq_len + num_new_tokens
        block_size = self.config.block_size
        required_blocks = (total_seq_len + block_size - 1) // block_size
        previous_tables = request_cache.block_tables
        additional_counts = tuple(
            max(0, required_blocks - len(table)) for table in previous_tables
        )
        for allocator, count in zip(self._allocators, additional_counts):
            if not allocator.can_allocate(count):
                raise MemoryError("Insufficient free cache blocks")

        tables = tuple(
            table if count == 0 else table + tuple(allocator.allocate(count))
            for allocator, table, count in zip(
                self._allocators, previous_tables, additional_counts
            )
        )
        slots = tuple(
            tuple(
                table[position // block_size] * block_size + position % block_size
                for position in range(previous_seq_len, total_seq_len)
            )
            for table in tables
        )
        request_cache._block_tables = tables
        request_cache._reserved_seq_len = total_seq_len
        return CacheMetadata(tables, previous_seq_len, num_new_tokens, slots)

    def release(self, request_cache: RequestCache) -> None:
        """Return blocks after the caller ensures GPU work has completed.

        This method changes ownership metadata only; it does not synchronize
        the GPU or clear cache tensors.
        """
        self._validate_request_cache(request_cache)
        for allocator, blocks in zip(self._allocators, request_cache.block_tables):
            allocator.release(blocks)
        request_cache._block_tables = ((),) * self.group_count
        request_cache._cached_seq_len = 0
        request_cache._reserved_seq_len = 0
        request_cache._active = False

    def _validate_request_cache(self, request_cache: RequestCache) -> None:
        if not isinstance(request_cache, RequestCache):
            raise TypeError("request_cache must be a RequestCache")
        if request_cache._owner_token is not self._owner_token:
            raise ValueError("RequestCache belongs to a different CacheManager")
        if not request_cache.active:
            raise ValueError("RequestCache is inactive")
