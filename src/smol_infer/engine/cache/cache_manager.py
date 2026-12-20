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
class FullCacheGroupMetadata:
    """Token-page coordinates for one full-attention cache group."""

    block_table: tuple[int, ...]
    slot_mapping: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RecurrentCacheGroupMetadata:
    """Committed and pending state slots for one recurrent cache group."""

    state_slots: tuple[int, int] | None


CacheGroupMetadata = FullCacheGroupMetadata | RecurrentCacheGroupMetadata


@dataclass(frozen=True, slots=True)
class CacheMetadata:
    """Immutable CPU execution metadata shared by a request's cache groups.

    Each group carries metadata specific to its retention strategy:
    :class:`FullCacheGroupMetadata` for token pages or
    :class:`RecurrentCacheGroupMetadata` for fixed-size recurrent state.
    """

    previous_seq_len: int
    num_new_tokens: int
    group_metadata: tuple[CacheGroupMetadata, ...]

    @property
    def total_seq_len(self) -> int:
        return self.previous_seq_len + self.num_new_tokens

    @property
    def cached_lengths(self) -> tuple[int, ...]:
        return (self.previous_seq_len,) * len(self.group_metadata)


@dataclass(frozen=True, slots=True)
class LayerCacheContext:
    """Model-facing bindings for one attention layer's cache storage."""

    group_index: int
    tensors: Mapping[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class CacheContext:
    """Read-only cache inputs for one model forward.

    Reservations are ordered like requests in the model input. Layer bindings
    expose the allocated tensors and group index without exposing the manager
    or its allocation and request-lifecycle operations.
    """

    metadata: tuple[CacheMetadata, ...]
    layer_caches: Mapping[int, LayerCacheContext]

    def get_layer_cache(self, layer: AttentionMixin) -> LayerCacheContext:
        return self.layer_caches[id(layer)]


class RequestCache:
    """Persistent block ownership and cached sequence length for one request.

    Block tables are indexed by cache group. The caller owns this
    object and calls :meth:`advance` after successful execution to record tokens
    that have actually been written. Per-step slot mappings live separately in
    :class:`CacheMetadata`; recurrent groups commit their pending state only
    when the full reserved extent is advanced.
    """

    __slots__ = (
        "_active",
        "_block_tables",
        "_cached_seq_len",
        "_has_recurrent_groups",
        "_owner_token",
        "_recurrent_read_buffer",
        "_reserved_seq_len",
    )

    _owner_token: object
    _block_tables: tuple[tuple[int, ...], ...]
    _cached_seq_len: int
    _reserved_seq_len: int
    _active: bool
    _recurrent_read_buffer: int
    _has_recurrent_groups: bool

    def __init__(
        self,
        owner_token: object,
        group_count: int,
        has_recurrent_groups: bool = False,
    ) -> None:
        self._owner_token = owner_token
        self._block_tables = ((),) * group_count
        self._cached_seq_len = 0
        self._reserved_seq_len = 0
        self._active = True
        self._recurrent_read_buffer = 0
        self._has_recurrent_groups = has_recurrent_groups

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
        """Commit successful tokens; recurrent groups require a full reservation."""
        if not self._active:
            raise ValueError("RequestCache is inactive")
        if type(num_tokens) is not int or num_tokens < 0:
            raise ValueError("num_tokens must be a nonnegative integer")
        reserved_extent = self._reserved_seq_len - self._cached_seq_len
        cached_seq_len = self._cached_seq_len + num_tokens
        if cached_seq_len > self._reserved_seq_len:
            raise ValueError("Cannot advance beyond the last reserved sequence length")
        if (
            self._has_recurrent_groups
            and reserved_extent > 0
            and num_tokens != reserved_extent
        ):
            raise ValueError(
                "Cannot partially advance when recurrent cache groups are present"
            )
        if (
            self._has_recurrent_groups
            and num_tokens == reserved_extent
            and num_tokens > 0
        ):
            self._recurrent_read_buffer = 1 - self._recurrent_read_buffer
        self._cached_seq_len = cached_seq_len


class CacheManager:
    """Preallocate per-layer storage and manage FULL and RECURRENT cache state.

    Grouping uses only ``CacheSpec.grouping_key`` and is performed once.
    ``layout_hook(spec, default_shape)`` optionally selects a backend's physical
    shape, preserving the number of entries but allowing any axis order. FULL
    tensors default to ``(num_blocks, block_size, *spec.shape)``; RECURRENT
    tensors default to ``(num_blocks, 2, *spec.shape)`` for committed and
    pending state, with one physical block per nonempty request regardless of
    ``block_size``. The hook receives the tensor name and dtype through
    ``spec``. Reading/writing these layouts remains the backend's
    responsibility.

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
        self._group_retentions: list[CacheRetention] = []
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
            if spec.retention not in (CacheRetention.FULL, CacheRetention.RECURRENT):
                raise NotImplementedError(
                    "Only FULL and RECURRENT retention are supported"
                )
            key = spec.grouping_key
            if key not in key_to_group:
                key_to_group[key] = len(self._allocators)
                self._group_keys.append(key)
                self._group_retentions.append(spec.retention)
                self._group_layers.append([])
                self._allocators.append(BlockAllocator(config.num_blocks))
            group_index = key_to_group[key]

            tensors: dict[str, torch.Tensor] = {}
            for tensor_spec in spec.tensors:
                if tensor_spec.name in tensors:
                    raise ValueError(
                        f"Duplicate cache tensor name: {tensor_spec.name!r}"
                    )
                if spec.retention == CacheRetention.FULL:
                    default_shape = (
                        config.num_blocks,
                        config.block_size,
                        *tensor_spec.shape,
                    )
                else:
                    default_shape = (
                        config.num_blocks,
                        2,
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

        self._group_capacities = (config.num_blocks,) * len(self._allocators)

    @property
    def group_count(self) -> int:
        return len(self._allocators)

    @property
    def group_keys(self) -> tuple[tuple, ...]:
        return tuple(self._group_keys)

    @property
    def group_capacities(self) -> tuple[int, ...]:
        """Return each cache group's fixed physical block capacity."""
        return self._group_capacities

    @property
    def group_usage(self) -> tuple[int, ...]:
        """Return the number of allocated physical blocks in each group."""
        return tuple(
            capacity - allocator.num_available_blocks
            for capacity, allocator in zip(self._group_capacities, self._allocators)
        )

    def capacity_bound(self, max_seq_len: int) -> tuple[int, ...]:
        """Return conservative per-group blocks needed through ``max_seq_len``."""
        if type(max_seq_len) is not int or max_seq_len < 0:
            raise ValueError("max_seq_len must be a nonnegative integer")
        return tuple(
            self._required_block_count(retention, max_seq_len)
            for retention in self._group_retentions
        )

    def _required_block_count(
        self, retention: CacheRetention, total_seq_len: int
    ) -> int:
        if retention == CacheRetention.FULL:
            block_size = self.config.block_size
            return (total_seq_len + block_size - 1) // block_size
        return int(total_seq_len > 0)

    def get_cache_tensors(self, layer: AttentionMixin) -> Mapping[str, torch.Tensor]:
        """Return the layer's preallocated tensors by their declared names."""
        return self._cache_tensors[id(layer)]

    def get_group_index(self, layer: AttentionMixin) -> int:
        return self._layer_groups[id(layer)]

    def create_cache_context(self, metadata: Sequence[CacheMetadata]) -> CacheContext:
        """Bind reservations to model-facing per-layer cache tensors.

        The scheduler calls this after reserving request capacity, then passes
        the returned view through ``ForwardContext``. The model never needs the
        manager itself.
        """
        reservations = tuple(metadata)
        for reservation in reservations:
            if not isinstance(reservation, CacheMetadata):
                raise TypeError("metadata entries must be CacheMetadata instances")
            if len(reservation.group_metadata) != self.group_count:
                raise ValueError("metadata cache group count does not match manager")
            for retention, group_metadata in zip(
                self._group_retentions, reservation.group_metadata
            ):
                if retention == CacheRetention.FULL and not isinstance(
                    group_metadata, FullCacheGroupMetadata
                ):
                    raise ValueError("full cache group metadata has the wrong type")
                if retention == CacheRetention.RECURRENT and not isinstance(
                    group_metadata, RecurrentCacheGroupMetadata
                ):
                    raise ValueError(
                        "recurrent cache group metadata has the wrong type"
                    )

        layer_caches = {
            layer_id: LayerCacheContext(
                group_index=self._layer_groups[layer_id],
                tensors=tensors,
            )
            for layer_id, tensors in self._cache_tensors.items()
        }
        return CacheContext(reservations, MappingProxyType(layer_caches))

    def get_group_layers(self, group_index: int) -> tuple[AttentionMixin, ...]:
        if type(group_index) is not int or not 0 <= group_index < self.group_count:
            raise IndexError(f"Invalid cache group index: {group_index!r}")
        return tuple(self._group_layers[group_index])

    def create_request_cache(self) -> RequestCache:
        """Create an active request cache with no blocks or cached tokens."""
        return RequestCache(
            self._owner_token,
            self.group_count,
            has_recurrent_groups=CacheRetention.RECURRENT in self._group_retentions,
        )

    def reserve(
        self, request_cache: RequestCache, num_new_tokens: int
    ) -> CacheMetadata:
        """Reserve blocks and return an immutable execution-metadata snapshot.

        Reservations operate only on CPU metadata and do not advance the cached
        length. Every group is preflighted before any physical blocks are
        reserved; failed capacity checks leave the request cache unchanged.
        Retrying without advancing reuses reserved capacity and the same pending
        recurrent-state buffer. A recurrent state is committed only by advancing
        the full nonzero reservation.
        """
        if type(num_new_tokens) is not int or num_new_tokens < 0:
            raise ValueError("num_new_tokens must be a nonnegative integer")
        self._validate_request_cache(request_cache)

        previous_seq_len = request_cache.cached_seq_len
        total_seq_len = previous_seq_len + num_new_tokens
        block_size = self.config.block_size
        previous_tables = request_cache.block_tables
        additional_counts = tuple(
            max(
                0,
                self._required_block_count(retention, total_seq_len) - len(table),
            )
            for retention, table in zip(self._group_retentions, previous_tables)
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
            (
                tuple(
                    table[position // block_size] * block_size + position % block_size
                    for position in range(previous_seq_len, total_seq_len)
                )
                if retention == CacheRetention.FULL
                else ()
            )
            for retention, table in zip(self._group_retentions, tables)
        )
        group_metadata: list[CacheGroupMetadata] = []
        for retention, table, slot_mapping in zip(
            self._group_retentions, tables, slots
        ):
            if retention == CacheRetention.FULL:
                group_metadata.append(FullCacheGroupMetadata(table, slot_mapping))
                continue

            state_slots = None
            if table:
                state_slots = (
                    table[0] * 2 + request_cache._recurrent_read_buffer,
                    table[0] * 2 + (1 - request_cache._recurrent_read_buffer),
                )
            group_metadata.append(RecurrentCacheGroupMetadata(state_slots))

        request_cache._block_tables = tables
        request_cache._reserved_seq_len = total_seq_len
        return CacheMetadata(previous_seq_len, num_new_tokens, tuple(group_metadata))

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
        request_cache._recurrent_read_buffer = 0
        request_cache._active = False

    def _validate_request_cache(self, request_cache: RequestCache) -> None:
        if not isinstance(request_cache, RequestCache):
            raise TypeError("request_cache must be a RequestCache")
        if request_cache._owner_token is not self._owner_token:
            raise ValueError("RequestCache belongs to a different CacheManager")
        if not request_cache.active:
            raise ValueError("RequestCache is inactive")
