from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType

import torch

from smol_infer.components.mixins.attention_mixin import (
    AttentionMixin,
    CacheRetention,
)
from smol_infer.config.cache_config import CacheConfig
from smol_infer.engine.cache.block_allocator import BlockAllocator
from smol_infer.engine.cache.context import CacheContext, LayerCacheContext
from smol_infer.engine.cache.metadata import (
    CacheGroupMetadata,
    CacheMetadata,
    FullCacheGroupMetadata,
    RecurrentCacheGroupMetadata,
)
from smol_infer.engine.cache.request_cache import RequestCache
from smol_infer.engine.cache.storage import LayoutHook, allocate_layer_tensors

logger = logging.getLogger(__name__)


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
        capacities: list[int] = []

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
                capacities.append(
                    config.max_requests
                    if spec.retention == CacheRetention.RECURRENT
                    else config.num_blocks
                )
                self._allocators.append(BlockAllocator(capacities[-1]))
            group_index = key_to_group[key]

            self._cache_tensors[layer_id] = allocate_layer_tensors(
                spec,
                capacities[group_index],
                config.block_size,
                device,
                layout_hook,
            )
            self._layer_groups[layer_id] = group_index
            self._group_layers[group_index].append(layer)

        self._group_capacities = tuple(capacities)
        logger.debug(
            "allocated %.1f MiB of cache on %s: groups of %s blocks",
            sum(
                tensor.nbytes
                for tensors in self._cache_tensors.values()
                for tensor in tensors.values()
            )
            / 2**20,
            device,
            self._group_capacities,
        )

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

    def additional_blocks(
        self, request_cache: RequestCache, num_new_tokens: int
    ) -> tuple[int, ...]:
        """Return the per-group blocks ``reserve`` would allocate.

        Blocks left over from a failed forward count as already held.
        """
        total_seq_len = request_cache.cached_seq_len + num_new_tokens
        return tuple(
            max(0, self._required_block_count(retention, total_seq_len) - len(table))
            for retention, table in zip(
                self._group_retentions, request_cache.block_tables
            )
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
        additional_counts = self.additional_blocks(request_cache, num_new_tokens)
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
