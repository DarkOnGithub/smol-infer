from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType

import torch

from smol_infer.components.mixins.attention_mixin import (
    AttentionMixin,
    CacheRetention,
)
from smol_infer.config.cache_config import CacheConfig
from smol_infer.engine.cache.block_allocator import BlockAllocator
from smol_infer.engine.cache.context import (
    CacheContext,
    DecodeShape,
    LayerCacheContext,
    PagedExecutors,
)
from smol_infer.engine.cache.metadata import (
    CacheGroupMetadata,
    CacheMetadata,
    FullCacheGroupMetadata,
    RecurrentCacheGroupMetadata,
)
from smol_infer.engine.cache.request_cache import RequestCache
from smol_infer.engine.cache.segments import SegmentedGraph
from smol_infer.engine.cache.storage import LayoutHook, allocate_layer_tensors

logger = logging.getLogger(__name__)


class CacheManager:
    """Preallocate per-layer storage and manage FULL and RECURRENT cache state.

    Grouping uses only ``CacheSpec.grouping_key`` and is performed once.
    ``layout_hook(spec, default_shape)`` optionally selects a backend's physical
    shape, preserving the number of entries but allowing any axis order. FULL
    tensors default to ``(num_blocks, block_size, *spec.shape)``; RECURRENT
    tensors default to ``(num_slots // 2, 2, *spec.shape)``. Their allocation
    unit is one state slot, and a nonempty request holds two: committed and
    pending state. The hook receives the tensor name and dtype through
    ``spec``. Reading/writing these layouts remains the backend's
    responsibility.

    Reservation/release operate only on CPU metadata, never tensor storage.
    Calls must be serialized by the engine. The caller must ensure GPU work
    has completed before releasing blocks; this class does not synchronize.

    With prefix caching, ``commit`` publishes finished blocks under a hash of the
    whole prefix they end, and ``match_prefix`` gives a new request references to
    them. Published contents are never written again: matches cover full blocks
    only, so a request's next tokens always go to blocks of its own.

    ``paged_attention`` names the ``paged_attention`` kernel variant that reads
    FULL groups. By default that is ``flashinfer`` for half precision on CUDA,
    which reads blocks in place and compiles on first use, and ``sdpa`` otherwise.
    Name ``sdpa`` for head sizes that FlashInfer cannot compile.
    """

    def __init__(
        self,
        attention_layers: Iterable[AttentionMixin],
        config: CacheConfig,
        device: str | torch.device = "cuda",
        layout_hook: LayoutHook | None = None,
        paged_attention: str | None = None,
    ) -> None:
        self.config = config
        self._executors = PagedExecutors(paged_attention)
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
                    2 * self._num_state_pairs(config)
                    if spec.retention == CacheRetention.RECURRENT
                    else config.num_blocks
                )
                self._allocators.append(BlockAllocator(capacities[-1]))
            group_index = key_to_group[key]

            self._cache_tensors[layer_id] = allocate_layer_tensors(
                spec,
                (
                    self._num_state_pairs(config)
                    if spec.retention == CacheRetention.RECURRENT
                    else config.num_blocks
                ),
                config.block_size,
                device,
                layout_hook,
            )
            self._layer_groups[layer_id] = group_index
            self._group_layers[group_index].append(layer)

        self._layer_caches = MappingProxyType(
            {
                layer_id: LayerCacheContext(self._layer_groups[layer_id], tensors)
                for layer_id, tensors in self._cache_tensors.items()
            }
        )
        self._group_capacities = tuple(capacities)
        self._recurrent_groups = tuple(
            index
            for index, retention in enumerate(self._group_retentions)
            if retention == CacheRetention.RECURRENT
        )
        self.prefix_caching = config.enable_prefix_caching and bool(self._allocators)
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

    @staticmethod
    def _num_state_pairs(config: CacheConfig) -> int:
        """Physical blocks of a RECURRENT group, each holding two state slots."""
        if not config.enable_prefix_caching:
            return config.max_requests
        return config.max_requests + (config.num_state_snapshots + 1) // 2

    @property
    def needs_state_snapshots(self) -> bool:
        """Whether prefix hits require recurrent state saved at their end."""
        return self.prefix_caching and bool(self._recurrent_groups)

    @property
    def has_recurrent_groups(self) -> bool:
        return bool(self._recurrent_groups)

    @property
    def pads_histories(self) -> bool:
        """Whether recorded decodes slow down with the block count they allow.

        Depends on the attention kernels, which the first forward chooses.
        """
        return self._executors.pads_histories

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
        """Return the blocks referenced by requests in each group.

        Shared blocks count once. Unreferenced prefix blocks do not count,
        because allocation can reclaim them.
        """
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
        return 2 if total_seq_len > 0 else 0

    def get_cache_tensors(self, layer: AttentionMixin) -> Mapping[str, torch.Tensor]:
        """Return the layer's preallocated tensors by their declared names."""
        return self._cache_tensors[id(layer)]

    def get_group_index(self, layer: AttentionMixin) -> int:
        return self._layer_groups[id(layer)]

    def create_cache_context(
        self,
        metadata: Sequence[CacheMetadata],
        decode_shape: DecodeShape | None = None,
        recorder: SegmentedGraph | None = None,
        rewindable: bool = False,
    ) -> CacheContext:
        """Bind reservations to model-facing per-layer cache tensors.

        The scheduler calls this after reserving request capacity, then passes
        the returned view through ``ForwardContext``. The model never needs the
        manager itself. ``decode_shape`` makes the context reloadable, which a
        recorded decode forward needs; see :meth:`CacheContext.reload`.
        ``recorder`` records any other forward around its cache operations.
        ``rewindable`` allows :meth:`CacheContext.rewind` after the forward.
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

        return CacheContext(
            reservations,
            self._layer_caches,
            self._executors,
            decode_shape,
            recorder,
            rewindable,
        )

    def get_group_layers(self, group_index: int) -> tuple[AttentionMixin, ...]:
        if type(group_index) is not int or not 0 <= group_index < self.group_count:
            raise IndexError(f"Invalid cache group index: {group_index!r}")
        return tuple(self._group_layers[group_index])

    def create_request_cache(self) -> RequestCache:
        """Create an active request cache with no blocks or cached tokens."""
        return RequestCache(
            self._owner_token,
            self.group_count,
            recurrent_groups=self._recurrent_groups,
        )

    def match_prefix(
        self, request_cache: RequestCache, block_hashes: Sequence[bytes]
    ) -> int:
        """Move a request forward to the end of its longest reusable prefix.

        ``block_hashes`` keys the request's leading full blocks. Leave out any
        block holding its last known token, which must run to produce logits.
        This can be repeated between forwards to pick up blocks published since;
        blocks the request holds past its new start are released.

        Returns the token length cached by every FULL group. It exceeds the
        request's new ``cached_seq_len`` when no recurrent state was saved there,
        so a snapshot at that length would let the next request reuse it all.
        """
        self._validate_request_cache(request_cache)
        block_size = self.config.block_size
        start = request_cache.cached_seq_len // block_size
        depth, full_depth = self._match_depth(block_hashes, start)
        if depth > start:
            tables: list[tuple[int, ...]] = []
            for allocator, retention, table in zip(
                self._allocators, self._group_retentions, request_cache.block_tables
            ):
                # A recurrent state summarizes the whole prefix, so one is enough.
                kept = start if retention == CacheRetention.FULL else 0
                first = start if retention == CacheRetention.FULL else depth - 1
                matched = tuple(map(allocator.lookup, block_hashes[first:depth]))
                for block in matched:
                    allocator.acquire(block)
                allocator.release(reversed(table[kept:]))
                tables.append(table[:kept] + matched)
            request_cache._block_tables = tuple(tables)
            request_cache._cached_seq_len = depth * block_size
            request_cache._reserved_seq_len = request_cache._cached_seq_len
        return full_depth * block_size

    def _match_depth(
        self, block_hashes: Sequence[bytes], start: int
    ) -> tuple[int, int]:
        """Return how many leading blocks are reusable, and how many have KV.

        The first ``start`` blocks are taken as held already.
        """
        full = [
            allocator
            for allocator, retention in zip(self._allocators, self._group_retentions)
            if retention == CacheRetention.FULL
        ]
        recurrent = [self._allocators[index] for index in self._recurrent_groups]
        full_depth = start
        while full_depth < len(block_hashes) and all(
            allocator.lookup(block_hashes[full_depth]) is not None for allocator in full
        ):
            full_depth += 1
        depth = full_depth
        while depth > start and any(
            allocator.lookup(block_hashes[depth - 1]) is None for allocator in recurrent
        ):
            depth -= 1
        return depth, full_depth

    def admission_blocks(
        self, seq_len: int, block_hashes: Sequence[bytes]
    ) -> tuple[int, ...]:
        """Return the blocks a new request would add to those already in use.

        Like ``capacity_bound``, minus the prefix blocks that other requests hold.
        Matched blocks nobody holds still count, since using them takes capacity.
        Saved recurrent states do too: each request soon needs two slots of its own.
        """
        bound = list(self.capacity_bound(seq_len))
        depth, _ = self._match_depth(block_hashes, 0)
        for group, (allocator, retention) in enumerate(
            zip(self._allocators, self._group_retentions)
        ):
            if retention == CacheRetention.FULL:
                bound[group] -= sum(
                    allocator.is_referenced(allocator.lookup(block_hash))
                    for block_hash in block_hashes[:depth]
                )
        return tuple(bound)

    def commit(
        self,
        request_cache: RequestCache,
        num_tokens: int,
        block_hashes: Sequence[bytes],
        *,
        keep_state: bool,
    ) -> None:
        """Advance after successful execution, then publish finished blocks.

        ``num_tokens`` must be positive, and ``block_hashes`` must cover every
        full block up to the new length. If that length ends a block, the
        recurrent state is published too. Without ``keep_state`` it is temporary:
        the request's next temporary state replaces it, so a long output occupies
        one slot rather than one per block. No tensor is copied: later forwards
        read the published slot and write elsewhere.
        """
        self._validate_request_cache(request_cache)
        block_size = self.config.block_size
        first_new_block = request_cache.cached_seq_len // block_size
        request_cache.advance(num_tokens)
        num_full_blocks, partial = divmod(request_cache.cached_seq_len, block_size)

        tables = list(request_cache.block_tables)
        for group, (allocator, retention) in enumerate(
            zip(self._allocators, self._group_retentions)
        ):
            table = tables[group]
            if retention == CacheRetention.FULL:
                for index in range(first_new_block, num_full_blocks):
                    allocator.publish(table[index], block_hashes[index])
                continue
            committed, previous = table
            if not allocator.is_exclusive(previous):
                # The next forward would overwrite it; reserve a new slot instead.
                allocator.release((previous,))
                tables[group] = (committed,)
            if partial:
                continue
            block_hash = block_hashes[num_full_blocks - 1]
            allocator.publish(committed, block_hash)
            if keep_state:
                continue
            rolling = request_cache._rolling_states.pop(group, None)
            # The slot may have been reclaimed and now hold something else.
            if rolling is not None and allocator.lookup(rolling[1]) == rolling[0]:
                allocator.unpublish(rolling[0])
            if allocator.lookup(block_hash) == committed:
                request_cache._rolling_states[group] = (committed, block_hash)
        request_cache._block_tables = tuple(tables)

    def shorten(
        self, request_cache: RequestCache, metadata: CacheMetadata, num_tokens: int
    ) -> CacheMetadata:
        """Keep only the first ``num_tokens`` of the request's last reservation.

        Returns the metadata with which :meth:`CacheContext.rewind` stores recurrent
        states at that length. Exactly ``num_tokens`` can then be committed. KV
        written past them is ignored, and its blocks stay reserved for the next
        tokens.
        """
        self._validate_request_cache(request_cache)
        request_cache._reserved_seq_len = metadata.previous_seq_len + num_tokens
        return replace(metadata, num_kept_tokens=num_tokens)

    def reserve(
        self, request_cache: RequestCache, num_new_tokens: int, uncommitted: int = 0
    ) -> CacheMetadata:
        """Reserve blocks and return an immutable execution-metadata snapshot.

        Reservations operate only on CPU metadata and do not advance the cached
        length. Every group is preflighted before any physical blocks are
        reserved; failed capacity checks leave the request cache unchanged.
        Retrying without advancing reuses reserved capacity and the same pending
        recurrent-state buffer. A recurrent state is committed only by advancing
        the full nonzero reservation.

        ``uncommitted`` continues from that many tokens which earlier forwards
        already wrote past the committed length, such as drafts. Recurrent states
        then advance within the pending buffer, so the committed one survives.
        """
        if type(num_new_tokens) is not int or num_new_tokens < 0:
            raise ValueError("num_new_tokens must be a nonnegative integer")
        self._validate_request_cache(request_cache)

        previous_seq_len = request_cache.cached_seq_len + uncommitted
        total_seq_len = previous_seq_len + num_new_tokens
        block_size = self.config.block_size
        previous_tables = request_cache.block_tables
        additional_counts = self.additional_blocks(
            request_cache, uncommitted + num_new_tokens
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
                committed, pending = table
                state_slots = (pending if uncommitted else committed, pending)
            group_metadata.append(RecurrentCacheGroupMetadata(state_slots))

        request_cache._block_tables = tables
        request_cache._reserved_seq_len = total_seq_len
        return CacheMetadata(previous_seq_len, num_new_tokens, tuple(group_metadata))

    def release(self, request_cache: RequestCache) -> None:
        """Drop block references after the caller ensures GPU work has completed.

        This method changes ownership metadata only; it does not synchronize
        the GPU or clear cache tensors.
        """
        self._validate_request_cache(request_cache)
        for allocator, blocks in zip(self._allocators, request_cache.block_tables):
            # Last block first: later blocks are useless without earlier ones, so
            # they should be reclaimed sooner.
            allocator.release(reversed(blocks))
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
