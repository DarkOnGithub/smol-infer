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
    """Preallocate per-layer storage and manage each request's cache state.

    Grouping uses only ``CacheSpec.grouping_key`` and is performed once.
    SLIDING layers name their window in ``CacheSpec.metadata``. They work like FULL
    ones, except that reserving first drops the blocks no later token can see.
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
        # Attention windows of SLIDING groups, None for others.
        self._group_windows: list[int | None] = []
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
            key = spec.grouping_key
            if key not in key_to_group:
                key_to_group[key] = len(self._allocators)
                self._group_keys.append(key)
                self._group_retentions.append(spec.retention)
                self._group_layers.append([])
                window = None
                capacity = config.num_blocks
                if spec.retention == CacheRetention.RECURRENT:
                    capacity = 2 * self._num_state_pairs(config)
                elif spec.retention == CacheRetention.SLIDING:
                    window = spec.metadata["window"]
                    capacity = min(
                        capacity, config.max_requests * self._window_blocks(window)
                    )
                self._group_windows.append(window)
                capacities.append(capacity)
                self._allocators.append(BlockAllocator(capacity))
            group_index = key_to_group[key]

            self._cache_tensors[layer_id] = allocate_layer_tensors(
                spec,
                (
                    self._num_state_pairs(config)
                    if spec.retention == CacheRetention.RECURRENT
                    else capacities[group_index]
                ),
                config.block_size,
                device,
                layout_hook,
            )
            self._layer_groups[layer_id] = group_index
            self._group_layers[group_index].append(layer)

        self._layer_caches = MappingProxyType(
            {
                layer_id: LayerCacheContext(
                    self._layer_groups[layer_id],
                    tensors,
                    self._group_windows[self._layer_groups[layer_id]],
                )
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

    def _window_blocks(self, window: int) -> int:
        """Most blocks a request holds in a SLIDING group, during its longest chunk."""
        tokens = window - 1 + self.config.max_chunk_tokens
        # The first and last blocks can both be partly used.
        return (tokens + self.config.block_size - 2) // self.config.block_size + 1

    def _first_visible_block(self, group: int, cached_seq_len: int) -> int:
        """First logical block that tokens from ``cached_seq_len`` on can see."""
        window = self._group_windows[group]
        if window is None:
            return 0
        return max(0, cached_seq_len - window + 1) // self.config.block_size

    @property
    def needs_state_snapshots(self) -> bool:
        """Whether prefix hits require recurrent state saved at their end."""
        return self.prefix_caching and bool(self._recurrent_groups)

    @property
    def has_recurrent_groups(self) -> bool:
        return bool(self._recurrent_groups)

    @property
    def has_sliding_groups(self) -> bool:
        return CacheRetention.SLIDING in self._group_retentions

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
            self._required_block_count(group, max_seq_len)
            for group in range(self.group_count)
        )

    def additional_blocks(
        self, request_cache: RequestCache, num_new_tokens: int
    ) -> tuple[int, ...]:
        """Return the blocks per group that adding tokens takes from those available.

        Blocks left over from a failed forward count as already held. SLIDING groups
        subtract the blocks that ``reserve`` frees first, and assume that tokens are
        added in chunks of at most ``max_chunk_tokens``.
        """
        total_seq_len = request_cache.cached_seq_len + num_new_tokens
        counts: list[int] = []
        for group, table in enumerate(request_cache.block_tables):
            window = self._group_windows[group]
            if window is None:
                required = self._required_block_count(group, total_seq_len)
                counts.append(max(0, required - len(table)))
                continue
            dropped = self._dropped_blocks(request_cache, group)
            held = len(table) - len(dropped)
            block_size = self.config.block_size
            end = (total_seq_len + block_size - 1) // block_size
            first = request_cache._first_blocks[group] + len(dropped)
            required = min(end - first, self._window_blocks(window))
            freed = self._count_freed(group, dropped)
            counts.append(max(0, required - held - freed))
        return tuple(counts)

    def _dropped_blocks(
        self, request_cache: RequestCache, group: int
    ) -> tuple[int, ...]:
        """Blocks that the request's next tokens can no longer see."""
        first = self._first_visible_block(group, request_cache.cached_seq_len)
        count = first - request_cache._first_blocks[group]
        return request_cache.block_tables[group][: max(0, count)]

    def _count_freed(self, group: int, blocks: Sequence[int]) -> int:
        """How many of a request's ``blocks`` nobody else holds."""
        allocator = self._allocators[group]
        return sum(allocator.is_last_reference(block) for block in blocks)

    def _required_block_count(self, group: int, total_seq_len: int) -> int:
        if self._group_retentions[group] == CacheRetention.RECURRENT:
            return 2 if total_seq_len > 0 else 0
        block_size = self.config.block_size
        blocks = (total_seq_len + block_size - 1) // block_size
        window = self._group_windows[group]
        return blocks if window is None else min(blocks, self._window_blocks(window))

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
                if retention != CacheRetention.RECURRENT and not isinstance(
                    group_metadata, FullCacheGroupMetadata
                ):
                    raise ValueError("token cache group metadata has the wrong type")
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
            first_blocks: list[int] = []
            for group, (allocator, table) in enumerate(
                zip(self._allocators, request_cache.block_tables)
            ):
                if self._group_retentions[group] == CacheRetention.RECURRENT:
                    # A state summarizes the whole prefix, so one is enough.
                    kept: tuple[int, ...] = ()
                    dropped = table
                    first = depth - 1
                    first_blocks.append(0)
                else:
                    held_from = request_cache._first_blocks[group]
                    visible = max(
                        held_from, self._first_visible_block(group, depth * block_size)
                    )
                    kept = table[visible - held_from : max(start, visible) - held_from]
                    dropped = (
                        table[: visible - held_from]
                        + table[max(start, visible) - held_from :]
                    )
                    first = max(start, visible)
                    first_blocks.append(visible)
                matched = tuple(map(allocator.lookup, block_hashes[first:depth]))
                for block in matched:
                    allocator.acquire(block)
                allocator.release(reversed(dropped))
                tables.append(kept + matched)
            request_cache._block_tables = tuple(tables)
            request_cache._first_blocks = tuple(first_blocks)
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
        while depth > start:
            if any(
                allocator.lookup(block_hashes[depth - 1]) is None
                for allocator in recurrent
            ):
                depth -= 1
                continue
            missing = self._last_missing_block(block_hashes, start, depth)
            if missing is None:
                break
            # Every longer prefix up to ``depth`` would need that block too.
            depth = missing
        return depth, full_depth

    def _last_missing_block(
        self, block_hashes: Sequence[bytes], start: int, depth: int
    ) -> int | None:
        """Find a block that SLIDING groups need to continue after ``depth`` blocks."""
        for group, window in enumerate(self._group_windows):
            if window is None:
                continue
            lookup = self._allocators[group].lookup
            first = self._first_visible_block(group, depth * self.config.block_size)
            for index in range(depth - 1, max(start, first) - 1, -1):
                if lookup(block_hashes[index]) is None:
                    return index
        return None

    def admission_blocks(
        self, seq_len: int, block_hashes: Sequence[bytes]
    ) -> tuple[int, ...]:
        """Return the blocks a new request would add to those already in use.

        Like ``capacity_bound``, minus the prefix blocks that other requests hold.
        Matched blocks nobody holds still count, since using them takes capacity.
        Saved recurrent states do too: each request soon needs two slots of its own.
        So do SLIDING groups, whose window soon moves past the shared blocks.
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
            if retention != CacheRetention.RECURRENT:
                first = request_cache._first_blocks[group]
                for index in range(first_new_block, num_full_blocks):
                    allocator.publish(table[index - first], block_hashes[index])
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

        SLIDING groups first give up blocks that no token from the committed length
        on can see. A forward still running may read them: whoever gets them next
        writes them on the same stream, after it.
        """
        if type(num_new_tokens) is not int or num_new_tokens < 0:
            raise ValueError("num_new_tokens must be a nonnegative integer")
        self._validate_request_cache(request_cache)

        previous_seq_len = request_cache.cached_seq_len + uncommitted
        total_seq_len = previous_seq_len + num_new_tokens
        block_size = self.config.block_size
        all_dropped = [
            self._dropped_blocks(request_cache, group)
            for group in range(self.group_count)
        ]
        first_blocks = tuple(
            first + len(dropped)
            for first, dropped in zip(request_cache._first_blocks, all_dropped)
        )
        counts: list[int] = []
        for group, dropped in enumerate(all_dropped):
            held = len(request_cache.block_tables[group]) - len(dropped)
            if self._group_retentions[group] == CacheRetention.RECURRENT:
                required = self._required_block_count(group, total_seq_len)
            else:
                end = (total_seq_len + block_size - 1) // block_size
                required = end - first_blocks[group]
            counts.append(max(0, required - held))
            available = self._allocators[group].num_available_blocks
            if counts[-1] > available + self._count_freed(group, dropped):
                raise MemoryError("Insufficient free cache blocks")

        tables: list[tuple[int, ...]] = []
        for allocator, table, dropped, count in zip(
            self._allocators, request_cache.block_tables, all_dropped, counts
        ):
            if dropped:
                allocator.release(reversed(dropped))
                table = table[len(dropped) :]
            tables.append(table + tuple(allocator.allocate(count)) if count else table)
        group_metadata: list[CacheGroupMetadata] = []
        for retention, table, first in zip(
            self._group_retentions, tables, first_blocks
        ):
            if retention != CacheRetention.RECURRENT:
                slot_mapping = tuple(
                    table[position // block_size - first] * block_size
                    + position % block_size
                    for position in range(previous_seq_len, total_seq_len)
                )
                group_metadata.append(
                    FullCacheGroupMetadata(table, slot_mapping, first)
                )
                continue

            state_slots = None
            if table:
                committed, pending = table
                state_slots = (pending if uncommitted else committed, pending)
            group_metadata.append(RecurrentCacheGroupMetadata(state_slots))

        request_cache._block_tables = tuple(tables)
        request_cache._first_blocks = first_blocks
        request_cache._reserved_seq_len = total_seq_len
        return CacheMetadata(previous_seq_len, num_new_tokens, tuple(group_metadata))

    def peek(self, request_cache: RequestCache) -> CacheMetadata:
        """Describe a query at the last committed token, which must exist.

        It only reads: attention sees the committed history, nothing is reserved,
        and the forward must not write to the cache.
        """
        self._validate_request_cache(request_cache)
        groups: list[CacheGroupMetadata] = []
        for retention, table, first in zip(
            self._group_retentions,
            request_cache.block_tables,
            request_cache._first_blocks,
        ):
            if retention == CacheRetention.RECURRENT:
                groups.append(RecurrentCacheGroupMetadata((table[0], table[0])))
            else:
                groups.append(FullCacheGroupMetadata(table, (), first))
        return CacheMetadata(request_cache.cached_seq_len - 1, 1, tuple(groups))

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
        request_cache._first_blocks = (0,) * self.group_count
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
