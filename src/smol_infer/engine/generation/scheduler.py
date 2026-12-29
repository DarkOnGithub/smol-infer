from __future__ import annotations

import logging
from bisect import bisect_left, insort
from collections import deque
from collections.abc import Sequence
from copy import copy

from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation.batch_selector import BatchSelector
from smol_infer.engine.generation.request import (
    BatchPlan,
    ForwardKind,
    RequestState,
    RequestStatus,
    WorkItem,
)

logger = logging.getLogger(__name__)


class Scheduler:
    """Admission, eviction, and round planning.

    Admission sets aside blocks for a request's known tokens only. Output growth
    can therefore exhaust the cache, in which case the youngest requests are
    evicted and later recomputed. The oldest active request is never evicted.
    """

    def __init__(
        self,
        cache_manager: CacheManager,
        config: SchedulerConfig,
        num_drafts: int = 0,
    ) -> None:
        self.cache_manager = cache_manager
        self.config = config
        # Waiting and active requests, plus cancelled ones still in a forward.
        self.states: dict[str, RequestState] = {}
        # Always in arrival order, including evicted requests.
        self._waiting: deque[RequestState] = deque()
        self._next_sequence = 0
        # Waiting entries [1, _unfit_until) do not fit. That holds until a
        # release, or until a prompt block that one of them may share is ready.
        self._unfit_until = 1
        self._active: dict[str, RequestState] = {}
        self._selector = BatchSelector(cache_manager, config, num_drafts)

    @property
    def committed_blocks(self) -> tuple[int, ...]:
        """Blocks active requests need for their known tokens and next output.

        Covers blocks they already hold, counting shared ones once. Output growth
        can push it past capacity.
        """
        totals = list(self.cache_manager.group_usage)
        for state in self._active.values():
            cached_seq_len = state.cache.cached_seq_len
            length = max(state.prefill_length, cached_seq_len + 1)
            missing = self.cache_manager.additional_blocks(
                state.cache, length - cached_seq_len
            )
            for group, amount in enumerate(missing):
                totals[group] += amount
        return tuple(totals)

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)

    def enqueue(self, state: RequestState) -> None:
        self.states[state.request_id] = state
        state._sequence = self._next_sequence
        self._next_sequence += 1
        self._waiting.append(state)

    def admit_waiting(self, now: float) -> None:
        """Admit feasible queue entries, allowing bounded capacity bypass."""
        if not self._waiting:
            return
        # Admitted requests allocate nothing until they run, so admission counts
        # committed blocks rather than physical ones.
        free = [
            capacity - committed
            for capacity, committed in zip(
                self.cache_manager.group_capacities, self.committed_blocks
            )
        ]
        while self._waiting and self.active_count < self.config.max_active_requests:
            partial_prefills = sum(
                state.cache is not None
                and state.status == RequestStatus.ACTIVE
                and state.is_prefilling
                for state in self._active.values()
            )
            if partial_prefills >= self.config.max_prefill_requests:
                return

            head = self._waiting[0]
            if self._fits(head, free):
                self._admit(self._waiting.popleft(), free, now)
                self._unfit_until = max(1, self._unfit_until - 1)
                continue

            if head._queue_bypasses >= self.config.max_queue_bypasses:
                return
            # Indexing from the watermark keeps a blocked round proportional to
            # new arrivals rather than to the queue length.
            bypass_index = next(
                (
                    index
                    for index in range(self._unfit_until, len(self._waiting))
                    if self._fits(self._waiting[index], free)
                ),
                None,
            )
            if bypass_index is None:
                self._unfit_until = max(1, len(self._waiting))
                return
            self._unfit_until = bypass_index
            candidate = self._waiting[bypass_index]
            del self._waiting[bypass_index]
            head._queue_bypasses += 1
            logger.debug(
                "request %s bypasses %s, which lacks cache capacity (%d of %d)",
                candidate.request_id,
                head.request_id,
                head._queue_bypasses,
                self.config.max_queue_bypasses,
            )
            self._admit(candidate, free, now)

    def release(self, state: RequestState) -> None:
        """Free an ended request's cache and forget the request."""
        if state.cache is None:
            return
        self._release_cache(state)
        del self.states[state.request_id]

    def _release_cache(self, state: RequestState) -> None:
        state.draft = None
        self.cache_manager.release(state.cache)
        state.cache = None
        del self._active[state.request_id]
        self._unfit_until = 1

    def cancel_waiting(self, state: RequestState) -> None:
        del self.states[state.request_id]
        self._waiting = deque(item for item in self._waiting if item is not state)
        self._unfit_until = 1
        state.status = RequestStatus.CANCELLED

    def plan_ahead(self) -> BatchPlan | None:
        """Plan the forward after one whose outputs the host cannot read yet.

        Returns ``None`` if there is nothing to run, or if blocks are too scarce to
        plan without evicting. An evicted request needs all its tokens to be known.
        """
        selector = copy(self._selector)
        work = self._select_work()
        runnable = self._make_room(work, evict=False)
        if not work or len(runnable) < len(work):
            # The round will be planned again, and must not count as two turns.
            self._selector = selector
            return None
        return BatchPlan(self._kind(work), tuple(work))

    def plan_round(self) -> tuple[BatchPlan, ...]:
        """Plan one round whose blocks are all free, evicting if necessary.

        Evicting releases blocks, so no forward may be in flight.
        """
        selected = self._select_work()
        if not selected:
            return ()
        work = self._make_room(selected)
        if not work:
            # Everything selected is waiting for blocks held by older requests.
            # The oldest can always run, because it may evict all the others.
            oldest = min(self._active.values(), key=lambda state: state._sequence)
            work = self._make_room(
                self._selector.select_alone(
                    oldest, decode_ready=bool(self._ready_decoders())
                )
            )

        if not self._selector.is_split:
            return (BatchPlan(self._kind(work), tuple(work)),)
        # Decode runs first, so prefill cannot delay its tokens.
        decode_work = tuple(item for item in work if not item.is_prefill)
        prefill_work = tuple(item for item in work if item.is_prefill)
        plans: list[BatchPlan] = []
        if decode_work:
            plans.append(BatchPlan(ForwardKind.DECODE, decode_work))
        if prefill_work:
            plans.append(BatchPlan(ForwardKind.PREFILL, prefill_work))
        return tuple(plans)

    def _ready_decoders(self) -> list[RequestState]:
        return [
            state
            for state in self._active.values()
            if state.status == RequestStatus.ACTIVE
            and state.cache is not None
            and not state.is_prefilling
            and state.num_sampled < state.max_new_tokens
        ]

    def _select_work(self) -> list[WorkItem]:
        """Choose a round's work, without checking that the cache has room."""
        ready_prefill = [
            state
            for state in self._active.values()
            if state.status == RequestStatus.ACTIVE
            and state.cache is not None
            and state.is_prefilling
        ]
        ready_decode = self._ready_decoders()
        if not ready_prefill and not ready_decode:
            return []
        if self.cache_manager.prefix_caching:
            ready_prefill = self._share_prefixes(ready_prefill)
        return self._selector.select(ready_decode, ready_prefill)

    def commit(self, item: WorkItem, num_tokens: int | None = None) -> None:
        """Record that ``item`` ran successfully, publishing its finished blocks.

        It may still be running if only later forwards on its stream use the cache.
        ``num_tokens`` is how many of its tokens to keep, by default all.
        """
        cache = item.state.cache
        if num_tokens is None:
            num_tokens = item.token_count
        if not self.cache_manager.prefix_caching:
            cache.advance(num_tokens)
            return
        block_size = self.cache_manager.config.block_size
        first_new_block = cache.cached_seq_len // block_size
        seq_len = cache.cached_seq_len + num_tokens
        item.state.hash_blocks(seq_len, block_size)
        # One state per decoded block would crowd out those of prompts, which are
        # likelier to be repeated.
        self.cache_manager.commit(
            cache,
            num_tokens,
            item.state.block_hashes,
            keep_state=item.is_prefill,
        )
        if item.is_prefill and seq_len // block_size > first_new_block:
            self._unfit_until = 1

    def _share_prefixes(self, prefills: list[RequestState]) -> list[RequestState]:
        """Reuse newly cached blocks, then return the requests to prefill now.

        The rest wait for a request that is computing a prefix they share. Each
        waits only for one that is further ahead, or as far and older, so at
        least one request always proceeds. Waits are decided anew every round,
        so they end if that request is cancelled or evicted.
        """
        for state in prefills:
            if self._reuse_prefix(state):
                self._unfit_until = 1
        ordered = sorted(
            prefills, key=lambda state: (-state.cache.cached_seq_len, state._sequence)
        )
        waiting: set[str] = set()
        for index, state in enumerate(ordered):
            cursor = state.cache.cached_seq_len
            chunk = min(state.prefill_length - cursor, self.config.prefill_chunk_size)
            for leader in ordered[:index]:
                shared = self._shared_length(leader, state)
                # Waiting can cost a round, so it must save half a chunk or more.
                if (
                    leader.cache.cached_seq_len < shared
                    and 2 * (shared - cursor) >= chunk
                ):
                    leader._state_stops.add(shared)
                    waiting.add(state.request_id)
        return [state for state in prefills if state.request_id not in waiting]

    def _shared_length(self, leader: RequestState, state: RequestState) -> int:
        """Tokens ``state`` could reuse from ``leader``, or 0 if it has them all."""
        block_size = self.cache_manager.config.block_size
        start = state.cache.cached_seq_len // block_size
        stop = min(
            (state.prefill_length - 1) // block_size,
            leader.prefill_length // block_size,
        )
        ours, theirs = state.block_hashes, leader.block_hashes
        if start >= stop or ours[start] != theirs[start]:
            return 0
        # Hashes are chained, so every block after the first mismatch differs too.
        return block_size * bisect_left(
            range(stop), True, lo=start + 1, key=lambda i: ours[i] != theirs[i]
        )

    def _make_room(self, work: list[WorkItem], evict: bool = True) -> list[WorkItem]:
        """Drop items without blocks, after evicting requests younger than each.

        A dropped request keeps its cache and waits. That is cheaper than
        evicting it, and an older request can still take its blocks later.
        """
        manager = self.cache_manager
        promised = [0] * manager.group_count

        def free_blocks() -> list[int]:
            return [
                capacity - used - taken
                for capacity, used, taken in zip(
                    manager.group_capacities, manager.group_usage, promised
                )
            ]

        free = free_blocks()
        runnable: set[str] = set()
        # Oldest first, so an eviction never hits a request already given blocks.
        for item in sorted(work, key=lambda item: item.state._sequence):
            state = item.state
            if state.cache is None:  # Evicted for an older item.
                continue
            needed = manager.additional_blocks(state.cache, item.token_count)
            while any(need > available for need, available in zip(needed, free)):
                youngest = max(self._active.values(), key=lambda s: s._sequence)
                if youngest is state or not evict:
                    break
                self._evict(youngest)
                # Blocks it shared with other requests are still in use.
                free = free_blocks()
            else:
                for group, need in enumerate(needed):
                    promised[group] += need
                free = free_blocks()
                runnable.add(state.request_id)
        return [item for item in work if item.state.request_id in runnable]

    def _evict(self, state: RequestState) -> None:
        """Requeue an active request.

        Readmission recomputes the tokens it no longer finds in the prefix cache.
        """
        cached_seq_len = state.cache.cached_seq_len
        self._release_cache(state)
        state.prefill_length = len(state.prompt_token_ids) + len(state.output_token_ids)
        state.stats.evictions += 1
        state.stats.recomputed_tokens += cached_seq_len
        state._evicted_seq_len = cached_seq_len
        state.status = RequestStatus.WAITING
        insort(self._waiting, state, key=lambda waiting: waiting._sequence)
        logger.debug(
            "evicted request %s with %d cached tokens", state.request_id, cached_seq_len
        )

    @staticmethod
    def _kind(work: Sequence[WorkItem]) -> ForwardKind:
        has_prefill = any(item.is_prefill for item in work)
        has_decode = any(not item.is_prefill for item in work)
        if has_prefill and has_decode:
            return ForwardKind.MIXED
        return ForwardKind.PREFILL if has_prefill else ForwardKind.DECODE

    def blocks_to_admit(self, state: RequestState) -> tuple[int, ...]:
        """Blocks that admitting ``state`` would add to ``committed_blocks``."""
        if not self.cache_manager.prefix_caching:
            return self.cache_manager.capacity_bound(state.prefill_length)
        return self.cache_manager.admission_blocks(
            state.prefill_length, self._reusable_hashes(state)
        )

    def _reusable_hashes(self, state: RequestState) -> list[bytes]:
        block_size = self.cache_manager.config.block_size
        state.hash_blocks(state.prefill_length, block_size)
        # The last known token must run, because its logits are sampled.
        return state.block_hashes[: (state.prefill_length - 1) // block_size]

    def _fits(self, state: RequestState, free: Sequence[int]) -> bool:
        needed = self.blocks_to_admit(state)
        return all(need <= available for need, available in zip(needed, free))

    def _admit(self, state: RequestState, free: list[int], now: float) -> None:
        # Counted before the request takes its own references to shared blocks.
        needed = self.blocks_to_admit(state)
        state.cache = self.cache_manager.create_request_cache()
        if self.cache_manager.prefix_caching:
            self._reuse_prefix(state)
        state.status = RequestStatus.ACTIVE
        self._active[state.request_id] = state
        for group, amount in enumerate(needed):
            free[group] -= amount
        if state.stats.admitted_at is not None:
            logger.debug("readmitted request %s", state.request_id)
            return
        state.stats.admitted_at = now
        logger.debug(
            "admitted request %s after %.1f ms",
            state.request_id,
            (now - state.stats.arrived_at) * 1000,
        )

    def _reuse_prefix(self, state: RequestState) -> bool:
        """Skip prompt tokens cached by now, returning whether there were any."""
        previous = state.cache.cached_seq_len
        # KV may outlast the saved states: another prompt diverged there.
        state._state_stops = {
            self.cache_manager.match_prefix(state.cache, self._reusable_hashes(state))
        }
        current = state.cache.cached_seq_len
        state.stats.prefix_hit_tokens += current - previous
        state.stats.recomputed_tokens -= max(
            0, min(current, state._evicted_seq_len) - previous
        )
        return current > previous
