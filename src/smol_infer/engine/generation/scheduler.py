from __future__ import annotations

import logging
from bisect import insort
from collections import deque
from collections.abc import Sequence
from copy import copy

from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation.batch_selector import BatchSelector
from smol_infer.engine.generation.prefix import PrefixPolicy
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
        self.states: dict[str, RequestState] = {}
        self._waiting: deque[RequestState] = deque()
        self._next_sequence = 0
        self._unfit_until = 1
        self._active: dict[str, RequestState] = {}
        self._prefix = PrefixPolicy(cache_manager, config)
        self._selector = BatchSelector(self._prefix, config, num_drafts)

    @property
    def committed_blocks(self) -> tuple[int, ...]:
        """Blocks active requests need for their known tokens and next output."""
        totals = list(self.cache_manager.group_usage)
        for state in self._active.values():
            cached_seq_len = state.cache.cached_seq_len
            needed = self.cache_manager.additional_blocks(
                state.cache, max(state.prefill_length, cached_seq_len + 1) - cached_seq_len
            )
            for group, amount in enumerate(needed):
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
        free = [
            capacity - committed
            for capacity, committed in zip(
                self.cache_manager.group_capacities, self.committed_blocks
            )
        ]
        partial_prefills = sum(
            state.is_prefilling
            for state in self._active.values()
            if state.status == RequestStatus.ACTIVE and state.cache is not None
        )
        while self._waiting and self.active_count < self.config.max_active_requests:
            if partial_prefills >= self.config.max_prefill_requests:
                return
            head = self._waiting[0]
            needed = self.blocks_to_admit(head)
            if self._fits(needed, free):
                self._admit(self._waiting.popleft(), free, now, needed)
                partial_prefills += 1
                self._unfit_until = max(1, self._unfit_until - 1)
                continue
            if head._queue_bypasses >= self.config.max_queue_bypasses:
                return
            bypass = None
            for index in range(self._unfit_until, len(self._waiting)):
                candidate_blocks = self.blocks_to_admit(self._waiting[index])
                if self._fits(candidate_blocks, free):
                    bypass = index, candidate_blocks
                    break
            if bypass is None:
                self._unfit_until = max(1, len(self._waiting))
                return
            bypass_index, needed = bypass
            self._unfit_until = bypass_index
            candidate = self._waiting[bypass_index]
            del self._waiting[bypass_index]
            head._queue_bypasses += 1
            logger.debug(
                "request %s bypasses %s, which lacks cache capacity (%d of %d)",
                candidate.request_id, head.request_id, head._queue_bypasses,
                self.config.max_queue_bypasses,
            )
            self._admit(candidate, free, now, needed)
            partial_prefills += 1

    def release(self, state: RequestState) -> None:
        """Free an ended request's cache and forget the request."""
        if state.cache is None:
            return
        self._release_cache(state)
        self._prefix.forget(state)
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
        """Plan the forward after one whose outputs the host cannot read yet."""
        selector = copy(self._selector)
        work = self._select_work()
        runnable = self._make_room(work, evict=False)
        if not work or len(runnable) < len(work):
            self._selector = selector
            return None
        return BatchPlan(self._kind(work), tuple(work))

    def plan_round(self) -> tuple[BatchPlan, ...]:
        """Plan one round whose blocks are all free, evicting if necessary."""
        work = self._make_room(selected) if (selected := self._select_work()) else []
        if not work:
            if not selected:
                return ()
            oldest = min(self._active.values(), key=lambda state: state._sequence)
            work = self._make_room(
                self._selector.select_alone(oldest, decode_ready=bool(self._ready_decoders()))
            )
        if not self._selector.is_split:
            return (BatchPlan(self._kind(work), tuple(work)),)
        decode_work = tuple(item for item in work if not item.is_prefill)
        prefill_work = tuple(item for item in work if item.is_prefill)
        return tuple(
            plan for plan in (
                BatchPlan(ForwardKind.DECODE, decode_work) if decode_work else None,
                BatchPlan(ForwardKind.PREFILL, prefill_work) if prefill_work else None,
            ) if plan is not None
        )

    def _ready_decoders(self) -> list[RequestState]:
        return [
            state for state in self._active.values()
            if state.status == RequestStatus.ACTIVE and state.cache is not None
            and not state.is_prefilling and state.num_sampled < state.max_new_tokens
        ]

    def _select_work(self) -> list[WorkItem]:
        ready_prefill = [
            state for state in self._active.values()
            if state.status == RequestStatus.ACTIVE and state.cache is not None
            and state.is_prefilling
        ]
        ready_decode = self._ready_decoders()
        if not ready_prefill and not ready_decode:
            return []
        if self.cache_manager.prefix_caching:
            ready_prefill, reused = self._prefix.share(ready_prefill)
            if reused:
                self._unfit_until = 1
        return self._selector.select(ready_decode, ready_prefill)

    def commit(self, item: WorkItem, num_tokens: int | None = None) -> None:
        """Record that ``item`` ran successfully, publishing its finished blocks."""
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
        self.cache_manager.commit(cache, num_tokens, item.state.block_hashes, keep_state=item.is_prefill)
        if item.is_prefill and seq_len // block_size > first_new_block:
            self._unfit_until = 1

    def _make_room(self, work: list[WorkItem], evict: bool = True) -> list[WorkItem]:
        """Drop items without blocks, after evicting requests younger than each."""
        manager = self.cache_manager
        promised = [0] * manager.group_count

        def free_blocks() -> list[int]:
            return [capacity - used - taken for capacity, used, taken in zip(
                manager.group_capacities, manager.group_usage, promised
            )]

        free = free_blocks()
        runnable: set[str] = set()
        for item in sorted(work, key=lambda item: item.state._sequence):
            state = item.state
            if state.cache is None:
                continue
            needed = manager.additional_blocks(state.cache, item.token_count)
            while any(need > available for need, available in zip(needed, free)):
                youngest = max(self._active.values(), key=lambda s: s._sequence)
                if youngest is state or not evict:
                    break
                self._evict(youngest)
                free = free_blocks()
            else:
                for group, need in enumerate(needed):
                    promised[group] += need
                free = free_blocks()
                runnable.add(state.request_id)
        return [item for item in work if item.state.request_id in runnable]

    def _evict(self, state: RequestState) -> None:
        """Requeue an active request for recomputation or prefix reuse."""
        cached_seq_len = state.cache.cached_seq_len
        self._release_cache(state)
        state.prefill_length = state.known_length
        state.stats.evictions += 1
        state.stats.recomputed_tokens += cached_seq_len
        state._evicted_seq_len = cached_seq_len
        state.status = RequestStatus.WAITING
        insort(self._waiting, state, key=lambda waiting: waiting._sequence)
        logger.debug("evicted request %s with %d cached tokens", state.request_id, cached_seq_len)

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
            state.prefill_length, self._prefix.reusable_hashes(state)
        )

    def _fits(self, needed: Sequence[int], free: Sequence[int]) -> bool:
        return all(need <= available for need, available in zip(needed, free))

    def _admit(self, state: RequestState, free: list[int], now: float, needed: Sequence[int]) -> None:
        state.cache = self.cache_manager.create_request_cache()
        if self.cache_manager.prefix_caching and self._prefix.reuse(state):
            self._unfit_until = 1
        state.status = RequestStatus.ACTIVE
        self._active[state.request_id] = state
        for group, amount in enumerate(needed):
            free[group] -= amount
        if state.stats.admitted_at is not None:
            logger.debug("readmitted request %s", state.request_id)
            return
        state.stats.admitted_at = now
        logger.debug("admitted request %s after %.1f ms", state.request_id, (now - state.stats.arrived_at) * 1000)
