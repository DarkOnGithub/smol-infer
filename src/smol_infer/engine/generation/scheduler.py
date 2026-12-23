from __future__ import annotations

import logging
from bisect import insort
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from smol_infer.config.sampling_params import GREEDY, SamplingParams
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.request_cache import RequestCache

logger = logging.getLogger(__name__)


class RequestStatus(str, Enum):
    WAITING = "waiting"
    ACTIVE = "active"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class ForwardKind(str, Enum):
    DECODE = "decode"
    PREFILL = "prefill"
    MIXED = "mixed"


@dataclass(slots=True)
class RequestState:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    stop_token_ids: frozenset[int]
    status: RequestStatus
    arrived_at: float
    output_token_ids: list[int]
    sampling: SamplingParams = GREEDY
    cache: RequestCache | None = None
    admitted_at: float | None = None
    output_timestamps: list[float] = field(default_factory=list)
    rejection_reason: str | None = None
    # Known tokens to process before the next sample. Eviction adds the tokens
    # generated so far, which are recomputed as if they were prompt.
    prefill_length: int = field(init=False)
    evictions: int = 0
    # Cached tokens lost to evictions, each processed again after readmission.
    recomputed_tokens: int = 0
    # Arrival order: older requests keep their cache ahead of younger ones.
    _sequence: int = 0
    _queue_bypasses: int = 0

    def __post_init__(self) -> None:
        self.prefill_length = len(self.prompt_token_ids)

    @property
    def is_prefilling(self) -> bool:
        """Whether known tokens remain unprocessed. Requires an admitted cache."""
        return self.cache.cached_seq_len < self.prefill_length


@dataclass(frozen=True, slots=True)
class WorkItem:
    state: RequestState
    token_count: int
    sample: bool
    # Fixed at planning time; the live cursor moves when the forward commits.
    is_prefill: bool


@dataclass(frozen=True, slots=True)
class BatchPlan:
    kind: ForwardKind
    work: tuple[WorkItem, ...]

    @property
    def token_count(self) -> int:
        return sum(item.token_count for item in self.work)


class Scheduler:
    """Admission, eviction, and fair, bounded work selection.

    Admission sets aside blocks for a request's known tokens only. Output growth
    can therefore exhaust the cache, in which case the youngest requests are
    evicted and later recomputed. The oldest active request is never evicted.
    """

    def __init__(self, cache_manager: CacheManager, config: SchedulerConfig) -> None:
        self.cache_manager = cache_manager
        self.config = config
        # Waiting and active requests, plus cancelled ones still in a forward.
        self.states: dict[str, RequestState] = {}
        # Always in arrival order, including evicted requests.
        self._waiting: deque[RequestState] = deque()
        self._next_sequence = 0
        # Waiting entries [1, _unfit_until) do not fit. Committed blocks only
        # grow until a release, so this holds until then.
        self._unfit_until = 1
        self._active: dict[str, RequestState] = {}
        self._last_decode: str | None = None
        self._last_prefill: str | None = None
        # Consulted only when a round cannot hold both decode and prefill.
        self._prefill_turn = True

    @property
    def committed_blocks(self) -> tuple[int, ...]:
        """Blocks active requests need for their known tokens and next output.

        Covers blocks they already hold. Output growth can push it past capacity.
        """
        totals = [0] * self.cache_manager.group_count
        for state in self._active.values():
            length = max(state.prefill_length, state.cache.cached_seq_len + 1)
            for group, amount in enumerate(self.cache_manager.capacity_bound(length)):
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
        self.cache_manager.release(state.cache)
        state.cache = None
        del self._active[state.request_id]
        self._unfit_until = 1

    def cancel_waiting(self, state: RequestState) -> None:
        del self.states[state.request_id]
        self._waiting = deque(item for item in self._waiting if item is not state)
        self._unfit_until = 1
        state.status = RequestStatus.CANCELLED

    def plan_round(self) -> tuple[BatchPlan, ...]:
        """Plan one round whose blocks are all free, evicting if necessary.

        Evicting releases blocks, so no forward may be in flight.
        """
        ready_prefill = [
            state
            for state in self._active.values()
            if state.status == RequestStatus.ACTIVE
            and state.cache is not None
            and state.is_prefilling
        ]
        ready_decode = [
            state
            for state in self._active.values()
            if state.status == RequestStatus.ACTIVE
            and state.cache is not None
            and not state.is_prefilling
            and len(state.output_token_ids) < state.max_new_tokens
        ]
        if not ready_prefill and not ready_decode:
            return ()

        # Chosen before alternation, which hides decoders that are still waiting.
        prefill_limit = (
            self.config.max_prefill_tokens
            if ready_decode
            else self.config.max_round_tokens
        )
        if ready_prefill and ready_decode and not self._round_fits_both():
            if self._prefill_turn:
                ready_decode = []
            else:
                ready_prefill = []
            self._prefill_turn = not self._prefill_turn

        mixed = self.config.execution_mode == "mixed"
        select = self._select_mixed if mixed else self._select_split
        work = self._make_room(select(ready_decode, ready_prefill, prefill_limit))
        if not work:
            # Everything selected is waiting for blocks held by older requests.
            # The oldest can always run, because it may evict all the others.
            oldest = min(self._active.values(), key=lambda state: state._sequence)
            budget = min(
                self.config.max_round_tokens,
                self.config.max_forward_tokens,
                prefill_limit,
            )
            work = self._make_room(self._select([oldest], budget, 1))

        if mixed:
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

    def _make_room(self, work: list[WorkItem]) -> list[WorkItem]:
        """Drop items without blocks, after evicting requests younger than each.

        A dropped request keeps its cache and waits. That is cheaper than
        evicting it, and an older request can still take its blocks later.
        """
        manager = self.cache_manager
        free = [
            capacity - used
            for capacity, used in zip(manager.group_capacities, manager.group_usage)
        ]
        runnable: set[str] = set()
        # Oldest first, so an eviction never hits a request already given blocks.
        for item in sorted(work, key=lambda item: item.state._sequence):
            state = item.state
            if state.cache is None:  # Evicted for an older item.
                continue
            needed = manager.additional_blocks(state.cache, item.token_count)
            while any(need > available for need, available in zip(needed, free)):
                youngest = max(self._active.values(), key=lambda s: s._sequence)
                if youngest is state:
                    break
                for group, table in enumerate(youngest.cache.block_tables):
                    free[group] += len(table)
                self._evict(youngest)
            else:
                for group, need in enumerate(needed):
                    free[group] -= need
                runnable.add(state.request_id)
        return [item for item in work if item.state.request_id in runnable]

    def _evict(self, state: RequestState) -> None:
        """Requeue an active request; its tokens are recomputed on readmission."""
        cached_seq_len = state.cache.cached_seq_len
        self._release_cache(state)
        state.prefill_length = len(state.prompt_token_ids) + len(state.output_token_ids)
        state.evictions += 1
        state.recomputed_tokens += cached_seq_len
        state.status = RequestStatus.WAITING
        insort(self._waiting, state, key=lambda waiting: waiting._sequence)
        logger.debug(
            "evicted request %s with %d cached tokens", state.request_id, cached_seq_len
        )

    def _round_fits_both(self) -> bool:
        """Whether one round has room for a decode token and a prefill token."""
        config = self.config
        if config.execution_mode == "split":
            # Each class has its own forward, so only the round budget is shared.
            return config.max_round_tokens > 1
        return (
            min(
                config.max_round_tokens,
                config.max_forward_tokens,
                config.max_batch_requests,
            )
            > 1
        )

    def _select_mixed(
        self,
        decoders: list[RequestState],
        prefills: list[RequestState],
        prefill_limit: int,
    ) -> list[WorkItem]:
        budget = min(self.config.max_round_tokens, self.config.max_forward_tokens)
        slots = self.config.max_batch_requests
        # Hold back one token and one slot so decoders cannot starve prefill.
        reserved = 1 if prefills else 0
        work = self._select(decoders, budget - reserved, slots - reserved)
        # Each decoder takes exactly one token.
        prefill_budget = min(budget - len(work), prefill_limit)
        work += self._select(prefills, prefill_budget, slots - len(work))
        return work

    def _select_split(
        self,
        decoders: list[RequestState],
        prefills: list[RequestState],
        prefill_limit: int,
    ) -> list[WorkItem]:
        round_budget = self.config.max_round_tokens
        forward_budget = self.config.max_forward_tokens
        slots = self.config.max_batch_requests
        # Prefill has its own forward, so only a round token needs holding back.
        reserved = 1 if prefills else 0
        decode_work = self._select(
            decoders, min(round_budget - reserved, forward_budget), slots
        )
        prefill_budget = min(
            round_budget - len(decode_work), forward_budget, prefill_limit
        )
        return decode_work + self._select(prefills, prefill_budget, slots)

    def _select(
        self,
        states: Sequence[RequestState],
        token_budget: int,
        request_budget: int,
    ) -> list[WorkItem]:
        if not states:
            return []
        rotated = self._rotate(states, self._last_for(states))
        work: list[WorkItem] = []
        for state in rotated:
            if token_budget == 0 or len(work) == request_budget:
                break
            is_prefill = state.is_prefilling
            if is_prefill:
                cursor = state.cache.cached_seq_len
                count = min(
                    state.prefill_length - cursor,
                    self.config.prefill_chunk_size,
                    token_budget,
                )
                sample = cursor + count == state.prefill_length
                self._last_prefill = state.request_id
            else:
                count = 1
                sample = True
                self._last_decode = state.request_id
            work.append(WorkItem(state, count, sample, is_prefill))
            token_budget -= count
        return work

    def _last_for(self, states: Sequence[RequestState]) -> str | None:
        if states[0].is_prefilling:
            return self._last_prefill
        return self._last_decode

    @staticmethod
    def _rotate(
        states: Sequence[RequestState], last_id: str | None
    ) -> tuple[RequestState, ...]:
        if last_id is None:
            return tuple(states)
        for index, state in enumerate(states):
            if state.request_id == last_id:
                return tuple(states[index + 1 :]) + tuple(states[: index + 1])
        return tuple(states)

    @staticmethod
    def _kind(work: Sequence[WorkItem]) -> ForwardKind:
        has_prefill = any(item.is_prefill for item in work)
        has_decode = any(not item.is_prefill for item in work)
        if has_prefill and has_decode:
            return ForwardKind.MIXED
        return ForwardKind.PREFILL if has_prefill else ForwardKind.DECODE

    def _fits(self, state: RequestState, free: Sequence[int]) -> bool:
        needed = self.cache_manager.capacity_bound(state.prefill_length)
        return all(need <= available for need, available in zip(needed, free))

    def _admit(self, state: RequestState, free: list[int], now: float) -> None:
        cache = self.cache_manager.create_request_cache()
        state.cache = cache
        state.status = RequestStatus.ACTIVE
        self._active[state.request_id] = state
        needed = self.cache_manager.capacity_bound(state.prefill_length)
        for group, amount in enumerate(needed):
            free[group] -= amount
        if state.admitted_at is not None:
            logger.debug("readmitted request %s", state.request_id)
            return
        state.admitted_at = now
        logger.debug(
            "admitted request %s after %.1f ms",
            state.request_id,
            (now - state.arrived_at) * 1000,
        )
