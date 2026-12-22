from __future__ import annotations

import logging
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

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
    cache: RequestCache | None = None
    admitted_at: float | None = None
    output_timestamps: list[float] = field(default_factory=list)
    rejection_reason: str | None = None
    _capacity_bound: tuple[int, ...] = ()
    _queue_bypasses: int = 0

    @property
    def is_prefilling(self) -> bool:
        """Whether prompt tokens remain unprocessed. Requires an admitted cache."""
        return self.cache.cached_seq_len < len(self.prompt_token_ids)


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
    """Admission accounting and fair, bounded work selection."""

    def __init__(self, cache_manager: CacheManager, config: SchedulerConfig) -> None:
        self.cache_manager = cache_manager
        self.config = config
        self.states: dict[str, RequestState] = {}
        self._waiting: deque[RequestState] = deque()
        # Waiting entries [1, _unfit_until) do not fit. Admissions only add
        # obligations, so this holds until a release.
        self._unfit_until = 1
        self._active: dict[str, RequestState] = {}
        self._obligations = [0] * cache_manager.group_count
        self._last_decode: str | None = None
        self._last_prefill: str | None = None
        # Consulted only when a round cannot hold both decode and prefill.
        self._prefill_turn = True

    @property
    def capacity_obligations(self) -> tuple[int, ...]:
        return tuple(self._obligations)

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)

    def enqueue(self, state: RequestState) -> None:
        self.states[state.request_id] = state
        self._waiting.append(state)

    def admit_waiting(self, now: float) -> None:
        """Admit feasible queue entries, allowing bounded capacity bypass."""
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
            if self._fits(head._capacity_bound):
                self._admit(self._waiting.popleft(), now)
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
                    if self._fits(self._waiting[index]._capacity_bound)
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
            self._admit(candidate, now)

    def release(self, state: RequestState) -> None:
        if state.cache is None:
            return
        self.cache_manager.release(state.cache)
        state.cache = None
        self._active.pop(state.request_id, None)
        for group, amount in enumerate(state._capacity_bound):
            self._obligations[group] -= amount
        self._unfit_until = 1

    def cancel_waiting(self, state: RequestState) -> None:
        self._waiting = deque(item for item in self._waiting if item is not state)
        self._unfit_until = 1
        state.status = RequestStatus.CANCELLED

    def plan_round(self) -> tuple[BatchPlan, ...]:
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

        if self.config.execution_mode == "mixed":
            return (self._mixed_plan(ready_decode, ready_prefill, prefill_limit),)
        return self._split_plans(ready_decode, ready_prefill, prefill_limit)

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

    def _mixed_plan(
        self,
        decoders: list[RequestState],
        prefills: list[RequestState],
        prefill_limit: int,
    ) -> BatchPlan:
        budget = min(self.config.max_round_tokens, self.config.max_forward_tokens)
        slots = self.config.max_batch_requests
        # Hold back one token and one slot so decoders cannot starve prefill.
        reserved = 1 if prefills else 0
        work = self._select(decoders, budget - reserved, slots - reserved)
        # Each decoder takes exactly one token.
        prefill_budget = min(budget - len(work), prefill_limit)
        work += self._select(prefills, prefill_budget, slots - len(work))
        return BatchPlan(self._kind(work), tuple(work))

    def _split_plans(
        self,
        decoders: list[RequestState],
        prefills: list[RequestState],
        prefill_limit: int,
    ) -> tuple[BatchPlan, ...]:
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
        prefill_work = self._select(prefills, prefill_budget, slots)
        plans: list[BatchPlan] = []
        if decode_work:
            plans.append(BatchPlan(ForwardKind.DECODE, tuple(decode_work)))
        if prefill_work:
            plans.append(BatchPlan(ForwardKind.PREFILL, tuple(prefill_work)))
        return tuple(plans)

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
                    len(state.prompt_token_ids) - cursor,
                    self.config.prefill_chunk_size,
                    token_budget,
                )
                sample = cursor + count == len(state.prompt_token_ids)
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

    def _fits(self, bound: tuple[int, ...]) -> bool:
        return all(
            used + required <= capacity
            for used, required, capacity in zip(
                self._obligations, bound, self.cache_manager.group_capacities
            )
        )

    def _admit(self, state: RequestState, now: float) -> None:
        cache = self.cache_manager.create_request_cache()
        state.cache = cache
        state.status = RequestStatus.ACTIVE
        state.admitted_at = now
        self._active[state.request_id] = state
        for group, amount in enumerate(state._capacity_bound):
            self._obligations[group] += amount
        logger.debug(
            "admitted request %s after %.1f ms",
            state.request_id,
            (now - state.arrived_at) * 1000,
        )
