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
        self._decode_rounds_since_prefill = config.prefill_interval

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

        prefill_due = bool(ready_prefill) and (
            not ready_decode
            or self._decode_rounds_since_prefill >= self.config.prefill_interval
        )
        if self.config.execution_mode == "mixed":
            plan = self._mixed_plan(ready_decode, ready_prefill, prefill_due)
            plans = (plan,) if plan.work else ()
        else:
            plans = self._split_plans(ready_decode, ready_prefill, prefill_due)

        did_prefill = any(item.is_prefill for plan in plans for item in plan.work)
        did_decode = any(not item.is_prefill for plan in plans for item in plan.work)
        if did_prefill:
            self._decode_rounds_since_prefill = 0
        elif did_decode:
            self._decode_rounds_since_prefill += 1
        return plans

    def _mixed_plan(
        self,
        decoders: list[RequestState],
        prefills: list[RequestState],
        prefill_due: bool,
    ) -> BatchPlan:
        ordered_classes = (prefills, decoders) if prefill_due else (decoders, prefills)
        budget = min(self.config.max_round_tokens, self.config.max_forward_tokens)
        work: list[WorkItem] = []
        for states in ordered_classes:
            additions, budget = self._select(
                states, budget, self.config.max_batch_requests - len(work)
            )
            work.extend(additions)
            if len(work) >= self.config.max_batch_requests or budget == 0:
                break
        kind = self._kind(work)
        return BatchPlan(kind, tuple(work))

    def _split_plans(
        self,
        decoders: list[RequestState],
        prefills: list[RequestState],
        prefill_due: bool,
    ) -> tuple[BatchPlan, ...]:
        round_left = self.config.max_round_tokens
        decode_work: list[WorkItem] = []
        prefill_work: list[WorkItem] = []
        decode_budget = round_left
        if prefill_due and prefills and decoders:
            decode_budget = max(0, decode_budget - 1)
        decode_budget = min(decode_budget, self.config.max_forward_tokens)
        if decoders:
            decode_work, unused = self._select(
                decoders, decode_budget, self.config.max_batch_requests
            )
            round_left -= decode_budget - unused
        if prefills and round_left > 0:
            prefill_work, _ = self._select(
                prefills,
                min(round_left, self.config.max_forward_tokens),
                self.config.max_batch_requests,
            )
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
    ) -> tuple[list[WorkItem], int]:
        if not states or token_budget <= 0 or request_budget <= 0:
            return [], token_budget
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
        return work, token_budget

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
