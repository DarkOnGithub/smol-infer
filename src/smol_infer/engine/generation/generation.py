from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import replace
from random import getrandbits
from time import perf_counter

from smol_infer.config.sampling_params import GREEDY, SamplingParams
from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation.records import TokenOutput
from smol_infer.engine.generation.request import (
    BatchPlan,
    RequestState,
    RequestStatus,
)
from smol_infer.engine.generation.runner import ModelRunner, SubmittedForward
from smol_infer.engine.generation.scheduler import Scheduler
from smol_infer.model.base_model import BaseModel
from smol_infer.telemetry import CacheRecord, ForwardRecord, HostTimes, Telemetry

logger = logging.getLogger(__name__)


class GenerationEngine:
    """Schedule text generation with one model forward in flight.

    Decode forwards are recorded and replayed as device graphs if the device and
    model support it. ``decode_graphs=False`` always runs the model's Python code,
    for example to profile single kernels or to save the graphs' memory.
    """

    def __init__(
        self,
        model: BaseModel,
        cache_manager: CacheManager,
        config: SchedulerConfig,
        *,
        telemetry: Telemetry | None = None,
        decode_graphs: bool = True,
    ) -> None:
        self.model = model
        self.cache_manager = cache_manager
        self.config = config
        self.scheduler = Scheduler(cache_manager, config)
        self.runner = ModelRunner(
            model,
            cache_manager,
            record_timing=telemetry is not None,
            decode_graphs=decode_graphs,
        )
        self.telemetry = telemetry
        self._inflight: SubmittedForward | None = None
        # Forwards of the current scheduling round that are not yet submitted.
        self._pending_plans: deque[BatchPlan] = deque()
        self._closed = False

    @property
    def group_usage(self) -> tuple[int, ...]:
        return self.cache_manager.group_usage

    @property
    def has_pending(self) -> bool:
        return bool(
            self.scheduler.waiting_count
            or self.scheduler.active_count
            or self._inflight is not None
            or self._pending_plans
        )

    def submit(
        self,
        request_id: str,
        prompt_token_ids: Sequence[int],
        max_new_tokens: int,
        stop_token_ids: Iterable[int] = (),
        *,
        sampling: SamplingParams = GREEDY,
        cache_breakpoints: Iterable[int] = (),
    ) -> RequestState:
        """Queue a request, greedy by default.

        The engine forgets a request once it ends, so keep the returned state to
        read its results. Its ID can then be reused.

        Each output's random number depends only on the seed and the output's
        position. Without a seed, a random one is chosen and kept in the returned
        state's ``sampling``.

        ``cache_breakpoints`` are prompt lengths after which other prompts are
        expected to differ, such as the end of a system prompt. With prefix
        caching, models with recurrent layers save their state at the last full
        block before each, so the next such prompt can reuse all of it.
        Attention-only models can reuse any full block and ignore them.
        """
        self._ensure_open()
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")
        if request_id in self.scheduler.states:
            raise ValueError(f"request_id {request_id!r} is already in use")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if sampling.seed is None:
            sampling = replace(sampling, seed=getrandbits(64))
        prompt = tuple(self._token_id(token) for token in prompt_token_ids)
        stop_ids = frozenset(self._token_id(token) for token in stop_token_ids)
        breakpoints = tuple(cache_breakpoints)
        if any(
            type(length) is not int or not 0 < length <= len(prompt)
            for length in breakpoints
        ):
            raise ValueError("cache_breakpoints must be lengths within the prompt")
        state = RequestState(
            request_id=request_id,
            prompt_token_ids=prompt,
            max_new_tokens=max_new_tokens,
            stop_token_ids=stop_ids,
            status=RequestStatus.WAITING,
            arrived_at=perf_counter(),
            output_token_ids=[],
            sampling=sampling,
            cache_breakpoints=breakpoints,
        )
        if max_new_tokens == 0:
            state.status = RequestStatus.FINISHED
            return state
        if not prompt:
            return self._reject(state, "positive output requires a nonempty prompt")
        max_length = len(prompt) + max_new_tokens
        if max_length > self.config.max_seq_len:
            return self._reject(state, "request exceeds max_seq_len")

        # Every request must fit alone, so the oldest can always finish.
        bound = self.cache_manager.capacity_bound(max_length)
        if any(
            required > capacity
            for required, capacity in zip(bound, self.cache_manager.group_capacities)
        ):
            return self._reject(state, "request cannot fit cache capacity")
        self.scheduler.enqueue(state)
        return state

    def submit_forward(self) -> bool:
        """Submit the next forward in one round without waiting for completion."""
        self._ensure_open()
        if self._inflight is not None:
            raise RuntimeError(
                "retire the outstanding forward before submitting another"
            )
        schedule_duration = 0.0
        if not self._pending_plans:
            scheduled_at = perf_counter()
            self.scheduler.admit_waiting(scheduled_at)
            self._pending_plans.extend(self.scheduler.plan_round())
            schedule_duration = perf_counter() - scheduled_at

        while self._pending_plans:
            plan = self._pending_plans.popleft()
            # A request may have been cancelled after the round was planned.
            work = tuple(
                item
                for item in plan.work
                if item.state.status == RequestStatus.ACTIVE
                and item.state.cache is not None
            )
            if not work:
                continue
            if len(work) != len(plan.work):
                plan = BatchPlan(plan.kind, work)
            usage_before = self.group_usage if self.telemetry is not None else ()
            try:
                self._inflight = self.runner.submit(plan)
            except BaseException:
                self._pending_plans.clear()
                raise
            self._inflight.schedule_duration = schedule_duration
            if self.telemetry is not None:
                usage = self.group_usage
                self._inflight.cache_record = CacheRecord(
                    blocks_allocated=tuple(
                        after - before for before, after in zip(usage_before, usage)
                    ),
                    group_usage=usage,
                )
            return True
        return False

    def retire_forward(self, wait: bool = False) -> list[TokenOutput]:
        """Retire completed work; a failed/abandoned forward never commits."""
        submitted = self._inflight
        if submitted is None:
            return []
        polled_at = perf_counter()
        if not submitted.poll_completion(wait):
            return []

        self._inflight = None
        retired_at = perf_counter()
        submitted.wait_duration = retired_at - polled_at
        try:
            emitted = self._commit(submitted)
        except BaseException:
            self._pending_plans.clear()
            self._record(submitted, retired_at, succeeded=False)
            raise
        self._record(submitted, retired_at, succeeded=True)
        return emitted

    def _commit(self, submitted: SubmittedForward) -> list[TokenOutput]:
        """Advance progress and publish samples of a completed forward.

        A failed forward commits nothing and raises its error, after releasing
        any request cancelled while it was in flight.
        """
        if submitted.error is not None:
            for item in submitted.plan.work:
                if item.state.status == RequestStatus.CANCELLED:
                    self.scheduler.release(item.state)
            raise submitted.error

        sampled_tokens: dict[str, int] = {}
        if submitted.sample_buffer is not None:
            sampled_ids = submitted.sample_buffer.tolist()
            sampled_tokens = {
                request_id: int(token_id)
                for request_id, token_id in zip(
                    submitted.sample_request_ids, sampled_ids
                )
            }
        emitted: list[TokenOutput] = []
        for item in submitted.plan.work:
            state = item.state
            if state.cache is None or state.status != RequestStatus.ACTIVE:
                if state.status == RequestStatus.CANCELLED:
                    self.scheduler.release(state)
                continue
            self.scheduler.commit(item)
            token_id = sampled_tokens.get(state.request_id)
            if token_id is None:
                continue
            state.output_token_ids.append(token_id)
            timestamp = perf_counter()
            state.output_timestamps.append(timestamp)
            emitted.append(TokenOutput(state.request_id, token_id, timestamp))
            if (
                token_id in state.stop_token_ids
                or len(state.output_token_ids) >= state.max_new_tokens
            ):
                state.status = RequestStatus.FINISHED
                self.scheduler.release(state)
                logger.debug(
                    "finished request %s after %d tokens",
                    state.request_id,
                    len(state.output_token_ids),
                )
        return emitted

    def step(self) -> list[TokenOutput]:
        """Run and retire one scheduling round, including both split forwards."""
        if self._inflight is not None:
            raise RuntimeError("retire the outstanding forward before calling step")
        outputs: list[TokenOutput] = []
        submitted = self.submit_forward()
        while submitted:
            outputs.extend(self.retire_forward(wait=True))
            submitted = bool(self._pending_plans) and self.submit_forward()
        return outputs

    def cancel(self, request_id: str) -> None:
        """Stop a request. Does nothing if it has ended or was never submitted."""
        state = self.scheduler.states.get(request_id)
        if state is None or state.status == RequestStatus.CANCELLED:
            return
        logger.debug("cancelled %s request %s", state.status.value, request_id)
        if state.status == RequestStatus.WAITING:
            self.scheduler.cancel_waiting(state)
            return
        state.status = RequestStatus.CANCELLED
        is_submitted = self._inflight is not None and any(
            item.state is state for item in self._inflight.plan.work
        )
        if not is_submitted:
            self.scheduler.release(state)

    def close(self) -> None:
        if self._closed:
            return
        for request_id in tuple(self.scheduler.states):
            self.cancel(request_id)
        try:
            self.retire_forward(wait=True)
        finally:
            if self._inflight is None:
                for state in tuple(self.scheduler.states.values()):
                    self.scheduler.release(state)
                self._pending_plans.clear()
                self._closed = True

    def _record(
        self,
        submitted: SubmittedForward,
        retired_at: float,
        *,
        succeeded: bool,
    ) -> None:
        if self.telemetry is None:
            return
        work = submitted.plan.work
        self.telemetry.forwards.append(
            ForwardRecord(
                kind=submitted.plan.kind,
                request_ids=tuple(item.state.request_id for item in work),
                token_counts=tuple(item.token_count for item in work),
                submitted_at=submitted.started_at,
                retired_at=retired_at,
                execution_duration=submitted.execution_timer.duration(),
                host=HostTimes(
                    schedule=submitted.schedule_duration,
                    reserve=submitted.reserve_duration,
                    prepare=submitted.prepare_duration,
                    dispatch=submitted.dispatch_duration,
                    wait=submitted.wait_duration,
                    commit=perf_counter() - retired_at,
                ),
                cache=submitted.cache_record,
                succeeded=succeeded,
            )
        )

    @staticmethod
    def _token_id(value: int) -> int:
        if type(value) is not int:
            raise ValueError("token IDs must be integers")
        return value

    @staticmethod
    def _reject(state: RequestState, reason: str) -> RequestState:
        state.status = RequestStatus.REJECTED
        state.rejection_reason = reason
        logger.debug("rejected request %s: %s", state.request_id, reason)
        return state

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("generation engine is closed")
