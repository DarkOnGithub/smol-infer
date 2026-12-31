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
from smol_infer.engine.generation.drafting import Drafter
from smol_infer.engine.generation.records import TokenOutput
from smol_infer.engine.generation.request import (
    BatchPlan,
    RequestState,
    RequestStats,
    RequestStatus,
)
from smol_infer.engine.generation.runner import ModelRunner, SubmittedForward
from smol_infer.engine.generation.scheduler import Scheduler
from smol_infer.model.base_model import BaseModel
from smol_infer.telemetry import CacheRecord, ForwardRecord, HostTimes, Telemetry

logger = logging.getLogger(__name__)


class GenerationEngine:
    """Schedule text generation, launching each forward as early as possible.

    Forwards are recorded and replayed as device graphs if the device and model
    support it. ``device_graphs=False`` always runs the model's Python code,
    for example to profile single kernels or to save the graphs' memory.

    ``drafter`` turns on speculative decoding: each decode forward also verifies
    the drafter's guesses, and publishes every one the model agrees with. Outputs
    stay the same, except for rounding on an accelerator. It decodes and prefills
    in separate forwards, whatever the config's ``execution_mode``.

    With ``overlap``, :meth:`step` launches the next forward before it waits for the
    current one, so that an accelerator does not idle in between. Requests submitted
    between steps then join one forward later. It has no effect on a CPU, with a
    drafter, or in split mode.
    """

    def __init__(
        self,
        model: BaseModel,
        cache_manager: CacheManager,
        config: SchedulerConfig,
        *,
        telemetry: Telemetry | None = None,
        device_graphs: bool = True,
        drafter: Drafter | None = None,
        overlap: bool = True,
    ) -> None:
        self.model = model
        self.cache_manager = cache_manager
        self.config = config
        self.drafter = drafter
        self._num_drafts = drafter.num_tokens if drafter is not None else 0
        config.validate_workload(
            cache_manager.config,
            sliding=cache_manager.has_sliding_groups,
            num_drafts=self._num_drafts,
        )
        self.scheduler = Scheduler(cache_manager, config, self._num_drafts)
        self.runner = ModelRunner(
            model,
            cache_manager,
            record_timing=telemetry is not None,
            device_graphs=device_graphs,
            drafter=drafter,
        )
        self.telemetry = telemetry
        self._overlap = (
            overlap
            and self.runner.device.type != "cpu"
            and drafter is None
            and config.execution_mode == "mixed"
        )
        # Retire in launch order. Only overlap can enqueue a second forward.
        self._inflight: deque[SubmittedForward] = deque()
        # Split rounds defer their prefill until decode retires.
        self._pending_prefill: BatchPlan | None = None
        self._closed = False

    @property
    def group_usage(self) -> tuple[int, ...]:
        return self.cache_manager.group_usage

    @property
    def has_pending(self) -> bool:
        return bool(self.scheduler.states or self._pending_prefill)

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
            stats=RequestStats(arrived_at=perf_counter()),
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

        # Every request must fit alone, so the oldest can always finish. Its last
        # drafts can go past its length.
        bound = self.cache_manager.capacity_bound(max_length + self._num_drafts)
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
        if self._inflight:
            raise RuntimeError(
                "retire the outstanding forward before submitting another"
            )
        if self._pending_prefill is not None:
            plan = self._pending_prefill
            self._pending_prefill = None
            # Only deferred work can have been cancelled since planning.
            work = tuple(
                item for item in plan.work if item.state.status == RequestStatus.ACTIVE
            )
            if not work:
                return False
            self._launch(BatchPlan(plan.kind, work), 0.0)
            return True

        scheduled_at = perf_counter()
        self.scheduler.admit_waiting(scheduled_at)
        plans = self.scheduler.plan_round()
        if not plans:
            return False
        self._launch(plans[0], perf_counter() - scheduled_at)
        if len(plans) == 2:
            self._pending_prefill = plans[1]
        return True

    def _submit_ahead(self) -> None:
        """Launch the forward after the one in flight, if it can be planned now.

        Without drafts, the host knows how far a forward advances each request. It
        only lacks the sampled tokens, which the next forward reads on the device.
        A request may turn out to have sampled a stop token. Its part of the next
        forward is then wasted, and its cache is held until that retires.
        """
        current = self._inflight[0]
        # An earlier attempt may have raised after committing.
        if current.error is not None or current.is_committed:
            return
        scheduled_at = perf_counter()
        # Both forwards run on one stream, so the next one sees these cache writes.
        for item in current.plan.work:
            if item.state.status == RequestStatus.ACTIVE:
                self.scheduler.commit(item)
                item.state.has_unread_output = item.sample
        current.is_committed = True
        self.scheduler.admit_waiting(scheduled_at)
        plan = self.scheduler.plan_ahead()
        if plan is not None:
            self._launch(plan, perf_counter() - scheduled_at, current)

    def _launch(
        self,
        plan: BatchPlan,
        schedule_duration: float,
        previous: SubmittedForward | None = None,
    ) -> None:
        usage_before = self.group_usage if self.telemetry is not None else ()
        submitted = self.runner.submit(plan, previous)
        self._inflight.append(submitted)
        submitted.schedule_duration = schedule_duration
        if self.telemetry is not None:
            usage = self.group_usage
            submitted.cache_record = CacheRecord(
                blocks_allocated=tuple(
                    after - before for before, after in zip(usage_before, usage)
                ),
                group_usage=usage,
            )

    def retire_forward(self, wait: bool = False) -> list[TokenOutput]:
        """Retire completed work; a failed/abandoned forward never commits."""
        if not self._inflight:
            return []
        submitted = self._inflight[0]
        polled_at = perf_counter()
        if not submitted.poll_completion(wait):
            return []

        self._inflight.popleft()
        retired_at = perf_counter()
        submitted.wait_duration = retired_at - polled_at
        try:
            emitted = self._commit(submitted)
        except BaseException:
            self._pending_prefill = None
            self._record(submitted, retired_at, succeeded=False)
            raise
        self._record(submitted, retired_at, succeeded=True)
        return emitted

    def _commit(self, submitted: SubmittedForward) -> list[TokenOutput]:
        """Advance progress and publish samples of a completed forward.

        A failed forward commits nothing and raises its error, after releasing
        any request cancelled while it was in flight.
        """
        work = submitted.plan.work
        if submitted.error is not None:
            for item in work:
                self._release_if_ended(item.state)
            raise submitted.error

        new_tokens = submitted.new_tokens()
        if submitted.num_drafts:
            # Rewind the whole batch before committing any row. The token before
            # the drafts was processed, but the last new token was not.
            counts = [
                len(new_tokens[item.state.request_id])
                if item.state.status == RequestStatus.ACTIVE
                else item.token_count
                for item in work
            ]
            self.runner.keep_tokens(submitted, counts)

        emitted: list[TokenOutput] = []
        for item in work:
            state = item.state
            if state.status != RequestStatus.ACTIVE:
                # Cancelled, or finished by the previous overlapping forward.
                self._release_if_ended(state)
                continue

            state.has_unread_output = False
            count = item.token_count
            if item.sample:
                tokens = new_tokens[state.request_id]
                if submitted.num_drafts:
                    count = len(tokens)
                    state.stats.drafted_tokens += submitted.num_drafts
                    state.stats.accepted_tokens += count - 1
                self._publish(state, tokens, emitted)
            # Tokens after a stop token were never published, so there is nothing
            # to index their blocks by.
            if (
                not submitted.is_committed
                and state.cache.cached_seq_len + count <= state.known_length
            ):
                self.scheduler.commit(item, count)
            self._release_if_ended(state)
            if self.drafter is not None and state.status == RequestStatus.ACTIVE:
                self.drafter.accept(state, count)
        return emitted

    def _release_if_ended(self, state: RequestState) -> None:
        """Release a finished or cancelled request that no forward still uses."""
        if state.status != RequestStatus.ACTIVE and not self._is_in_flight(state):
            self.scheduler.release(state)

    def _is_in_flight(self, state: RequestState) -> bool:
        return any(
            item.state is state
            for submitted in self._inflight
            for item in submitted.plan.work
        )

    @staticmethod
    def _publish(
        state: RequestState, tokens: Sequence[int], emitted: list[TokenOutput]
    ) -> None:
        """Append new tokens until one ends the request."""
        for token_id in tokens:
            timestamp = perf_counter()
            state.output_token_ids.append(token_id)
            state.stats.output_timestamps.append(timestamp)
            emitted.append(TokenOutput(state.request_id, token_id, timestamp))
            if (
                token_id in state.stop_token_ids
                or len(state.output_token_ids) >= state.max_new_tokens
            ):
                state.status = RequestStatus.FINISHED
                logger.debug(
                    "finished request %s after %d tokens",
                    state.request_id,
                    len(state.output_token_ids),
                )
                break

    def step(self) -> list[TokenOutput]:
        """Run and retire one scheduling round, including both split forwards.

        With overlap, this leaves the next round in flight, and can return nothing
        for a round whose requests all turned out to have ended.
        """
        if self._inflight and not self._overlap:
            raise RuntimeError("retire the outstanding forward before calling step")
        if not self._inflight and not self.submit_forward():
            return []
        if self._overlap:
            self._submit_ahead()
        outputs = self.retire_forward(wait=True)
        if self._pending_prefill is not None and self.submit_forward():
            outputs.extend(self.retire_forward(wait=True))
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
        self._release_if_ended(state)

    def close(self) -> None:
        if self._closed:
            return
        for request_id in tuple(self.scheduler.states):
            self.cancel(request_id)
        try:
            while self._inflight:
                self.retire_forward(wait=True)
        finally:
            if not self._inflight:
                for state in tuple(self.scheduler.states.values()):
                    self.scheduler.release(state)
                self._pending_prefill = None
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
