from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor

from smol_infer.engine.cache.cache_manager import CacheManager, CacheMetadata
from smol_infer.engine.generation.scheduler import BatchPlan
from smol_infer.model.base_model import BaseModel
from smol_infer.model.forward_context import ForwardContext


class ExecutionTimer:
    """Time one model execution: host clock on CPU, stream events otherwise."""

    __slots__ = (
        "_end_event",
        "_finished_at",
        "_start_event",
        "_start_recorded",
        "_started_at",
    )

    def __init__(self, device: torch.device) -> None:
        self._start_event = (
            None
            if device.type == "cpu"
            else torch.Event(device=device, enable_timing=True)
        )
        self._start_recorded = False
        self._end_event: torch.Event | None = None
        self._started_at: float | None = None
        self._finished_at: float | None = None

    def start(self, stream: torch.Stream | None) -> None:
        if self._start_event is None:
            self._started_at = perf_counter()
        else:
            self._start_event.record(stream)
            self._start_recorded = True

    def stop(self, end_event: torch.Event | None = None) -> None:
        """Accelerators pass the forward's recorded completion event."""
        if self._start_event is None:
            self._finished_at = perf_counter()
        else:
            self._end_event = end_event

    def duration(self) -> float | None:
        """Seconds; only valid once the forward has completed."""
        if self._start_event is None:
            if self._started_at is None or self._finished_at is None:
                return None
            return max(0.0, self._finished_at - self._started_at)
        if not self._start_recorded or self._end_event is None:
            return None
        return max(0.0, self._start_event.elapsed_time(self._end_event) / 1000.0)


@dataclass(slots=True)
class SubmittedForward:
    plan: BatchPlan
    metadata: tuple[CacheMetadata, ...]
    sample_request_ids: tuple[str, ...]
    sample_buffer: Tensor | None
    started_at: float
    event: torch.Event | None
    error: BaseException | None = None
    group_usage: tuple[int, ...] = ()
    obligations: tuple[int, ...] = ()
    stream: torch.Stream | None = None
    completion_unknown: bool = False
    timer: ExecutionTimer | None = None

    def poll_completion(self, wait: bool) -> bool:
        """Whether device work is done, blocking until it is if ``wait``."""
        if self.completion_unknown:
            if not wait:
                return False
            self.stream.synchronize()
            self.completion_unknown = False
        elif self.event is not None:
            if not wait:
                return self.event.query()
            self.event.synchronize()
        return True


class ModelRunner:
    """Execute scheduled model forwards using packed request inputs."""

    def __init__(
        self,
        model: BaseModel,
        cache_manager: CacheManager,
        sampler: Callable[[Tensor], Tensor] | None = None,
        *,
        record_execution_timing: bool = False,
    ) -> None:
        self.model = model
        self.cache_manager = cache_manager
        if sampler is None:
            self.sampler = lambda logits: logits.argmax(dim=-1)
        else:
            self.sampler = sampler
        self.device = next(model.parameters()).device
        self.record_execution_timing = record_execution_timing

    @torch.inference_mode()
    def submit(self, plan: BatchPlan) -> SubmittedForward:
        """Reserve and run ``plan``. Every request in it must be active."""
        started_at = perf_counter()
        stream = None
        event = None
        if self.device.type != "cpu":
            stream = torch.accelerator.current_stream(self.device)
            event = torch.Event(
                device=self.device, enable_timing=self.record_execution_timing
            )
        timer = ExecutionTimer(self.device) if self.record_execution_timing else None
        metadata: list[CacheMetadata] = []
        token_ids: list[int] = []
        positions: list[int] = []
        sample_rows: list[tuple[str, int]] = []
        offset = 0
        for item in plan.work:
            state = item.state
            cache = state.cache
            cursor = cache.cached_seq_len
            reservation = self.cache_manager.reserve(cache, item.token_count)
            metadata.append(reservation)
            for position in range(cursor, cursor + item.token_count):
                if position < len(state.prompt_token_ids):
                    token_ids.append(state.prompt_token_ids[position])
                else:
                    output_index = position - len(state.prompt_token_ids)
                    token_ids.append(state.output_token_ids[output_index])
                positions.append(position)
            if item.sample:
                sample_rows.append((state.request_id, offset + item.token_count - 1))
            offset += item.token_count

        input_ids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        position_ids = torch.tensor(positions, dtype=torch.long, device=self.device)
        sample_buffer: Tensor | None = None
        sample_request_ids = tuple(request_id for request_id, _ in sample_rows)
        error: BaseException | None = None
        completion_unknown = False
        try:
            cache_context = self.cache_manager.create_cache_context(metadata)
            if timer is not None:
                timer.start(stream)
            hidden_states = self.model(
                input_ids,
                position_ids,
                forward_context=ForwardContext(cache=cache_context),
            )
            if sample_rows:
                row_indices = torch.tensor(
                    [row for _, row in sample_rows],
                    dtype=torch.long,
                    device=hidden_states.device,
                )
                logits = self.model.compute_logits(
                    hidden_states.index_select(0, row_indices)
                )
                sampled_tokens = self.sampler(logits)
                sample_buffer = torch.empty_like(
                    sampled_tokens,
                    device="cpu",
                    pin_memory=stream is not None,
                )
                sample_buffer.copy_(sampled_tokens, non_blocking=stream is not None)
        except BaseException as caught:  # noqa: BLE001 - deferred until device retirement
            error = caught
        finally:
            if event is None:
                if timer is not None:
                    timer.stop()
            else:
                try:
                    event.record(stream)
                    if timer is not None:
                        timer.stop(event)
                except BaseException as event_error:  # noqa: BLE001 - retain ownership
                    if error is None:
                        error = event_error
                    try:
                        stream.synchronize()
                    except BaseException:  # noqa: BLE001 - completion remains unconfirmed
                        completion_unknown = True
                    else:
                        event = None

        return SubmittedForward(
            plan,
            tuple(metadata),
            sample_request_ids,
            sample_buffer,
            started_at,
            event,
            error,
            stream=stream,
            completion_unknown=completion_unknown,
            timer=timer,
        )

    def execution_duration(self, submitted: SubmittedForward) -> float | None:
        return None if submitted.timer is None else submitted.timer.duration()
