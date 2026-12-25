from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor

from smol_infer.device import upload
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.metadata import CacheMetadata
from smol_infer.engine.generation.decode_graphs import DecodeGraphs
from smol_infer.engine.generation.prefill_graphs import PrefillGraphs
from smol_infer.engine.generation.request import BatchPlan, ForwardKind, RequestState
from smol_infer.engine.generation.sampling import (
    sample_tokens,
    upload_sampling_inputs,
)
from smol_infer.model.base_model import BaseModel
from smol_infer.model.forward_context import ForwardContext
from smol_infer.telemetry import CacheRecord, Timer

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SubmittedForward:
    plan: BatchPlan
    metadata: tuple[CacheMetadata, ...]
    sample_request_ids: tuple[str, ...]
    sample_buffer: Tensor | None
    started_at: float
    event: torch.Event | None
    error: BaseException | None = None
    stream: torch.Stream | None = None
    completion_unknown: bool = False
    # Host seconds by phase; see telemetry.HostTimes.
    schedule_duration: float = 0.0
    reserve_duration: float = 0.0
    prepare_duration: float = 0.0
    dispatch_duration: float = 0.0
    wait_duration: float = 0.0
    # Set only when the engine records telemetry.
    execution_timer: Timer | None = None
    cache_record: CacheRecord | None = None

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
        *,
        record_timing: bool = False,
        device_graphs: bool = True,
    ) -> None:
        self.model = model
        self.cache_manager = cache_manager
        self.device = next(model.parameters()).device
        self.record_timing = record_timing
        self.decode_graphs: DecodeGraphs | None = None
        self.prefill_graphs: PrefillGraphs | None = None
        if (
            device_graphs
            and self.device.type == "cuda"
            and model.supports_device_graphs
        ):
            self.decode_graphs = DecodeGraphs(model, cache_manager)
            self.prefill_graphs = PrefillGraphs(model, cache_manager)

    @torch.inference_mode()
    def submit(self, plan: BatchPlan) -> SubmittedForward:
        """Reserve and run ``plan``. Every request in it must be active."""
        started_at = perf_counter()
        stream = None
        event = None
        if self.device.type != "cpu":
            stream = torch.accelerator.current_stream(self.device)
            event = torch.Event(device=self.device)
        execution_timer = Timer(stream) if self.record_timing else None
        reserve_started_at = perf_counter()
        metadata = tuple(
            self.cache_manager.reserve(item.state.cache, item.token_count)
            for item in plan.work
        )
        reserved_at = perf_counter()
        token_ids: list[int] = []
        positions: list[int] = []
        sample_states: list[RequestState] = []
        sample_rows: list[int] = []
        offset = 0
        for item in plan.work:
            state = item.state
            cursor = state.cache.cached_seq_len
            for position in range(cursor, cursor + item.token_count):
                if position < len(state.prompt_token_ids):
                    token_ids.append(state.prompt_token_ids[position])
                else:
                    output_index = position - len(state.prompt_token_ids)
                    token_ids.append(state.output_token_ids[output_index])
                positions.append(position)
            if item.sample:
                sample_states.append(state)
                sample_rows.append(offset + item.token_count - 1)
            offset += item.token_count

        sampling_inputs = upload_sampling_inputs(sample_states, self.device)
        sample_buffer: Tensor | None = None
        sample_request_ids = tuple(state.request_id for state in sample_states)
        error: BaseException | None = None
        completion_unknown = False
        prepared_at = perf_counter()
        try:
            with execution_timer or nullcontext():
                if self.decode_graphs is not None and plan.kind == ForwardKind.DECODE:
                    logits = self.decode_graphs.run(token_ids, positions, metadata)
                else:
                    logits = self._forward(token_ids, positions, metadata, sample_rows)
                if logits is not None:
                    sampled_tokens = sample_tokens(logits, sampling_inputs)
                    sample_buffer = torch.empty_like(
                        sampled_tokens,
                        device="cpu",
                        pin_memory=stream is not None,
                    )
                    sample_buffer.copy_(sampled_tokens, non_blocking=stream is not None)
        except BaseException as caught:  # noqa: BLE001 - deferred until device retirement
            error = caught
        finally:
            if event is not None:
                try:
                    event.record(stream)
                except BaseException as event_error:  # Retain ownership.
                    if error is None:
                        error = event_error
                    else:
                        # Only the first error reaches the caller.
                        logger.error(
                            "completion event failed after a forward error",
                            exc_info=event_error,
                        )
                    try:
                        stream.synchronize()
                    except BaseException as sync_error:
                        completion_unknown = True
                        logger.error(
                            "cannot confirm forward completion; keeping its cache blocks",
                            exc_info=sync_error,
                        )
                    else:
                        event = None

        dispatched_at = perf_counter()
        return SubmittedForward(
            plan,
            metadata,
            sample_request_ids,
            sample_buffer,
            started_at,
            event,
            error,
            stream=stream,
            completion_unknown=completion_unknown,
            reserve_duration=reserved_at - reserve_started_at,
            prepare_duration=prepared_at - reserved_at,
            dispatch_duration=dispatched_at - prepared_at,
            execution_timer=execution_timer,
        )

    def _forward(
        self,
        token_ids: list[int],
        positions: list[int],
        metadata: tuple[CacheMetadata, ...],
        sample_rows: list[int],
    ) -> Tensor | None:
        """Run the model and return logits of ``sample_rows``, if there are any."""
        hidden_states = None
        if self.prefill_graphs is not None:
            hidden_states = self.prefill_graphs.run(token_ids, positions, metadata)
        if hidden_states is None:
            hidden_states = self.model(
                upload(token_ids, self.device),
                upload(positions, self.device),
                forward_context=ForwardContext(
                    cache=self.cache_manager.create_cache_context(metadata)
                ),
            )
        if not sample_rows:
            return None
        rows = upload(sample_rows, self.device)
        return self.model.compute_logits(hidden_states.index_select(0, rows))
