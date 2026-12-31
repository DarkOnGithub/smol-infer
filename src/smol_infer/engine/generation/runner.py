from __future__ import annotations

import logging
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from time import perf_counter

import torch
from torch import Tensor

from smol_infer.device import upload
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.context import CacheContext
from smol_infer.engine.cache.metadata import CacheMetadata
from smol_infer.engine.generation.decode_graphs import (
    DecodeGraphs,
    DecodeRun,
    can_record,
)
from smol_infer.engine.generation.drafting import Drafter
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


def _decode_forward(
    model: BaseModel, input_ids: Tensor, positions: Tensor, context: CacheContext
) -> tuple[Tensor, Tensor]:
    """Return the logits and hidden states of every token."""
    hidden_states = model(
        input_ids, positions, forward_context=ForwardContext(cache=context)
    )
    return model.compute_logits(hidden_states), hidden_states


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
    # Drafts per request that this forward verifies.
    num_drafts: int = 0
    decode_run: DecodeRun | None = None
    # The new tokens on the device, one per entry of ``sample_request_ids``.
    sampled_tokens: Tensor | None = None
    # Whether the next forward was planned as if this one had completed.
    is_committed: bool = False

    def new_tokens(self) -> dict[str, list[int]]:
        """Return each sampled request's new tokens. Requires completion.

        A draft is right if the model samples the same token in its place. The
        model's own token replaces the first wrong draft, or follows the last.
        """
        if self.sample_buffer is None:
            return {}
        # Each row holds a request's drafts, then the model's tokens.
        rows = self.sample_buffer.view(len(self.sample_request_ids), -1).tolist()
        if not self.num_drafts:
            return dict(zip(self.sample_request_ids, rows))

        tokens: dict[str, list[int]] = {}
        for request_id, row in zip(self.sample_request_ids, rows):
            drafts, sampled = row[: self.num_drafts], row[self.num_drafts :]
            agreed = 0
            while agreed < len(drafts) and drafts[agreed] == sampled[agreed]:
                agreed += 1
            tokens[request_id] = sampled[: agreed + 1]
        return tokens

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
        drafter: Drafter | None = None,
    ) -> None:
        self.model = model
        self.cache_manager = cache_manager
        self.device = next(model.parameters()).device
        self.record_timing = record_timing
        record = can_record(model, device_graphs)
        if device_graphs and not record:
            logger.debug(
                "device graphs unavailable on %s; model supports them: %s",
                self.device.type,
                model.supports_device_graphs,
            )
        self.decode_graphs = DecodeGraphs(
            partial(_decode_forward, model), cache_manager, record=record
        )
        self.prefill_graphs = PrefillGraphs(model, cache_manager) if record else None
        self.drafter = drafter
        if drafter is not None:
            drafter.attach(model, cache_manager, device_graphs=device_graphs)

    @torch.inference_mode()
    def submit(
        self, plan: BatchPlan, previous: SubmittedForward | None = None
    ) -> SubmittedForward:
        """Reserve and run ``plan``. Every request in it must be active.

        ``previous`` is the forward still in flight, if any. Outputs that the host
        has yet to read are taken from its samples on the device.
        """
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
        prepared = self._prepare(plan, previous)
        prepared_at = perf_counter()
        sample_request_ids = prepared[6]
        num_drafts = prepared[5]
        decode_run, sampled_tokens, sample_buffer, error = self._dispatch(
            plan, metadata, prepared, execution_timer
        )
        event, error, completion_unknown = self._complete(event, stream, error)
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
            num_drafts=num_drafts,
            decode_run=decode_run,
            sampled_tokens=sampled_tokens,
        )

    def _prepare(
        self, plan: BatchPlan, previous: SubmittedForward | None
    ) -> tuple[Tensor, Tensor, list[RequestState], list[int], Tensor, int, tuple[str, ...]]:
        """Pack host inputs and upload sampling inputs for one forward."""
        token_ids: list[int] = []
        positions: list[int] = []
        sample_states: list[RequestState] = []
        sample_rows: list[int] = []
        unread_rows: list[int] = []
        unread_offsets: list[int] = []
        previous_rows = (
            {
                request_id: row
                for row, request_id in enumerate(previous.sample_request_ids)
            }
            if previous is not None
            else {}
        )
        offset = 0
        for item in plan.work:
            state = item.state
            cursor = state.cache.cached_seq_len
            if state.has_unread_output:
                token_ids.append(0)
                unread_rows.append(previous_rows[state.request_id])
                unread_offsets.append(offset)
            else:
                token_ids += state.known_tokens(cursor, cursor + item.token_count)
            positions += range(cursor, cursor + item.token_count)
            if item.sample:
                sample_states.append(state)
                sample_rows.append(offset + item.token_count - 1)
            offset += item.token_count

        is_decode = plan.kind == ForwardKind.DECODE
        decode_tokens = plan.work[0].token_count if is_decode else 1
        sampling_inputs = upload_sampling_inputs(
            sample_states, self.device, decode_tokens
        )
        if unread_rows and unread_rows == list(range(len(token_ids))):
            input_ids = previous.sampled_tokens[: len(token_ids)]
        else:
            input_ids = upload(token_ids, self.device)
            if unread_rows:
                rows, offsets = upload([unread_rows, unread_offsets], self.device)
                input_ids[offsets] = previous.sampled_tokens[rows]
        return (
            input_ids,
            upload(positions, self.device),
            sample_states,
            sample_rows,
            sampling_inputs,
            decode_tokens - 1,
            tuple(state.request_id for state in sample_states),
        )

    def _dispatch(
        self,
        plan: BatchPlan,
        metadata: tuple[CacheMetadata, ...],
        prepared: tuple[
            Tensor, Tensor, list[RequestState], list[int], Tensor, int, tuple[str, ...]
        ],
        execution_timer: Timer | None,
    ) -> tuple[
        DecodeRun | None, Tensor | None, Tensor | None, BaseException | None
    ]:
        """Run the model and stage sampled tokens for host completion."""
        (
            input_ids,
            position_ids,
            sample_states,
            sample_rows,
            sampling_inputs,
            num_drafts,
            _,
        ) = prepared
        is_decode = plan.kind == ForwardKind.DECODE
        decode_tokens = plan.work[0].token_count if is_decode else 1
        decode_run = None
        sampled_tokens = None
        sample_buffer = None
        error = None
        logits = None
        hidden_states = None
        try:
            with execution_timer or nullcontext():
                drafts = None
                if num_drafts:
                    drafts = self.drafter.draft(sample_states, input_ids, sampling_inputs)
                    input_ids = torch.cat((input_ids[:, None], drafts), dim=1).flatten()
                if is_decode:
                    decode_run = self.decode_graphs.run(input_ids, position_ids, metadata)
                    logits, hidden_states = decode_run.outputs
                else:
                    logits, hidden_states = self._forward(
                        input_ids, position_ids, metadata, sample_rows
                    )
                if self.drafter is not None:
                    self.drafter.follow(
                        plan.work, input_ids, position_ids, metadata, hidden_states
                    )
                if logits is not None:
                    sampled_tokens = sample_tokens(logits, sampling_inputs)
                    if drafts is not None:
                        sampled_tokens = torch.cat(
                            (drafts, sampled_tokens.view(-1, decode_tokens)), dim=1
                        )
                    sample_buffer = torch.empty_like(
                        sampled_tokens,
                        device="cpu",
                        pin_memory=self.device.type != "cpu",
                    )
                    sample_buffer.copy_(
                        sampled_tokens, non_blocking=self.device.type != "cpu"
                    )
        except BaseException as caught:  # noqa: BLE001 - deferred until device retirement
            error = caught
        return decode_run, sampled_tokens, sample_buffer, error

    def _complete(
        self,
        event: torch.Event | None,
        stream: torch.Stream | None,
        error: BaseException | None,
    ) -> tuple[torch.Event | None, BaseException | None, bool]:
        """Record device completion, synchronizing only if recording fails."""
        completion_unknown = False
        if event is not None:
            try:
                event.record(stream)
            except BaseException as event_error:  # Retain ownership.
                if error is None:
                    error = event_error
                else:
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
        return event, error, completion_unknown

    @torch.inference_mode()
    def keep_tokens(self, submitted: SubmittedForward, counts: Sequence[int]) -> None:
        """Discard rejected drafts, so that ``counts`` tokens can be committed.

        Launches work without waiting for it. Later forwards read its results, and
        run after it on the same stream.
        """
        metadata = tuple(
            self.cache_manager.shorten(item.state.cache, reserved, count)
            for item, reserved, count in zip(
                submitted.plan.work, submitted.metadata, counts
            )
        )
        if self.cache_manager.has_recurrent_groups and any(
            count < item.token_count for item, count in zip(submitted.plan.work, counts)
        ):
            submitted.decode_run.rewind(metadata)

    def _forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        metadata: tuple[CacheMetadata, ...],
        sample_rows: list[int],
    ) -> tuple[Tensor | None, Tensor]:
        """Return logits of ``sample_rows``, if there are any, and hidden states."""
        hidden_states = None
        if self.prefill_graphs is not None:
            hidden_states = self.prefill_graphs.run(input_ids, positions, metadata)
        if hidden_states is None:
            hidden_states = self.model(
                input_ids,
                positions,
                forward_context=ForwardContext(
                    cache=self.cache_manager.create_cache_context(metadata)
                ),
            )
        if not sample_rows:
            return None, hidden_states
        rows = upload(sample_rows, self.device)
        logits = self.model.compute_logits(hidden_states.index_select(0, rows))
        return logits, hidden_states
