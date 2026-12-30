"""Draft with a head that only reads the target's cache."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from itertools import accumulate

import torch
from torch import Tensor

from smol_infer.device import upload
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.context import CacheContext
from smol_infer.engine.cache.metadata import CacheMetadata
from smol_infer.engine.generation.decode_graphs import DecodeGraphs, can_record
from smol_infer.engine.generation.drafting.base import MAX_DRAFT_TOKENS
from smol_infer.engine.generation.request import RequestState, WorkItem
from smol_infer.engine.generation.sampling import SamplingInputs, sample_tokens
from smol_infer.model.base_model import BaseModel
from smol_infer.model.forward_context import ForwardContext


def _draft_forward(
    model: BaseModel,
    num_tokens: int,
    input_ids: Tensor,
    positions: Tensor,
    context: CacheContext,
    hidden_states: Tensor,
    *sampling: Tensor,
) -> tuple[Tensor]:
    """Run all steps of a round. They share a context, since none writes to it."""
    inputs = None
    if sampling:
        temperature, draw, *top_p = sampling
        inputs = SamplingInputs(
            temperature, draw, top_p[0] if top_p else None, num_tokens + 1
        )
    forward_context = ForwardContext(cache=context)
    drafts: list[Tensor] = []
    for index in range(num_tokens):
        hidden_states = model.forward_mtp(
            input_ids, positions, hidden_states, forward_context=forward_context
        )
        logits = model.compute_mtp_logits(hidden_states)
        input_ids = sample_tokens(logits, inputs and inputs.at(index))
        drafts.append(input_ids)
    return (torch.stack(drafts, dim=1),)


@dataclass(slots=True)
class _TargetStates:
    """Hidden states of the target, from which the next round starts."""

    # ``[hidden]``, of the last committed token. None before the first commit.
    last: Tensor | None = None
    # ``[tokens, hidden]`` of the last forward, or only of its last token.
    pending: Tensor | None = None


class AssistantDrafter:
    """Guess each request's next ``num_tokens`` tokens with a Gemma 4 assistant.

    The assistant reads the target's keys and values in place and has none of its
    own, so it needs no prefill, and nothing to correct after a wrong guess. All
    steps of a round see the committed tokens only. A round is therefore a single
    device graph with one attention plan per cache group, however many tokens it
    drafts.

    Load the target with ``load_model(..., mtp=True)``.
    """

    def __init__(self, num_tokens: int = 4) -> None:
        if type(num_tokens) is not int or not 0 < num_tokens <= MAX_DRAFT_TOKENS:
            raise ValueError(f"num_tokens must be from 1 to {MAX_DRAFT_TOKENS}")
        self.num_tokens = num_tokens

    def attach(
        self, model: BaseModel, cache_manager: CacheManager, *, device_graphs: bool
    ) -> None:
        if not getattr(model.mtp, "reads_target_cache", False):
            raise ValueError("assistant drafting needs a model loaded with one")
        self.cache_manager = cache_manager
        self.device = next(model.parameters()).device
        forward = partial(_draft_forward, model, self.num_tokens)
        record = can_record(model, device_graphs)
        # Keyed by the number of sampling tensors, which a recording cannot change.
        self._rounds = {
            count: DecodeGraphs(forward, cache_manager, record=record)
            for count in (0, 2, 3)
        }

    def draft(
        self,
        states: Sequence[RequestState],
        last_tokens: Tensor,
        sampling: SamplingInputs | None,
    ) -> Tensor:
        """See :class:`Drafter`. The result is only valid until the next call."""
        inputs: list[Tensor] = []
        if sampling is not None:
            inputs = [sampling.temperature, sampling.draw]
            if sampling.top_p is not None:
                inputs.append(sampling.top_p)
        (drafts,) = (
            self._rounds[len(inputs)]
            .run(
                last_tokens,
                upload([state.cache.cached_seq_len for state in states], self.device),
                [self.cache_manager.peek(state.cache) for state in states],
                torch.stack([state.draft.last for state in states]),
                *inputs,
            )
            .outputs
        )
        return drafts

    def follow(
        self,
        work: Sequence[WorkItem],
        input_ids: Tensor,
        positions: Tensor,
        metadata: Sequence[CacheMetadata],
        hidden_states: Tensor,
    ) -> None:
        for item in work:
            if item.state.draft is None:
                item.state.draft = _TargetStates()
        counts = [item.token_count for item in work]
        if any(item.is_prefill for item in work):
            # Prompt tokens are all committed, so only the last one matters. With a
            # drafter, prefill and decode never share a forward.
            ends = upload([end - 1 for end in accumulate(counts)], self.device)
            kept = hidden_states.index_select(0, ends)
            counts = [1] * len(work)
        else:
            kept = hidden_states[: sum(counts)].clone()
        for item, pending in zip(work, kept.split(counts)):
            item.state.draft.pending = pending

    def accept(self, state: RequestState, num_tokens: int) -> None:
        pending = state.draft.pending
        state.draft.last = pending[min(num_tokens, len(pending)) - 1]
        state.draft.pending = None
