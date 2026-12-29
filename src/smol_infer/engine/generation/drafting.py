"""Propose tokens for the target model to verify several at a time."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Protocol

import torch
from torch import Tensor

from smol_infer.device import upload
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.context import CacheContext
from smol_infer.engine.cache.metadata import CacheMetadata
from smol_infer.engine.generation.decode_graphs import DecodeGraphs
from smol_infer.engine.generation.request import RequestState, WorkItem
from smol_infer.engine.generation.sampling import SamplingInputs, sample_tokens
from smol_infer.model.base_model import BaseModel
from smol_infer.model.forward_context import ForwardContext

# Verified and drafted tokens go through the recurrent layers' short path.
MAX_DRAFT_TOKENS = 15


def can_record(model: BaseModel, device_graphs: bool) -> bool:
    device = next(model.parameters()).device
    return device_graphs and device.type == "cuda" and model.supports_device_graphs


def decode_forward(
    model: BaseModel, input_ids: Tensor, positions: Tensor, context: CacheContext
) -> tuple[Tensor, Tensor]:
    """Return the logits and hidden states of every token."""
    hidden_states = model(
        input_ids, positions, forward_context=ForwardContext(cache=context)
    )
    return model.compute_logits(hidden_states), hidden_states


def _mtp_forward(
    model: BaseModel,
    input_ids: Tensor,
    positions: Tensor,
    context: CacheContext,
    previous_hidden: Tensor,
) -> tuple[Tensor]:
    hidden_states = model.forward_mtp(
        input_ids,
        positions,
        previous_hidden,
        forward_context=ForwardContext(cache=context),
    )
    return (hidden_states,)


def _mtp_decode_forward(
    model: BaseModel,
    input_ids: Tensor,
    positions: Tensor,
    context: CacheContext,
    previous_hidden: Tensor,
) -> tuple[Tensor, Tensor]:
    (hidden_states,) = _mtp_forward(
        model, input_ids, positions, context, previous_hidden
    )
    return model.compute_mtp_logits(hidden_states), hidden_states


class Drafter(Protocol):
    """Guesses tokens for the engine's model to verify.

    The engine calls ``attach`` once, then ``draft`` before and ``follow`` after the
    model's forwards, and ``accept`` once their results are known. Wrong guesses cost
    time but never change the output. ``RequestState.draft`` is the drafter's own, and
    is reset when a request loses its cache.
    """

    num_tokens: int

    def attach(
        self, model: BaseModel, cache_manager: CacheManager, *, device_graphs: bool
    ) -> None:
        """Prepare to draft for ``model``, whose requests use ``cache_manager``."""

    def draft(
        self,
        states: Sequence[RequestState],
        last_tokens: Tensor,
        sampling: SamplingInputs | None,
    ) -> Tensor:
        """Return ``[requests, num_tokens]`` guesses, without waiting for them.

        ``last_tokens`` are the newest known tokens, which the target has not
        processed. ``sampling`` has ``num_tokens + 1`` rows per request. Drafting
        with the same random numbers as the target makes agreement likelier.
        """
        ...

    def follow(
        self,
        work: Sequence[WorkItem],
        input_ids: Tensor,
        positions: Tensor,
        metadata: Sequence[CacheMetadata],
        hidden_states: Tensor,
    ) -> None:
        """Take what the drafter needs from a forward of the target.

        The target's results are not known yet. ``hidden_states`` may end with
        padding rows, and are only valid during this call.
        """

    def accept(self, state: RequestState, num_tokens: int) -> None:
        """Learn how many tokens of the last forward the target committed."""


@dataclass(slots=True)
class _HeadInput:
    """Hidden states of the target that its MTP head has yet to use."""

    # ``[hidden]``, of the last committed token.
    last: Tensor
    # ``[tokens, hidden]`` of the last forward, or only of its last token.
    pending: Tensor | None = None


class MTPDrafter:
    """Guess each request's next ``num_tokens`` tokens with the target's MTP head.

    The head predicts the token after next from the target's hidden state and the
    next token, and continues from its own hidden states for further guesses. Its
    keys and values live in the target's cache, so sharing and evicting a request's
    blocks covers them too. Slot ``i`` holds token ``i`` with the hidden state
    before it, and therefore depends on no later token.

    Load the target with ``load_model(..., mtp=True)``.
    """

    def __init__(self, num_tokens: int = 2) -> None:
        if type(num_tokens) is not int or not 0 < num_tokens <= MAX_DRAFT_TOKENS:
            raise ValueError(f"num_tokens must be from 1 to {MAX_DRAFT_TOKENS}")
        self.num_tokens = num_tokens

    def attach(
        self, model: BaseModel, cache_manager: CacheManager, *, device_graphs: bool
    ) -> None:
        if model.mtp is None:
            raise ValueError("MTP drafting needs a model loaded with its MTP head")
        if getattr(model.mtp, "reads_target_cache", False):
            raise ValueError("assistant models draft with AssistantDrafter")
        self.model = model
        self.cache_manager = cache_manager
        self.device = next(model.parameters()).device
        record = can_record(model, device_graphs)
        self._steps = DecodeGraphs(
            partial(_mtp_decode_forward, model), cache_manager, record=record
        )
        self._updates = DecodeGraphs(
            partial(_mtp_forward, model), cache_manager, record=record
        )

    def draft(
        self,
        states: Sequence[RequestState],
        last_tokens: Tensor,
        sampling: SamplingInputs | None,
    ) -> Tensor:
        hidden_states = torch.stack([state.draft.last for state in states])
        drafts: list[Tensor] = []
        token_ids = last_tokens
        for index in range(self.num_tokens):
            metadata = [
                self.cache_manager.reserve(state.cache, 1, uncommitted=index)
                for state in states
            ]
            positions = [state.cache.cached_seq_len + index for state in states]
            logits, hidden_states = self._steps.run(
                token_ids, upload(positions, self.device), metadata, hidden_states
            ).outputs
            token_ids = sample_tokens(logits, sampling and sampling.at(index))
            drafts.append(token_ids)
        return torch.stack(drafts, dim=1)

    def follow(
        self,
        work: Sequence[WorkItem],
        input_ids: Tensor,
        positions: Tensor,
        metadata: Sequence[CacheMetadata],
        hidden_states: Tensor,
    ) -> None:
        """Store the head's entries for these tokens from true hidden states.

        This replaces those that ``draft`` wrote from the head's own guesses.
        """
        starts = [0]
        for item in work:
            starts.append(starts[-1] + item.token_count)
        hidden_states = hidden_states[: starts[-1]]
        for item in work:
            if item.state.draft is None:
                # The token before a request's first, or before a reused prefix's
                # end, has no known hidden state. That only affects one entry.
                item.state.draft = _HeadInput(torch.zeros_like(hidden_states[0]))
        previous = hidden_states.roll(1, dims=0)
        previous[upload(starts[:-1], self.device)] = torch.stack(
            [item.state.draft.last for item in work]
        )
        if all(not item.is_prefill for item in work):
            self._updates.run(input_ids, positions, metadata, previous)
            kept = hidden_states.clone()
            for item, start in zip(work, starts):
                item.state.draft.pending = kept[start : start + item.token_count]
            return
        context = self.cache_manager.create_cache_context(metadata)
        _mtp_forward(self.model, input_ids, positions, context, previous)
        ends = upload([end - 1 for end in starts[1:]], self.device)
        for item, last in zip(work, hidden_states.index_select(0, ends).split(1)):
            item.state.draft.pending = last

    def accept(self, state: RequestState, num_tokens: int) -> None:
        pending = state.draft.pending
        state.draft.last = pending[min(num_tokens, len(pending)) - 1]
        state.draft.pending = None
