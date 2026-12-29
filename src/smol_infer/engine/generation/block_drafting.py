"""Propose whole blocks of tokens with a head that guesses them together."""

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
from smol_infer.engine.generation.drafting import can_record
from smol_infer.engine.generation.request import RequestState, WorkItem
from smol_infer.engine.generation.sampling import SamplingInputs, sample_tokens
from smol_infer.model.base_model import BaseModel


class BlockHead(Protocol):
    """What a model's ``mtp`` head must provide for :class:`BlockDrafter`.

    See ``Inkling2DraftHead`` for the shapes.
    """

    block_size: int

    def store_context(
        self, positions: Tensor, target_states: Tensor, context: CacheContext
    ) -> None: ...

    def draft_block(
        self,
        last_tokens: Tensor,
        positions: Tensor,
        target_states: Tensor,
        context: CacheContext,
    ) -> tuple[Tensor, Tensor]: ...

    def initial_state(self, num_requests: int) -> Tensor: ...

    def step(
        self, state: Tensor, previous: Tensor, logits: Tensor, gates: Tensor
    ) -> tuple[Tensor, Tensor]: ...


def _store_context(
    head: BlockHead,
    input_ids: Tensor,
    positions: Tensor,
    context: CacheContext,
    target_states: Tensor,
) -> tuple[Tensor, ...]:
    head.store_context(positions, target_states, context)
    return ()


def _draft_block(
    head: BlockHead,
    last_tokens: Tensor,
    positions: Tensor,
    context: CacheContext,
    target_states: Tensor,
) -> tuple[Tensor, Tensor]:
    return head.draft_block(last_tokens, positions, target_states, context)


@dataclass(slots=True)
class _TargetStates:
    """Hidden states of the target that the head has yet to use."""

    # Of the last committed token. None until a forward completes.
    last: Tensor | None = None
    # ``[tokens, ...]`` of the last forward, or only of its last token.
    pending: Tensor | None = None


class BlockDrafter:
    """Guess each request's next tokens with one forward of the target's block head.

    A block covers the newest token and the ``num_tokens`` after it, the same tokens
    that the target then verifies. The head's keys and values live in the target's
    cache. Those of a block use the slots reserved for verifying it, and ``follow``
    replaces them, so that committed slots only depend on the target's states.

    ``num_tokens`` must be one less than the head's block size. Load the target with
    ``load_model(..., mtp=True)``.
    """

    def __init__(self, num_tokens: int = 7) -> None:
        self.num_tokens = num_tokens

    def attach(
        self, model: BaseModel, cache_manager: CacheManager, *, device_graphs: bool
    ) -> None:
        block_size = getattr(model.mtp, "block_size", None)
        if block_size is None:
            raise ValueError("block drafting needs a model loaded with a block head")
        if self.num_tokens != block_size - 1:
            raise ValueError(f"the model's head drafts {block_size - 1} tokens at once")
        self.head: BlockHead = model.mtp
        self.cache_manager = cache_manager
        self.device = next(model.parameters()).device
        record = can_record(model, device_graphs)
        self._blocks = DecodeGraphs(
            partial(_draft_block, self.head), cache_manager, record=record
        )
        self._updates = DecodeGraphs(
            partial(_store_context, self.head), cache_manager, record=record
        )

    def draft(
        self,
        states: Sequence[RequestState],
        last_tokens: Tensor,
        sampling: SamplingInputs | None,
    ) -> Tensor:
        block = range(1 + self.num_tokens)
        # The target has reserved the same tokens, so this takes no more blocks.
        metadata = [
            self.cache_manager.reserve(state.cache, len(block)) for state in states
        ]
        positions = [state.cache.cached_seq_len + i for state in states for i in block]
        logits, gates = self._blocks.run(
            last_tokens,
            upload(positions, self.device),
            metadata,
            torch.stack([state.draft.last for state in states]),
        ).outputs
        hidden = self.head.initial_state(len(states))
        drafts: list[Tensor] = []
        token_ids = last_tokens
        for index in range(self.num_tokens):
            hidden, corrected = self.head.step(
                hidden, token_ids, logits[:, index], gates[:, index]
            )
            token_ids = sample_tokens(corrected, sampling and sampling.at(index))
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
        """Store the head's entries for these tokens, over those of a block."""
        counts = [item.token_count for item in work]
        hidden_states = hidden_states[: sum(counts)]
        if all(not item.is_prefill for item in work):
            self._updates.run(input_ids, positions, metadata, hidden_states)
            # How many of these tokens are right is not known yet.
            pending = hidden_states.clone().split(counts)
        else:
            context = self.cache_manager.create_cache_context(metadata)
            self.head.store_context(positions, hidden_states, context)
            ends = upload(counts, self.device).cumsum(0) - 1
            pending = hidden_states.index_select(0, ends).split(1)
        for item, rows in zip(work, pending):
            if item.state.draft is None:
                item.state.draft = _TargetStates()
            item.state.draft.pending = rows

    def accept(self, state: RequestState, num_tokens: int) -> None:
        pending = state.draft.pending
        state.draft.last = pending[min(num_tokens, len(pending)) - 1]
        state.draft.pending = None
