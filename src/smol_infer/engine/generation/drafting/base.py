"""Propose tokens for the target model to verify several at a time."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from torch import Tensor

from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.metadata import CacheMetadata
from smol_infer.engine.generation.request import RequestState, WorkItem
from smol_infer.engine.generation.sampling import SamplingInputs
from smol_infer.model.base_model import BaseModel

# Verified and drafted tokens go through the recurrent layers' short path.
MAX_DRAFT_TOKENS = 15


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
