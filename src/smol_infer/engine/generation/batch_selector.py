from __future__ import annotations

from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.generation.prefix import PrefixPolicy
from smol_infer.engine.generation.request import RequestState, WorkItem


class BatchSelector:
    """Choose which ready requests run in a round, and for how many tokens.

    Applies token and batch limits. Decoders rotate so each gets a turn, while
    prompts run in arrival order. Does not check whether the cache has blocks for
    the selected work.
    """

    def __init__(
        self, prefix: PrefixPolicy, config: SchedulerConfig, num_drafts: int = 0
    ) -> None:
        self._prefix = prefix
        self.config = config
        # Decoders process their newest token and ``num_drafts`` guesses.
        self._decode_tokens = 1 + num_drafts
        # Verifying drafts needs a forward of its own.
        self.is_split = config.execution_mode == "split" or num_drafts > 0
        self._last_decode: str | None = None
        # Consulted only when a round cannot hold both decode and prefill.
        self._prefill_turn = True

    def select(
        self, decoders: list[RequestState], prefills: list[RequestState]
    ) -> list[WorkItem]:
        """Select one round of work, decoders first."""
        # Chosen before alternation, which hides decoders that are still waiting.
        prefill_limit = self._prefill_limit(bool(decoders))
        if prefills and decoders and not self._round_fits_both():
            if self._prefill_turn:
                decoders = []
            else:
                prefills = []
            self._prefill_turn = not self._prefill_turn

        config = self.config
        slots = config.max_batch_requests
        # Reserve one token for prefill, and a slot only if the forward is shared.
        reserved = 1 if prefills else 0
        if self.is_split:
            budget = min(config.max_round_tokens - reserved, config.max_forward_tokens)
            work = self._decoders(decoders, budget, slots)
            remaining = config.max_round_tokens - len(work) * self._decode_tokens
            budget = min(remaining, config.max_forward_tokens)
        else:
            budget = config.forward_budget
            work = self._decoders(decoders, budget - reserved, slots - reserved)
            budget -= len(work)
            slots -= len(work)

        if prefills and budget and slots:
            self._append_prefills(work, prefills, min(budget, prefill_limit), slots)
        return work

    def select_alone(
        self, state: RequestState, *, decode_ready: bool
    ) -> list[WorkItem]:
        """Select only ``state``. ``decode_ready`` is whether any decoder is ready."""
        if not state.is_prefilling:
            return self._decoders([state], self.config.forward_budget, 1)
        budget = min(self.config.forward_budget, self._prefill_limit(decode_ready))
        return [self._prefill_item(state, budget)]

    def _prefill_limit(self, decode_ready: bool) -> int:
        if decode_ready:
            return self.config.max_prefill_tokens
        return self.config.max_round_tokens

    def _round_fits_both(self) -> bool:
        """Whether one round has room for a decode token and a prefill token."""
        config = self.config
        if self.is_split:
            # Each class has its own forward, so only the round budget is shared.
            return config.max_round_tokens > self._decode_tokens
        return config.forward_budget > 1 and config.max_batch_requests > 1

    def _decoders(
        self, states: list[RequestState], budget: int, slots: int
    ) -> list[WorkItem]:
        count = min(len(states), slots, budget // self._decode_tokens)
        if not count:
            return []
        # Resume after the last decoder without copying or rotating the ready list.
        start = 0
        if self._last_decode is not None:
            for index, state in enumerate(states):
                if state.request_id == self._last_decode:
                    start = index + 1
                    break
        work = [
            WorkItem(states[i % len(states)], self._decode_tokens, True, False)
            for i in range(start, start + count)
        ]
        self._last_decode = work[-1].state.request_id
        return work

    def _append_prefills(
        self,
        work: list[WorkItem],
        states: list[RequestState],
        budget: int,
        slots: int,
    ) -> None:
        # A partial prompt yields no token, so finish it before starting others.
        states.sort(key=lambda state: state._sequence)
        for state in states:
            item = self._prefill_item(state, budget)
            work.append(item)
            budget -= item.token_count
            slots -= 1
            if not budget or not slots:
                break

    def _prefill_item(self, state: RequestState, budget: int) -> WorkItem:
        count = self._prefix.prefill_count(state, budget)
        sample = state.cache.cached_seq_len + count == state.prefill_length
        return WorkItem(state, count, sample, True)
