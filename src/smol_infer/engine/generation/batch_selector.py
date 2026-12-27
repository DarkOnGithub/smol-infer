from __future__ import annotations

from collections.abc import Sequence

from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation.request import RequestState, WorkItem


class BatchSelector:
    """Choose which ready requests run in a round, and for how many tokens.

    Applies token and batch limits. Decoders rotate so each gets a turn, while
    prompts run in arrival order. Does not check whether the cache has blocks for
    the selected work.
    """

    def __init__(
        self, cache_manager: CacheManager, config: SchedulerConfig, num_drafts: int = 0
    ) -> None:
        self.cache_manager = cache_manager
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

        if self.is_split:
            return self._select_split(decoders, prefills, prefill_limit)
        return self._select_mixed(decoders, prefills, prefill_limit)

    def select_alone(
        self, state: RequestState, *, decode_ready: bool
    ) -> list[WorkItem]:
        """Select only ``state``. ``decode_ready`` is whether any decoder is ready."""
        budget = min(
            self.config.max_round_tokens,
            self.config.max_forward_tokens,
            self._prefill_limit(decode_ready),
        )
        return self._select([state], budget, 1)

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
        return (
            min(
                config.max_round_tokens,
                config.max_forward_tokens,
                config.max_batch_requests,
            )
            > 1
        )

    def _select_mixed(
        self,
        decoders: list[RequestState],
        prefills: list[RequestState],
        prefill_limit: int,
    ) -> list[WorkItem]:
        budget = min(self.config.max_round_tokens, self.config.max_forward_tokens)
        slots = self.config.max_batch_requests
        # Hold back one token and one slot so decoders cannot starve prefill.
        reserved = 1 if prefills else 0
        work = self._select(decoders, budget - reserved, slots - reserved)
        # Each decoder takes exactly one token.
        prefill_budget = min(budget - len(work), prefill_limit)
        work += self._select(prefills, prefill_budget, slots - len(work))
        return work

    def _select_split(
        self,
        decoders: list[RequestState],
        prefills: list[RequestState],
        prefill_limit: int,
    ) -> list[WorkItem]:
        round_budget = self.config.max_round_tokens
        forward_budget = self.config.max_forward_tokens
        slots = self.config.max_batch_requests
        # Prefill has its own forward, so only a round token needs holding back.
        reserved = 1 if prefills else 0
        decode_work = self._select(
            decoders, min(round_budget - reserved, forward_budget), slots
        )
        decode_tokens = sum(item.token_count for item in decode_work)
        prefill_budget = min(
            round_budget - decode_tokens, forward_budget, prefill_limit
        )
        return decode_work + self._select(prefills, prefill_budget, slots)

    def _select(
        self,
        states: Sequence[RequestState],
        token_budget: int,
        request_budget: int,
    ) -> list[WorkItem]:
        if not states:
            return []
        if states[0].is_prefilling:
            # A partial prompt yields no token, so finish it before starting others.
            ordered = sorted(states, key=lambda state: state._sequence)
        else:
            ordered = self._rotate(states, self._last_decode)
        work: list[WorkItem] = []
        for state in ordered:
            if token_budget == 0 or len(work) == request_budget:
                break
            is_prefill = state.is_prefilling
            if is_prefill:
                count = self._prefill_count(state, token_budget)
                sample = state.cache.cached_seq_len + count == state.prefill_length
            else:
                count = self._decode_tokens
                if count > token_budget:
                    break
                sample = True
                self._last_decode = state.request_id
            work.append(WorkItem(state, count, sample, is_prefill))
            token_budget -= count
        return work

    def _prefill_count(self, state: RequestState, token_budget: int) -> int:
        """Size a prefill chunk, ending it where a recurrent state is worth saving.

        States can only be saved between forwards, and are only reusable at block
        boundaries. The useful stops are where this prompt departs from another,
        as observed or as marked by the caller, and its last full block, for
        prompts that extend it.
        """
        cursor = state.cache.cached_seq_len
        limit = min(self.config.prefill_chunk_size, token_budget)
        end = min(state.prefill_length, cursor + limit)
        if not self.cache_manager.needs_state_snapshots:
            return end - cursor
        block_size = self.cache_manager.config.block_size
        stops = {
            length // block_size * block_size
            for length in (*state.cache_breakpoints, state.prefill_length - 1)
        }
        stop = min(
            (stop for stop in stops | state._state_stops if cursor < stop < end),
            default=None,
        )
        if stop is not None:
            return stop - cursor
        aligned = end // block_size * block_size
        # A budget smaller than a block must still make progress.
        if end < state.prefill_length and aligned > cursor:
            end = aligned
        return end - cursor

    @staticmethod
    def _rotate(
        states: Sequence[RequestState], last_id: str | None
    ) -> tuple[RequestState, ...]:
        if last_id is None:
            return tuple(states)
        for index, state in enumerate(states):
            if state.request_id == last_id:
                return tuple(states[index + 1 :]) + tuple(states[: index + 1])
        return tuple(states)
