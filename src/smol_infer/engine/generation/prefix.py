from __future__ import annotations

from bisect import bisect_left

from smol_infer.config.scheduler_config import SchedulerConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.generation.request import RequestState


class PrefixPolicy:
    """Manage prefix reuse and recurrent-state-aware prefill boundaries."""

    def __init__(self, cache_manager: CacheManager, config: SchedulerConfig) -> None:
        self.cache_manager = cache_manager
        self.config = config
        self._state_stops: dict[str, set[int]] = {}

    def forget(self, state: RequestState) -> None:
        self._state_stops.pop(state.request_id, None)

    def reusable_hashes(self, state: RequestState) -> list[bytes]:
        block_size = self.cache_manager.config.block_size
        state.hash_blocks(state.prefill_length, block_size)
        # The last known token must run, because its logits are sampled.
        return state.block_hashes[: (state.prefill_length - 1) // block_size]

    def reuse(self, state: RequestState) -> bool:
        """Skip prompt tokens cached by now, returning whether there were any."""
        previous = state.cache.cached_seq_len
        self._state_stops[state.request_id] = {
            self.cache_manager.match_prefix(state.cache, self.reusable_hashes(state))
        }
        current = state.cache.cached_seq_len
        state.stats.prefix_hit_tokens += current - previous
        state.stats.recomputed_tokens -= max(
            0, min(current, state._evicted_seq_len) - previous
        )
        return current > previous

    def share(self, prefills: list[RequestState]) -> tuple[list[RequestState], bool]:
        """Reuse available prefixes and defer work when sharing saves a chunk."""
        reused = False
        for state in prefills:
            reused |= self.reuse(state)
        ordered = sorted(
            prefills, key=lambda state: (-state.cache.cached_seq_len, state._sequence)
        )
        waiting: set[str] = set()
        for index, state in enumerate(ordered):
            cursor = state.cache.cached_seq_len
            chunk = min(state.prefill_length - cursor, self.config.prefill_chunk_size)
            for leader in ordered[:index]:
                shared = self.shared_length(leader, state)
                if leader.cache.cached_seq_len < shared and 2 * (shared - cursor) >= chunk:
                    self._state_stops.setdefault(leader.request_id, set()).add(shared)
                    waiting.add(state.request_id)
        return [state for state in prefills if state.request_id not in waiting], reused

    def shared_length(self, leader: RequestState, state: RequestState) -> int:
        """Tokens ``state`` could reuse from ``leader``, or 0 if all are present."""
        block_size = self.cache_manager.config.block_size
        start = state.cache.cached_seq_len // block_size
        stop = min(
            (state.prefill_length - 1) // block_size,
            leader.prefill_length // block_size,
        )
        ours, theirs = state.block_hashes, leader.block_hashes
        if start >= stop or ours[start] != theirs[start]:
            return 0
        return block_size * bisect_left(
            range(stop), True, lo=start + 1, key=lambda i: ours[i] != theirs[i]
        )

    def prefill_count(self, state: RequestState, token_budget: int) -> int:
        cursor = state.cache.cached_seq_len
        end = min(
            state.prefill_length,
            cursor + min(self.config.prefill_chunk_size, token_budget),
        )
        if not self.cache_manager.needs_state_snapshots:
            return end - cursor
        block_size = self.cache_manager.config.block_size
        state_stops = self._state_stops.get(state.request_id, ())
        stop = min(
            (
                candidate
                for candidate in (
                    *(length // block_size * block_size for length in state.cache_breakpoints),
                    (state.prefill_length - 1) // block_size * block_size,
                    *state_stops,
                )
                if cursor < candidate < end
            ),
            default=None,
        )
        if stop is not None:
            return stop - cursor
        aligned = end // block_size * block_size
        if end < state.prefill_length and aligned > cursor:
            end = aligned
        return end - cursor
