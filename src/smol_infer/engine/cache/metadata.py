"""Immutable CPU execution metadata produced by cache reservations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FullCacheGroupMetadata:
    """Token-page coordinates for one full or sliding attention cache group.

    ``block_table`` starts at the request's logical block ``first_block``. Earlier
    blocks have left a sliding window and are gone.
    """

    block_table: tuple[int, ...]
    slot_mapping: tuple[int, ...]
    first_block: int = 0


@dataclass(frozen=True, slots=True)
class RecurrentCacheGroupMetadata:
    """Committed and pending state slots for one recurrent cache group."""

    state_slots: tuple[int, int] | None


CacheGroupMetadata = FullCacheGroupMetadata | RecurrentCacheGroupMetadata


@dataclass(frozen=True, slots=True)
class CacheMetadata:
    """Immutable CPU execution metadata shared by a request's cache groups.

    Each group carries metadata specific to its retention strategy:
    :class:`FullCacheGroupMetadata` for token pages or
    :class:`RecurrentCacheGroupMetadata` for fixed-size recurrent state.

    Recurrent states are stored after the first ``num_kept_tokens`` new tokens,
    or after all of them by default. The rest are rejected drafts.
    """

    previous_seq_len: int
    num_new_tokens: int
    group_metadata: tuple[CacheGroupMetadata, ...]
    num_kept_tokens: int | None = None

    @property
    def state_length(self) -> int:
        """New tokens that the stored recurrent states cover."""
        if self.num_kept_tokens is None:
            return self.num_new_tokens
        return self.num_kept_tokens

    @property
    def total_seq_len(self) -> int:
        return self.previous_seq_len + self.num_new_tokens

    @property
    def cached_lengths(self) -> tuple[int, ...]:
        return (self.previous_seq_len,) * len(self.group_metadata)
