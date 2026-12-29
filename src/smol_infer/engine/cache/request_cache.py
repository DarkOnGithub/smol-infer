"""Per-request cache ownership and sequence progress."""

from __future__ import annotations


class RequestCache:
    """Persistent block references and cached sequence length for one request.

    Block tables are indexed by cache group. A recurrent group's table is its
    committed state slot followed by its pending one. A sliding group's table
    starts at logical block ``_first_blocks[group]``. The caller owns this
    object and calls :meth:`advance` after successful execution to record tokens
    that have actually been written. Per-step slot mappings live separately in
    :class:`~smol_infer.engine.cache.metadata.CacheMetadata`; recurrent groups
    commit their pending state only when the full reserved extent is advanced.

    :class:`~smol_infer.engine.cache.cache_manager.CacheManager` creates
    instances and is the only other writer of their private state.
    """

    __slots__ = (
        "_active",
        "_block_tables",
        "_cached_seq_len",
        "_first_blocks",
        "_owner_token",
        "_recurrent_groups",
        "_reserved_seq_len",
        "_rolling_states",
    )

    _owner_token: object
    _block_tables: tuple[tuple[int, ...], ...]
    _cached_seq_len: int
    _first_blocks: tuple[int, ...]
    _reserved_seq_len: int
    _active: bool
    _recurrent_groups: tuple[int, ...]
    # The slot and hash of each recurrent group's latest temporary saved state.
    _rolling_states: dict[int, tuple[int, bytes]]

    def __init__(
        self,
        owner_token: object,
        group_count: int,
        recurrent_groups: tuple[int, ...] = (),
    ) -> None:
        self._owner_token = owner_token
        self._block_tables = ((),) * group_count
        self._first_blocks = (0,) * group_count
        self._cached_seq_len = 0
        self._reserved_seq_len = 0
        self._active = True
        self._recurrent_groups = recurrent_groups
        self._rolling_states = {}

    @property
    def block_tables(self) -> tuple[tuple[int, ...], ...]:
        return self._block_tables

    @property
    def cached_seq_len(self) -> int:
        return self._cached_seq_len

    @property
    def active(self) -> bool:
        return self._active

    def advance(self, num_tokens: int) -> None:
        """Commit successful tokens; recurrent groups require a full reservation."""
        if not self._active:
            raise ValueError("RequestCache is inactive")
        if type(num_tokens) is not int or num_tokens < 0:
            raise ValueError("num_tokens must be a nonnegative integer")
        reserved_extent = self._reserved_seq_len - self._cached_seq_len
        cached_seq_len = self._cached_seq_len + num_tokens
        if cached_seq_len > self._reserved_seq_len:
            raise ValueError("Cannot advance beyond the last reserved sequence length")
        if (
            self._recurrent_groups
            and reserved_extent > 0
            and num_tokens != reserved_extent
        ):
            raise ValueError(
                "Cannot partially advance when recurrent cache groups are present"
            )
        if self._recurrent_groups and num_tokens > 0:
            tables = list(self._block_tables)
            for group in self._recurrent_groups:
                committed, pending = tables[group]
                tables[group] = (pending, committed)
            self._block_tables = tuple(tables)
        self._cached_seq_len = cached_seq_len
