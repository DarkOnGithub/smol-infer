from dataclasses import dataclass


@dataclass(frozen=True)
class CacheConfig:
    """Token block size and physical capacity of each cache group.

    ``num_blocks`` sizes each FULL group. ``max_requests`` is the most requests
    holding cache at once; it sizes each RECURRENT group, which uses two state
    slots per request regardless of length. Those slots can be far larger than KV
    blocks, so match it to the engine's ``max_active_requests``.

    SLIDING groups hold only the blocks that their window still reaches. Each gets
    enough for ``max_requests`` windows while all of them process a chunk of
    ``max_chunk_tokens``, and never more than ``num_blocks``.

    ``enable_prefix_caching`` lets requests reuse the cache of earlier requests
    that start with the same tokens. A recurrent state cannot be cut back to a
    shorter prefix, so models with RECURRENT groups also need saved states:
    ``num_state_snapshots`` adds that many slots, rounded up to even, to each
    RECURRENT group. It has no effect while prefix caching is disabled.
    """

    num_blocks: int = 1024
    block_size: int = 16
    max_requests: int = 32
    enable_prefix_caching: bool = False
    num_state_snapshots: int = 32
    max_chunk_tokens: int = 512

    def __post_init__(self) -> None:
        for name in ("num_blocks", "block_size", "max_requests", "max_chunk_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.num_state_snapshots) is not int or self.num_state_snapshots < 0:
            raise ValueError("num_state_snapshots must be a nonnegative integer")
