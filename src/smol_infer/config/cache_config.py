from dataclasses import dataclass


@dataclass(frozen=True)
class CacheConfig:
    """Token block size and physical capacity of each cache group.

    ``num_blocks`` sizes each FULL group. ``max_requests`` is the most requests
    holding cache at once; it sizes each RECURRENT group, which uses one block
    per request regardless of length. Those blocks can be far larger than KV
    blocks, so match it to the engine's ``max_active_requests``.
    """

    num_blocks: int = 1024
    block_size: int = 16
    max_requests: int = 32

    def __post_init__(self) -> None:
        for name in ("num_blocks", "block_size", "max_requests"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
