from dataclasses import dataclass


@dataclass(frozen=True)
class CacheConfig:
    """Engine-wide token block size and physical block capacity per cache group."""

    num_blocks: int = 1024
    block_size: int = 16

    def __post_init__(self) -> None:
        for name in ("num_blocks", "block_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
