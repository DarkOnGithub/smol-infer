from collections.abc import Iterable


class BlockAllocator:
    """CPU-side free stack of exclusively allocated integer block indices."""

    def __init__(self, num_blocks: int) -> None:
        if type(num_blocks) is not int or num_blocks < 0:
            raise ValueError("num_blocks must be a nonnegative integer")
        self._num_blocks = num_blocks
        self._free_blocks = list(range(num_blocks - 1, -1, -1))
        self._allocated: set[int] = set()

    @property
    def num_available_blocks(self) -> int:
        return len(self._free_blocks)

    def can_allocate(self, num_blocks: int) -> bool:
        self._validate_count(num_blocks)
        return num_blocks <= self.num_available_blocks

    def allocate(self, num_blocks: int = 1) -> list[int]:
        if not self.can_allocate(num_blocks):
            raise MemoryError("Insufficient free cache blocks")
        if num_blocks == 0:
            return []
        blocks = self._free_blocks[-num_blocks:]
        del self._free_blocks[-num_blocks:]
        blocks.reverse()
        self._allocated.update(blocks)
        return blocks

    def release(self, blocks: Iterable[int]) -> None:
        """Return allocated indices, rejecting an invalid batch without mutation."""
        blocks = list(blocks)
        seen: set[int] = set()
        for block in blocks:
            if type(block) is not int or not 0 <= block < self._num_blocks:
                raise ValueError(f"Invalid physical block index: {block!r}")
            if block in seen or block not in self._allocated:
                raise ValueError(
                    f"Physical block is not exclusively allocated: {block}"
                )
            seen.add(block)
        self._allocated.difference_update(seen)
        self._free_blocks.extend(blocks)

    @staticmethod
    def _validate_count(num_blocks: int) -> None:
        if type(num_blocks) is not int or num_blocks < 0:
            raise ValueError("num_blocks must be a nonnegative integer")
