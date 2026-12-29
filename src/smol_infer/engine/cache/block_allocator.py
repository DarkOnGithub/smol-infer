from collections import OrderedDict
from collections.abc import Iterable


class BlockAllocator:
    """CPU-side reference counts and content index of integer block indices.

    A block is free, referenced, or reclaimable. Published blocks become
    reclaimable instead of free when their last reference is released: their
    contents can be acquired again until ``allocate`` runs out of free blocks and
    takes the least recently released one. Both states count as available.
    """

    def __init__(self, num_blocks: int) -> None:
        if type(num_blocks) is not int or num_blocks < 0:
            raise ValueError("num_blocks must be a nonnegative integer")
        self._num_blocks = num_blocks
        self._free_blocks = list(range(num_blocks - 1, -1, -1))
        self._ref_counts = [0] * num_blocks
        self._hash_to_block: dict[bytes, int] = {}
        self._block_to_hash: dict[int, bytes] = {}
        # Keys only, least recently released first.
        self._reclaimable: OrderedDict[int, None] = OrderedDict()

    @property
    def num_available_blocks(self) -> int:
        return len(self._free_blocks) + len(self._reclaimable)

    def can_allocate(self, num_blocks: int) -> bool:
        self._validate_count(num_blocks)
        return num_blocks <= self.num_available_blocks

    def allocate(self, num_blocks: int = 1) -> list[int]:
        """Return blocks with one reference each, unpublishing any reclaimed."""
        if not self.can_allocate(num_blocks):
            raise MemoryError("Insufficient free cache blocks")
        split = max(0, len(self._free_blocks) - num_blocks)
        blocks = self._free_blocks[split:]
        del self._free_blocks[split:]
        blocks.reverse()
        while len(blocks) < num_blocks:
            block, _ = self._reclaimable.popitem(last=False)
            del self._hash_to_block[self._block_to_hash.pop(block)]
            blocks.append(block)
        for block in blocks:
            self._ref_counts[block] = 1
        return blocks

    def lookup(self, block_hash: bytes) -> int | None:
        """Return the block published under ``block_hash`` without acquiring it."""
        return self._hash_to_block.get(block_hash)

    def acquire(self, block: int) -> None:
        """Add a reference to a published block."""
        if self._ref_counts[block] == 0:
            del self._reclaimable[block]
        self._ref_counts[block] += 1

    def publish(self, block: int, block_hash: bytes) -> None:
        """Index a referenced block whose contents are final.

        If another block already holds the same contents, ``block`` stays private.
        """
        if block_hash not in self._hash_to_block:
            self._hash_to_block[block_hash] = block
            self._block_to_hash[block] = block_hash

    def unpublish(self, block: int) -> None:
        """Stop offering a published block; current references stay valid."""
        del self._hash_to_block[self._block_to_hash.pop(block)]
        if self._ref_counts[block] == 0:
            del self._reclaimable[block]
            self._free_blocks.append(block)

    def is_referenced(self, block: int) -> bool:
        return self._ref_counts[block] > 0

    def is_last_reference(self, block: int) -> bool:
        """Whether releasing ``block`` once would make it available."""
        return self._ref_counts[block] == 1

    def is_exclusive(self, block: int) -> bool:
        """Whether the only holder of ``block`` may overwrite it.

        An unpublished block can still have several readers.
        """
        return self._ref_counts[block] == 1 and block not in self._block_to_hash

    def release(self, blocks: Iterable[int]) -> None:
        """Drop one reference per index, rejecting an invalid batch without mutation."""
        blocks = list(blocks)
        seen: set[int] = set()
        for block in blocks:
            if type(block) is not int or not 0 <= block < self._num_blocks:
                raise ValueError(f"Invalid physical block index: {block!r}")
            if block in seen or self._ref_counts[block] == 0:
                raise ValueError(f"Physical block is not allocated: {block}")
            seen.add(block)
        for block in blocks:
            self._ref_counts[block] -= 1
            if self._ref_counts[block]:
                continue
            if block in self._block_to_hash:
                self._reclaimable[block] = None
            else:
                self._free_blocks.append(block)

    @staticmethod
    def _validate_count(num_blocks: int) -> None:
        if type(num_blocks) is not int or num_blocks < 0:
            raise ValueError("num_blocks must be a nonnegative integer")
