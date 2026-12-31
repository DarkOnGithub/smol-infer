"""Find reusable prefixes without acquiring or releasing any blocks."""

from collections.abc import Sequence

from smol_infer.components.mixins.attention_mixin import CacheRetention
from smol_infer.engine.cache.block_allocator import BlockAllocator


def first_visible_block(window: int, seq_len: int, block_size: int) -> int:
    """First logical block visible to the next token in a sliding window."""
    return max(0, seq_len - window + 1) // block_size


class PrefixMatcher:
    """Read the same group indexes for both admission estimates and prefix hits."""

    def __init__(
        self,
        allocators: Sequence[BlockAllocator],
        retentions: Sequence[CacheRetention],
        windows: Sequence[int | None],
        block_size: int,
    ) -> None:
        self._block_size = block_size
        self.full: dict[int, BlockAllocator] = {}
        self._recurrent: list[BlockAllocator] = []
        self._sliding: list[tuple[int, BlockAllocator]] = []
        for group, allocator in enumerate(allocators):
            window = windows[group]
            if window is not None:
                self._sliding.append((window, allocator))
            elif retentions[group] == CacheRetention.RECURRENT:
                self._recurrent.append(allocator)
            else:
                self.full[group] = allocator

    def match(self, hashes: Sequence[bytes], start: int) -> tuple[int, int]:
        """Return reusable depth and full KV depth, in blocks. Already own `start`."""
        if start >= len(hashes):
            return start, start
        full_depth = len(hashes)
        for allocator in self.full.values():
            for index in range(start, full_depth):
                if allocator.lookup(hashes[index]) is None:
                    full_depth = index
                    break

        depth = full_depth
        while depth > start:
            if any(a.lookup(hashes[depth - 1]) is None for a in self._recurrent):
                depth -= 1
                continue
            missing = self._last_missing_block(hashes, start, depth)
            if missing is None:
                break
            # Every longer prefix up to `depth` would need that block too.
            depth = missing
        return depth, full_depth

    def _last_missing_block(
        self, hashes: Sequence[bytes], start: int, depth: int
    ) -> int | None:
        for window, allocator in self._sliding:
            first = first_visible_block(
                window, depth * self._block_size, self._block_size
            )
            for index in range(depth - 1, max(start, first) - 1, -1):
                if allocator.lookup(hashes[index]) is None:
                    return index
        return None
