import pytest

from smol_infer.config.cache_config import CacheConfig
from smol_infer.engine.cache.block_allocator import BlockAllocator


def test_allocation_release_and_stack_reuse():
    allocator = BlockAllocator(4)
    assert allocator.num_available_blocks == 4
    assert allocator.can_allocate(4)
    first = allocator.allocate()
    second = allocator.allocate(2)
    assert first == [0]
    assert second == [1, 2]
    assert allocator.num_available_blocks == 1
    allocator.release(second)
    assert allocator.allocate(3) == [2, 1, 3]
    assert allocator.num_available_blocks == 0
    allocator.release(first)
    assert allocator.allocate() == first


def test_exhaustion_is_atomic():
    allocator = BlockAllocator(2)
    first = allocator.allocate()
    assert not allocator.can_allocate(2)
    with pytest.raises(MemoryError):
        allocator.allocate(2)
    assert allocator.num_available_blocks == 1
    assert allocator.allocate() == [1]
    with pytest.raises(MemoryError):
        allocator.allocate()
    allocator.release(first)
    assert allocator.num_available_blocks == 1


@pytest.mark.parametrize("blocks", [[0, 0], [0, 3], [0, -1], [0, 1.0], [0, True]])
def test_invalid_release_is_atomic(blocks):
    allocator = BlockAllocator(3)
    allocated = allocator.allocate(2)
    with pytest.raises(ValueError):
        allocator.release(blocks)
    assert allocator.num_available_blocks == 1
    allocator.release(allocated)
    assert allocator.num_available_blocks == 3


def test_unallocated_and_double_release():
    allocator = BlockAllocator(2)
    with pytest.raises(ValueError):
        allocator.release([0])
    blocks = allocator.allocate()
    allocator.release(blocks)
    with pytest.raises(ValueError):
        allocator.release(blocks)
    assert allocator.num_available_blocks == 2


def test_empty_allocations_and_iterable_release():
    empty = BlockAllocator(0)
    assert empty.can_allocate(0)
    assert empty.allocate(0) == []
    empty.release([])
    allocator = BlockAllocator(3)
    allocator.allocate(3)
    allocator.release(iter([0, 2]))
    assert allocator.allocate(2) == [2, 0]


def test_shared_block_stays_in_use_until_its_last_release():
    allocator = BlockAllocator(1)
    (block,) = allocator.allocate()
    allocator.publish(block, b"a")
    allocator.acquire(block)
    allocator.release([block])
    assert allocator.num_available_blocks == 0
    allocator.release([block])
    assert allocator.num_available_blocks == 1
    with pytest.raises(ValueError):
        allocator.release([block])


def test_published_blocks_are_reusable_until_reclaimed_in_release_order():
    allocator = BlockAllocator(3)
    first, second, private = allocator.allocate(3)
    allocator.publish(first, b"a")
    allocator.publish(second, b"b")
    allocator.release([private, first, second])

    # Acquiring and releasing again makes the first block the most recent.
    assert allocator.lookup(b"a") == first
    allocator.acquire(first)
    assert allocator.num_available_blocks == 2
    allocator.release([first])

    assert allocator.allocate(2) == [private, second]
    assert allocator.lookup(b"b") is None
    assert allocator.lookup(b"a") == first
    assert allocator.allocate() == [first]
    assert allocator.lookup(b"a") is None
    # A reclaimed block is private again.
    allocator.release([first])
    assert allocator.allocate() == [first]


def test_duplicate_contents_keep_the_first_block_published():
    allocator = BlockAllocator(2)
    first, duplicate = allocator.allocate(2)
    allocator.publish(first, b"a")
    allocator.publish(duplicate, b"a")
    assert allocator.lookup(b"a") == first
    assert allocator.is_exclusive(duplicate)
    allocator.release([first, duplicate])
    assert allocator.allocate() == [duplicate]


def test_unpublished_block_is_exclusive_only_after_its_other_readers_leave():
    allocator = BlockAllocator(1)
    (block,) = allocator.allocate()
    allocator.publish(block, b"a")
    allocator.acquire(block)
    allocator.unpublish(block)
    assert allocator.lookup(b"a") is None
    assert not allocator.is_exclusive(block)
    allocator.release([block])
    assert allocator.is_exclusive(block)

    allocator.publish(block, b"b")
    allocator.release([block])
    allocator.unpublish(block)
    assert allocator.num_available_blocks == 1
    assert allocator.allocate() == [block]


@pytest.mark.parametrize("count", [-1, 1.5, True])
def test_invalid_counts(count):
    with pytest.raises(ValueError):
        BlockAllocator(count)
    allocator = BlockAllocator(2)
    with pytest.raises(ValueError):
        allocator.can_allocate(count)
    with pytest.raises(ValueError):
        allocator.allocate(count)
    assert allocator.num_available_blocks == 2


@pytest.mark.parametrize("field", ["num_blocks", "block_size", "max_requests"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_invalid_cache_configuration(field, value):
    with pytest.raises(ValueError, match=field):
        CacheConfig(**{field: value})


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_snapshot_count(value):
    with pytest.raises(ValueError, match="num_state_snapshots"):
        CacheConfig(num_state_snapshots=value)
