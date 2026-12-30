from dataclasses import FrozenInstanceError

import pytest
import torch

from smol_infer.components.mixins.attention_mixin import (
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.config.cache_config import CacheConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.metadata import (
    CacheMetadata,
    FullCacheGroupMetadata,
    RecurrentCacheGroupMetadata,
)
from smol_infer.engine.cache.request_cache import RequestCache


class FakeAttentionLayer:
    def __init__(self, specs, retention=CacheRetention.FULL, metadata=None):
        self.specs = CacheSpec(
            tensors=tuple(specs),
            retention=retention,
            metadata={} if metadata is None else metadata,
        )
        self.spec_calls = 0

    def get_cache_specs(self):
        self.spec_calls += 1
        return self.specs


def layer(name, shape=(2, 3), dtype=torch.float32, **kwargs):
    return FakeAttentionLayer([TensorSpec(name, shape, dtype)], **kwargs)


def get_full_group(metadata, group_index=0):
    group = metadata.group_metadata[group_index]
    assert isinstance(group, FullCacheGroupMetadata)
    return group


def get_recurrent_group(metadata, group_index=0):
    group = metadata.group_metadata[group_index]
    assert isinstance(group, RecurrentCacheGroupMetadata)
    return group


def full_block_tables(metadata):
    return tuple(
        get_full_group(metadata, index).block_table
        for index in range(len(metadata.group_metadata))
    )


def full_slot_mappings(metadata):
    return tuple(
        get_full_group(metadata, index).slot_mapping
        for index in range(len(metadata.group_metadata))
    )


def recurrent_state_slots(metadata):
    return tuple(
        get_recurrent_group(metadata, index).state_slots
        for index in range(len(metadata.group_metadata))
    )


def test_layers_with_different_tensor_specs_share_group_and_specs_are_read_once():
    first = layer("key", (2, 3), torch.float32)
    second = layer("value", (7,), torch.float16)
    manager = CacheManager([first, second], CacheConfig(3, 4), device="cpu")

    assert manager.group_count == 1
    assert manager.get_group_index(first) == manager.get_group_index(second) == 0
    assert manager.get_group_layers(0) == (first, second)
    assert tuple(manager.get_cache_tensors(first)["key"].shape) == (3, 4, 2, 3)
    assert tuple(manager.get_cache_tensors(second)["value"].shape) == (3, 4, 7)
    assert manager.get_cache_tensors(first)["key"].dtype is torch.float32
    assert manager.get_cache_tensors(second)["value"].dtype is torch.float16
    assert first.spec_calls == second.spec_calls == 1
    with pytest.raises(TypeError):
        manager.get_cache_tensors(first)["replacement"] = torch.empty(1)


def test_capacity_bounds_follow_full_recurrent_and_hybrid_group_order():
    full_first = layer("key", metadata={"kind": "full-first"})
    recurrent = layer("state", retention=CacheRetention.RECURRENT)
    full_last = layer("key", metadata={"kind": "full-last"})
    manager = CacheManager(
        [full_first, recurrent, full_last],
        CacheConfig(5, 16, max_requests=7),
        device="cpu",
    )

    assert manager.group_capacities == (5, 14, 5)
    assert manager.capacity_bound(0) == (0, 0, 0)
    assert manager.capacity_bound(31) == (2, 2, 2)
    assert manager.capacity_bound(32) == (2, 2, 2)
    assert manager.capacity_bound(33) == (3, 2, 3)


def test_max_requests_sizes_only_recurrent_groups():
    full = layer("key")
    recurrent = layer("state", retention=CacheRetention.RECURRENT)
    manager = CacheManager(
        [full, recurrent],
        CacheConfig(num_blocks=5, block_size=4, max_requests=2),
        device="cpu",
    )

    assert manager.group_capacities == (5, 4)
    assert manager.get_cache_tensors(full)["key"].shape[:2] == (5, 4)
    assert manager.get_cache_tensors(recurrent)["state"].shape[:2] == (2, 2)
    first, second, third = (manager.create_request_cache() for _ in range(3))
    manager.reserve(first, 4)
    manager.reserve(second, 4)
    with pytest.raises(MemoryError):
        manager.reserve(third, 4)
    assert manager.group_usage == (2, 4)


def test_capacity_bound_is_nonmutating_and_group_usage_tracks_each_group():
    full = layer("key", metadata={"kind": "full"})
    recurrent = layer("state", retention=CacheRetention.RECURRENT)
    manager = CacheManager([full, recurrent], CacheConfig(4, 16), device="cpu")
    request = manager.create_request_cache()

    assert manager.group_usage == (0, 0)
    reservation = manager.reserve(request, 17)
    before = (request.block_tables, request.cached_seq_len, manager.group_usage)

    assert manager.capacity_bound(33) == (3, 2)
    assert (request.block_tables, request.cached_seq_len, manager.group_usage) == before
    assert manager.group_usage == (2, 2)
    assert get_full_group(reservation, 0).block_table == (0, 1)
    assert get_recurrent_group(reservation, 1).state_slots == (0, 1)
    request.advance(17)
    manager.release(request)
    assert manager.group_usage == (0, 0)


def test_full_capacity_and_usage_follow_block_boundaries_at_block_size_16():
    manager = CacheManager([layer("key")], CacheConfig(3, 16), device="cpu")
    request = manager.create_request_cache()

    assert manager.capacity_bound(31) == (2,)
    assert manager.capacity_bound(32) == (2,)
    assert manager.capacity_bound(33) == (3,)

    at_31 = manager.reserve(request, 31)
    assert len(get_full_group(at_31).block_table) == 2
    assert manager.group_usage == (2,)
    request.advance(31)

    at_32 = manager.reserve(request, 1)
    assert len(get_full_group(at_32).block_table) == 2
    assert manager.group_usage == (2,)
    request.advance(1)

    at_33 = manager.reserve(request, 1)
    assert len(get_full_group(at_33).block_table) == 3
    assert manager.group_usage == (3,)
    manager.release(request)


def test_allocation_release_exhaustion_and_independent_requests():
    manager = CacheManager([layer("key")], CacheConfig(2, 4), device="cpu")
    first = manager.create_request_cache()
    second = manager.create_request_cache()
    assert isinstance(first, RequestCache)
    assert first is not second

    first_metadata = manager.reserve(first, 1)
    second_metadata = manager.reserve(second, 4)
    assert isinstance(first_metadata, CacheMetadata)
    assert full_block_tables(first_metadata) != full_block_tables(second_metadata)
    assert first.active and second.active
    assert first.cached_seq_len == second.cached_seq_len == 0
    assert first_metadata.previous_seq_len == 0

    third = manager.create_request_cache()
    with pytest.raises(MemoryError):
        manager.reserve(third, 1)

    manager.release(first)
    assert not first.active
    assert not any(first.block_tables)
    assert first.cached_seq_len == 0
    third_metadata = manager.reserve(third, 1)
    assert full_block_tables(third_metadata) == full_block_tables(first_metadata)
    manager.release(second)
    manager.release(third)


def test_oversized_request_fails_without_consuming_capacity():
    manager = CacheManager([layer("key")], CacheConfig(1, 4), device="cpu")
    request = manager.create_request_cache()

    with pytest.raises(MemoryError):
        manager.reserve(request, 5)

    metadata = manager.reserve(request, 4)
    assert full_block_tables(metadata) == ((0,),)
    manager.release(request)


def test_same_request_continues_six_then_three_and_advance_is_explicit():
    manager = CacheManager([layer("key")], CacheConfig(3, 4), device="cpu")
    request = manager.create_request_cache()
    first = manager.reserve(request, 6)

    assert request.active
    assert request.cached_seq_len == 0
    assert first.previous_seq_len == 0
    assert first.cached_lengths == (0,)
    assert full_slot_mappings(first) == (
        tuple(
            get_full_group(first).block_table[index // 4] * 4 + index % 4
            for index in range(6)
        ),
    )
    assert request.advance(6) is None
    assert request.cached_seq_len == 6

    continued = manager.reserve(request, 3)
    assert request.active
    assert request.cached_seq_len == 6
    assert len(get_full_group(continued).block_table) == 3
    assert (
        get_full_group(continued).block_table[:2] == get_full_group(first).block_table
    )
    assert continued.previous_seq_len == 6
    assert continued.num_new_tokens == 3
    assert continued.total_seq_len == 9
    assert continued.cached_lengths == (6,)
    assert full_slot_mappings(continued) == (
        tuple(
            get_full_group(continued).block_table[index // 4] * 4 + index % 4
            for index in range(6, 9)
        ),
    )
    assert request.advance(3) is None
    assert request.cached_seq_len == 9
    manager.release(request)


def test_zero_token_continuation_does_not_allocate_an_extra_block():
    manager = CacheManager([layer("key")], CacheConfig(2, 4), device="cpu")
    request = manager.create_request_cache()
    initial = manager.reserve(request, 6)
    request.advance(6)

    continued = manager.reserve(request, 0)
    assert full_block_tables(continued) == full_block_tables(initial)
    assert full_slot_mappings(continued) == ((),)
    assert continued.previous_seq_len == 6
    assert continued.total_seq_len == 6
    assert request.cached_seq_len == 6
    assert request.advance(0) is None
    manager.release(request)


def test_multigroup_capacity_is_preflighted_before_any_allocation():
    first_layer = layer("key", metadata={"kind": "first"})
    second_layer = layer("key", metadata={"kind": "second"})
    manager = CacheManager([first_layer, second_layer], CacheConfig(1, 4), device="cpu")

    occupied = manager._allocators[1].allocate()
    request = manager.create_request_cache()
    with pytest.raises(MemoryError):
        manager.reserve(request, 1)
    assert manager._allocators[0].num_available_blocks == 1
    assert not any(request.block_tables)
    assert request.cached_seq_len == 0
    manager._allocators[1].release(occupied)

    metadata = manager.reserve(request, 1)
    assert full_block_tables(metadata) == ((0,), (0,))
    assert full_slot_mappings(metadata) == ((0,), (0,))
    manager.release(request)


def test_failed_all_group_continuation_preserves_request_and_earlier_allocator():
    first_layer = layer("key", metadata={"kind": "first"})
    second_layer = layer("key", metadata={"kind": "second"})
    manager = CacheManager([first_layer, second_layer], CacheConfig(2, 4), device="cpu")
    request = manager.create_request_cache()
    initial = manager.reserve(request, 1)
    request.advance(1)
    occupied = manager._allocators[1].allocate()
    available_before = manager._allocators[0].num_available_blocks

    with pytest.raises(MemoryError):
        manager.reserve(request, 5)

    assert manager._allocators[0].num_available_blocks == available_before
    assert request.active
    assert request.block_tables == full_block_tables(initial)
    assert request.cached_seq_len == 1
    manager._allocators[1].release(occupied)

    continued = manager.reserve(request, 5)
    assert continued.previous_seq_len == 1
    assert (
        len(get_full_group(continued, 0).block_table)
        == len(get_full_group(continued, 1).block_table)
        == 2
    )
    request.advance(5)
    assert request.cached_seq_len == 6
    manager.release(request)


def test_layout_hook_receives_default_shape_and_can_adjust_inner_layout():
    attention_layer = FakeAttentionLayer(
        [
            TensorSpec("key", (2, 3), torch.float16),
            TensorSpec("value", (5, 2), torch.int32),
        ]
    )
    seen_shapes = []

    def layout_hook(spec, shape):
        seen_shapes.append((spec.name, shape))
        return shape[:2] + tuple(reversed(shape[2:]))

    manager = CacheManager(
        [attention_layer], CacheConfig(3, 4), device="cpu", layout_hook=layout_hook
    )
    tensors = manager.get_cache_tensors(attention_layer)

    assert seen_shapes == [("key", (3, 4, 2, 3)), ("value", (3, 4, 5, 2))]
    assert tuple(tensors["key"].shape) == (3, 4, 3, 2)
    assert tensors["key"].dtype is torch.float16
    assert tuple(tensors["value"].shape) == (3, 4, 2, 5)
    assert tensors["value"].dtype is torch.int32


def test_layout_hook_can_move_block_and_slot_axes():
    attention_layer = layer("key")
    manager = CacheManager(
        [attention_layer],
        CacheConfig(2, 4),
        device="cpu",
        layout_hook=lambda spec, shape: (shape[0], shape[2], shape[3], shape[1]),
    )
    assert manager.get_cache_tensors(attention_layer)["key"].shape == (2, 2, 3, 4)
    request = manager.create_request_cache()
    metadata = manager.reserve(request, 5)
    assert full_slot_mappings(metadata) == ((0, 1, 2, 3, 4),)
    manager.release(request)


def test_layout_hook_must_preserve_cache_capacity():
    with pytest.raises(ValueError, match="preserve"):
        CacheManager(
            [layer("key")],
            CacheConfig(2, 4),
            device="cpu",
            layout_hook=lambda spec, shape: (1,),
        )


def make_sliding_manager(max_requests=1, **kwargs):
    sliding = layer("key", retention=CacheRetention.SLIDING, metadata={"window": 5})
    return CacheManager(
        [sliding],
        CacheConfig(32, 4, max_requests=max_requests, max_chunk_tokens=4, **kwargs),
        device="cpu",
    )


def test_sliding_requests_outgrow_their_group_by_reusing_blocks():
    manager = make_sliding_manager()
    # Four earlier tokens and a chunk of four can touch three blocks.
    assert manager.group_capacities == manager.capacity_bound(1000) == (3,)
    request = manager.create_request_cache()
    for num_tokens in [3, 4, 4, 1, 1, 2, 4, 4, 1, 4]:
        start = request.cached_seq_len
        (needed,) = manager.additional_blocks(request, num_tokens)
        assert needed <= manager._allocators[0].num_available_blocks
        group = get_full_group(manager.reserve(request, num_tokens))
        assert group.first_block == max(0, start - 4) // 4
        positions = range(start, start + num_tokens)
        assert group.slot_mapping == tuple(
            group.block_table[position // 4 - group.first_block] * 4 + position % 4
            for position in positions
        )
        request.advance(num_tokens)
    manager.release(request)
    assert manager.group_usage == (0,)


def test_sliding_prefix_needs_only_the_blocks_in_its_last_window():
    manager = make_sliding_manager(max_requests=4, enable_prefix_caching=True)
    first = manager.create_request_cache()
    for _ in range(4):
        run_prefix(manager, first, 4)
    manager.release(first)

    second = manager.create_request_cache()
    # The next token sees four before it, which fill one block.
    assert manager._allocators[0].lookup(b"d") is not None
    manager._allocators[0].unpublish(manager._allocators[0].lookup(b"a"))
    manager.match_prefix(second, PREFIX_HASHES)
    assert second.cached_seq_len == 16
    assert get_full_group(manager.reserve(second, 1)).first_block == 3

    third = manager.create_request_cache()
    manager.match_prefix(third, [b"a", b"b", b"c", b"missing"])
    assert third.cached_seq_len == 12
    manager.release(second)
    manager.release(third)
    assert manager.group_usage == (0,)


def test_recurrent_pool_retries_commits_isolates_and_releases_state():
    attention_layer = layer("state", shape=(2, 3), retention=CacheRetention.RECURRENT)
    manager = CacheManager(
        [attention_layer], CacheConfig(2, 64, max_requests=2), device="cpu"
    )
    state = manager.get_cache_tensors(attention_layer)["state"]

    assert tuple(state.shape) == (2, 2, 2, 3)
    first = manager.create_request_cache()
    initial = manager.reserve(first, 5)
    assert recurrent_state_slots(initial) == ((0, 1),)
    available_after_initial = manager._allocators[0].num_available_blocks

    # A failed attempt leaves committed state unchanged and reuses the pending slot.
    retry = manager.reserve(first, 3)
    assert recurrent_state_slots(retry) == recurrent_state_slots(initial)
    assert manager._allocators[0].num_available_blocks == available_after_initial
    with pytest.raises(ValueError, match="partially advance"):
        first.advance(0)
    with pytest.raises(ValueError, match="partially advance"):
        first.advance(1)
    assert first.cached_seq_len == 0

    first.advance(3)
    continued = manager.reserve(first, 2)
    assert recurrent_state_slots(continued) == ((1, 0),)
    first.advance(2)
    final = manager.reserve(first, 1)
    assert recurrent_state_slots(final) == ((0, 1),)
    first.advance(1)

    second = manager.create_request_cache()
    second_metadata = manager.reserve(second, 1)
    assert recurrent_state_slots(second_metadata) == ((2, 3),)
    assert manager._allocators[0].num_available_blocks == 0

    third = manager.create_request_cache()
    with pytest.raises(MemoryError):
        manager.reserve(third, 1)

    manager.release(first)
    assert not first.active
    assert manager._allocators[0].num_available_blocks == 2
    ((read_slot, write_slot),) = recurrent_state_slots(manager.reserve(third, 1))
    assert {read_slot, write_slot} == {0, 1}
    manager.release(second)
    manager.release(third)


def test_recurrent_zero_reserve_does_not_allocate_or_toggle_buffers():
    attention_layer = layer("state", retention=CacheRetention.RECURRENT)
    manager = CacheManager(
        [attention_layer], CacheConfig(1, 4, max_requests=1), device="cpu"
    )
    request = manager.create_request_cache()

    empty = manager.reserve(request, 0)
    assert recurrent_state_slots(empty) == (None,)
    assert manager._allocators[0].num_available_blocks == 2
    request.advance(0)
    assert manager._allocators[0].num_available_blocks == 2

    initial = manager.reserve(request, 2)
    assert recurrent_state_slots(initial) == ((0, 1),)
    request.advance(2)

    zero = manager.reserve(request, 0)
    assert recurrent_state_slots(zero) == ((1, 0),)
    request.advance(0)
    continued = manager.reserve(request, 1)
    assert recurrent_state_slots(continued) == recurrent_state_slots(zero)
    assert manager._allocators[0].num_available_blocks == 0

    manager.release(request)
    assert manager._allocators[0].num_available_blocks == 2


PREFIX_HASHES = [b"a", b"b", b"c", b"d"]


def run_prefix(manager, request, num_tokens, *, keep_state=True):
    metadata = manager.reserve(request, num_tokens)
    manager.commit(request, num_tokens, PREFIX_HASHES, keep_state=keep_state)
    return metadata


def test_matched_blocks_are_shared_and_new_tokens_use_private_blocks():
    manager = CacheManager(
        [layer("key")], CacheConfig(6, 4, enable_prefix_caching=True), device="cpu"
    )
    first = manager.create_request_cache()
    run_prefix(manager, first, 10)
    second = manager.create_request_cache()
    # The third block is only partly filled, so it is not reusable.
    assert manager.match_prefix(second, PREFIX_HASHES) == 8
    assert second.cached_seq_len == 8
    assert manager.group_usage == (3,)

    metadata = manager.reserve(second, 2)
    assert second.block_tables[0][:2] == first.block_tables[0][:2]
    assert second.block_tables[0][2] != first.block_tables[0][2]
    assert metadata.previous_seq_len == 8
    manager.release(first)
    assert manager.group_usage == (3,)
    manager.release(second)
    assert manager.group_usage == (0,)


def test_match_stops_at_a_missing_block():
    manager = CacheManager(
        [layer("key")], CacheConfig(4, 4, enable_prefix_caching=True), device="cpu"
    )
    request = manager.create_request_cache()
    run_prefix(manager, request, 12)
    manager.release(request)
    second = manager.create_request_cache()
    assert manager.match_prefix(second, [b"a", b"missing", b"c"]) == 4
    assert second.cached_seq_len == 4


def test_reclaiming_takes_the_end_of_a_prefix_first():
    manager = CacheManager(
        [layer("key")], CacheConfig(3, 4, enable_prefix_caching=True), device="cpu"
    )
    request = manager.create_request_cache()
    run_prefix(manager, request, 12)
    manager.release(request)
    other = manager.create_request_cache()
    manager.reserve(other, 4)

    request = manager.create_request_cache()
    assert manager.match_prefix(request, PREFIX_HASHES) == 8


def test_saved_state_is_never_written_by_its_creator_or_its_readers():
    recurrent = layer("state", retention=CacheRetention.RECURRENT)
    manager = CacheManager(
        [layer("key"), recurrent],
        CacheConfig(
            8, 4, max_requests=2, enable_prefix_caching=True, num_state_snapshots=1
        ),
        device="cpu",
    )
    assert manager.group_capacities == (8, 6)
    creator = manager.create_request_cache()
    saved = get_recurrent_group(run_prefix(manager, creator, 4), 1).state_slots[1]
    reader = manager.create_request_cache()
    assert manager.match_prefix(reader, PREFIX_HASHES) == 4

    for request in (creator, reader):
        first = manager.reserve(request, 1)
        assert get_recurrent_group(first, 1).state_slots[0] == saved
        manager.commit(request, 1, PREFIX_HASHES, keep_state=False)
        for _ in range(2):
            later = run_prefix(manager, request, 1, keep_state=False)
            assert saved not in get_recurrent_group(later, 1).state_slots
    assert manager.group_usage[1] == 4  # the saved state is reclaimable
    third = manager.create_request_cache()
    manager.match_prefix(third, PREFIX_HASHES)
    assert third.block_tables[1] == (saved,)


def test_hybrid_match_ends_at_the_deepest_saved_state():
    manager = CacheManager(
        [layer("key"), layer("state", retention=CacheRetention.RECURRENT)],
        CacheConfig(8, 4, enable_prefix_caching=True),
        device="cpu",
    )
    request = manager.create_request_cache()
    run_prefix(manager, request, 4)
    run_prefix(manager, request, 9)  # ends inside a block, so nothing is saved
    second = manager.create_request_cache()
    assert manager.match_prefix(second, PREFIX_HASHES) == 12
    assert second.cached_seq_len == 4
    assert [len(table) for table in second.block_tables] == [1, 1]


def make_hybrid_prefix_manager(num_state_snapshots=4):
    return CacheManager(
        [layer("key"), layer("state", retention=CacheRetention.RECURRENT)],
        CacheConfig(
            16,
            4,
            max_requests=3,
            enable_prefix_caching=True,
            num_state_snapshots=num_state_snapshots,
        ),
        device="cpu",
    )


def test_temporary_states_replace_each_other_but_not_kept_ones():
    manager = make_hybrid_prefix_manager()
    request = manager.create_request_cache()
    run_prefix(manager, request, 4)
    for _ in range(12):
        run_prefix(manager, request, 1, keep_state=False)
    manager.release(request)

    states = manager._allocators[1]
    saved = [states.lookup(block_hash) is not None for block_hash in PREFIX_HASHES]
    assert saved == [True, False, False, True]
    follower = manager.create_request_cache()
    manager.match_prefix(follower, PREFIX_HASHES)
    assert follower.cached_seq_len == 16


def test_replaced_temporary_state_is_not_overwritten_while_others_read_it():
    manager = make_hybrid_prefix_manager()
    creator = manager.create_request_cache()
    run_prefix(manager, creator, 4, keep_state=False)
    readers = [manager.create_request_cache() for _ in range(2)]
    for reader in readers:
        manager.match_prefix(reader, PREFIX_HASHES)
    saved = readers[0].block_tables[1][0]
    run_prefix(manager, creator, 4, keep_state=False)
    assert manager._allocators[1].lookup(b"a") is None

    # The first reader moves on twice while the second has yet to read the state.
    for _ in range(2):
        metadata = run_prefix(manager, readers[0], 1)
        assert get_recurrent_group(metadata, 1).state_slots[1] != saved
    metadata = manager.reserve(readers[1], 1)
    assert get_recurrent_group(metadata, 1).state_slots[0] == saved


def test_started_request_can_move_onto_blocks_published_since():
    manager = make_hybrid_prefix_manager()
    behind = manager.create_request_cache()
    ahead = manager.create_request_cache()
    run_prefix(manager, behind, 6)
    run_prefix(manager, ahead, 12)
    manager.match_prefix(behind, PREFIX_HASHES)
    assert behind.cached_seq_len == 12
    # behind published its first block; the partial second one was given up.
    assert behind.block_tables[0][1:] == ahead.block_tables[0][1:]
    assert manager.group_usage[0] == 4
    manager.release(behind)
    manager.release(ahead)
    assert manager.group_usage == (0, 0)


def test_admission_discounts_only_blocks_that_requests_hold():
    manager = make_hybrid_prefix_manager()
    request = manager.create_request_cache()
    run_prefix(manager, request, 8)
    assert manager.admission_blocks(16, PREFIX_HASHES) == (2, 2)
    manager.release(request)
    assert manager.admission_blocks(16, PREFIX_HASHES) == (4, 2)


def test_full_and_recurrent_groups_have_distinct_slot_metadata():
    full_layer = layer("key")
    recurrent_layer = layer("state", retention=CacheRetention.RECURRENT)
    manager = CacheManager(
        [full_layer, recurrent_layer], CacheConfig(2, 4), device="cpu"
    )
    request = manager.create_request_cache()

    metadata = manager.reserve(request, 2)
    full_group_index = manager.get_group_index(full_layer)
    recurrent_group_index = manager.get_group_index(recurrent_layer)
    assert full_group_index != recurrent_group_index
    full_metadata = get_full_group(metadata, full_group_index)
    recurrent_metadata = get_recurrent_group(metadata, recurrent_group_index)
    assert full_metadata.block_table == (0,)
    assert full_metadata.slot_mapping == (0, 1)
    assert recurrent_metadata.state_slots == (0, 1)
    request.advance(2)
    manager.release(request)


def test_foreign_request_reserve_and_release_are_rejected():
    manager = CacheManager([layer("key")], CacheConfig(2, 4), device="cpu")
    other_manager = CacheManager([layer("key")], CacheConfig(2, 4), device="cpu")
    request = manager.create_request_cache()
    metadata = manager.reserve(request, 1)

    with pytest.raises(ValueError):
        other_manager.reserve(request, 1)
    with pytest.raises(ValueError):
        other_manager.release(request)

    assert request.active
    assert request.block_tables == full_block_tables(metadata)
    assert request.cached_seq_len == 0
    manager.release(request)


def test_double_release_is_rejected_after_blocks_are_reallocated():
    manager = CacheManager([layer("key")], CacheConfig(1, 4), device="cpu")
    first = manager.create_request_cache()
    first_metadata = manager.reserve(first, 1)
    manager.release(first)
    second = manager.create_request_cache()
    second_metadata = manager.reserve(second, 1)
    assert full_block_tables(second_metadata) == full_block_tables(first_metadata)

    with pytest.raises(ValueError):
        manager.release(first)
    assert second.active
    assert second.block_tables == full_block_tables(second_metadata)
    manager.release(second)


def test_released_request_cannot_be_reserved_or_advanced():
    manager = CacheManager([layer("key")], CacheConfig(1, 4), device="cpu")
    request = manager.create_request_cache()
    manager.reserve(request, 1)
    manager.release(request)

    assert not request.active
    assert not any(request.block_tables)
    assert request.cached_seq_len == 0
    with pytest.raises(ValueError):
        manager.reserve(request, 1)
    with pytest.raises(ValueError):
        request.advance(0)


def test_zero_tokens_and_no_layer_groups_are_supported():
    manager = CacheManager([], CacheConfig(1, 4), device="cpu")
    request = manager.create_request_cache()
    empty = manager.reserve(request, 0)

    assert manager.group_count == 0
    assert empty.cached_lengths == ()
    assert empty.group_metadata == ()
    assert empty.total_seq_len == 0
    assert request.cached_seq_len == 0
    request.advance(0)
    with pytest.raises(ValueError):
        request.advance(1)

    nonempty = manager.reserve(request, 5)
    assert nonempty.previous_seq_len == 0
    assert nonempty.group_metadata == ()
    assert request.cached_seq_len == 0
    with pytest.raises(ValueError):
        request.advance(6)
    request.advance(5)
    assert request.cached_seq_len == 5

    continued = manager.reserve(request, 2)
    assert continued.previous_seq_len == 5
    assert continued.total_seq_len == 7
    assert continued.group_metadata == ()
    request.advance(2)
    assert request.cached_seq_len == 7
    manager.release(request)
    assert request.cached_seq_len == 0
    assert not any(request.block_tables)


def test_metadata_is_immutable_and_snapshots_survive_continuation_and_release():
    manager = CacheManager([layer("key")], CacheConfig(2, 4), device="cpu")
    request = manager.create_request_cache()
    first = manager.reserve(request, 2)
    request.advance(2)

    first_group = get_full_group(first)
    with pytest.raises(TypeError):
        first_group.block_table[0] = 9
    with pytest.raises(FrozenInstanceError):
        first_group.block_table = (9,)

    continued = manager.reserve(request, 1)
    request.advance(1)
    assert first.previous_seq_len == 0
    assert first.num_new_tokens == 2
    assert first.total_seq_len == 2
    assert first.cached_lengths == (0,)
    assert full_slot_mappings(first) == ((0, 1),)
    assert continued.previous_seq_len == 2
    assert continued.num_new_tokens == 1
    assert continued.total_seq_len == 3
    assert full_slot_mappings(continued) == ((2,),)

    manager.release(request)
    assert not any(request.block_tables)
    assert request.cached_seq_len == 0
    assert full_block_tables(first) == ((0,),)
    assert full_block_tables(continued) == full_block_tables(first)
    assert first.total_seq_len == 2
    assert continued.total_seq_len == 3


def test_failed_execution_retry_reuses_excess_capacity_without_negative_allocation():
    manager = CacheManager([layer("key")], CacheConfig(2, 4), device="cpu")
    request = manager.create_request_cache()
    failed_execution = manager.reserve(request, 6)
    available_after_first_reserve = manager._allocators[0].num_available_blocks
    assert manager.group_usage == (2,)
    assert manager.capacity_bound(6) == (2,)

    # Without advance, a smaller retry starts at the same cached length.
    retry = manager.reserve(request, 3)

    assert request.cached_seq_len == 0
    assert full_block_tables(failed_execution) == full_block_tables(retry) == ((0, 1),)
    assert retry.previous_seq_len == 0
    assert retry.total_seq_len == 3
    assert full_slot_mappings(retry) == ((0, 1, 2),)
    assert manager.capacity_bound(3) == (1,)
    assert manager.group_usage == (2,)
    assert manager._allocators[0].num_available_blocks == available_after_first_reserve
    with pytest.raises(ValueError):
        request.advance(4)
    request.advance(3)
    assert request.cached_seq_len == 3
    manager.release(request)


def test_failed_continuation_keeps_request_ownership_and_reuses_partial_block():
    manager = CacheManager([layer("key")], CacheConfig(2, 4), device="cpu")
    request = manager.create_request_cache()
    first = manager.reserve(request, 3)
    request.advance(3)
    other = manager.create_request_cache()
    manager.reserve(other, 1)

    with pytest.raises(MemoryError):
        manager.reserve(request, 2)
    assert request.active
    assert request.block_tables == full_block_tables(first) == ((0,),)
    assert request.cached_seq_len == 3

    # The remaining slot in the owned block is usable even with a full pool.
    continued = manager.reserve(request, 1)
    assert full_block_tables(continued) == full_block_tables(first)
    assert full_slot_mappings(continued) == ((3,),)
    assert request.cached_seq_len == 3
    request.advance(1)
    manager.release(request)
    manager.release(other)


def test_fragmented_physical_blocks_keep_sequence_order_and_tensor_storage():
    attention_layer = layer("key")
    manager = CacheManager([attention_layer], CacheConfig(3, 4), device="cpu")
    tensor = manager.get_cache_tensors(attention_layer)["key"]
    pointer = tensor.data_ptr()
    first = manager.create_request_cache()
    second = manager.create_request_cache()
    third = manager.create_request_cache()
    manager.reserve(first, 1)
    manager.reserve(second, 1)
    manager.reserve(third, 1)
    second.advance(1)
    manager.release(first)
    manager.release(third)

    continued = manager.reserve(second, 8)
    assert full_block_tables(continued) == ((1, 2, 0),)
    assert full_slot_mappings(continued) == ((5, 6, 7, 8, 9, 10, 11, 0),)
    manager.release(second)
    assert manager.get_cache_tensors(attention_layer)["key"] is tensor
    assert tensor.data_ptr() == pointer


@pytest.mark.parametrize("num_new_tokens", [-1, 1.5, True])
def test_invalid_reserve_token_counts_leave_pool_available(num_new_tokens):
    manager = CacheManager([layer("key")], CacheConfig(1, 4), device="cpu")
    request = manager.create_request_cache()
    with pytest.raises(ValueError):
        manager.reserve(request, num_new_tokens)
    assert not any(request.block_tables)
    assert request.cached_seq_len == 0
    assert manager._allocators[0].num_available_blocks == 1

    metadata = manager.reserve(request, 4)
    assert full_block_tables(metadata) == ((0,),)
    manager.release(request)


@pytest.mark.parametrize("num_tokens", [-1, 1.5, True])
def test_invalid_advance_counts_leave_cached_length_unchanged(num_tokens):
    manager = CacheManager([layer("key")], CacheConfig(1, 4), device="cpu")
    request = manager.create_request_cache()
    manager.reserve(request, 4)

    with pytest.raises(ValueError):
        request.advance(num_tokens)
    assert request.cached_seq_len == 0
    assert request.active
    request.advance(4)
    assert request.cached_seq_len == 4
    manager.release(request)


def test_advance_cannot_exceed_last_reserved_extent():
    manager = CacheManager([layer("key")], CacheConfig(2, 4), device="cpu")
    request = manager.create_request_cache()
    manager.reserve(request, 2)

    with pytest.raises(ValueError):
        request.advance(3)
    assert request.cached_seq_len == 0
    request.advance(2)
    with pytest.raises(ValueError):
        request.advance(1)
    assert request.cached_seq_len == 2
    manager.release(request)


@pytest.mark.parametrize("dimension", [-1, 1.5])
def test_layout_hook_rejects_negative_or_noninteger_dimensions(dimension):
    with pytest.raises(ValueError, match="nonnegative integer"):
        CacheManager(
            [layer("key")],
            CacheConfig(2, 4),
            device="cpu",
            layout_hook=lambda spec, shape: shape[:2] + (dimension, 2),
        )
