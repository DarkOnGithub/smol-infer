from math import prod

import pytest
import torch

from smol_infer.components.mixins.attention_mixin import (
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.config.cache_config import CacheConfig
from smol_infer.engine.cache.cache_manager import CacheManager
from smol_infer.engine.cache.metadata import FullCacheGroupMetadata
from smol_infer.kernels import use_kernel
from smol_infer.kernels.cache import (
    gather_paged,
    gather_paged_batch,
    scatter_paged,
)


class _AttentionLayer:
    def __init__(self, name, shape, dtype):
        self._spec = CacheSpec(
            tensors=(TensorSpec(name, shape, dtype),),
            retention=CacheRetention.FULL,
        )

    def get_cache_specs(self):
        return self._spec


@pytest.mark.parametrize(
    "entry_shape",
    [
        pytest.param((), id="scalar"),
        pytest.param((2, 4), id="two-head-axes"),
        pytest.param((2, 3), id="small-head-axes"),
        pytest.param((1, 3), id="singleton-head-axis"),
        pytest.param((6,), id="vector"),
    ],
)
def test_scatter_and_gather_support_arbitrary_entry_shapes(entry_shape):
    cache = torch.full((4, 3, *entry_shape), -1.0)
    entries = torch.arange(1, 3 * prod(entry_shape) + 1, dtype=torch.float32)
    entries = entries.reshape((3, *entry_shape))
    slots = torch.tensor([10, 1, 6], dtype=torch.int64)
    scatter = use_kernel("scatter_paged", backend="cpu", variant="torch")
    gather = use_kernel("gather_paged", backend="cpu", variant="torch")

    scatter(cache, entries, slots)
    gathered = gather(cache, torch.tensor([3, 0, 2, 1]), seq_len=7)

    untouched = torch.full(entry_shape, -1.0)
    expected = torch.stack(
        [untouched, entries[0], untouched, untouched, entries[1], untouched, entries[2]]
    )
    assert gathered.shape == (7, *entry_shape)
    torch.testing.assert_close(gathered, expected)


def test_packed_scatter_writes_multiple_requests_without_touching_other_slots():
    cache = torch.full((5, 4, 2), -99.0)
    original = cache.clone()
    pointer = cache.data_ptr()
    entries = torch.tensor([[1.0, 11.0], [2.0, 22.0], [3.0, 33.0], [4.0, 44.0]])
    # Interleaved packed tokens from two requests, targeting noncontiguous slots.
    slots = torch.tensor([17, 3, 14, 7], dtype=torch.int32)

    result = scatter_paged(cache, entries, slots)

    expected_cache = original.clone()
    expected_cache[4, 1] = entries[0]
    expected_cache[0, 3] = entries[1]
    expected_cache[3, 2] = entries[2]
    expected_cache[1, 3] = entries[3]
    assert result is None
    assert cache.data_ptr() == pointer
    torch.testing.assert_close(cache, expected_cache)


def test_noncontiguous_cache_and_entries_preserve_reference_axis_order():
    cache = torch.full((3, 3, 4, 2), -7.0).transpose(-1, -2)
    entry_storage = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)
    entries = entry_storage.transpose(-1, -2)
    assert not cache.is_contiguous()
    assert not entries.is_contiguous()

    scatter_paged(cache, entries, torch.tensor([8, 2]))
    gathered = gather_paged(cache, torch.tensor([2, 0]), seq_len=6)

    untouched = torch.full((2, 4), -7.0)
    expected = torch.stack(
        [untouched, untouched, entries[0], untouched, untouched, entries[1]]
    )
    torch.testing.assert_close(gathered, expected)


@pytest.mark.parametrize(
    ("dtype", "fill_value"),
    [
        (torch.float16, 0),
        (torch.bfloat16, 0),
        (torch.float32, 0),
        (torch.float64, 0),
        (torch.int64, 0),
        (torch.bool, True),
    ],
)
def test_scatter_and_gather_preserve_supported_cache_dtypes(dtype, fill_value):
    cache = torch.full((2, 2, 1), fill_value, dtype=dtype)
    entries = torch.tensor([[1], [0]], dtype=dtype)

    scatter_paged(cache, entries, torch.tensor([3, 0]))
    gathered = gather_paged(cache, torch.tensor([0, 1]), seq_len=4)

    expected = torch.tensor([[0], [0], [0], [1]], dtype=dtype)
    if dtype is torch.bool:
        expected = torch.tensor([[False], [True], [True], [True]], dtype=dtype)
    torch.testing.assert_close(gathered, expected)


def test_scatter_accepts_safe_float32_to_float16_cast():
    cache = torch.zeros((2, 2, 2), dtype=torch.float16)
    entries = torch.tensor([[0.125, -2.5], [1.75, 4.0]], dtype=torch.float32)

    scatter_paged(cache, entries, torch.tensor([3, 0]))
    gathered = gather_paged(cache, torch.tensor([0, 1]), seq_len=4)

    expected = torch.zeros((4, 2), dtype=torch.float16)
    expected[0] = entries[1].to(torch.float16)
    expected[3] = entries[0].to(torch.float16)
    torch.testing.assert_close(gathered, expected)


def test_manager_metadata_drives_append_only_cross_block_continuation():
    layer = _AttentionLayer("key", (2,), torch.float32)
    manager = CacheManager(
        [layer], CacheConfig(num_blocks=4, block_size=3), device="cpu"
    )
    cache = manager.get_cache_tensors(layer)["key"]
    cache.fill_(-1)

    first_blocker = manager.create_request_cache()
    spacer = manager.create_request_cache()
    request = manager.create_request_cache()
    manager.reserve(first_blocker, 1)
    manager.reserve(spacer, 1)
    initial = manager.reserve(request, 2)
    first_entries = torch.tensor([[10.0, 11.0], [20.0, 21.0]])
    initial_group = initial.group_metadata[0]
    assert isinstance(initial_group, FullCacheGroupMetadata)
    scatter_paged(
        cache,
        first_entries,
        torch.tensor(initial_group.slot_mapping, dtype=torch.int64),
    )
    request.advance(2)

    # Releasing the middle allocation makes the continued logical block table
    # noncontiguous in physical storage: (2, 1).
    manager.release(spacer)
    continuation = manager.reserve(request, 4)
    continuation_entries = torch.tensor(
        [[30.0, 31.0], [40.0, 41.0], [50.0, 51.0], [60.0, 61.0]]
    )
    continuation_group = continuation.group_metadata[0]
    assert isinstance(continuation_group, FullCacheGroupMetadata)
    scatter_paged(
        cache,
        continuation_entries,
        torch.tensor(continuation_group.slot_mapping, dtype=torch.int32),
    )
    request.advance(4)

    block_table = torch.tensor(continuation_group.block_table, dtype=torch.int64)
    gathered = gather_paged(cache, block_table, seq_len=6)
    torch.testing.assert_close(
        gathered, torch.cat((first_entries, continuation_entries), dim=0)
    )
    manager.release(request)
    manager.release(first_blocker)


@pytest.mark.parametrize("num_blocks", [0, 2])
def test_empty_scatter_and_zero_block_empty_cache(num_blocks):
    cache = torch.full((num_blocks, 2, 3), 12, dtype=torch.float64)
    original = cache.clone()
    empty_entries = torch.empty((0, 3), dtype=torch.float64)

    result = scatter_paged(cache, empty_entries, torch.empty((0,), dtype=torch.int32))
    gathered = gather_paged(cache, torch.empty((0,), dtype=torch.int64), seq_len=0)

    assert result is None
    assert gathered.shape == (0, 3)
    assert gathered.dtype is torch.float64
    assert gathered.device == cache.device
    torch.testing.assert_close(cache, original)


def test_batched_gather_uses_each_fragmented_block_table_and_zeros_padding():
    cache = torch.full((4, 2, 1), float("nan"))
    cache[3, 0] = 10
    cache[3, 1] = 11
    cache[0, 0] = 12
    cache[2, 0] = 20
    cache[2, 1] = 21

    gathered = gather_paged_batch(
        cache,
        torch.tensor([[3, 0], [2, 1]], dtype=torch.int64),
        torch.tensor([3, 2], dtype=torch.int64),
        max_seq_len=3,
    )

    expected = torch.tensor([[[10], [11], [12]], [[20], [21], [0]]], dtype=cache.dtype)
    torch.testing.assert_close(gathered, expected)


def test_batched_gather_empty_batch_preserves_entry_shape():
    cache = torch.empty((2, 3, 2, 1), dtype=torch.float32)

    gathered = gather_paged_batch(
        cache,
        torch.empty((0, 1), dtype=torch.int64),
        torch.empty((0,), dtype=torch.int64),
        max_seq_len=2,
    )

    assert gathered.shape == (0, 2, 2, 1)
    assert gathered.device == cache.device


def test_zero_length_gather_returns_empty_entry_shape():
    cache = torch.empty((2, 3, 2, 1), dtype=torch.float32)

    gathered = gather_paged(cache, torch.tensor([1]), seq_len=0)

    assert gathered.shape == (0, 2, 1)
    assert gathered.dtype is cache.dtype
    assert gathered.device == cache.device


@pytest.mark.parametrize("cache", [torch.empty((4,)), torch.empty((2, 0, 1))])
def test_cache_requires_block_and_token_axes_with_positive_block_size(cache):
    with pytest.raises(ValueError):
        scatter_paged(cache, torch.empty((0,)), torch.empty((0,), dtype=torch.int64))
    with pytest.raises(ValueError):
        gather_paged(cache, torch.empty((0,), dtype=torch.int64), seq_len=0)


@pytest.mark.parametrize(
    ("entries", "match"),
    [
        (torch.empty((1, 2)), "shape"),
        (torch.empty((2,)), "shape"),
        (torch.empty((2, 3)), "shape"),
    ],
)
def test_scatter_rejects_entry_count_rank_and_trailing_shape_mismatches(entries, match):
    cache = torch.zeros((2, 2, 2))
    slots = torch.tensor([0, 1])

    with pytest.raises(ValueError, match=match):
        scatter_paged(cache, entries, slots)


@pytest.mark.parametrize(
    "slot_mapping",
    [torch.tensor([[0, 1]]), torch.tensor([0.0, 1.0]), torch.tensor([True, False])],
)
def test_scatter_rejects_nonvector_or_unsupported_index_dtype(slot_mapping):
    cache = torch.zeros((2, 2, 1))
    entries = torch.zeros((2, 1))
    exception = ValueError if slot_mapping.ndim != 1 else TypeError

    with pytest.raises(exception):
        scatter_paged(cache, entries, slot_mapping)


@pytest.mark.parametrize(
    "entries",
    [
        torch.ones((2, 1), dtype=torch.complex64),
        torch.ones((2, 1), dtype=torch.float32),
    ],
)
def test_scatter_rejects_incompatible_casts_without_writing(entries):
    cache = torch.full((1, 2, 1), 5, dtype=torch.int64)
    original = cache.clone()

    with pytest.raises(TypeError):
        scatter_paged(cache, entries, torch.tensor([0, 1]))
    torch.testing.assert_close(cache, original)


@pytest.mark.parametrize(
    "block_table", [torch.tensor([[0]]), torch.tensor([0.0]), torch.tensor([True])]
)
def test_gather_rejects_nonvector_or_unsupported_block_table(block_table):
    cache = torch.zeros((2, 2, 1))
    exception = ValueError if block_table.ndim != 1 else TypeError

    with pytest.raises(exception):
        gather_paged(cache, block_table, seq_len=0)


@pytest.mark.parametrize("seq_len", [-1, True, 1.5])
def test_gather_rejects_negative_or_noninteger_sequence_lengths(seq_len):
    with pytest.raises(ValueError):
        gather_paged(torch.zeros((2, 2, 1)), torch.tensor([0]), seq_len=seq_len)


def test_gather_rejects_insufficient_block_table_capacity():
    with pytest.raises(ValueError, match="enough"):
        gather_paged(torch.zeros((2, 2, 1)), torch.tensor([0]), seq_len=3)
