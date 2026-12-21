import torch

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


def _validate_cache(cache: torch.Tensor) -> None:
    if cache.ndim < 2 or cache.shape[1] == 0:
        raise ValueError(
            "cache must have shape (num_blocks, block_size, *entry_shape) with block_size > 0"
        )


def _validate_indices(indices: torch.Tensor, device: torch.device, name: str) -> None:
    if indices.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} must have int32 or int64 dtype")
    if indices.device != device:
        raise ValueError(f"{name} must be on the cache device")


@register_kernel(name="scatter_paged", backends={"cpu", "cuda"}, variant="torch")
@profiled("scatter_paged.torch")
def scatter_paged(
    cache: torch.Tensor,
    entries: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """Write entries in place using linear physical token-slot indices.

    ``cache`` has shape ``(P, B, *entry_shape)``, ``entries`` has shape
    ``(N, *entry_shape)``, and ``slot_mapping`` has shape ``(N,)``. All tensors
    must share a device; indices must be int32 or int64. Entry dtypes compatible
    under ``torch.can_cast`` are converted to the cache dtype when necessary.
    Trailing dimensions are opaque, and tokens may belong to multiple requests.

    The caller must reserve destination slots and ensure they are in range and
    unique within this operation. The ``P`` and ``B`` axes must be adjacent in
    memory. Allocation, ownership, and synchronization are not handled.
    """
    _validate_cache(cache)
    _validate_indices(slot_mapping, cache.device, "slot_mapping")
    if entries.shape != (slot_mapping.numel(), *cache.shape[2:]):
        raise ValueError("entries must have shape (num_slots, *cache.shape[2:])")
    if entries.device != cache.device:
        raise ValueError("entries must be on the cache device")
    if not torch.can_cast(entries.dtype, cache.dtype):
        raise TypeError("entries dtype cannot be cast to the cache dtype")
    # view, not reshape: a silent copy would discard the write.
    slots = cache.view(cache.shape[0] * cache.shape[1], *cache.shape[2:])
    slots.index_copy_(0, slot_mapping.long(), entries.to(dtype=cache.dtype))


@register_kernel(name="gather_paged", backends={"cpu", "cuda"}, variant="torch")
@profiled("gather_paged.torch")
def gather_paged(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
) -> torch.Tensor:
    """Materialize one request's cached entries in logical token order.

    ``block_table`` is a one-dimensional int32/int64 tensor on the cache device,
    listing physical blocks in sequence order. Only the first ``seq_len`` token
    entries are copied, excluding unused slots and excess reserved blocks.
    The result has shape ``(seq_len, *cache.shape[2:])`` and the cache dtype.

    This is a reference read for backends such as SDPA, not a prerequisite for
    native paged attention, which can read the physical cache directly.
    """
    _validate_cache(cache)
    _validate_indices(block_table, cache.device, "block_table")
    if type(seq_len) is not int or seq_len < 0:
        raise ValueError("seq_len must be a nonnegative integer")
    block_size = cache.shape[1]
    if seq_len > block_table.numel() * block_size:
        raise ValueError("block_table does not contain enough blocks for seq_len")
    num_blocks = (seq_len + block_size - 1) // block_size
    # Whole-block copies avoid building and applying one index per token.
    return cache.index_select(0, block_table[:num_blocks]).flatten(0, 1)[:seq_len]


@register_kernel(name="gather_paged_batch", backends={"cpu", "cuda"}, variant="torch")
@profiled("gather_paged_batch.torch")
def gather_paged_batch(
    cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int | None = None,
) -> torch.Tensor:
    """Gather variable-length request histories into one padded batch.

    ``block_tables`` has shape ``(batch, blocks)`` and uses zero-filled block
    IDs for padding. ``seq_lens`` contains each row's logical history length.
    The returned shape is ``(batch, max_seq_len, *entry_shape)``; padding is
    zeroed because NaNs in stale slots would survive an attention mask. Lengths
    must not exceed ``max_seq_len``; omitting it synchronizes with the host.
    """
    _validate_cache(cache)
    if block_tables.ndim != 2:
        raise ValueError("block_tables must be two-dimensional")
    if block_tables.dtype not in (torch.int32, torch.int64):
        raise TypeError("block_tables must have int32 or int64 dtype")
    if block_tables.device != cache.device:
        raise ValueError("block_tables must be on the cache device")
    if seq_lens.ndim != 1 or seq_lens.shape[0] != block_tables.shape[0]:
        raise ValueError("seq_lens must have one length per block-table row")
    if seq_lens.dtype not in (torch.int32, torch.int64):
        raise TypeError("seq_lens must have int32 or int64 dtype")
    if seq_lens.device != cache.device:
        raise ValueError("seq_lens must be on the cache device")
    if max_seq_len is None:
        max_seq_len = int(seq_lens.max().item()) if seq_lens.numel() else 0
    if type(max_seq_len) is not int or max_seq_len < 0:
        raise ValueError("max_seq_len must be a nonnegative integer")
    if max_seq_len > block_tables.shape[1] * cache.shape[1]:
        raise ValueError("block_tables do not contain enough blocks for max_seq_len")
    batch_size = block_tables.shape[0]
    if batch_size == 0 or max_seq_len == 0:
        return cache.new_zeros((batch_size, max_seq_len, *cache.shape[2:]))

    block_size = cache.shape[1]
    num_blocks = (max_seq_len + block_size - 1) // block_size
    blocks = cache.index_select(0, block_tables[:, :num_blocks].reshape(-1))
    gathered = blocks.reshape(batch_size, num_blocks * block_size, *cache.shape[2:])
    gathered = gathered[:, :max_seq_len]
    positions = torch.arange(max_seq_len, device=cache.device)
    valid = positions.unsqueeze(0) < seq_lens.unsqueeze(1)
    valid = valid.reshape(batch_size, max_seq_len, *([1] * (cache.ndim - 2)))
    return gathered.masked_fill_(~valid, 0)
