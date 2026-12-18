"""Reference PyTorch storage operations for ``(blocks, tokens, *entry_shape)``.

These helpers do not allocate blocks or manage ownership. Index bounds checks
synchronize CUDA inputs with the host; optimized backends may bypass these
reference operations and consume physical cache tensors directly.
"""

import torch

from smol_infer.kernels.registry import register_kernel


def _validate_cache(cache: torch.Tensor) -> None:
    if cache.ndim < 2 or cache.shape[1] == 0:
        raise ValueError(
            "cache must have shape (num_blocks, block_size, *entry_shape) with block_size > 0"
        )


def _validate_indices(
    indices: torch.Tensor, size: int, device: torch.device, name: str
) -> None:
    if indices.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(f"{name} must have int32 or int64 dtype")
    if indices.device != device:
        raise ValueError(f"{name} must be on the cache device")
    if indices.numel() and torch.any((indices < 0) | (indices >= size)):
        raise IndexError(f"{name} contains an out-of-range index")


@register_kernel(name="scatter_paged", backends={"cpu", "cuda"}, variant="torch")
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

    The caller must reserve destination slots and ensure they are unique within
    this operation. Allocation, ownership, and synchronization are not handled.
    """
    _validate_cache(cache)
    block_size = cache.shape[1]
    _validate_indices(
        slot_mapping, cache.shape[0] * block_size, cache.device, "slot_mapping"
    )
    if entries.shape != (slot_mapping.numel(), *cache.shape[2:]):
        raise ValueError("entries must have shape (num_slots, *cache.shape[2:])")
    if entries.device != cache.device:
        raise ValueError("entries must be on the cache device")
    if not torch.can_cast(entries.dtype, cache.dtype):
        raise TypeError("entries dtype cannot be cast to the cache dtype")
    if slot_mapping.numel() == 0:
        return
    block_ids = slot_mapping // block_size
    offsets = slot_mapping % block_size
    cache[block_ids, offsets] = entries.to(dtype=cache.dtype)


@register_kernel(name="gather_paged", backends={"cpu", "cuda"}, variant="torch")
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
    _validate_indices(block_table, cache.shape[0], cache.device, "block_table")
    if type(seq_len) is not int or seq_len < 0:
        raise ValueError("seq_len must be a nonnegative integer")
    block_size = cache.shape[1]
    if seq_len > block_table.numel() * block_size:
        raise ValueError("block_table does not contain enough blocks for seq_len")
    if seq_len == 0:
        return cache.new_empty((0, *cache.shape[2:]))
    positions = torch.arange(seq_len, device=cache.device)
    block_ids = block_table[positions // block_size]
    return cache[block_ids, positions % block_size]
