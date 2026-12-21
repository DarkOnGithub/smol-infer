"""Allocation and physical layout of per-layer cache tensors."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import prod
from types import MappingProxyType

import torch

from smol_infer.components.mixins.attention_mixin import (
    CacheRetention,
    CacheSpec,
    TensorSpec,
)
from smol_infer.config.cache_config import CacheConfig

LayoutHook = Callable[[TensorSpec, tuple[int, ...]], Sequence[int]]


def allocate_layer_tensors(
    spec: CacheSpec,
    config: CacheConfig,
    device: str | torch.device,
    layout_hook: LayoutHook | None,
) -> Mapping[str, torch.Tensor]:
    """Return one layer's uninitialized cache tensors, keyed by declared name.

    FULL tensors default to ``(num_blocks, block_size, *entry_shape)`` and
    RECURRENT tensors to ``(num_blocks, 2, *entry_shape)``. ``layout_hook`` may
    pick another physical shape with the same number of entries.
    """
    slots_per_block = config.block_size if spec.retention == CacheRetention.FULL else 2
    tensors: dict[str, torch.Tensor] = {}
    for tensor_spec in spec.tensors:
        if tensor_spec.name in tensors:
            raise ValueError(f"Duplicate cache tensor name: {tensor_spec.name!r}")
        default_shape = (config.num_blocks, slots_per_block, *tensor_spec.shape)
        physical_shape = default_shape
        if layout_hook is not None:
            physical_shape = tuple(layout_hook(tensor_spec, default_shape))
            if any(type(dim) is not int or dim < 0 for dim in physical_shape):
                raise ValueError("Layout dimensions must be nonnegative integers")
            if prod(physical_shape) != prod(default_shape):
                raise ValueError("Layout must preserve the number of cache entries")
        tensors[tensor_spec.name] = torch.empty(
            physical_shape, dtype=tensor_spec.dtype, device=device
        )
    return MappingProxyType(tensors)
