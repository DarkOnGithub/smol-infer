"""Load GGUF tensors into a model, keeping quantized matrices packed."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import prod
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from torch import Tensor, nn

from smol_infer.components.quantized import install_experts, install_weight
from smol_infer.kernels.quantized import QuantizedWeight, pack_weight
from smol_infer.model.gguf.blocks import (
    BLOCK_TYPES,
    DENSE_TYPES,
    UNSUPPORTED_TYPES,
    BlockType,
    DecodedBlocks,
)
from smol_infer.model.gguf.reader import GGUFFile, GGUFTensor

# Weights unpacked at a time, which bounds the memory loading needs beyond the
# model. Embeddings alone would otherwise take several times their final size.
_CHUNK_WEIGHTS = 1 << 26


@dataclass(frozen=True, slots=True)
class GGUFSource:
    """Where one of our parameters comes from in a GGUF file.

    ``rows`` and ``columns`` list the GGUF indices that form our rows and columns,
    in our order; None takes all. Quantized matrices can only move whole groups of
    columns that share a scale. ``transform`` undoes a change of values or shape by
    the converter, and applies to dense tensors in their stored precision.
    """

    name: str
    rows: Tensor | None = None
    columns: Tensor | None = None
    transform: Callable[[Tensor], Tensor] | None = None


def find_gguf(reference: str | Path) -> Path:
    """Resolve a local path, or ``owner/repo/file.gguf`` on the hub."""
    path = Path(reference)
    if path.is_file():
        return path
    parts = str(reference).split("/", 2)
    if len(parts) != 3:
        raise FileNotFoundError(f"No GGUF file at {reference}")
    return Path(hf_hub_download("/".join(parts[:2]), parts[2]))


def _check(file: GGUFFile, sources: Mapping[str, GGUFSource]) -> None:
    """Reject files we cannot load before allocating anything."""
    missing = sorted({x.name for x in sources.values()} - file.tensors.keys())
    if missing:
        raise ValueError(f"{file.path} has no tensors named {', '.join(missing)}")
    unsupported = {
        f"{source.name} ({UNSUPPORTED_TYPES.get(type_id, f'type {type_id}')})"
        for source in sources.values()
        if (type_id := file.tensors[source.name].type_id) not in DENSE_TYPES
        and type_id not in BLOCK_TYPES
    }
    if unsupported:
        supported = ", ".join(block.name for block in BLOCK_TYPES.values())
        raise ValueError(
            f"{file.path} has unsupported tensor types: "
            f"{', '.join(sorted(unsupported))}; supported: F32, F16, BF16, {supported}"
        )


def _read_dense(
    file: GGUFFile, tensor: GGUFTensor, source: GGUFSource, device: torch.device
) -> Tensor:
    dtype = DENSE_TYPES[tensor.type_id]
    data = file.read(tensor, prod(tensor.shape) * dtype.itemsize)
    value = data.to(device).view(dtype).view(tensor.shape)
    if source.rows is not None:
        value = value[source.rows.to(device)]
    if source.columns is not None:
        value = value[:, source.columns.to(device)]
    return value if source.transform is None else source.transform(value)


def _group_order(columns: Tensor, group: int) -> Tensor:
    """Reduce a column order to one of whole groups."""
    order = columns.view(-1, group)
    first = order[:, :1]
    if (first % group).any() or (order != first + torch.arange(group)).any():
        raise ValueError(f"Column order splits groups of {group} quantized weights")
    return first.squeeze(1) // group


def _reorder_columns(blocks: DecodedBlocks, columns: Tensor) -> DecodedBlocks:
    def reorder(values: Tensor) -> Tensor:
        group = len(columns) // values.shape[1]
        return values[:, _group_order(columns, group).to(values.device)]

    offset = None if blocks.offset is None else reorder(blocks.offset)
    return DecodedBlocks(reorder(blocks.codes), reorder(blocks.scale), offset)


def _read_quantized(
    file: GGUFFile,
    tensor: GGUFTensor,
    block: BlockType,
    source: GGUFSource,
    device: torch.device,
) -> QuantizedWeight:
    """Pack a matrix, or the rows of all matrices in a stack."""
    *stacked, columns = tensor.shape
    rows = prod(stacked)
    row_bytes = columns // block.block_weights * block.block_bytes
    data = file.read(tensor, rows * row_bytes).view(rows, row_bytes)
    order = source.rows if source.rows is not None else torch.arange(rows)
    parts = []
    for selected in order.split(max(1, _CHUNK_WEIGHTS // columns)):
        first, last = int(selected[0]), int(selected[-1])
        if last - first + 1 == len(selected) and bool((selected.diff() == 1).all()):
            chunk = data[first : last + 1]  # Avoids a copy in host memory.
        else:
            chunk = data[selected]
        decoded = block.decode(chunk.to(device).unflatten(1, (-1, block.block_bytes)))
        if source.columns is not None:
            decoded = _reorder_columns(decoded, source.columns)
        parts.append(
            pack_weight(
                decoded.codes,
                block.bits,
                block.zero_point,
                decoded.scale,
                decoded.offset,
            )
        )
    return QuantizedWeight.concatenate(parts)


@torch.no_grad()
def load_gguf_weights(
    model: nn.Module,
    file: GGUFFile,
    sources: Mapping[str, GGUFSource],
    device: torch.device,
    dtype: torch.dtype,
    quantized_linear: str | None = None,
) -> None:
    """Fill ``model``, built on the meta device, from a GGUF file.

    ``sources`` maps the names of parameters and of buffers that the file has, and
    may name others too. Dense tensors are converted to ``dtype``. Quantized ones go
    through :func:`install_weight`, with ``quantized_linear`` as their kernel
    variant, or through :func:`install_experts` if they have three dimensions.

    Raises:
        ValueError: If a parameter has no source, or the file lacks its tensor or
            stores it in a type we do not support. The message names them.
    """
    unmapped = [name for name, _ in model.named_parameters() if name not in sources]
    if unmapped:
        raise ValueError(f"No GGUF source for {', '.join(unmapped)}")
    targets = dict(model.named_parameters())
    targets |= {name: x for name, x in model.named_buffers() if name in sources}
    sources = {name: sources[name] for name in targets}
    _check(file, sources)
    for name, target in targets.items():
        source = sources[name]
        tensor = file.tensors[source.name]
        block = BLOCK_TYPES.get(tensor.type_id)
        if block is not None:
            weight = _read_quantized(file, tensor, block, source, device)
            if target.ndim == 3:
                install_experts(model, name, weight)
            else:
                install_weight(model, name, weight, dtype, quantized_linear)
            continue
        value = _read_dense(file, tensor, source, device).to(dtype)
        if value.shape != target.shape:
            raise ValueError(
                f"{name!r} has shape {tuple(target.shape)}, but {source.name} "
                f"gives {tuple(value.shape)}"
            )
        # The owner may be a new layer by now, if this is a quantized layer's bias.
        path, _, attribute = name.rpartition(".")
        owner = model.get_submodule(path)
        if isinstance(target, nn.Parameter):
            value = nn.Parameter(value, requires_grad=False)
        setattr(owner, attribute, value)
    if device.type == "cuda":
        # Packing large embeddings leaves gigabytes unused in PyTorch's pool, where
        # streams, graphs, and other libraries cannot allocate them.
        torch.cuda.empty_cache()
