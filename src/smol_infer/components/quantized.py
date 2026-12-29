from __future__ import annotations

import torch
from torch import Tensor, nn

from smol_infer.kernels import use_kernel
from smol_infer.kernels.quantized import (
    BlockFloatWeight,
    QuantizedStack,
    QuantizedWeight,
)

# Linear layers with fewer outputs, such as one per head, are unpacked. They hold
# almost no memory, and one dense matmul launches less work than unpacking does.
_MIN_PACKED_ROWS = 64


def _project(
    hidden_states: Tensor,
    weight: QuantizedWeight | BlockFloatWeight,
    variant: str | None = None,
) -> Tensor:
    is_float = isinstance(weight, BlockFloatWeight)
    name = "block_float_linear" if is_float else "quantized_linear"
    kernel = use_kernel(name, hidden_states.device.type, variant, hidden_states.dtype)
    return kernel(hidden_states, weight)


class QuantizedLinear(nn.Module):
    """A linear layer whose weight stays quantized in memory.

    Maps ``[..., in_features]`` inputs, in their dtype. The weight is not a
    parameter, so the layer must be created on its final device. ``variant`` names
    a kernel to use instead of the default: a ``quantized_linear`` one for integer
    weights, or a ``block_float_linear`` one.
    """

    def __init__(
        self,
        weight: QuantizedWeight | BlockFloatWeight,
        bias: nn.Parameter | None = None,
        variant: str | None = None,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.bias = bias
        self.variant = variant
        self.in_features = weight.columns
        self.out_features = weight.rows

    def forward(self, hidden_states: Tensor) -> Tensor:
        # Kernels need contiguous rows, which Hugging Face's callers may not pass.
        rows = hidden_states.contiguous().view(-1, self.in_features)
        output = _project(rows, self.weight, self.variant)
        if self.bias is not None:
            output = output + self.bias
        return output.view(*hidden_states.shape[:-1], self.out_features)


class QuantizedEmbedding(nn.Module):
    """Token embeddings that stay quantized. Lookups return ``dtype``.

    Lookups are multiplied by ``scale``, rounded to ``dtype``; projections are not.
    ``variant`` names the kernel for :meth:`project`, as in :class:`QuantizedLinear`.
    """

    def __init__(
        self,
        weight: QuantizedWeight,
        dtype: torch.dtype,
        variant: str | None = None,
        scale: float | None = None,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.dtype = dtype
        self.variant = variant
        self.scale = None if scale is None else torch.tensor(scale, dtype=dtype).item()

    def forward(self, token_ids: Tensor) -> Tensor:
        rows = self.weight.select(token_ids.flatten()).dequantize(self.dtype)
        if self.scale is not None:
            rows *= self.scale
        return rows.view(*token_ids.shape, self.weight.columns)

    def project(self, hidden_states: Tensor) -> Tensor:
        """Return ``[tokens, vocab]`` logits."""
        return _project(hidden_states, self.weight, self.variant)


def tied_head(embedding: nn.Module) -> nn.Module:
    """Return an output layer that shares the weight of ``embedding``."""
    if isinstance(embedding, QuantizedEmbedding):
        return QuantizedLinear(embedding.weight, variant=embedding.variant)
    assert isinstance(embedding, nn.Embedding)
    head = nn.Linear(
        embedding.embedding_dim, embedding.num_embeddings, bias=False, device="meta"
    )
    head.weight = embedding.weight
    return head


def install_experts(model: nn.Module, name: str, weight: QuantizedWeight) -> None:
    """Replace the ``[experts, rows, columns]`` parameter ``name`` by a stack.

    ``weight`` has the rows of all experts. The module that owns the parameter must
    pass it to the ``moe_experts`` kernel, which accepts stacks.
    """
    path, _, attribute = name.rpartition(".")
    owner = model.get_submodule(path)
    shape = tuple(getattr(owner, attribute).shape)
    stack = QuantizedStack(weight, shape[0])
    if stack.shape != shape:
        raise ValueError(f"{name!r} has shape {shape}, got weights of {stack.shape}")
    # Modules only accept tensors in place of a parameter.
    delattr(owner, attribute)
    setattr(owner, attribute, stack)


def install_weight(
    model: nn.Module,
    name: str,
    weight: QuantizedWeight | BlockFloatWeight,
    dtype: torch.dtype,
    variant: str | None = None,
) -> None:
    """Make ``model`` compute with ``weight`` in place of the parameter ``name``.

    Replaces the linear or embedding layer that owns the parameter, so model code
    and checkpoint formats need not know about each other. The new layer keeps the
    old one's bias, or the scale of Hugging Face's scaled embeddings. ``dtype`` is
    that of the activations, and ``variant`` goes to the new layer.

    Raises:
        ValueError: If the shapes differ, or the owner is another kind of layer.
    """
    path, _, attribute = name.rpartition(".")
    owner = model.get_submodule(path)
    # Subclasses may change the forward. Those of embeddings with this attribute
    # only multiply by it.
    embedding_scale = getattr(owner, "scalar_embed_scale", None)
    forwards = (nn.Linear.forward, nn.Embedding.forward)
    if (
        attribute != "weight"
        or not isinstance(owner, nn.Linear | nn.Embedding)
        or (type(owner).forward not in forwards and embedding_scale is None)
    ):
        raise ValueError(f"{name!r} cannot use quantized weights")
    shape = (weight.rows, weight.columns)
    if shape != owner.weight.shape:
        raise ValueError(
            f"{name!r} has shape {tuple(owner.weight.shape)}, got weights of {shape}"
        )
    if isinstance(owner, nn.Embedding):
        embedding = QuantizedEmbedding(weight, dtype, variant, embedding_scale)
        model.set_submodule(path, embedding)
    elif weight.rows < _MIN_PACKED_ROWS:
        owner.weight = nn.Parameter(weight.dequantize(dtype), requires_grad=False)
    else:
        model.set_submodule(path, QuantizedLinear(weight, owner.bias, variant))
