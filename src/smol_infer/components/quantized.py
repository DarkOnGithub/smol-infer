from __future__ import annotations

import torch
from torch import Tensor, nn

from smol_infer.kernels import use_kernel
from smol_infer.kernels.quantized import QuantizedWeight

# Linear layers with fewer outputs, such as one per head, are unpacked. They hold
# almost no memory, and one dense matmul launches less work than unpacking does.
_MIN_PACKED_ROWS = 64


def _project(
    hidden_states: Tensor, weight: QuantizedWeight, variant: str | None = None
) -> Tensor:
    device, dtype = hidden_states.device.type, hidden_states.dtype
    kernel = use_kernel("quantized_linear", device, variant, dtype)
    return kernel(hidden_states, weight)


class QuantizedLinear(nn.Module):
    """A linear layer whose weight stays quantized in memory.

    Maps ``[..., in_features]`` inputs, in their dtype. The weight is not a
    parameter, so the layer must be created on its final device. ``variant`` names
    a ``quantized_linear`` kernel to use instead of the default.
    """

    def __init__(
        self,
        weight: QuantizedWeight,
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

    ``variant`` names the kernel for :meth:`project`, as in :class:`QuantizedLinear`.
    """

    def __init__(
        self, weight: QuantizedWeight, dtype: torch.dtype, variant: str | None = None
    ) -> None:
        super().__init__()
        self.weight = weight
        self.dtype = dtype
        self.variant = variant

    def forward(self, token_ids: Tensor) -> Tensor:
        rows = self.weight.select(token_ids.flatten()).dequantize(self.dtype)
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


def install_weight(
    model: nn.Module,
    name: str,
    weight: QuantizedWeight,
    dtype: torch.dtype,
    variant: str | None = None,
) -> None:
    """Make ``model`` compute with ``weight`` in place of the parameter ``name``.

    Replaces the linear or embedding layer that owns the parameter, so model code
    and checkpoint formats need not know about each other. The new layer keeps the
    old one's bias. ``dtype`` is that of the activations, and
    ``variant`` goes to the new layer.

    Raises:
        ValueError: If the shapes differ, or the owner is another kind of layer.
    """
    path, _, attribute = name.rpartition(".")
    owner = model.get_submodule(path)
    # Subclasses may change the forward, such as to scale embeddings.
    forwards = (nn.Linear.forward, nn.Embedding.forward)
    if (
        attribute != "weight"
        or not isinstance(owner, nn.Linear | nn.Embedding)
        or type(owner).forward not in forwards
    ):
        raise ValueError(f"{name!r} cannot use quantized weights")
    shape = (weight.rows, weight.columns)
    if shape != owner.weight.shape:
        raise ValueError(
            f"{name!r} has shape {tuple(owner.weight.shape)}, got weights of {shape}"
        )
    if isinstance(owner, nn.Embedding):
        model.set_submodule(path, QuantizedEmbedding(weight, dtype, variant))
    elif weight.rows < _MIN_PACKED_ROWS:
        owner.weight = nn.Parameter(weight.dequantize(dtype), requires_grad=False)
    else:
        model.set_submodule(path, QuantizedLinear(weight, owner.bias, variant))
