from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
from torch.nn import functional as F

from smol_infer.kernels.quantized import BlockFloatWeight, QuantizedStack
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled

type ExpertWeight = Tensor | BlockFloatWeight | QuantizedStack
# Combines the gate and up projections of ``[pairs, inner]`` each into one.
type GatedActivation = Callable[[Tensor, Tensor], Tensor]


@register_kernel(name="moe_experts", variant="torch")
@profiled("moe_experts.torch")
def moe_experts(
    hidden: Tensor,
    top_k_index: Tensor,
    top_k_weights: Tensor,
    gate_up: ExpertWeight,
    down: ExpertWeight,
    activation: GatedActivation,
) -> Tensor:
    """Send each token through its experts and add up their weighted outputs.

    ``hidden`` is ``[tokens, dim]``; the chosen experts and their weights are
    ``[tokens, top_k]``. ``gate_up`` is ``[experts, 2 * inner, dim]`` with the gate
    first, and ``down`` is ``[experts, dim, inner]``. Either may be quantized.
    Weighted outputs are summed in float32, or float64 for such inputs, and returned
    in the dtype of ``hidden``.

    This reference runs one expert after another, and has to wait for the device
    to learn which are in use.
    """

    def project(x: Tensor, weight: ExpertWeight, expert: int) -> Tensor:
        matrix = weight[expert]
        if not isinstance(matrix, Tensor):
            matrix = matrix.dequantize(x.dtype)
        return F.linear(x, matrix)

    wide = torch.promote_types(hidden.dtype, torch.float32)
    output = torch.zeros_like(hidden, dtype=wide)
    for expert in top_k_index.unique().tolist():
        tokens, ranks = torch.where(top_k_index == expert)
        gate, up = project(hidden[tokens], gate_up, expert).chunk(2, dim=-1)
        result = project(activation(gate, up), down, expert).to(wide)
        weights = top_k_weights[tokens, ranks, None].to(wide)
        output.index_add_(0, tokens, result * weights)
    return output.to(hidden.dtype)
