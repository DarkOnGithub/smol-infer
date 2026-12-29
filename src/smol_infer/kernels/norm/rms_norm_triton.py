from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


@triton.jit
def _norm_kernel(
    x,
    weight,
    gate,
    output,
    DIM,
    GROUPS,
    eps,
    HAS_GATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Normalize one group, which must fit into registers."""
    index = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, BLOCK)
    mask = column < DIM
    values = tl.load(x + index * DIM + column, mask=mask, other=0).to(tl.float32)
    scale = tl.load(weight + index % GROUPS * DIM + column, mask=mask, other=0)
    values *= tl.rsqrt(tl.sum(values * values) / DIM + eps)
    values *= scale.to(tl.float32)
    if HAS_GATE:
        gates = tl.load(gate + index * DIM + column, mask=mask, other=0)
        values *= tl.sigmoid(gates.to(tl.float32))
    tl.store(
        output + index * DIM + column, values.to(output.dtype.element_ty), mask=mask
    )


@register_kernel(
    name="rms_norm",
    variant="triton",
    backends={"cuda"},
    optimized_for={torch.bfloat16, torch.float16, torch.float32},
)
@profiled("rms_norm.triton")
def triton_rms_norm(
    x: Tensor, weight: Tensor, eps: float, gate: Tensor | None = None
) -> Tensor:
    """Do the same in one launch, without float32 copies."""
    x = x.contiguous()
    dim = weight.shape[-1]
    output = torch.empty_like(x)
    block = triton.next_power_of_2(dim)
    _norm_kernel[(x.numel() // dim,)](
        x,
        weight,
        None if gate is None else gate.contiguous(),
        output,
        dim,
        weight.numel() // dim,
        eps,
        HAS_GATE=gate is not None,
        BLOCK=block,
        num_warps=min(max(block // 128, 1), 16),
    )
    return output
