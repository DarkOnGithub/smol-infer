from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


@register_kernel(name="clip_norm", variant="torch")
@profiled("clip_norm.torch")
def clip_norm(
    x: Tensor,
    threshold: float,
    scale: Tensor | None = None,
    token_scale: Tensor | None = None,
) -> Tensor:
    """Shorten the vectors of ``[tokens, heads, dim]`` that exceed ``threshold``.

    ``scale``, ``[heads, dim]``, multiplies them before. ``token_scale``, a float32
    ``[tokens]``, does so afterwards. Computes in float32, or float64 for such inputs,
    and rounds once, to the dtype of ``x``.
    """
    wide = torch.promote_types(x.dtype, torch.float32)
    vectors = x.to(wide)
    if scale is not None:
        vectors = vectors * scale.to(wide)
    norm = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    factor = (threshold / (norm + 1e-6)).clamp(max=1.0)
    if token_scale is not None:
        factor = factor * token_scale[:, None, None]
    return (vectors * factor).to(x.dtype)


@triton.jit
def _clip_kernel(
    x,
    scale,
    token_scale,
    output,
    HEADS,
    DIM,
    threshold,
    HAS_SCALE: tl.constexpr,
    HAS_TOKEN_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64)
    column = tl.arange(0, BLOCK)
    mask = column < DIM
    values = tl.load(x + index * DIM + column, mask=mask, other=0).to(tl.float32)
    if HAS_SCALE:
        head = scale + index % HEADS * DIM
        values *= tl.load(head + column, mask=mask, other=0).to(tl.float32)
    norm = tl.sqrt(tl.sum(values * values))
    factor = tl.minimum(threshold / (norm + 1e-6), 1.0)
    if HAS_TOKEN_SCALE:
        factor *= tl.load(token_scale + index // HEADS)
    values *= factor
    tl.store(
        output + index * DIM + column, values.to(output.dtype.element_ty), mask=mask
    )


@register_kernel(
    name="clip_norm",
    variant="triton",
    backends={"cuda"},
    optimized_for={torch.bfloat16, torch.float16, torch.float32},
)
@profiled("clip_norm.triton")
def triton_clip_norm(
    x: Tensor,
    threshold: float,
    scale: Tensor | None = None,
    token_scale: Tensor | None = None,
) -> Tensor:
    """Do the same in one launch."""
    x = x.contiguous()
    tokens, heads, dim = x.shape
    output = torch.empty_like(x)
    block = triton.next_power_of_2(dim)
    _clip_kernel[(tokens * heads,)](
        x,
        scale,
        token_scale,
        output,
        heads,
        dim,
        threshold,
        HAS_SCALE=scale is not None,
        HAS_TOKEN_SCALE=token_scale is not None,
        BLOCK=block,
        num_warps=min(max(block // 128, 1), 16),
    )
    return output
