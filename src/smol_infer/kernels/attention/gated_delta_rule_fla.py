from __future__ import annotations

import torch
from torch import Tensor

from smol_infer.kernels.attention.gated_delta_rule import (
    gated_delta_rule as torch_gated_delta_rule,
)
from smol_infer.kernels.registry import register_kernel
from smol_infer.telemetry import profiled


@register_kernel(
    name="gated_delta_rule",
    backends={"cuda"},
    variant="fla",
    # Too inexact to replace the reference in float32.
    optimized_for={torch.bfloat16, torch.float16},
)
def fla_gated_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Run prompts through flash-linear-attention's fused Triton kernels.

    Takes and returns the same as the ``torch`` variant, which still runs single
    tokens. Meant for half precision: intermediates are rounded to the dtype of
    ``q``, ``k``, and ``v``, and even float32 inputs only give about three digits.
    The first call for new head sizes or a new dtype compiles for up to a minute;
    Triton caches the result on disk.
    """
    run = torch_gated_delta_rule if q.shape[1] <= 1 else _run_chunks
    return run(q, k, v, log_decay, beta, initial_state, output_final_state)


@profiled("gated_delta_rule.fla")
def _run_chunks(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    log_decay: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    output_final_state: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    # Importing FLA takes seconds; only pay for it when it is used.
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    output, state = chunk_gated_delta_rule(
        q,
        k,
        v,
        log_decay,
        beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
    )
    return (output, state) if output_final_state else output
