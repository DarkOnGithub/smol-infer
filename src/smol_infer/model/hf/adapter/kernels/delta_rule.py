"""Gated delta rule replacements for Hugging Face's linear attention kernels."""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from smol_infer.kernels import use_kernel


def gated_delta_rule(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor | None = None,
    **kwargs: Any,
) -> tuple[Tensor, Tensor]:
    # HF models always ask for normalized queries and keys, which ours implies.
    kernel = use_kernel("gated_delta_rule", value.device.type, dtype=value.dtype)
    return kernel(query, key, value, g, beta, initial_state, output_final_state=True)
