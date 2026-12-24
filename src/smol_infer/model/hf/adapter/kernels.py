"""Run our kernels where Hugging Face marks its own as replaceable."""

from __future__ import annotations

from types import MethodType
from typing import Any

from torch import Tensor, nn
from torch.nn import functional as F

from smol_infer.kernels import gated_delta_rule


def _delta_rule(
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
    return gated_delta_rule(
        query, key, value, g, beta, initial_state, output_final_state=True
    )


def _rms_norm(module: nn.Module, hidden_states: Tensor) -> Tensor:
    normalized = F.rms_norm(
        hidden_states.float(), module.weight.shape, eps=module.variance_epsilon
    )
    # Scale after rounding, like HF, so that reduced precision gives its tokens.
    return module.weight * normalized.to(hidden_states.dtype)


def _zero_centered_rms_norm(module: nn.Module, x: Tensor) -> Tensor:
    scale = 1.0 + module.weight.float()
    return F.rms_norm(x.float(), scale.shape, scale, module.eps).to(x.dtype)


# Keyed by the name HF gives a kernel, which all model families share. Its gated
# norm is missing because families disagree on what that name computes.
_FORWARDS = {
    "chunk_gated_delta_rule": _delta_rule,
    "fused_recurrent_gated_delta_rule": _delta_rule,
    "RMSNorm": _rms_norm,
    "RMSNormZeroCentered": _zero_centered_rms_norm,
}


def use_engine_kernels(model: nn.Module) -> None:
    """Replace the kernels of ``model`` that we have a faster version of.

    Other models are unaffected, because HF gives each module its own copy of
    the kernel functions it calls.
    """
    for module in model.modules():
        for target in (module, *getattr(module, "_kernel_funcs", {}).values()):
            # Subclasses may compute something else, so ignore inherited names.
            name = vars(type(target)).get("kernel_layer_name")
            if name in _FORWARDS:
                target.forward = MethodType(_FORWARDS[name], target)
