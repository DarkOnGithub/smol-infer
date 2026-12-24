"""Run our kernels where Hugging Face marks its own as replaceable."""

from __future__ import annotations

from types import MethodType

from torch import nn

from smol_infer.model.hf.adapter.kernels.delta_rule import gated_delta_rule
from smol_infer.model.hf.adapter.kernels.norm import rms_norm, zero_centered_rms_norm

# Keyed by the name HF gives a kernel, which all model families share. Its gated
# norm is missing because families disagree on what that name computes.
_FORWARDS = {
    "chunk_gated_delta_rule": gated_delta_rule,
    "fused_recurrent_gated_delta_rule": gated_delta_rule,
    "RMSNorm": rms_norm,
    "RMSNormZeroCentered": zero_centered_rms_norm,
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
