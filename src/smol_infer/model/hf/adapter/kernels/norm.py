"""Normalization replacements for Hugging Face's norm layers."""

from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F


def rms_norm(module: nn.Module, hidden_states: Tensor) -> Tensor:
    normalized = F.rms_norm(
        hidden_states.float(), module.weight.shape, eps=module.variance_epsilon
    )
    # Scale after rounding, like HF, so that reduced precision gives its tokens.
    return module.weight * normalized.to(hidden_states.dtype)


def zero_centered_rms_norm(module: nn.Module, x: Tensor) -> Tensor:
    scale = 1.0 + module.weight.float()
    return F.rms_norm(x.float(), scale.shape, scale, module.eps).to(x.dtype)
