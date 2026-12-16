from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from smol_infer.components.base_component import BaseComponent
from smol_infer.components.registry import register_component
from smol_infer.config.engine_config import EngineConfig


@register_component("zero_centered_rms_norm")
class ZeroCenteredRMSNorm(BaseComponent):
    """RMS normalization with a zero-centered learned scale."""

    def __init__(
        self,
        config: EngineConfig,
        prefix: str,
        normalized_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(config, prefix)
        self.weight = nn.Parameter(torch.zeros(normalized_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        input_dtype = hidden_states.dtype
        values = hidden_states.float()
        variance = values.square().mean(dim=-1, keepdim=True)
        values = values * torch.rsqrt(variance + self.variance_epsilon)
        return (values * (1.0 + self.weight.float())).to(input_dtype)


@register_component("gated_rms_norm")
class GatedRMSNorm(BaseComponent):
    """RMS normalization followed by the SiLU gate used by Gated DeltaNet."""

    def __init__(
        self,
        config: EngineConfig,
        prefix: str,
        normalized_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(config, prefix)
        self.weight = nn.Parameter(torch.ones(normalized_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: Tensor, gate: Tensor) -> Tensor:
        input_dtype = hidden_states.dtype
        values = hidden_states.float()
        variance = values.square().mean(dim=-1, keepdim=True)
        normalized = values * torch.rsqrt(variance + self.variance_epsilon)
        normalized = normalized * self.weight.float()
        return normalized.to(input_dtype) * F.silu(gate)
